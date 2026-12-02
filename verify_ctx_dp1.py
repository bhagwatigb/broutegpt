import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from broutegpt import _estimate_text_tokens  # noqa: E402
from broutegpt_agent.context_compiler import (  # noqa: E402
    BUILTIN_NAMES,
    STDLIB_TOP_MODULES,
    ContextCompiler,
    build_ast_metadata,
)


def main() -> None:
    t0 = time.perf_counter()
    meta = build_ast_metadata(ROOT, force=True)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    meta_path = ROOT / ".broutegpt" / "ast_metadata.json"
    assert meta_path.is_file(), f"Missing {meta_path}"

    raw_json = meta_path.read_text(encoding="utf-8")
    parsed = json.loads(raw_json)
    index_tokens = _estimate_text_tokens(raw_json)
    total_repo_tokens = int(parsed["total_repo_tokens"])
    file_count = int(parsed["file_count"])
    ratio = round(total_repo_tokens / max(1, index_tokens), 1)

    print(
        f"[DP 1 | AST Index] files={file_count} | repo_tokens={total_repo_tokens:,} | "
        f"index_tokens={index_tokens:,} (<6,500) | compression={ratio}x | build_ms={elapsed_ms}ms"
    )
    assert file_count >= 15, f"Expected >= 15 Python files indexed, got {file_count}"
    assert index_tokens < 6500, f"Expected index_tokens < 6500, got {index_tokens}"

    files = parsed["files"]
    assert "broutegpt_core/config.py" in files, "broutegpt_core/config.py missing from ast_metadata.json"
    assert "broutegpt.py" in files, "broutegpt.py missing from ast_metadata.json"

    # Verify broutegpt_core/config.py line spans match actual source lines
    cfg_meta = files["broutegpt_core/config.py"]
    cfg_lines = (ROOT / "broutegpt_core" / "config.py").read_text(encoding="utf-8").splitlines()
    imp_lo, imp_hi = cfg_meta["imports"]["span"]
    assert 1 <= imp_lo <= imp_hi <= len(cfg_lines), f"Invalid imports span: {cfg_meta['imports']['span']}"

    cfg_syms = {s["name"]: s for s in cfg_meta["symbols"]}
    assert "load_all_api_keys" in cfg_syms, f"load_all_api_keys missing from config.py symbols: {list(cfg_syms)}"
    la_lo, la_hi = cfg_syms["load_all_api_keys"]["span"]
    assert 1 <= la_lo <= la_hi <= len(cfg_lines), f"Invalid span for load_all_api_keys: {[la_lo, la_hi]}"
    span_text = "\n".join(cfg_lines[la_lo - 1 : la_hi])
    assert "def load_all_api_keys" in span_text, f"Span L{la_lo}..L{la_hi} does not contain def load_all_api_keys"
    la_tok = cfg_syms["load_all_api_keys"].get("tokens") or _estimate_text_tokens(span_text)
    cfg_line_cnt = cfg_meta.get("lines") or len(cfg_lines)
    print(
        f"[DP 1 | config.py] lines={cfg_line_cnt} | imports=L{imp_lo}..L{imp_hi} | "
        f"load_all_api_keys=L{la_lo}..L{la_hi} ({la_tok} tok)"
    )

    # Verify broutegpt.py re-exports and reverse_importers edges
    root_shim = files["broutegpt.py"]
    rev_imp = parsed["reverse_importers"]
    assert "broutegpt.py" in rev_imp.get("broutegpt_core/config.py", []), (
        f"Expected broutegpt.py in reverse_importers['broutegpt_core/config.py'], got {rev_imp.get('broutegpt_core/config.py')}"
    )
    assert len(root_shim.get("reexports", [])) > 0, "Expected non-empty reexports in broutegpt.py"
    print(
        f"[DP 1 | broutegpt.py] reexports={len(root_shim['reexports'])} | "
        f"config_importers={rev_imp['broutegpt_core/config.py']}"
    )

    # Verify no stdlib/builtin pollution in intra-repo call edges
    leaked_calls = []
    for fpath, fdata in files.items():
        for sym in fdata.get("symbols", []):
            for call_name in sym.get("calls", []):
                if call_name in BUILTIN_NAMES or call_name in STDLIB_TOP_MODULES:
                    leaked_calls.append((fpath, sym["name"], call_name))
            for meth in sym.get("methods", []):
                for call_name in meth.get("calls", []):
                    if call_name in BUILTIN_NAMES or call_name in STDLIB_TOP_MODULES:
                        leaked_calls.append((fpath, meth["name"], call_name))
    assert not leaked_calls, f"Stdlib/builtin calls leaked into intra-repo call edges: {leaked_calls[:5]}"

    # Verify incremental cache hit preserves identical index
    compiler = ContextCompiler(ROOT)
    meta_cached = compiler.build_ast_metadata(force=False)
    assert meta_cached["file_count"] == meta["file_count"]
    assert meta_cached["index_tokens"] == meta["index_tokens"]
    print("[DP 1 | Cache & Edge Purity] stdlib_leaks=0 | incremental_cache=PASS")
    print("\nDP 1 VERIFICATION PASSED!")


if __name__ == "__main__":
    main()

