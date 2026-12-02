import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from broutegpt_agent.context_compiler import ContextCompiler, compile_gear1_context  # noqa: E402


def main() -> None:
    plan_path = ROOT / ".broutegpt" / "dp_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else {}
    dps_by_id = {int(d["id"]): d for d in plan.get("dps", [])}

    # Test Gear-1 slicing on Wave 1C DP 127 & DP 128 (broutegpt_core/config.py)
    for target_id in (127, 128):
        dp = dps_by_id.get(
            target_id,
            {
                "id": target_id,
                "title": "Config loader & key validation",
                "description": "Update load_all_api_keys and redact_secret in broutegpt_core/config.py",
                "deliverables": ["broutegpt_core/config.py", f"verify_dp{target_id}.py"],
                "verification_criteria": "Verify load_all_api_keys and redact_secret",
            },
        )
        res = compile_gear1_context(dp, project_root=ROOT, max_tokens=4800)
        ctx = res["context_text"]
        tok = res["estimated_tokens"]
        print(
            f"[DP 2 | Gear-1 DP {target_id}] api_calls={res['api_calls']} | tokens={tok:,} (<5,000) | "
            f"targets={res['target_files']} | neighbors={res['neighbors']}"
        )
        assert res["api_calls"] == 0, "Gear 1 must make 0 API calls"
        assert tok < 5000, f"Expected Gear-1 bundle < 5000 tokens, got {tok}"
        assert "broutegpt_core/config.py" in ctx, "Missing target file broutegpt_core/config.py"
        assert "import " in ctx, "Missing L1..imports_end header in Gear-1 slice"
        assert "broutegpt.py" in res["neighbors"], f"Expected broutegpt.py in 1-hop neighbors, got {res['neighbors']}"
        assert "1-Hop Caller/Re-Exporter Stub: broutegpt.py" in ctx, "Missing broutegpt.py re-exporter stub"

    # Test outline_file & read_symbol on a multi-symbol module (broutegpt_agent/condenser.py)
    compiler = ContextCompiler(ROOT)
    outline = compiler.outline_file("broutegpt_agent/condenser.py")
    assert "compute_dynamic_token_budget" in outline and "RollingCondenser" in outline
    sym_src = compiler.read_symbol("broutegpt_agent/condenser.py", "compute_dynamic_token_budget")
    assert "def compute_dynamic_token_budget" in sym_src
    print(f"[DP 2 | Outline & ReadSymbol] outline_chars={len(outline)} | symbol_lines={len(sym_src.splitlines())}")

    # Test apply_symbol_patch + atomic SyntaxError rollback in an isolated temp copy
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "broutegpt_core").mkdir(parents=True)
        shutil.copy2(ROOT / "broutegpt_core" / "config.py", tmp_dir / "broutegpt_core" / "config.py")
        tmp_cc = ContextCompiler(tmp_dir)

        orig_cfg = (tmp_dir / "broutegpt_core" / "config.py").read_text(encoding="utf-8")
        # 1. Invalid syntax must roll back atomically
        bad_patch = tmp_cc.apply_symbol_patch(
            "broutegpt_core/config.py",
            "load_all_api_keys",
            "def load_all_api_keys(:\n    return {}",
        )
        assert bad_patch["ok"] is False and bad_patch["rolled_back"] is True
        after_bad = (tmp_dir / "broutegpt_core" / "config.py").read_text(encoding="utf-8")
        assert after_bad == orig_cfg, "File content must remain untouched after syntax rollback"

        # 2. Valid replacement must succeed and update AST metadata
        good_patch = tmp_cc.apply_symbol_patch(
            "broutegpt_core/config.py",
            "load_all_api_keys",
            'def load_all_api_keys(env_path: str = ".env") -> dict:\n    return {"_patched": env_path}',
        )
        assert good_patch["ok"] is True and good_patch["rolled_back"] is False
        after_good = (tmp_dir / "broutegpt_core" / "config.py").read_text(encoding="utf-8")
        assert '"_patched": env_path' in after_good
        print("[DP 2 | Symbol Splicer] syntax_rollback=PASS | valid_splice=PASS")

    print("\nDP 2 VERIFICATION PASSED!")


if __name__ == "__main__":
    main()

