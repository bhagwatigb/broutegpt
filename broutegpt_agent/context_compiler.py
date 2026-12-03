import ast
import builtins
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from broutegpt import _estimate_text_tokens
except Exception:
    def _estimate_text_tokens(text: str) -> int:
        if not text:
            return 0
        return max(1, (len(text) + 3) // 4)


INDEXER_VERSION = 1
MAX_INDEX_TOKENS = 5800
MAX_MEDIATOR_PROMPT_TOKENS = 6400
MAX_GEAR2_BUNDLE_TOKENS = 7800

MEDIATOR_SYSTEM_PROMPT = (
    "You are a principal software architect acting as a surgical Context Mediator. "
    "Given ONLY a Decision Point (DP) specification and a compressed AST repository index, "
    "select the exact target files and symbols needed to execute or fix the DP with minimal token overhead. "
    "Respond with ONLY valid JSON matching this schema:\n"
    '{"targets": ["rel/path.py"], "symbols": ["symbol_or_Class.method"], '
    '"plan": ["step 1", "step 2"], "worker_prompt": "concise execution brief"}'
)


def _extract_mediator_json(raw_text: str) -> Dict[str, Any]:
    text = str(raw_text or "").strip()
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    candidates = [b.strip() for b in fenced if b.strip()]
    first, last = text.find("{"), text.rfind("}")
    if first != -1 and last > first:
        candidates.append(text[first : last + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    raise ValueError("Mediator output did not contain a valid JSON object.")


def _validate_mediator_pack(raw_text: str) -> Optional[str]:
    try:
        obj = _extract_mediator_json(raw_text)
        if not isinstance(obj.get("targets"), list):
            return "Mediator JSON must include a 'targets' list."
        if not isinstance(obj.get("symbols"), list):
            return "Mediator JSON must include a 'symbols' list."
        return None
    except Exception as exc:
        return str(exc)

IGNORE_DIRS: Set[str] = {
    ".git",
    ".broutegpt",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "venv",
    ".venv",
    "node_modules",
    "dist",
    "build",
}

BUILTIN_NAMES: Set[str] = set(dir(builtins)) | {
    "self",
    "cls",
    "super",
    "print",
    "len",
    "range",
    "enumerate",
    "zip",
    "map",
    "filter",
    "sorted",
    "reversed",
    "min",
    "max",
    "sum",
    "any",
    "all",
    "isinstance",
    "issubclass",
    "hasattr",
    "getattr",
    "setattr",
    "delattr",
    "type",
    "id",
    "repr",
    "str",
    "int",
    "float",
    "bool",
    "list",
    "dict",
    "set",
    "tuple",
    "bytes",
    "bytearray",
    "open",
    "iter",
    "next",
}

COMMON_NON_REPO_METHODS: Set[str] = {
    "append",
    "extend",
    "insert",
    "pop",
    "remove",
    "clear",
    "copy",
    "update",
    "get",
    "setdefault",
    "items",
    "keys",
    "values",
    "add",
    "discard",
    "union",
    "intersection",
    "difference",
    "issubset",
    "strip",
    "lstrip",
    "rstrip",
    "split",
    "rsplit",
    "splitlines",
    "join",
    "replace",
    "startswith",
    "endswith",
    "lower",
    "upper",
    "title",
    "encode",
    "decode",
    "format",
    "find",
    "rfind",
    "index",
    "count",
    "match",
    "search",
    "findall",
    "sub",
    "compile",
    "groups",
    "group",
    "loads",
    "dumps",
    "load",
    "dump",
    "read_text",
    "write_text",
    "read_bytes",
    "write_bytes",
    "exists",
    "is_file",
    "is_dir",
    "mkdir",
    "rglob",
    "glob",
    "resolve",
    "expanduser",
    "relative_to",
    "stat",
    "unlink",
    "parse",
    "unparse",
    "walk",
    "iter_child_nodes",
    "run",
    "Popen",
    "perf_counter",
    "time",
    "sleep",
    "now",
    "isoformat",
    "fromtimestamp",
    "info",
    "debug",
    "warning",
    "error",
    "exception",
}

STDLIB_TOP_MODULES: Set[str] = set(getattr(sys, "stdlib_module_names", set())) | {
    "os",
    "sys",
    "re",
    "json",
    "ast",
    "csv",
    "time",
    "math",
    "hashlib",
    "shutil",
    "subprocess",
    "threading",
    "pathlib",
    "typing",
    "datetime",
    "collections",
    "functools",
    "itertools",
    "concurrent",
    "unittest",
    "tempfile",
    "io",
    "logging",
    "urllib",
    "http",
    "socket",
    "inspect",
    "dataclasses",
    "copy",
    "glob",
    "fnmatch",
    "traceback",
    "contextlib",
}


def _node_span(node: ast.AST) -> Tuple[int, int]:
    decorators = getattr(node, "decorator_list", None) or []
    start_line = decorators[0].lineno if decorators else getattr(node, "lineno", 1)
    end_line = getattr(node, "end_lineno", start_line) or start_line
    return int(start_line), max(int(start_line), int(end_line))


def _slice_tokens(lines: List[str], start_line: int, end_line: int) -> int:
    if not lines:
        return 0
    lo = max(1, start_line)
    hi = min(len(lines), max(lo, end_line))
    snippet = "\n".join(lines[lo - 1 : hi])
    return _estimate_text_tokens(snippet)


def _format_arg(arg: ast.arg, include_annotations: bool = True) -> str:
    if not include_annotations or arg.annotation is None:
        return arg.arg
    try:
        ann = ast.unparse(arg.annotation)
        if len(ann) > 28:
            return arg.arg
        return f"{arg.arg}: {ann}"
    except Exception:
        return arg.arg


def _format_signature(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    include_annotations: bool = True,
) -> str:
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    parts: List[str] = []

    posonly = getattr(node.args, "posonlyargs", [])
    regular = node.args.args
    all_pos = list(posonly) + list(regular)
    defaults = [None] * (len(all_pos) - len(node.args.defaults)) + list(node.args.defaults)

    for idx, (arg, default) in enumerate(zip(all_pos, defaults)):
        item = _format_arg(arg, include_annotations=include_annotations)
        if default is not None:
            try:
                d_txt = ast.unparse(default)
                item += f"={d_txt if len(d_txt) <= 20 else '...'}"
            except Exception:
                item += "=..."
        parts.append(item)
        if posonly and idx == len(posonly) - 1:
            parts.append("/")

    if node.args.vararg is not None:
        parts.append(f"*{_format_arg(node.args.vararg, include_annotations=include_annotations)}")
    elif node.args.kwonlyargs:
        parts.append("*")

    for kw_arg, kw_def in zip(node.args.kwonlyargs, node.args.kw_defaults):
        item = _format_arg(kw_arg, include_annotations=include_annotations)
        if kw_def is not None:
            try:
                d_txt = ast.unparse(kw_def)
                item += f"={d_txt if len(d_txt) <= 20 else '...'}"
            except Exception:
                item += "=..."
        parts.append(item)

    if node.args.kwarg is not None:
        parts.append(f"**{_format_arg(node.args.kwarg, include_annotations=include_annotations)}")

    ret = ""
    if include_annotations and node.returns is not None:
        try:
            r_txt = ast.unparse(node.returns)
            if len(r_txt) <= 32:
                ret = f" -> {r_txt}"
        except Exception:
            ret = ""

    return f"{prefix}{node.name}({', '.join(parts)}){ret}"


def _node_contains_import(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, (ast.Import, ast.ImportFrom)):
            return True
    return False


def _resolve_import_to_repo_file(
    rel_file: str,
    module: Optional[str],
    level: int,
    known_py_files: Set[str],
) -> Optional[str]:
    base_parts: List[str] = []
    if level > 0:
        parent_parts = list(Path(rel_file).parent.parts)
        if parent_parts == ["."]:
            parent_parts = []
        up = level - 1
        if up > len(parent_parts):
            return None
        base_parts = parent_parts[: len(parent_parts) - up] if up > 0 else parent_parts

    mod_parts = [p for p in (module or "").split(".") if p]
    full_parts = base_parts + mod_parts
    if not full_parts:
        return None

    cand_file = "/".join(full_parts) + ".py"
    if cand_file in known_py_files:
        return cand_file

    cand_init = "/".join(full_parts) + "/__init__.py"
    if cand_init in known_py_files:
        return cand_init

    return None


def _extract_raw_calls(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> List[str]:
    calls: List[str] = []
    seen: Set[str] = set()
    for node in ast.walk(fn_node):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        callee: Optional[str] = None
        if isinstance(func, ast.Name):
            callee = func.id
        elif isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Name) and func.value.id in STDLIB_TOP_MODULES:
                continue
            callee = func.attr
        if not callee or callee in BUILTIN_NAMES or callee in COMMON_NON_REPO_METHODS:
            continue
        if callee not in seen:
            seen.add(callee)
            calls.append(callee)
    return calls


class ContextCompiler:
    """
    Hybrid 2-Gear AST Context Engine (Part 1: AST bitsizemetadata Indexer).
    Indexes workspace Python modules into `.broutegpt/ast_metadata.json` with
    line spans, token sizes, module constants, signatures, re-exports, and
    intra-repo call edges while keeping the repository index < 6,000 tokens.
    """

    def __init__(self, project_root: str | Path) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.state_dir = self.project_root / ".broutegpt"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.state_dir / "ast_metadata.json"

    @staticmethod
    def _is_aux_script(rel_parts: Tuple[str, ...]) -> bool:
        if len(rel_parts) != 1:
            return False
        fname = rel_parts[0]
        return fname.startswith(
            ("verify_", "queue_", "patch_", "diag_", "smoke_", "check_", "benchmark_", "test_tmp_")
        )


    def _iter_python_files(self) -> List[Path]:
        py_files: List[Path] = []
        for path in sorted(self.project_root.rglob("*.py")):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(self.project_root).parts
            if any(
                part in IGNORE_DIRS or part.startswith(".") or part.endswith(".egg-info")
                for part in rel_parts
            ):
                continue
            if self._is_aux_script(rel_parts):
                continue
            py_files.append(path)
        return py_files

    def _parse_single_file(
        self,
        fpath: Path,
        rel_path: str,
        known_py_files: Set[str],
    ) -> Dict[str, Any]:
        source = fpath.read_text(encoding="utf-8", errors="replace")
        lines = source.splitlines()
        line_count = len(lines)
        total_tokens = _estimate_text_tokens(source)
        sha = hashlib.sha256(source.encode("utf-8", errors="replace")).hexdigest()[:16]

        try:
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError as exc:
            return {
                "sha256": sha,
                "lines": line_count,
                "tokens": total_tokens,
                "syntax_error": f"L{exc.lineno}: {exc.msg}",
                "imports": {"span": [1, min(1, line_count)], "tokens": 0, "modules": []},
                "constants": [],
                "symbols": [],
                "reexports": [],
                "_imported_files": [],
            }

        header_end = 0
        import_modules: List[str] = []
        imported_files: List[str] = []
        reexports: List[str] = []
        seen_mods: Set[str] = set()
        seen_imp_files: Set[str] = set()
        seen_reexports: Set[str] = set()

        for idx, stmt in enumerate(tree.body):
            if idx == 0 and isinstance(stmt, ast.Expr) and isinstance(getattr(stmt, "value", None), ast.Constant):
                if isinstance(stmt.value.value, str):
                    header_end = max(header_end, getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno)
                    continue
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                header_end = max(header_end, getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno)
            elif isinstance(stmt, (ast.Try, ast.If)) and _node_contains_import(stmt):
                header_end = max(header_end, getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                break

        for stmt in tree.body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mod_name = alias.name
                        if mod_name not in seen_mods:
                            seen_mods.add(mod_name)
                            import_modules.append(mod_name)
                        resolved = _resolve_import_to_repo_file(rel_path, mod_name, 0, known_py_files)
                        if resolved and resolved != rel_path and resolved not in seen_imp_files:
                            seen_imp_files.add(resolved)
                            imported_files.append(resolved)
                elif isinstance(node, ast.ImportFrom):
                    mod_name = ("." * node.level) + (node.module or "")
                    if mod_name and mod_name not in seen_mods:
                        seen_mods.add(mod_name)
                        import_modules.append(mod_name)
                    resolved = _resolve_import_to_repo_file(rel_path, node.module, node.level, known_py_files)
                    if resolved and resolved != rel_path:
                        if resolved not in seen_imp_files:
                            seen_imp_files.add(resolved)
                            imported_files.append(resolved)
                        for alias in node.names:
                            sym_name = alias.asname or alias.name
                            if sym_name != "*" and sym_name not in seen_reexports:
                                seen_reexports.add(sym_name)
                                reexports.append(sym_name)
                    else:
                        for alias in node.names:
                            sub_mod = f"{node.module}.{alias.name}" if node.module else alias.name
                            sub_resolved = _resolve_import_to_repo_file(rel_path, sub_mod, node.level, known_py_files)
                            if sub_resolved and sub_resolved != rel_path and sub_resolved not in seen_imp_files:
                                seen_imp_files.add(sub_resolved)
                                imported_files.append(sub_resolved)

        imports_end = header_end if header_end > 0 else min(1, line_count)
        imports_info = {
            "span": [1, imports_end] if line_count > 0 else [0, 0],
            "tokens": _slice_tokens(lines, 1, imports_end) if header_end > 0 else 0,
            "modules": import_modules[:20],
        }

        constants: List[Dict[str, Any]] = []
        symbols: List[Dict[str, Any]] = []

        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                s_lo, s_hi = _node_span(stmt)
                c_tokens = _slice_tokens(lines, s_lo, s_hi)
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        cname = target.id
                        if cname == "__all__" and isinstance(stmt.value, (ast.List, ast.Tuple, ast.Set)):
                            for elt in stmt.value.elts:
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                    if elt.value not in seen_reexports:
                                        seen_reexports.add(elt.value)
                                        reexports.append(elt.value)
                        elif cname.isupper() or (cname[0].isupper() and not cname.startswith("_")):
                            constants.append({
                                "name": cname,
                                "span": [s_lo, s_hi],
                                "tokens": c_tokens,
                            })
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                cname = stmt.target.id
                if cname.isupper() or (cname[0].isupper() and not cname.startswith("_")):
                    s_lo, s_hi = _node_span(stmt)
                    constants.append({
                        "name": cname,
                        "span": [s_lo, s_hi],
                        "tokens": _slice_tokens(lines, s_lo, s_hi),
                    })
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                s_lo, s_hi = _node_span(stmt)
                symbols.append({
                    "name": stmt.name,
                    "kind": "async_function" if isinstance(stmt, ast.AsyncFunctionDef) else "function",
                    "sig": _format_signature(stmt, include_annotations=True),
                    "sig_compact": _format_signature(stmt, include_annotations=False),
                    "span": [s_lo, s_hi],
                    "tokens": _slice_tokens(lines, s_lo, s_hi),
                    "_raw_calls": _extract_raw_calls(stmt),
                })
            elif isinstance(stmt, ast.ClassDef):
                c_lo, c_hi = _node_span(stmt)
                bases: List[str] = []
                for b in stmt.bases:
                    try:
                        bases.append(ast.unparse(b))
                    except Exception:
                        pass
                base_str = f"({', '.join(bases)})" if bases else ""
                methods: List[Dict[str, Any]] = []
                for item in stmt.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        m_lo, m_hi = _node_span(item)
                        methods.append({
                            "name": f"{stmt.name}.{item.name}",
                            "short_name": item.name,
                            "sig": _format_signature(item, include_annotations=True),
                            "sig_compact": _format_signature(item, include_annotations=False),
                            "span": [m_lo, m_hi],
                            "tokens": _slice_tokens(lines, m_lo, m_hi),
                            "_raw_calls": _extract_raw_calls(item),
                        })
                symbols.append({
                    "name": stmt.name,
                    "kind": "class",
                    "sig": f"class {stmt.name}{base_str}",
                    "span": [c_lo, c_hi],
                    "tokens": _slice_tokens(lines, c_lo, c_hi),
                    "methods": methods,
                })

        return {
            "sha256": sha,
            "lines": line_count,
            "tokens": total_tokens,
            "imports": imports_info,
            "constants": constants,
            "symbols": symbols,
            "reexports": reexports,
            "_imported_files": imported_files,
        }

    def _serialize_bounded(self, payload: Dict[str, Any], max_tokens: int = MAX_INDEX_TOKENS) -> str:
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if _estimate_text_tokens(raw) <= max_tokens:
            return raw

        # Pass 1: trim per-symbol call lists from 12 -> 5
        for fentry in payload.get("files", {}).values():
            for sym in fentry.get("symbols", []):
                if isinstance(sym.get("calls"), list):
                    sym["calls"] = sym["calls"][:5]
                for meth in sym.get("methods", []):
                    if isinstance(meth.get("calls"), list):
                        meth["calls"] = meth["calls"][:5]
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if _estimate_text_tokens(raw) <= max_tokens:
            return raw

        # Pass 2: drop type annotations in signatures via compact signatures
        for fentry in payload.get("files", {}).values():
            fentry.get("imports", {}).pop("modules", None)
            for sym in fentry.get("symbols", []):
                if "_sig_compact" in sym:
                    sym["sig"] = sym.pop("_sig_compact")
                for meth in sym.get("methods", []):
                    if "_sig_compact" in meth:
                        meth["sig"] = meth.pop("_sig_compact")
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if _estimate_text_tokens(raw) <= max_tokens:
            return raw

        # Pass 3: strip private helper methods (_*) if repo grows very large
        for fentry in payload.get("files", {}).values():
            for sym in fentry.get("symbols", []):
                if sym.get("kind") == "class" and isinstance(sym.get("methods"), list):
                    sym["methods"] = [
                        m for m in sym["methods"]
                        if not str(m.get("name", "")).split(".")[-1].startswith("_")
                        or str(m.get("name", "")).split(".")[-1] == "__init__"
                    ]
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if _estimate_text_tokens(raw) <= max_tokens:
            return raw

        # Pass 4: compact symbol entries to name + span + tokens and drop calls/reexports
        for fentry in payload.get("files", {}).values():
            fentry.pop("sha256", None)
            if not fentry.get("constants"):
                fentry.pop("constants", None)
            if not fentry.get("reexports"):
                fentry.pop("reexports", None)
            for sym in fentry.get("symbols", []):
                sym.pop("calls", None)
                sym.pop("sig", None)
                for meth in sym.get("methods", []):
                    meth.pop("calls", None)
                    meth.pop("sig", None)
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if _estimate_text_tokens(raw) <= max_tokens:
            return raw

        # Pass 5: exclude tests/ files from inline mediator index so core/agent modules keep full detail
        files_map = payload.get("files", {})
        non_test_files = {k: v for k, v in files_map.items() if not k.startswith("tests/")}
        if non_test_files:
            payload["files"] = non_test_files
            payload["omitted_test_files"] = len(files_map) - len(non_test_files)
            rev_map = payload.get("reverse_importers", {})
            payload["reverse_importers"] = {
                k: [imp for imp in v if not imp.startswith("tests/")]
                for k, v in rev_map.items()
                if any(not imp.startswith("tests/") for imp in v)
            }
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if _estimate_text_tokens(raw) <= max_tokens:
            return raw

        # Pass 6: collapse class methods into class-level span + token entries
        for fentry in payload.get("files", {}).values():
            for sym in fentry.get("symbols", []):
                sym.pop("methods", None)
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if _estimate_text_tokens(raw) <= max_tokens:
            return raw

        # Pass 7: keep minimal symbol dicts with name and span only (tokens derivable from span)
        for fentry in payload.get("files", {}).values():
            fentry["imports"] = {"span": fentry.get("imports", {}).get("span", [0, 0])}
            compact_syms: List[Dict[str, Any]] = []
            for sym in fentry.get("symbols", []):
                compact_syms.append({
                    "name": sym.get("name", ""),
                    "span": sym.get("span") or [0, 0],
                })
            fentry["symbols"] = compact_syms
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if _estimate_text_tokens(raw) <= max_tokens:
            return raw

        # Pass 8: drop per-file lines/tokens metadata when repo has extra modules
        for fentry in payload.get("files", {}).values():
            fentry.pop("lines", None)
            fentry.pop("tokens", None)
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)

    def build_ast_metadata(self, force: bool = False) -> Dict[str, Any]:
        """
        Build or incrementally refresh `.broutegpt/ast_metadata.json` for all `.py`
        files in the workspace and return the metadata dictionary.
        """
        existing_files: Dict[str, Dict[str, Any]] = {}
        if not force and self.metadata_path.exists():
            try:
                old_data = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                if isinstance(old_data, dict) and old_data.get("version") == INDEXER_VERSION:
                    existing_files = old_data.get("files") or {}
            except Exception:
                existing_files = {}

        py_paths = self._iter_python_files()
        known_py_files = {str(p.relative_to(self.project_root)).replace("\\", "/") for p in py_paths}

        parsed_files: Dict[str, Dict[str, Any]] = {}
        for fpath in py_paths:
            rel_path = str(fpath.relative_to(self.project_root)).replace("\\", "/")
            try:
                src = fpath.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            sha = hashlib.sha256(src.encode("utf-8", errors="replace")).hexdigest()[:16]
            cached = existing_files.get(rel_path)
            if (
                not force
                and isinstance(cached, dict)
                and cached.get("sha256") == sha
                and "_imported_files" in cached
            ):
                parsed_files[rel_path] = cached
            else:
                parsed_files[rel_path] = self._parse_single_file(fpath, rel_path, known_py_files)

        # Collect all repo-defined symbols so call edges retain ONLY intra-repo symbols
        repo_symbols: Set[str] = set()
        for fentry in parsed_files.values():
            for const in fentry.get("constants", []):
                repo_symbols.add(str(const["name"]))
            for sym in fentry.get("symbols", []):
                sname = str(sym["name"])
                repo_symbols.add(sname)
                for meth in sym.get("methods", []):
                    short = str(meth.get("short_name") or str(meth["name"]).split(".")[-1])
                    if not short.startswith("__"):
                        repo_symbols.add(short)
                    repo_symbols.add(str(meth["name"]))

        reverse_importers: Dict[str, List[str]] = {}
        clean_files: Dict[str, Dict[str, Any]] = {}
        total_repo_tokens = 0

        for rel_path in sorted(parsed_files.keys()):
            raw_entry = parsed_files[rel_path]
            total_repo_tokens += int(raw_entry.get("tokens") or 0)

            for imp_target in raw_entry.get("_imported_files", []):
                reverse_importers.setdefault(imp_target, []).append(rel_path)

            clean_symbols: List[Dict[str, Any]] = []
            for sym in raw_entry.get("symbols", []):
                sym_copy = {k: v for k, v in sym.items() if not k.startswith("_")}
                if sym_copy.get("kind") == "class":
                    clean_methods: List[Dict[str, Any]] = []
                    for meth in sym_copy.get("methods", []):
                        raw_calls = meth.get("_raw_calls", [])
                        repo_calls = [c for c in raw_calls if c in repo_symbols][:12]
                        m_copy = {
                            "name": meth["name"],
                            "sig": meth["sig"],
                            "span": meth["span"],
                            "tokens": meth["tokens"],
                        }
                        if repo_calls:
                            m_copy["calls"] = repo_calls
                        if "sig_compact" in meth:
                            m_copy["_sig_compact"] = meth["sig_compact"]
                        clean_methods.append(m_copy)
                    sym_copy["methods"] = clean_methods
                else:
                    raw_calls = sym.get("_raw_calls", [])
                    repo_calls = [c for c in raw_calls if c in repo_symbols][:12]
                    if repo_calls:
                        sym_copy["calls"] = repo_calls
                    if "sig_compact" in sym:
                        sym_copy["_sig_compact"] = sym["sig_compact"]
                clean_symbols.append(sym_copy)

            clean_entry: Dict[str, Any] = {
                "sha256": raw_entry["sha256"],
                "lines": raw_entry["lines"],
                "tokens": raw_entry["tokens"],
                "imports": raw_entry["imports"],
                "constants": raw_entry["constants"],
                "symbols": clean_symbols,
                "reexports": raw_entry.get("reexports", []),
            }
            if "syntax_error" in raw_entry:
                clean_entry["syntax_error"] = raw_entry["syntax_error"]
            clean_files[rel_path] = clean_entry

        for target_k in list(reverse_importers.keys()):
            reverse_importers[target_k] = sorted(set(reverse_importers[target_k]))

        payload: Dict[str, Any] = {
            "version": INDEXER_VERSION,
            "generated_at": round(time.time(), 3),
            "file_count": len(clean_files),
            "total_repo_tokens": total_repo_tokens,
            "index_tokens": 0,
            "files": clean_files,
            "reverse_importers": dict(sorted(reverse_importers.items())),
        }

        serialized = self._serialize_bounded(payload, max_tokens=MAX_INDEX_TOKENS)
        final_obj = json.loads(serialized)
        final_obj["index_tokens"] = _estimate_text_tokens(serialized)

        # Strip temporary _sig_compact keys before persisting
        for fentry in final_obj.get("files", {}).values():
            for sym in fentry.get("symbols", []):
                sym.pop("_sig_compact", None)
                for meth in sym.get("methods", []):
                    meth.pop("_sig_compact", None)

        final_serialized = json.dumps(final_obj, separators=(",", ":"), ensure_ascii=False)
        final_obj["index_tokens"] = _estimate_text_tokens(final_serialized)
        final_serialized = json.dumps(final_obj, separators=(",", ":"), ensure_ascii=False)

        self.metadata_path.write_text(final_serialized, encoding="utf-8")
        return final_obj

    def load_ast_metadata(self, auto_build: bool = True) -> Dict[str, Any]:
        if self.metadata_path.exists():
            try:
                data = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("version") == INDEXER_VERSION:
                    return data
            except Exception:
                pass
        if auto_build:
            return self.build_ast_metadata(force=True)
        return {"version": INDEXER_VERSION, "file_count": 0, "files": {}, "reverse_importers": {}}

    def _resolve_repo_path(self, rel_path: str) -> Path:
        clean = str(rel_path).strip().lstrip("./")
        target = (self.project_root / clean).resolve()
        try:
            target.relative_to(self.project_root)
        except ValueError as exc:
            raise ValueError(f"Path outside workspace root: {rel_path}") from exc
        return target

    @staticmethod
    def _extract_candidate_identifiers(dp: Dict[str, Any]) -> Set[str]:
        blob = " ".join(
            str(dp.get(k, ""))
            for k in ("title", "description", "verification_criteria")
        )
        tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", blob))
        stopwords = {
            "def", "class", "return", "import", "from", "with", "assert", "raise",
            "True", "False", "None", "self", "cls", "args", "kwargs", "test", "verify",
            "file", "module", "function", "method", "update", "create", "ensure", "check",
            "and", "the", "for", "that", "this", "must", "should", "into", "when", "all",
        }
        return {t for t in tokens if t not in stopwords}

    def outline_file(self, rel_path: str) -> str:
        """Return a token-compact AST outline (imports, constants, signatures + line spans) of `rel_path`."""
        target = self._resolve_repo_path(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        rel_norm = str(target.relative_to(self.project_root)).replace("\\", "/")
        source = target.read_text(encoding="utf-8", errors="replace")
        lines = source.splitlines()
        try:
            tree = ast.parse(source, filename=rel_norm)
        except SyntaxError as exc:
            return f"=== OUTLINE: {rel_norm} (SyntaxError L{exc.lineno}: {exc.msg}) ==="

        out: List[str] = [f"=== OUTLINE: {rel_norm} ({len(lines)}L, {_estimate_text_tokens(source)} tok) ==="]
        for stmt in tree.body:
            s_lo, s_hi = _node_span(stmt)
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                out.append(f"  L{s_lo}..L{s_hi}: {lines[s_lo - 1].strip()}")
            elif isinstance(stmt, ast.Assign):
                names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
                if names:
                    out.append(f"  L{s_lo}..L{s_hi}: const {', '.join(names)}")
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                out.append(f"  L{s_lo}..L{s_hi}: const {stmt.target.id}")
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append(f"  L{s_lo}..L{s_hi}: {_format_signature(stmt)}")
            elif isinstance(stmt, ast.ClassDef):
                out.append(f"  L{s_lo}..L{s_hi}: class {stmt.name}:")
                for item in stmt.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        m_lo, m_hi = _node_span(item)
                        out.append(f"    L{m_lo}..L{m_hi}: {_format_signature(item)}")
        return "\n".join(out)

    def read_symbol(self, rel_path: str, symbol_name: str) -> str:
        """Read the exact numbered source lines of a top-level function, constant, class, or Class.method."""
        target = self._resolve_repo_path(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        rel_norm = str(target.relative_to(self.project_root)).replace("\\", "/")
        source = target.read_text(encoding="utf-8", errors="replace")
        lines = source.splitlines()
        tree = ast.parse(source, filename=rel_norm)

        want = str(symbol_name).strip()
        cls_part, meth_part = (want.split(".", 1) if "." in want else (None, None))

        for stmt in tree.body:
            if cls_part and isinstance(stmt, ast.ClassDef) and stmt.name == cls_part:
                for item in stmt.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == meth_part:
                        lo, hi = _node_span(item)
                        numbered = [f"{ln:>4} | {lines[ln - 1]}" for ln in range(lo, hi + 1)]
                        return f"=== SYMBOL: {rel_norm}::{want} (L{lo}..L{hi}) ===\n" + "\n".join(numbered)
            elif not cls_part:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and stmt.name == want:
                    lo, hi = _node_span(stmt)
                    numbered = [f"{ln:>4} | {lines[ln - 1]}" for ln in range(lo, hi + 1)]
                    return f"=== SYMBOL: {rel_norm}::{want} (L{lo}..L{hi}) ===\n" + "\n".join(numbered)
                if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == want for t in stmt.targets):
                    lo, hi = _node_span(stmt)
                    numbered = [f"{ln:>4} | {lines[ln - 1]}" for ln in range(lo, hi + 1)]
                    return f"=== SYMBOL: {rel_norm}::{want} (L{lo}..L{hi}) ===\n" + "\n".join(numbered)
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == want:
                    lo, hi = _node_span(stmt)
                    numbered = [f"{ln:>4} | {lines[ln - 1]}" for ln in range(lo, hi + 1)]
                    return f"=== SYMBOL: {rel_norm}::{want} (L{lo}..L{hi}) ===\n" + "\n".join(numbered)

        raise KeyError(f"Symbol '{want}' not found in {rel_norm}")

    def _slice_target_python_file(
        self,
        rel_path: str,
        target_symbols: Set[str],
        include_all_symbols: bool = False,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Deterministically slice a target Python module:
          - Always includes L1..imports_end and all module-level constants verbatim.
          - Includes full source for matched `target_symbols` (or all symbols if small/new).
          - Collapses unrelated top-level functions/methods into signature + `# ... omitted (L..L)`.
        """
        target = self._resolve_repo_path(rel_path)
        if not target.is_file():
            return (
                f"=== TARGET FILE (NEW / NOT YET CREATED): {rel_path} ===\n(File does not exist yet; create it cleanly.)",
                {"path": rel_path, "exists": False, "tokens": 18, "included_symbols": [], "omitted_symbols": []},
            )

        source = target.read_text(encoding="utf-8", errors="replace")
        lines = source.splitlines()
        total_lines = len(lines)
        total_tok = _estimate_text_tokens(source)

        try:
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError as exc:
            snippet = "\n".join(f"{i + 1:>4} | {ln}" for i, ln in enumerate(lines[:120]))
            return (
                f"=== TARGET FILE (SYNTAX ERROR L{exc.lineno}): {rel_path} ===\n{snippet}",
                {"path": rel_path, "exists": True, "tokens": _estimate_text_tokens(snippet)},
            )

        # If file is very small (<= 110 lines / <= 950 tokens) or explicitly requested, include whole file verbatim
        if include_all_symbols or (total_lines <= 110 and total_tok <= 950):
            numbered = "\n".join(f"{i + 1:>4} | {ln}" for i, ln in enumerate(lines))
            block = f"=== TARGET FILE (FULL): {rel_path} ({total_lines}L) ===\n{numbered}"
            return block, {
                "path": rel_path,
                "exists": True,
                "mode": "full",
                "tokens": _estimate_text_tokens(block),
                "included_symbols": ["*"],
                "omitted_symbols": [],
            }

        header_end = 0
        for idx, stmt in enumerate(tree.body):
            if idx == 0 and isinstance(stmt, ast.Expr) and isinstance(getattr(stmt, "value", None), ast.Constant):
                if isinstance(stmt.value.value, str):
                    header_end = max(header_end, getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno)
                    continue
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                header_end = max(header_end, getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno)
            elif isinstance(stmt, (ast.Try, ast.If)) and _node_contains_import(stmt):
                header_end = max(header_end, getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                break

        out_lines: List[str] = [f"=== TARGET FILE (AST SLICED): {rel_path} ({total_lines}L) ==="]
        if header_end > 0:
            out_lines.append(f"# --- Imports & Module Header (L1..L{header_end}) ---")
            for ln in range(1, header_end + 1):
                out_lines.append(f"{ln:>4} | {lines[ln - 1]}")

        included_syms: List[str] = []
        omitted_syms: List[str] = []
        lower_targets = {s.lower() for s in target_symbols}

        def _matches_target(name: str, qual_name: Optional[str] = None) -> bool:
            if not target_symbols:
                return False
            if name in target_symbols or (qual_name and qual_name in target_symbols):
                return True
            nl = name.lower()
            ql = (qual_name or "").lower()
            return any(t in nl or (ql and t in ql) for t in lower_targets if len(t) >= 4)

        for stmt in tree.body:
            s_lo, s_hi = _node_span(stmt)
            if s_hi <= header_end:
                continue

            # Always preserve module-level constants / assignments / __all__ verbatim
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                for ln in range(s_lo, s_hi + 1):
                    out_lines.append(f"{ln:>4} | {lines[ln - 1]}")
                continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _matches_target(stmt.name):
                    included_syms.append(stmt.name)
                    for ln in range(s_lo, s_hi + 1):
                        out_lines.append(f"{ln:>4} | {lines[ln - 1]}")
                else:
                    omitted_syms.append(stmt.name)
                    sig = _format_signature(stmt)
                    out_lines.append(f"{s_lo:>4} | {sig}:  # ... omitted (L{s_lo}..L{s_hi}; use read_symbol to expand)")
                continue

            if isinstance(stmt, ast.ClassDef):
                cls_matched = _matches_target(stmt.name)
                if cls_matched:
                    included_syms.append(stmt.name)
                    for ln in range(s_lo, s_hi + 1):
                        out_lines.append(f"{ln:>4} | {lines[ln - 1]}")
                else:
                    bases: List[str] = []
                    for b in stmt.bases:
                        try:
                            bases.append(ast.unparse(b))
                        except Exception:
                            pass
                    base_str = f"({', '.join(bases)})" if bases else ""
                    out_lines.append(f"{s_lo:>4} | class {stmt.name}{base_str}:")
                    for item in stmt.body:
                        m_lo, m_hi = _node_span(item)
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            qual = f"{stmt.name}.{item.name}"
                            if _matches_target(item.name, qual) or item.name == "__init__":
                                included_syms.append(qual)
                                for ln in range(m_lo, m_hi + 1):
                                    out_lines.append(f"{ln:>4} | {lines[ln - 1]}")
                            else:
                                omitted_syms.append(qual)
                                sig = _format_signature(item)
                                out_lines.append(f"{m_lo:>4} |     {sig}:  # ... omitted (L{m_lo}..L{m_hi})")
                        elif isinstance(item, (ast.Assign, ast.AnnAssign)):
                            for ln in range(m_lo, m_hi + 1):
                                out_lines.append(f"{ln:>4} | {lines[ln - 1]}")

        rendered = "\n".join(out_lines)
        return rendered, {
            "path": rel_path,
            "exists": True,
            "mode": "sliced",
            "tokens": _estimate_text_tokens(rendered),
            "included_symbols": included_syms,
            "omitted_symbols": omitted_syms,
        }

    def _build_one_hop_neighbor_stubs(
        self,
        target_files: List[str],
        meta: Dict[str, Any],
        max_neighbors: int = 5,
        max_tokens: int = 1100,
    ) -> Tuple[str, List[str]]:
        """
        Produce signature/re-export-only stubs for 1-hop callers & re-exporters
        (such as `broutegpt.py` when editing `broutegpt_core/config.py`).
        """
        rev_map = meta.get("reverse_importers") or {}
        files_meta = meta.get("files") or {}
        target_set = set(target_files)

        neighbor_candidates: List[str] = []
        seen: Set[str] = set()
        # Prioritize root shim `broutegpt.py` first if it imports any target file
        for tf in target_files:
            importers = rev_map.get(tf) or []
            ordered_imp = sorted(importers, key=lambda p: (0 if p == "broutegpt.py" else 1, p))
            for imp in ordered_imp:
                if imp not in target_set and imp not in seen:
                    seen.add(imp)
                    neighbor_candidates.append(imp)

        blocks: List[str] = []
        included_neighbors: List[str] = []
        used_tokens = 0

        for npath in neighbor_candidates[:max_neighbors]:
            fpath = self.project_root / npath
            if not fpath.is_file():
                continue
            src = fpath.read_text(encoding="utf-8", errors="replace")
            lines = src.splitlines()
            fmeta = files_meta.get(npath) or {}
            reexports = fmeta.get("reexports") or []

            stub_lines: List[str] = [f"--- 1-Hop Caller/Re-Exporter Stub: {npath} ({len(lines)}L) ---"]
            if reexports:
                stub_lines.append(f"  Re-exports: {', '.join(reexports[:25])}")

            # Include relevant import lines that reference any target module stem
            target_stems = {Path(tf).stem for tf in target_files}
            for idx, ln in enumerate(lines[:80], 1):
                if ("import " in ln) and any(stem in ln for stem in target_stems):
                    stub_lines.append(f"  L{idx}: {ln.strip()}")

            # Include top-level function/class signatures from AST
            try:
                tree = ast.parse(src, filename=npath)
                sig_count = 0
                for stmt in tree.body:
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        s_lo, _ = _node_span(stmt)
                        stub_lines.append(f"  L{s_lo}: {_format_signature(stmt, include_annotations=False)}")
                        sig_count += 1
                    elif isinstance(stmt, ast.ClassDef):
                        s_lo, _ = _node_span(stmt)
                        stub_lines.append(f"  L{s_lo}: class {stmt.name}")
                        sig_count += 1
                    if sig_count >= 10:
                        break
            except SyntaxError:
                pass

            block = "\n".join(stub_lines)
            btok = _estimate_text_tokens(block)
            if used_tokens + btok > max_tokens:
                break
            blocks.append(block)
            included_neighbors.append(npath)
            used_tokens += btok

        if not blocks:
            return "", []
        return "=== 1-HOP CALLERS & RE-EXPORTERS (SIGNATURES ONLY) ===\n" + "\n".join(blocks), included_neighbors

    def compile_gear1_context(
        self,
        dp: Dict[str, Any],
        extra_files: Optional[List[str]] = None,
        extra_symbols: Optional[List[str]] = None,
        max_tokens: int = 4800,
    ) -> Dict[str, Any]:
        """
        Gear 1 (0 API Calls): Deterministically assemble a bounded context pack (< 5,000 tok)
        from `dp['deliverables']` (excluding `verify_dp*.py` when source targets exist),
        matched symbol identifiers, L1..imports_end + constants, and 1-hop caller stubs.
        """
        meta = self.load_ast_metadata(auto_build=True)
        known_files = set((meta.get("files") or {}).keys())
        raw_deliverables = [str(d).strip() for d in (dp.get("deliverables") or []) if str(d).strip()]
        code_deliverables = [
            d for d in raw_deliverables
            if not Path(d).name.startswith("verify_")
        ]
        # Also detect existing repo Python files referenced in title/description/verification_criteria
        # (keep re-exporter shims like broutegpt.py / __init__.py as 1-hop neighbor stubs unless in deliverables)
        spec_blob = " ".join(
            str(dp.get(k, ""))
            for k in ("title", "description", "verification_criteria")
        )
        shim_names = {"broutegpt.py", "__init__.py"}
        referenced_repo_files = [
            cand for cand in re.findall(r"\b[A-Za-z0-9_./-]+\.py\b", spec_blob)
            if cand in known_files
            and not Path(cand).name.startswith("verify_")
            and Path(cand).name not in shim_names
        ]
        target_files = list(
            dict.fromkeys(
                code_deliverables
                + referenced_repo_files
                + [str(x).strip() for x in (extra_files or []) if str(x).strip()]
            )
        )
        if not target_files and raw_deliverables:
            target_files = raw_deliverables[:2]

        target_symbols = self._extract_candidate_identifiers(dp)
        if extra_symbols:
            target_symbols.update(str(s).strip() for s in extra_symbols if str(s).strip())

        sections: List[str] = []
        file_reports: List[Dict[str, Any]] = []
        used_tokens = 0

        for tf in target_files:
            if tf.endswith(".py"):
                rendered, rep = self._slice_target_python_file(tf, target_symbols=target_symbols)
            else:
                fpath = self._resolve_repo_path(tf)
                if fpath.is_file():
                    txt = fpath.read_text(encoding="utf-8", errors="replace")
                    clipped = "\n".join(txt.splitlines()[:120])
                    rendered = f"=== TARGET FILE: {tf} ===\n{clipped}"
                else:
                    rendered = f"=== TARGET FILE (NEW): {tf} ==="
                rep = {"path": tf, "exists": fpath.is_file(), "tokens": _estimate_text_tokens(rendered)}

            rtok = _estimate_text_tokens(rendered)
            if used_tokens + rtok > max_tokens - 900 and sections:
                # Fall back to outline if multiple large targets exceed budget
                if tf.endswith(".py") and (self.project_root / tf).is_file():
                    rendered = self.outline_file(tf)
                    rtok = _estimate_text_tokens(rendered)
            sections.append(rendered)
            file_reports.append(rep)
            used_tokens += rtok

        remaining_budget = max(350, max_tokens - used_tokens)
        neighbor_text, included_neighbors = self._build_one_hop_neighbor_stubs(
            target_files=[tf for tf in target_files if tf.endswith(".py")],
            meta=meta,
            max_neighbors=5,
            max_tokens=min(1100, remaining_budget),
        )
        if neighbor_text:
            sections.append(neighbor_text)

        # Inject immutable verification harness contract if verify_dp<k>.py already exists on disk
        dp_id_raw = dp.get("id")
        verify_candidates: List[str] = []
        if dp_id_raw is not None:
            verify_candidates.append(f"verify_dp{int(dp_id_raw)}.py")
        for d in raw_deliverables:
            if Path(d).name.startswith("verify_") and d not in verify_candidates:
                verify_candidates.append(d)

        for vrel in verify_candidates:
            vpath = self.project_root / vrel
            if vpath.is_file():
                vtext = vpath.read_text(encoding="utf-8", errors="replace").strip()
                vlines = vtext.splitlines()
                if len(vlines) > 140:
                    vtext = "\n".join(vlines[:140]) + f"\n# ... ({len(vlines) - 140} more lines)"
                vblock = (
                    f"=== IMMUTABLE VERIFICATION CONTRACT ({vrel} — READ-ONLY) ===\n"
                    f"{vtext}"
                )
                if _estimate_text_tokens(vblock) <= max(600, max_tokens - used_tokens):
                    sections.append(vblock)
                break

        bundle = "\n\n".join(sections)
        total_tokens = _estimate_text_tokens(bundle)
        return {
            "gear": 1,
            "api_calls": 0,
            "target_files": target_files,
            "target_symbols": sorted(target_symbols),
            "file_reports": file_reports,
            "neighbors": included_neighbors,
            "estimated_tokens": total_tokens,
            "context_text": bundle,
        }

    def apply_symbol_patch(
        self,
        rel_path: str,
        symbol_name: str,
        new_source: str,
    ) -> Dict[str, Any]:
        """
        Replace a top-level function, constant, class, or Class.method in `rel_path`
        by AST span, validate with `ast.parse()`, and rollback automatically on SyntaxError.
        """
        target = self._resolve_repo_path(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        rel_norm = str(target.relative_to(self.project_root)).replace("\\", "/")
        original_text = target.read_text(encoding="utf-8", errors="replace")
        lines = original_text.splitlines()
        tree = ast.parse(original_text, filename=rel_norm)

        want = str(symbol_name).strip()
        cls_part, meth_part = (want.split(".", 1) if "." in want else (None, None))
        found_span: Optional[Tuple[int, int]] = None

        for stmt in tree.body:
            if cls_part and isinstance(stmt, ast.ClassDef) and stmt.name == cls_part:
                for item in stmt.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == meth_part:
                        found_span = _node_span(item)
                        break
            elif not cls_part:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and stmt.name == want:
                    found_span = _node_span(stmt)
                    break
                if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == want for t in stmt.targets):
                    found_span = _node_span(stmt)
                    break
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == want:
                    found_span = _node_span(stmt)
                    break
            if found_span is not None:
                break

        if found_span is None:
            raise KeyError(f"Symbol '{want}' not found in {rel_norm}")

        lo, hi = found_span
        replacement_lines = new_source.rstrip("\n").splitlines()
        updated_lines = lines[: lo - 1] + replacement_lines + lines[hi:]
        candidate_text = "\n".join(updated_lines) + ("\n" if original_text.endswith("\n") else "")

        try:
            ast.parse(candidate_text, filename=rel_norm)
        except SyntaxError as exc:
            # Atomic rollback: do NOT overwrite file with syntax-invalid code
            target.write_text(original_text, encoding="utf-8")
            return {
                "ok": False,
                "rolled_back": True,
                "path": rel_norm,
                "symbol": want,
                "span": [lo, hi],
                "error": f"SyntaxError at L{exc.lineno}: {exc.msg}",
            }

        target.write_text(candidate_text, encoding="utf-8")
        # Refresh incremental AST metadata after successful splice
        self.build_ast_metadata(force=False)
        return {
            "ok": True,
            "rolled_back": False,
            "path": rel_norm,
            "symbol": want,
            "old_span": [lo, hi],
            "new_lines": len(replacement_lines),
        }

    @staticmethod
    def should_escalate_gear2(
        dp: Dict[str, Any],
        consecutive_failures: int = 0,
        need_symbols: Optional[List[str]] = None,
    ) -> Tuple[bool, str]:
        """
        Decide whether a DP step should wake up Gear 2 (1 Deep Mediator call):
          1. Multi-file DP (> 3 non-verify deliverables)
          2. Stalled worker (consecutive_failures >= 2)
          3. Explicit `need_symbol` / `need_symbols` request from worker
        """
        if need_symbols and any(str(s).strip() for s in need_symbols):
            return True, "need_symbol_request"
        if int(consecutive_failures) >= 2:
            return True, f"consecutive_failures={int(consecutive_failures)}"
        raw_deliv = [str(d).strip() for d in (dp.get("deliverables") or []) if str(d).strip()]
        code_deliv = [d for d in raw_deliv if not Path(d).name.startswith("verify_")]
        if len(code_deliv) > 3:
            return True, f"multi_file_deliverables={len(code_deliv)}"
        return False, "gear1_fast_path"

    def escalate_gear2_mediator(
        self,
        dp: Dict[str, Any],
        router: Any,
        consecutive_failures: int = 0,
        failure_note: str = "",
        need_symbols: Optional[List[str]] = None,
        max_mediator_tokens: int = MAX_MEDIATOR_PROMPT_TOKENS,
        max_worker_tokens: int = MAX_GEAR2_BUNDLE_TOKENS,
    ) -> Dict[str, Any]:
        """
        Gear 2 (1 Deep Mediator Call):
          - Sends ONLY [DP Spec + ast_metadata.json] (< 6,500 tok) to `tier="deep"`.
          - Parses JSON Context Pack (`targets`, `symbols`, `plan`, `worker_prompt`).
          - Hydrates exact AST slices locally (< 8,000 tok), falling back gracefully
            to Gear 1 if the mediator call fails or returns invalid paths.
        """
        meta = self.load_ast_metadata(auto_build=True)
        known_files = set((meta.get("files") or {}).keys())
        compact_index = json.dumps(meta, separators=(",", ":"), ensure_ascii=False)

        dp_spec_block = (
            f"DP ID: {dp.get('id', '?')}\n"
            f"Title: {dp.get('title', '')}\n"
            f"Description: {str(dp.get('description', ''))[:900]}\n"
            f"Deliverables: {json.dumps(dp.get('deliverables', []))}\n"
            f"Verification Criteria: {str(dp.get('verification_criteria', ''))[:500]}"
        )
        if consecutive_failures > 0 or failure_note:
            dp_spec_block += (
                f"\nStall Diagnostics (failures={consecutive_failures}): "
                f"{str(failure_note or 'Worker stalled; expand cross-file callers/callees.')[:400]}"
            )
        if need_symbols:
            dp_spec_block += f"\nWorker Requested Symbols: {json.dumps(list(need_symbols))}"

        mediator_prompt = (
            f"=== DECISION POINT SPEC ===\n{dp_spec_block}\n\n"
            f"=== REPOSITORY AST METADATA INDEX ===\n{compact_index}\n\n"
            "Select the exact `targets` (existing or new repo paths), `symbols` (functions/classes/constants), "
            "concise `plan` steps, and `worker_prompt` instruction needed to complete this DP."
        )

        # Ensure mediator prompt stays strictly below max_mediator_tokens
        if _estimate_text_tokens(mediator_prompt) > max_mediator_tokens:
            trimmed_meta = dict(meta)
            trimmed_meta.pop("reverse_importers", None)
            compact_index = json.dumps(trimmed_meta, separators=(",", ":"), ensure_ascii=False)
            mediator_prompt = (
                f"=== DECISION POINT SPEC ===\n{dp_spec_block}\n\n"
                f"=== REPOSITORY AST METADATA INDEX ===\n{compact_index}\n\n"
                "Select the exact `targets`, `symbols`, `plan`, and `worker_prompt` JSON."
            )

        mediator_input_tokens = _estimate_text_tokens(mediator_prompt)
        used_model = "fallback:gear1"
        pack: Dict[str, Any] = {}
        mediator_ok = False

        try:
            raw_reply, used_model = router.query_autonomous(
                prompt=mediator_prompt,
                system_prompt=MEDIATOR_SYSTEM_PROMPT,
                tier="deep",
                temperature=0.05,
                max_tokens=900,
                validator=_validate_mediator_pack,
            )
            pack = _extract_mediator_json(raw_reply)
            mediator_ok = True
        except Exception:
            pack = {}
            mediator_ok = False

        raw_targets = [str(t).strip().lstrip("./") for t in (pack.get("targets") or []) if str(t).strip()]
        valid_targets: List[str] = []
        for t in raw_targets:
            if t in known_files or not (self.project_root / t).exists():
                try:
                    self._resolve_repo_path(t)
                    valid_targets.append(t)
                except ValueError:
                    continue

        raw_symbols = [str(s).strip() for s in (pack.get("symbols") or []) if str(s).strip()]
        if need_symbols:
            raw_symbols.extend(str(s).strip() for s in need_symbols if str(s).strip())
        valid_symbols = list(dict.fromkeys(raw_symbols))

        plan_steps = [str(p).strip() for p in (pack.get("plan") or []) if str(p).strip()][:8]
        worker_prompt = str(pack.get("worker_prompt") or "").strip()

        hydrated = self.compile_gear1_context(
            dp=dp,
            extra_files=valid_targets,
            extra_symbols=valid_symbols,
            max_tokens=max(4200, max_worker_tokens - 600),
        )

        header_lines = [f"=== GEAR-2 MEDIATOR CONTEXT PACK (via {used_model}) ==="]
        if worker_prompt:
            header_lines.append(f"Mediator Guidance: {worker_prompt}")
        if plan_steps:
            header_lines.append("Execution Plan:\n" + "\n".join(f"  {i}. {st}" for i, st in enumerate(plan_steps, 1)))

        full_context = "\n".join(header_lines) + "\n\n" + hydrated["context_text"]
        total_worker_tokens = _estimate_text_tokens(full_context)

        return {
            "gear": 2,
            "api_calls": 1 if mediator_ok else 0,
            "mediator_ok": mediator_ok,
            "mediator_model": used_model,
            "mediator_input_tokens": mediator_input_tokens,
            "target_files": hydrated["target_files"],
            "target_symbols": hydrated["target_symbols"],
            "plan": plan_steps,
            "worker_prompt": worker_prompt,
            "neighbors": hydrated["neighbors"],
            "estimated_tokens": total_worker_tokens,
            "context_text": full_context,
        }

    def compile_dp_context(
        self,
        dp: Dict[str, Any],
        router: Optional[Any] = None,
        consecutive_failures: int = 0,
        failure_note: str = "",
        need_symbols: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Unified 2-Gear entrypoint: uses Gear 1 by default (0 API calls) and escalates to Gear 2 when triggered."""
        escalate, reason = self.should_escalate_gear2(
            dp=dp,
            consecutive_failures=consecutive_failures,
            need_symbols=need_symbols,
        )
        if escalate and router is not None:
            res = self.escalate_gear2_mediator(
                dp=dp,
                router=router,
                consecutive_failures=consecutive_failures,
                failure_note=failure_note,
                need_symbols=need_symbols,
            )
            res["escalation_reason"] = reason
            return res
        res = self.compile_gear1_context(
            dp=dp,
            extra_symbols=need_symbols,
            max_tokens=4800,
        )
        res["escalation_reason"] = reason
        return res


def build_ast_metadata(
    project_root: str | Path = ".",
    force: bool = False,
) -> Dict[str, Any]:
    """Convenience wrapper to build `.broutegpt/ast_metadata.json` for `project_root`."""
    return ContextCompiler(project_root).build_ast_metadata(force=force)


def compile_gear1_context(
    dp: Dict[str, Any],
    project_root: str | Path = ".",
    extra_files: Optional[List[str]] = None,
    extra_symbols: Optional[List[str]] = None,
    max_tokens: int = 4800,
) -> Dict[str, Any]:
    """Convenience wrapper for Gear-1 deterministic AST context slicing."""
    return ContextCompiler(project_root).compile_gear1_context(
        dp=dp,
        extra_files=extra_files,
        extra_symbols=extra_symbols,
        max_tokens=max_tokens,
    )

