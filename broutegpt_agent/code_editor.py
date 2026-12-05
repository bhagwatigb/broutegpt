import ast
import hashlib
import json
import os
import py_compile
import re
import shutil
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .terminal_executor import TerminalExecutor



VALID_ACTIONS = {
    "write_file",
    "patch_file",
    "read_file",
    "list_dir",
    "run_shell",
    "grep_search",
    "glob_files",
    "consult_advisor",
    "spawn_subagent",
    "dp_complete",
}

MAX_BATCH_ACTIONS = 6


def normalize_action_batch(action_obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    if "actions" in action_obj and isinstance(action_obj["actions"], list):
        raw_actions = list(action_obj["actions"])
        if len(raw_actions) > MAX_BATCH_ACTIONS:
            print(f"[WARNING] Action batch size {len(raw_actions)} exceeds MAX_BATCH_ACTIONS={MAX_BATCH_ACTIONS}. Truncating to {MAX_BATCH_ACTIONS}.")
            raw_actions = raw_actions[:MAX_BATCH_ACTIONS]
        return raw_actions
    return [action_obj]


@dataclass
class StaticCheckResult:
    ok: bool
    file_path: str
    error: str = ""


@dataclass
class EditOutcome:
    ok: bool
    file_path: str
    mode_used: str  # write_file | exact_patch | normalized_patch | fallback_write
    static_check: StaticCheckResult
    message: str


def _escape_raw_newlines_in_json_strings(raw: str) -> str:
    """
    Repairs JSON strings where an LLM emitted literal unescaped newlines or tabs
    inside double-quoted string values.
    """
    out: List[str] = []
    in_string = False
    escaped = False
    for ch in raw:
        if escaped:
            out.append(ch)
            escaped = False
            continue
        if ch == "\\":
            out.append(ch)
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            out.append(ch)
            continue
        if in_string and ch == "\n":
            out.append("\\n")
            continue
        if in_string and ch == "\r":
            continue
        if in_string and ch == "\t":
            out.append("\\t")
            continue
        out.append(ch)
    return "".join(out)


def _normalize_single_action_dict(item: Dict[str, Any]) -> Dict[str, Any]:
    action = str(item.get("action") or item.get("tool") or "").strip().lower()
    if action not in VALID_ACTIONS:
        raise ValueError(
            f"Invalid or missing 'action': '{action}'. Must be one of {sorted(VALID_ACTIONS)}."
        )
    normalized = dict(item)
    normalized["action"] = action
    return normalized


def parse_agent_action(raw_response: str) -> Dict[str, Any]:
    """
    Extracts and validates a single JSON action envelope OR a multi-action batch
    envelope (`{"thought": "...", "actions": [...]}`) from model output.
    Raises ValueError with a concise diagnostic if the response is malformed.
    """
    text = raw_response.strip()
    if not text:
        raise ValueError("Empty model response.")

    candidates: List[str] = []
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    candidates.extend(block.strip() for block in fenced if block.strip())

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])

    parsed: Optional[Dict[str, Any]] = None
    last_err = "No JSON object found in output."
    for cand in candidates:
        for attempt in (cand, _escape_raw_newlines_in_json_strings(cand)):
            try:
                obj = json.loads(attempt)
                if isinstance(obj, dict):
                    parsed = obj
                    break
            except Exception as exc:
                last_err = str(exc)
        if parsed is not None:
            break

    if parsed is None:
        raise ValueError(f"Could not parse valid JSON action object: {last_err}")

    if "actions" in parsed:
        raw_actions = parsed.get("actions")
        if not isinstance(raw_actions, list) or not (1 <= len(raw_actions) <= MAX_BATCH_ACTIONS):
            raise ValueError(
                f"'actions' must be a non-empty list of 1 to {MAX_BATCH_ACTIONS} action objects."
            )
        normalized_list: List[Dict[str, Any]] = []
        for idx, sub in enumerate(raw_actions):
            if not isinstance(sub, dict):
                raise ValueError(f"actions[{idx}] must be a JSON object.")
            normalized_list.append(_normalize_single_action_dict(sub))
        parsed["actions"] = normalized_list
        return parsed

    return _normalize_single_action_dict(parsed)


def _validate_single_action_fields(obj: Dict[str, Any]) -> Optional[str]:
    act = obj["action"]
    if act == "write_file":
        if not obj.get("path") or "content" not in obj:
            return "write_file requires 'path' and 'content'"
    elif act == "patch_file":
        if not obj.get("path"):
            return "patch_file requires 'path'"
        has_edits = isinstance(obj.get("edits"), list) and len(obj["edits"]) > 0
        has_flat = ("search" in obj and "replace" in obj)
        if not has_edits and not has_flat:
            return "patch_file requires 'edits' list (or 'search' and 'replace')"
    elif act == "read_file":
        if not obj.get("path"):
            return "read_file requires 'path'"
    elif act == "run_shell":
        if not str(obj.get("command") or "").strip():
            return "run_shell requires non-empty 'command'"
    elif act in ("grep_search", "glob_files"):
        if not str(obj.get("pattern") or "").strip():
            return f"{act} requires non-empty 'pattern'"
    elif act == "consult_advisor":
        if not str(obj.get("question") or obj.get("query") or "").strip():
            return "consult_advisor requires non-empty 'question'"
    elif act == "spawn_subagent":
        if not str(obj.get("task") or obj.get("query") or obj.get("objective") or "").strip():
            return "spawn_subagent requires non-empty 'task'"
    elif act == "dp_complete":
        if not str(obj.get("summary") or "").strip():
            return "dp_complete requires 'summary'"
    return None


def validate_action_json(raw_response: str) -> Optional[str]:
    """Router-compatible validator callback: returns None if valid, else error string."""
    try:
        obj = parse_agent_action(raw_response)
        if "actions" in obj:
            for idx, sub in enumerate(obj["actions"]):
                sub_err = _validate_single_action_fields(sub)
                if sub_err:
                    return f"actions[{idx}]: {sub_err}"
            return None
        return _validate_single_action_fields(obj)
    except Exception as exc:
        return str(exc)


def _normalized_block_replace(source_text: str, search_block: str, replace_block: str) -> Optional[str]:
    """
    Fallback matcher when exact substring replacement misses due to trailing
    whitespace differences on lines. Requires a unique contiguous line match.
    """
    src_lines = source_text.splitlines(keepends=True)
    srch_lines = search_block.splitlines()
    if not srch_lines:
        return None

    norm_srch = [ln.rstrip() for ln in srch_lines]
    n = len(norm_srch)
    matches: List[int] = []

    for i in range(len(src_lines) - n + 1):
        window = [src_lines[i + j].rstrip("\r\n").rstrip() for j in range(n)]
        if window == norm_srch:
            matches.append(i)

    if len(matches) != 1:
        return None

    idx = matches[0]
    newline = "\r\n" if (src_lines and src_lines[0].endswith("\r\n")) else "\n"
    rep_lines = [ln + newline for ln in replace_block.splitlines()]
    if replace_block == "":
        rep_lines = []
    elif not replace_block.endswith(("\n", "\r\n")) and idx + n == len(src_lines) and not src_lines[-1].endswith(("\n", "\r\n")):
        rep_lines[-1] = rep_lines[-1].rstrip("\r\n")

    merged = src_lines[:idx] + rep_lines + src_lines[idx + n :]
    return "".join(merged)


def _check_balanced_ts_syntax(source: str, rel_path: str) -> Optional[str]:
    """Fast lexical/delimiter syntax check for TypeScript/TSX files."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = {")": "(", "]": "[", "}": "{"}
    stack: List[tuple[str, int]] = []
    in_quote: Optional[str] = None
    in_line_comment = False
    in_block_comment = False
    escaped = False
    line_no = 1
    i = 0
    n = len(source)

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "\n":
            line_no += 1
            in_line_comment = False
            if in_quote in ("'", '"'):
                return f"TypeScript syntax error in {rel_path} at line {line_no}: unterminated string literal"
            escaped = False
            i += 1
            continue

        if in_line_comment:
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue

        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in ("'", '"', "`"):
            in_quote = ch
            i += 1
            continue

        if ch in pairs:
            stack.append((ch, line_no))
        elif ch in closing:
            if not stack or stack[-1][0] != closing[ch]:
                return f"TypeScript syntax error in {rel_path} at line {line_no}: unexpected '{ch}'"
            stack.pop()
        i += 1

    if in_block_comment:
        return f"TypeScript syntax error in {rel_path}: unclosed block comment"
    if in_quote is not None:
        return f"TypeScript syntax error in {rel_path}: unclosed {in_quote} literal"
    if stack:
        op_ch, op_line = stack[-1]
        return f"TypeScript syntax error in {rel_path} at line {op_line}: unclosed '{op_ch}'"
    return None


class CodeEditor:
    """
    Executes workspace-jailed file writes and surgical SEARCH/REPLACE patches,
    enforcing read-before-edit SHA-256 staleness guards and running static
    syntax/fatal-lint verification on every touched file.
    """

    def __init__(
        self,
        executor: TerminalExecutor,
        require_read_before_edit: bool = True,
        protect_existing_verify_scripts: bool = True,
    ) -> None:
        self.executor = executor
        self.require_read_before_edit = bool(require_read_before_edit)
        self.protect_existing_verify_scripts = bool(protect_existing_verify_scripts)
        self.mutable_verify_scripts: set[str] = set()
        self._file_hashes: Dict[str, str] = {}

    def _check_protected_verify_target(self, target: Path, rel_path: str) -> None:
        if (
            self.protect_existing_verify_scripts
            and target.is_file()
            and re.match(r"^verify_dp\d+.*\.py$", target.name)
            and target.name not in getattr(self, "mutable_verify_scripts", ())
        ):
            raise PermissionError(
                f"Protected verification file '{rel_path}' cannot be overwritten or patched once created."
            )

    def _check_anti_truncation(self, target: Path, rel_path: str, prev_bytes: bytes, new_text: str) -> Optional[str]:
        if target.suffix.lower() != ".py":
            return None
        old_text = prev_bytes.decode("utf-8", errors="replace")
        old_lines = old_text.splitlines()
        new_lines = new_text.splitlines()
        if len(old_lines) >= 40 and len(new_lines) < int(len(old_lines) * 0.70):
            return (
                f"Anti-truncation guard blocked write_file on '{rel_path}': "
                f"line count dropped from {len(old_lines)} to {len(new_lines)} (>30% shrinkage). "
                "Use patch_file or patch_symbol instead."
            )
        try:
            old_tree = ast.parse(old_text, filename=rel_path)
            new_tree = ast.parse(new_text, filename=rel_path)
        except SyntaxError:
            return None

        old_defs = {
            node.name
            for node in old_tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and not node.name.startswith("_")
        }
        new_defs = {
            node.name
            for node in new_tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and not node.name.startswith("_")
        }
        dropped = sorted(old_defs - new_defs)
        if dropped:
            return (
                f"Anti-truncation guard blocked write_file on '{rel_path}': "
                f"dropped existing public symbol(s) {dropped}. Use patch_file or patch_symbol instead."
            )
        return None

    def _compute_sha256(self, target: Path) -> str:
        return hashlib.sha256(target.read_bytes()).hexdigest()

    def _hash_key(self, target: Path) -> str:
        return str(target.relative_to(self.executor.workspace_root))

    def record_read(self, rel_path: str) -> Optional[str]:
        """Record the current on-disk SHA-256 digest of a workspace file after reading it."""
        target = self.executor.resolve_safe_path(rel_path)
        if not target.is_file():
            return None
        digest = self._compute_sha256(target)
        self._file_hashes[self._hash_key(target)] = digest
        return digest

    def _verify_not_stale(self, target: Path, rel_path: str) -> None:
        key = self._hash_key(target)
        current_digest = self._compute_sha256(target)
        recorded_digest = self._file_hashes.get(key)
        if recorded_digest is None:
            if self.require_read_before_edit:
                raise RuntimeError(
                    f"Read-before-edit guard: '{rel_path}' has not been read yet. Call read_file('{rel_path}') before patch_file."
                )
            return
        if current_digest != recorded_digest:
            raise RuntimeError(
                f"Stale file guard: '{rel_path}' changed on disk since it was last read/written "
                f"(expected {recorded_digest[:12]}, found {current_digest[:12]}). Call read_file('{rel_path}') to inspect latest contents."
            )

    def static_check_file(self, rel_path: str) -> StaticCheckResult:
        target = self.executor.resolve_safe_path(rel_path)
        if not target.exists():
            return StaticCheckResult(ok=False, file_path=rel_path, error="File does not exist after write.")

        ext = target.suffix.lower()
        if ext == ".py":
            source = target.read_text(encoding="utf-8", errors="replace")
            try:
                ast.parse(source, filename=rel_path)
            except SyntaxError as exc:
                err_line = (exc.text or "").strip()
                return StaticCheckResult(
                    ok=False,
                    file_path=rel_path,
                    error=f"Python SyntaxError in {rel_path} at line {exc.lineno}, col {exc.offset}: {exc.msg} -> `{err_line}`",
                )
            try:
                py_compile.compile(str(target), doraise=True)
            except py_compile.PyCompileError as exc:
                return StaticCheckResult(ok=False, file_path=rel_path, error=f"py_compile failed: {exc.msg}")

            ruff_bin = shutil.which("ruff")
            if ruff_bin:
                res = subprocess.run(
                    [ruff_bin, "check", "--select", "E9,F63,F7,F82", str(target)],
                    capture_output=True,
                    text=True,
                )
                if res.returncode != 0:
                    return StaticCheckResult(
                        ok=False,
                        file_path=rel_path,
                        error=f"Ruff fatal static check failed in {rel_path}:\n{(res.stdout or res.stderr).strip()}",
                    )
            return StaticCheckResult(ok=True, file_path=rel_path)

        if ext == ".json":
            try:
                json.loads(target.read_text(encoding="utf-8", errors="replace"))
            except Exception as exc:
                return StaticCheckResult(ok=False, file_path=rel_path, error=f"Invalid JSON in {rel_path}: {exc}")
            return StaticCheckResult(ok=True, file_path=rel_path)

        if ext in (".js", ".mjs"):
            node_bin = shutil.which("node")
            if node_bin:
                res = subprocess.run([node_bin, "--check", str(target)], capture_output=True, text=True)
                if res.returncode != 0:
                    return StaticCheckResult(
                        ok=False,
                        file_path=rel_path,
                        error=f"Node syntax check failed in {rel_path}:\n{(res.stderr or res.stdout).strip()}",
                    )
            return StaticCheckResult(ok=True, file_path=rel_path)

        if ext in (".sh", ".zsh"):
            res = subprocess.run(["/bin/zsh", "-n", str(target)], capture_output=True, text=True)
            if res.returncode != 0:
                return StaticCheckResult(
                    ok=False,
                    file_path=rel_path,
                    error=f"Shell syntax error in {rel_path}:\n{(res.stderr or res.stdout).strip()}",
                )
            return StaticCheckResult(ok=True, file_path=rel_path)

        if ext in (".yaml", ".yml"):
            raw_yaml = target.read_text(encoding="utf-8", errors="replace")
            try:
                import yaml  # type: ignore

                yaml.safe_load(raw_yaml)
            except ImportError:
                for idx, ln in enumerate(raw_yaml.splitlines(), 1):
                    if ln.startswith("\t"):
                        return StaticCheckResult(
                            ok=False,
                            file_path=rel_path,
                            error=f"YAML indentation error in {rel_path} at line {idx}: leading tab character",
                        )
            except Exception as exc:
                return StaticCheckResult(ok=False, file_path=rel_path, error=f"Invalid YAML in {rel_path}: {exc}")
            return StaticCheckResult(ok=True, file_path=rel_path)

        if ext == ".toml":
            try:
                tomllib.loads(target.read_text(encoding="utf-8", errors="replace"))
            except Exception as exc:
                return StaticCheckResult(ok=False, file_path=rel_path, error=f"Invalid TOML in {rel_path}: {exc}")
            return StaticCheckResult(ok=True, file_path=rel_path)

        if ext in (".ts", ".tsx"):
            ts_source = target.read_text(encoding="utf-8", errors="replace")
            ts_err = _check_balanced_ts_syntax(ts_source, rel_path)
            if ts_err:
                return StaticCheckResult(ok=False, file_path=rel_path, error=ts_err)
            tsc_bin = shutil.which("tsc")
            if tsc_bin:
                res = subprocess.run(
                    [tsc_bin, "--noEmit", "--pretty", "false", str(target)],
                    capture_output=True,
                    text=True,
                )
                if res.returncode != 0:
                    diag = (res.stdout or res.stderr).strip()
                    syntax_lines = [ln for ln in diag.splitlines() if re.search(r"error TS1\d{3}:", ln)]
                    if syntax_lines:
                        return StaticCheckResult(
                            ok=False,
                            file_path=rel_path,
                            error=f"TypeScript syntax check failed in {rel_path}:\n" + "\n".join(syntax_lines[:5]),
                        )
            return StaticCheckResult(ok=True, file_path=rel_path)

        return StaticCheckResult(ok=True, file_path=rel_path)

    def _atomic_write_bytes(self, target: Path, data: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def write_file(
        self,
        rel_path: str,
        content: str,
        allow_shrinkage: bool = False,
    ) -> EditOutcome:
        target = self.executor.resolve_safe_path(rel_path)
        self._check_protected_verify_target(target, rel_path)
        existed_before = target.exists()
        prev_bytes = target.read_bytes() if existed_before else None

        final_text = content if (not content or content.endswith("\n")) else (content + "\n")
        if existed_before and prev_bytes is not None and not allow_shrinkage:
            trunc_err = self._check_anti_truncation(target, rel_path, prev_bytes, final_text)
            if trunc_err:
                return EditOutcome(
                    ok=False,
                    file_path=rel_path,
                    mode_used="write_file",
                    static_check=StaticCheckResult(ok=False, file_path=rel_path, error=trunc_err),
                    message=trunc_err,
                )

        target.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write_bytes(target, final_text.encode("utf-8"))

        check = self.static_check_file(rel_path)
        if not check.ok:
            if existed_before and prev_bytes is not None:
                self._atomic_write_bytes(target, prev_bytes)
            else:
                target.unlink(missing_ok=True)
            return EditOutcome(
                ok=False,
                file_path=rel_path,
                mode_used="write_file",
                static_check=check,
                message=f"Rejected write to {rel_path} (rolled back disk state) because STATIC CHECK FAILED:\n{check.error}",
            )

        self._file_hashes[self._hash_key(target)] = self._compute_sha256(target)
        return EditOutcome(
            ok=True,
            file_path=rel_path,
            mode_used="write_file",
            static_check=check,
            message=f"Wrote {rel_path} ({len(final_text.splitlines())} lines) — static check PASSED.",
        )

    def patch_file(
        self,
        rel_path: str,
        edits: List[Dict[str, str]],
        fallback_content: Optional[str] = None,
    ) -> EditOutcome:
        target = self.executor.resolve_safe_path(rel_path)
        self._check_protected_verify_target(target, rel_path)
        if not target.exists():
            if fallback_content is not None:
                return self.write_file(rel_path, fallback_content)
            raise FileNotFoundError(f"Cannot patch missing file: {rel_path}")

        self._verify_not_stale(target, rel_path)

        prev_bytes = target.read_bytes()
        current = prev_bytes.decode("utf-8", errors="replace")
        mode_used = "exact_patch"

        try:
            for idx, edit in enumerate(edits, 1):
                search = str(edit.get("search", ""))
                replace = str(edit.get("replace", ""))
                if not search:
                    raise ValueError(f"Edit #{idx} has empty 'search' block.")

                hits = current.count(search)
                if hits == 1:
                    current = current.replace(search, replace, 1)
                    continue
                if hits > 1:
                    raise ValueError(
                        f"Edit #{idx} search block matched {hits} locations in {rel_path}. Include 3-5 surrounding context lines."
                    )

                norm_updated = _normalized_block_replace(current, search, replace)
                if norm_updated is not None:
                    current = norm_updated
                    mode_used = "normalized_patch"
                    continue

                raise ValueError(
                    f"Edit #{idx} search block not found in {rel_path}. Read the file with read_file to inspect exact lines."
                )
        except Exception as patch_err:
            if fallback_content is not None:
                outcome = self.write_file(rel_path, fallback_content)
                outcome.mode_used = "fallback_write"
                outcome.message = f"Search/replace missed ({patch_err}); applied fallback_content -> {outcome.message}"
                return outcome
            raise

        final_text = current if (not current or current.endswith("\n")) else (current + "\n")
        self._atomic_write_bytes(target, final_text.encode("utf-8"))

        check = self.static_check_file(rel_path)
        if not check.ok:
            self._atomic_write_bytes(target, prev_bytes)
            return EditOutcome(
                ok=False,
                file_path=rel_path,
                mode_used=mode_used,
                static_check=check,
                message=f"Rejected patch to {rel_path} ({mode_used}; rolled back disk state) because STATIC CHECK FAILED:\n{check.error}",
            )

        self._file_hashes[self._hash_key(target)] = self._compute_sha256(target)
        return EditOutcome(
            ok=True,
            file_path=rel_path,
            mode_used=mode_used,
            static_check=check,
            message=f"Patched {rel_path} ({len(edits)} block(s), {mode_used}) — static check PASSED.",
        )

    def batch_patch_file(self, rel_path: str, hunks: List[Dict[str, str]]) -> EditOutcome:
        """Transactionally applies all search/replace hunks in memory, validates syntax, and atomically replaces `rel_path`."""
        return self.patch_file(rel_path, edits=hunks, fallback_content=None)

