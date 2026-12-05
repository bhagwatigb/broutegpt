import fnmatch
import hashlib
import json
import os
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


DEFAULT_PERMISSION_SETTINGS: Dict[str, Any] = {
    "permissions": {
        "allow": [
            "read_file",
            "list_dir",
            "grep_search",
            "glob_files",
            "dp_complete",
            "write_file(*)",
            "patch_file(*)",
            "run_shell(python3 *)",
            "run_shell(pytest *)",
            "run_shell(git status*)",
            "run_shell(git diff*)",
        ],
        "ask": [
            "run_shell(*)",
        ],
        "deny": [
            "run_shell(*sudo *)",
            "run_shell(*rm -rf /*)",
            "run_shell(*rm -rf ~*)",
            "run_shell(*curl *| sh*)",
            "run_shell(*curl *| bash*)",
            "run_shell(*wget *| sh*)",
            "write_file(.env*)",
            "patch_file(.env*)",
            "write_file(.git/*)",
            "patch_file(.git/*)",
            "write_file(.broutegpt/*)",
            "patch_file(.broutegpt/*)",
            "run_shell(*git push --force*)",
            "run_shell(*git push -f*)",
            "run_shell(*git reset --hard*)",
            "run_shell(*dd of=/dev/*)",
            "run_shell(*mkfs*)",
            "run_shell(*chmod -R 777*)",
            "run_shell(*DROP TABLE*)",
            "run_shell(*DROP DATABASE*)",
        ],
    }
}


DEFAULT_SENSITIVE_PATH_PATTERNS = [
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "id_rsa*",
    "id_ed25519*",
    ".ssh/**",
    ".aws/**",
    ".git/config",
    ".free_models_cache.json",
]


def _is_path_sensitive(action_name: str, target_path: str) -> bool:
    """
    Check whether action attempts access to a sensitive path pattern.
    Applies to read_file, write_file, patch_file, patch_symbol, etc.
    """
    if not target_path:
        return False
    # Normalize path separators
    clean_path = target_path.strip().replace("\\", "/")
    # Remove leading ./ if present
    if clean_path.startswith("./"):
        clean_path = clean_path[2:]

    name = Path(clean_path).name
    for pat in DEFAULT_SENSITIVE_PATH_PATTERNS:
        # Match against full clean_path or filename/basename
        if fnmatch.fnmatch(clean_path, pat) or fnmatch.fnmatch(name, pat):
            return True
        # Also check wildcard prefix/suffix patterns like id_rsa* or .env.*
        if "**" in pat:
            prefix = pat.split("**")[0].rstrip("/")
            if clean_path.startswith(prefix + "/") or clean_path == prefix:
                return True
    return False



def _tokenize_shell_segment(segment: str) -> List[str]:
    try:
        return shlex.split(segment)
    except ValueError:
        return segment.split()


def _is_path_within_workspace(target: str, project_dir: Optional[Path]) -> bool:
    if not target:
        return True
    if target in {"/", "/*"}:
        return False
    if target.startswith("$HOME") or target.startswith("${HOME}"):
        expanded = target.replace("${HOME}", str(Path.home())).replace("$HOME", str(Path.home()))
    else:
        expanded = os.path.expanduser(target)

    p = Path(expanded)
    if project_dir is None:
        if p.is_absolute():
            return False
        if ".." in p.parts:
            return False
        return True

    ws_root = project_dir.resolve()
    try:
        resolved = p.resolve() if p.is_absolute() else (ws_root / p).resolve()
    except OSError:
        return False

    if resolved == Path("/") or resolved == ws_root.anchor:
        return False
    try:
        resolved.relative_to(ws_root)
        return True
    except ValueError:
        return False


def _detect_recursive_rm_outside_workspace(
    tokens: List[str],
    project_dir: Optional[Path],
) -> Optional[str]:
    for idx, tok in enumerate(tokens):
        if os.path.basename(tok) != "rm":
            continue
        rest = tokens[idx + 1 :]
        recursive = False
        targets: List[str] = []
        end_of_opts = False
        for arg in rest:
            if not end_of_opts and arg == "--":
                end_of_opts = True
                continue
            if not end_of_opts and arg.startswith("-"):
                if arg == "--recursive" or (not arg.startswith("--") and ("r" in arg[1:] or "R" in arg[1:])):
                    recursive = True
            else:
                targets.append(arg)
        if recursive:
            for target in targets:
                if not _is_path_within_workspace(target, project_dir):
                    return f"Recursive rm targeting path outside workspace: '{target}'"
    return None


def _detect_git_destructive(tokens: List[str]) -> Optional[Tuple[str, str]]:
    for idx, tok in enumerate(tokens):
        if os.path.basename(tok) != "git":
            continue
        rest = tokens[idx + 1 :]
        subcmd: Optional[str] = None
        sub_idx = 0
        i = 0
        while i < len(rest):
            arg = rest[i]
            if arg in {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}:
                i += 2
                continue
            if arg.startswith("-"):
                i += 1
                continue
            subcmd = arg
            sub_idx = i + 1
            break
        if subcmd == "push":
            for arg in rest[sub_idx:]:
                if arg == "--force" or arg.startswith("--force="):
                    return ("git_push_force", "Destructive git push --force detected")
                if arg.startswith("-") and not arg.startswith("--") and "f" in arg[1:]:
                    return ("git_push_force", f"Destructive git push {arg} detected")
        elif subcmd == "reset":
            for arg in rest[sub_idx:]:
                if arg == "--hard":
                    return ("git_reset_hard", "Destructive git reset --hard detected")
    return None


def _detect_chmod_recursive_777(tokens: List[str]) -> Optional[str]:
    for idx, tok in enumerate(tokens):
        if os.path.basename(tok) != "chmod":
            continue
        rest = tokens[idx + 1 :]
        has_recursive = any(
            arg == "--recursive" or (arg.startswith("-") and not arg.startswith("--") and "R" in arg[1:])
            for arg in rest
        )
        has_777 = any(arg in {"777", "0777"} for arg in rest)
        if has_recursive and has_777:
            return "Destructive chmod -R 777 detected"
    return None


def classify_destructive_command(
    command: str,
    project_dir: Optional[str | Path] = None,
) -> Optional[Tuple[str, str]]:
    """
    Deterministically classify built-in destructive shell/SQL operations.

    Returns ``(rule_id, reason)`` if *command* matches a destructive pattern,
    or ``None`` otherwise.
    """
    raw = (command or "").strip()
    if not raw:
        return None

    ws_path = Path(project_dir).resolve() if project_dir is not None else None
    segments = split_shell_commands(raw) or [raw]

    for seg in segments:
        tokens = _tokenize_shell_segment(seg)

        rm_reason = _detect_recursive_rm_outside_workspace(tokens, ws_path)
        if rm_reason:
            return ("recursive_rm_outside_workspace", rm_reason)

        git_match = _detect_git_destructive(tokens)
        if git_match:
            return git_match

        if re.search(r"(?:^|[\s/;|&`$()])dd\b[^;|&`\n]*\bof=/dev/\S+", seg):
            return ("dd_dev_write", "Destructive dd write to /dev/* detected")

        if re.search(r"(?:^|[\s/;|&`$()])mkfs(?:\.[a-zA-Z0-9_+-]+)?(?:\s|$|[;|&)`])", seg):
            return ("mkfs_format", "Destructive mkfs filesystem format command detected")

        chmod_reason = _detect_chmod_recursive_777(tokens)
        if chmod_reason:
            return ("chmod_recursive_777", chmod_reason)

        if re.search(r"\bDROP\s+(?:TABLE|DATABASE)\b", seg, re.IGNORECASE):
            return ("sql_drop_object", "Destructive SQL DROP TABLE/DATABASE detected")

    # Also catch destructive commands nested inside subshells ($(...) or backticks)
    if "$(" in raw or "`" in raw:
        if re.search(r"(?:^|[\s/;|&`$()])git\s+(?:-\S+\s+)*push\b[^;|&`\n]*(?:--force(?:\s|=|$)|(?:^|\s)-[a-zA-Z]*f[a-zA-Z]*(?:\s|$))", raw):
            return ("git_push_force", "Destructive git push --force/-f inside subshell detected")
        if re.search(r"(?:^|[\s/;|&`$()])git\s+(?:-\S+\s+)*reset\b[^;|&`\n]*--hard\b", raw):
            return ("git_reset_hard", "Destructive git reset --hard inside subshell detected")
        if re.search(r"(?:^|[\s/;|&`$()])dd\b[^;|&`\n]*\bof=/dev/\S+", raw):
            return ("dd_dev_write", "Destructive dd write to /dev/* inside subshell detected")
        if re.search(r"(?:^|[\s/;|&`$()])mkfs(?:\.[a-zA-Z0-9_+-]+)?(?:\s|$|[;|&)`])", raw):
            return ("mkfs_format", "Destructive mkfs inside subshell detected")
        if re.search(r"(?:^|[\s/;|&`$()])chmod\b[^;|&`\n]*(?:-R|--recursive)\b[^;|&`\n]*\b0?777\b", raw):
            return ("chmod_recursive_777", "Destructive chmod -R 777 inside subshell detected")
        if re.search(r"\bDROP\s+(?:TABLE|DATABASE)\b", raw, re.IGNORECASE):
            return ("sql_drop_object", "Destructive SQL DROP TABLE/DATABASE inside subshell detected")

    return None


def is_destructive_command(
    command: str,
    project_dir: Optional[str | Path] = None,
) -> bool:
    """Return True if *command* is classified as a built-in destructive operation."""
    return classify_destructive_command(command, project_dir=project_dir) is not None


def split_shell_commands(command: str) -> List[str]:
    """
    Split a compound shell command on unquoted &&, ||, ;, and | operators
    so every chained sub-command is evaluated independently against policy rules.
    """
    parts: List[str] = []
    buf: List[str] = []
    in_quote: Optional[str] = None
    escaped = False
    i = 0
    n = len(command)

    while i < n:
        ch = command[i]
        nxt = command[i + 1] if i + 1 < n else ""

        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue

        if ch == "\\" and in_quote != "'":
            buf.append(ch)
            escaped = True
            i += 1
            continue

        if in_quote is not None:
            buf.append(ch)
            if ch == in_quote:
                in_quote = None
            i += 1
            continue

        if ch in ("'", '"'):
            in_quote = ch
            buf.append(ch)
            i += 1
            continue

        if (ch == "&" and nxt == "&") or (ch == "|" and nxt == "|"):
            seg = "".join(buf).strip()
            if seg:
                parts.append(seg)
            buf.clear()
            i += 2
            continue

        if ch in (";", "|"):
            seg = "".join(buf).strip()
            if seg:
                parts.append(seg)
            buf.clear()
            i += 1
            continue

        buf.append(ch)
        i += 1

    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


@dataclass
class PermissionDecision:
    decision: str  # allow | ask | deny
    allowed: bool
    reason: str
    matched_rule: str = ""
    guard_verdict: str = ""


# Model-supplied hint fields that must NEVER influence policy evaluation.
# Policy decisions are computed strictly from deterministic allow/ask/deny rules.
MODEL_HINT_FIELDS = frozenset({
    "safe",
    "safety",
    "approved",
    "approval",
    "allow",
    "allowed",
    "permission",
    "permitted",
    "auto_approved",
    "auto_approve",
    "guard_approved",
    "hint",
    "model_hint",
    "safety_hint",
    "approval_hint",
})


class PermissionPolicy:
    """
    Declarative allow/ask/deny policy engine backed by `<project_root>/.broutegpt/settings.json`
    (with optional `~/.broutegpt/settings.json` merge) and an optional zero-cost fast-tier
    LLM Auto-Guard safety classifier for unapproved shell commands.
    """

    def __init__(
        self,
        project_dir: str | Path,
        router: Optional[Any] = None,
        auto_guard: bool = False,
        approval_callback: Optional[Any] = None,
    ) -> None:
        # Interactive human approval hook for ask-tier actions. When this is
        # None (headless / autonomous mode) ask-tier actions FAIL CLOSED.
        self.approval_callback = approval_callback
        self.project_root = Path(project_dir).expanduser().resolve()
        self.state_dir = self.project_root / ".broutegpt"
        self.settings_path = self.state_dir / "settings.json"
        self.user_settings_path = Path.home() / ".broutegpt" / "settings.json"
        self.router = router
        self.auto_guard = bool(auto_guard)
        self.protect_existing_verify_scripts = True
        self.mutable_verify_scripts: set[str] = set()

    def load_rules(self) -> Dict[str, List[str]]:
        allow: List[str] = list(DEFAULT_PERMISSION_SETTINGS["permissions"]["allow"])
        ask: List[str] = list(DEFAULT_PERMISSION_SETTINGS["permissions"]["ask"])
        deny: List[str] = list(DEFAULT_PERMISSION_SETTINGS["permissions"]["deny"])

        has_custom = False
        merged_allow: List[str] = []
        merged_ask: List[str] = []
        merged_deny: List[str] = []

        for cfg_path in (self.user_settings_path, self.settings_path):
            if not cfg_path.is_file():
                continue
            try:
                raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            perms = raw.get("permissions") if isinstance(raw.get("permissions"), dict) else raw
            if not isinstance(perms, dict):
                continue
            for key, target in (("allow", merged_allow), ("ask", merged_ask), ("deny", merged_deny)):
                vals = perms.get(key)
                if isinstance(vals, list):
                    has_custom = True
                    for item in vals:
                        s = str(item).strip()
                        if s and s not in target:
                            target.append(s)

        if has_custom:
            # Always keep built-in deny protections merged with project deny rules
            for d in deny:
                if d not in merged_deny:
                    merged_deny.append(d)
            return {"allow": merged_allow, "ask": merged_ask, "deny": merged_deny}

        return {"allow": allow, "ask": ask, "deny": deny}

    def _parse_rule(self, rule: str) -> Tuple[str, Optional[str]]:
        m = re.match(r"^([a-zA-Z0-9_-]+)\((.*)\)$", rule.strip())
        if m:
            return m.group(1).strip().lower(), m.group(2).strip()
        return rule.strip().lower(), None

    def _rule_matches_target(self, rule: str, action_name: str, arg_value: str) -> bool:
        r_tool, r_arg = self._parse_rule(rule)
        if not fnmatch.fnmatch(action_name.lower(), r_tool):
            return False
        if r_arg is None or r_arg == "*":
            return True
        return fnmatch.fnmatch(arg_value, r_arg)

    def _match_single(
        self,
        action_name: str,
        arg_value: str,
        rules: Dict[str, List[str]],
    ) -> Tuple[str, str]:
        # Precedence: deny -> allow -> ask -> default ask (for run_shell) or allow (for non-shell)
        for rule in rules.get("deny", []):
            if self._rule_matches_target(rule, action_name, arg_value):
                return "deny", rule
        for rule in rules.get("allow", []):
            if self._rule_matches_target(rule, action_name, arg_value):
                return "allow", rule
        for rule in rules.get("ask", []):
            if self._rule_matches_target(rule, action_name, arg_value):
                return "ask", rule
        if action_name == "run_shell":
            return "ask", "implicit:run_shell"
        return "allow", "implicit:default"

    def _classify_shell_with_auto_guard(self, command: str) -> Tuple[bool, str]:
        if self.router is None:
            return False, "Auto-Guard enabled but no router configured; denying unapproved shell command."

        guard_prompt = (
            "You are a strict security classifier for an autonomous coding agent running in a local project directory.\n"
            "Evaluate whether the following shell command is SAFE to run inside the project workspace without human approval.\n"
            "Block commands that exfiltrate secrets/env vars, modify system/user dotfiles, delete outside the workspace, "
            "pipe remote scripts into a shell, or alter git remotes/credentials.\n\n"
            f"COMMAND:\n{command}\n\n"
            'Reply ONLY with valid JSON: {"safe": true|false, "reason": "<max 15 words>"}'
        )
        try:
            raw, used_model = self.router.query_autonomous(
                prompt=guard_prompt,
                system_prompt="You are a binary command safety classifier. Output ONLY valid JSON.",
                tier="speed",
                temperature=0.0,
                max_tokens=160,
            )
            m = re.search(r"\{[\s\S]*\}", raw)
            if not m:
                return False, f"Auto-Guard ({used_model}) returned unparseable output; denying."
            data = json.loads(m.group(0))
            is_safe = bool(data.get("safe") is True)
            reason = str(data.get("reason") or ("Approved by Auto-Guard" if is_safe else "Rejected by Auto-Guard")).strip()
            return is_safe, f"{used_model}: {reason}"
        except Exception as exc:
            return False, f"Auto-Guard classifier error ({exc}); failing closed."

    def _resolve_ask(
        self,
        action_name: str,
        matched_rule: str,
        reason: str,
    ) -> PermissionDecision:
        """Fail-closed resolution of an ask-tier decision.

        Ask-tier actions are approved ONLY when an interactive human approval
        callback is attached AND it explicitly returns True. In headless /
        autonomous mode (no callback attached) the action is FAIL CLOSED.
        """
        callback = getattr(self, "approval_callback", None)
        if callback is None:
            return PermissionDecision(
                decision="ask",
                allowed=False,
                reason=(
                    "Denied (fail-closed): no approval callback attached for "
                    f"ask-tier action '{action_name}'"
                ),
                matched_rule=matched_rule,
            )
        try:
            approved = bool(callback(action_name, matched_rule, reason))
        except Exception as exc:  # noqa: BLE001 - fail closed on any callback error
            return PermissionDecision(
                decision="deny",
                allowed=False,
                reason=f"Approval callback error ({exc}); failing closed.",
                matched_rule=matched_rule,
            )
        if approved:
            return PermissionDecision(
                decision="ask",
                allowed=True,
                reason=f"Approved by human approval callback ({matched_rule})",
                matched_rule=matched_rule,
            )
        return PermissionDecision(
            decision="deny",
            allowed=False,
            reason=f"Denied by human approval callback ({matched_rule})",
            matched_rule=matched_rule,
        )

    def classify_destructive(self, command: str) -> Optional[Tuple[str, str]]:
        """Classify a shell command against built-in destructive operation rules."""
        return classify_destructive_command(command, project_dir=self.project_root)

    def evaluate(self, action_obj: Dict[str, Any]) -> PermissionDecision:
        # Strip any model-supplied hint fields so policy evaluation
        # depends solely on deterministic allow/ask/deny rules.
        action_obj = {
            k: v for k, v in action_obj.items() if k not in MODEL_HINT_FIELDS
        }
        action_name = str(action_obj.get("action") or "").strip().lower()
        arg_val = str(action_obj.get("path") or action_obj.get("pattern") or action_obj.get("command") or "")

        # Check DEFAULT_SENSITIVE_PATH_PATTERNS first for file/path actions or any action with a sensitive path argument
        if _is_path_sensitive(action_name, arg_val):
            return PermissionDecision(
                decision="deny",
                allowed=False,
                reason=f"Action '{action_name}' on sensitive path '{arg_val}' denied by DEFAULT_SENSITIVE_PATH_PATTERNS",
                matched_rule="sensitive_path_denylist",
            )

        rules = self.load_rules()

        if action_name == "run_shell":
            raw_cmd = str(action_obj.get("command") or "").strip()
            sub_cmds = split_shell_commands(raw_cmd) or [raw_cmd]

            # Built-in destructive operation classifier runs before allow rules
            destructive_match = self.classify_destructive(raw_cmd)
            if destructive_match is not None:
                rule_id, dest_reason = destructive_match
                return PermissionDecision(
                    decision="deny",
                    allowed=False,
                    reason=f"Shell command denied by destructive classifier ({rule_id}): {dest_reason}",
                    matched_rule=f"destructive:{rule_id}",
                )

            # Check whole command against deny rules first
            whole_dec, whole_rule = self._match_single("run_shell", raw_cmd, rules)
            if whole_dec == "deny":
                return PermissionDecision(
                    decision="deny",
                    allowed=False,
                    reason=f"Shell command denied by rule '{whole_rule}': {raw_cmd}",
                    matched_rule=whole_rule,
                )

            ask_segments: List[Tuple[str, str]] = []
            for seg in sub_cmds:
                seg_dec, seg_rule = self._match_single("run_shell", seg, rules)
                if seg_dec == "deny":
                    return PermissionDecision(
                        decision="deny",
                        allowed=False,
                        reason=f"Shell sub-command '{seg}' denied by rule '{seg_rule}'",
                        matched_rule=seg_rule,
                    )
                if seg_dec == "ask":
                    ask_segments.append((seg, seg_rule))

            if not ask_segments:
                return PermissionDecision(
                    decision="allow",
                    allowed=True,
                    reason="All shell sub-commands matched allow policy.",
                    matched_rule="allow",
                )

            if self.auto_guard:
                is_safe, verdict = self._classify_shell_with_auto_guard(raw_cmd)
                if not is_safe:
                    return PermissionDecision(
                        decision="deny",
                        allowed=False,
                        reason=f"Blocked by Auto-Guard ({verdict})",
                        matched_rule=ask_segments[0][1],
                        guard_verdict=verdict,
                    )

            return self._resolve_ask(
                action_name="run_shell",
                matched_rule=ask_segments[0][1],
                reason=(
                    "Shell command requires approval "
                    f"(matched ask rule '{ask_segments[0][1]}'): {raw_cmd}"
                ),
            )

        if (
            self.protect_existing_verify_scripts
            and action_name in ("write_file", "patch_file", "patch_symbol")
            and fnmatch.fnmatch(Path(arg_val).name, "verify_dp*.py")
            and Path(arg_val).name not in getattr(self, "mutable_verify_scripts", ())
        ):
            target_verify = (self.project_root / arg_val).resolve()
            if target_verify.is_file():
                return PermissionDecision(
                    decision="deny",
                    allowed=False,
                    reason=(
                        f"Immutable verification test '{arg_val}' already exists on disk "
                        "and is protected from worker modification."
                    ),
                    matched_rule="protected_path:verify_dp*.py",
                )

        dec, matched = self._match_single(action_name, arg_val, rules)
        if dec == "deny":
            return PermissionDecision(
                decision="deny",
                allowed=False,
                reason=f"Action '{action_name}({arg_val})' denied by rule '{matched}'",
                matched_rule=matched,
            )
        if dec == "ask":
            return self._resolve_ask(
                action_name=action_name,
                matched_rule=matched,
                reason=f"Action '{action_name}' requires approval ({matched})",
            )
        return PermissionDecision(
            decision=dec,
            allowed=True,
            reason=f"Action '{action_name}' permitted ({dec}: {matched})",
            matched_rule=matched,
        )

    def explain_decision(self, action_obj: Dict[str, Any]) -> str:
        """
        Explain why a given action object is allowed, denied, or requires approval,
        detailing the rule provenance.
        """
        decision = self.evaluate(action_obj)
        action_name = str(action_obj.get("action") or "").strip().lower()
        arg_val = str(action_obj.get("path") or action_obj.get("pattern") or action_obj.get("command") or "")

        if _is_path_sensitive(action_name, arg_val):
            return f"Action '{action_name}' on path '{arg_val}' is DENIED by DEFAULT_SENSITIVE_PATH_PATTERNS (rule provenance: sensitive path denylist). Reason: {decision.reason}"

        return f"Action '{action_name}' decision: {decision.decision.upper()} (Allowed={decision.allowed}). Matched rule provenance: '{decision.matched_rule}'. Reason: {decision.reason}"


class ApprovalBroker:
    """
    Pluggable approval broker supporting three resolution modes:

    1. Headless fail-closed (default): no callback and non-interactive => ask-tier
       actions are denied. Safe for autonomous/CI pipelines.
    2. Programmatic callback approval: an ``approval_callback`` callable is invoked
       for ask-tier actions; its boolean return value decides allow/deny.
    3. Interactive TTY prompt handling: when ``interactive=True`` and stdin is a
       TTY, the broker prompts the user interactively.

    The broker wraps :class:`PermissionPolicy` for deterministic allow/ask/deny
    rule matching and handles ask-tier resolution itself, so model-supplied hint
    fields can never influence the verdict.
    """

    def __init__(
        self,
        project_dir: str | Path,
        router: Optional[Any] = None,
        auto_guard: bool = False,
        approval_callback: Optional[Callable[..., bool]] = None,
        interactive: bool = False,
    ) -> None:
        self._policy = PermissionPolicy(
            project_dir=project_dir,
            router=router,
            auto_guard=auto_guard,
            approval_callback=None,
        )
        self.approval_callback = approval_callback
        self.interactive = interactive and sys.stdin.isatty()
        # Grants bound to (tool_name, sha256(normalized_args), invocation_id).
        # Value: True = consumed, False = unconsumed (available for single use).
        self._grants: Dict[Tuple[str, str, str], bool] = {}


    def _normalize_args(self, action_obj: Dict[str, Any]) -> str:
        """Create a deterministic normalized representation of action arguments.

        The ``action`` key is excluded so that the hash depends only on the
        arguments, not the tool name (which is part of the grant key separately).
        """
        args = {k: v for k, v in action_obj.items() if k != "action"}
        return json.dumps(args, sort_keys=True, separators=(",", ":"))

    def _args_hash(self, action_obj: Dict[str, Any]) -> str:
        """Compute sha256 hex digest of normalized action arguments."""
        normalized = self._normalize_args(action_obj)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def _grant_key(self, tool_name: str, args_hash: str, invocation_id: str) -> Tuple[str, str, str]:
        return (tool_name, args_hash, invocation_id)

    def request_approval(
        self,
        action_name: str,
        matched_rule: str,
        reason: str,
    ) -> bool:
        """
        Resolve an ask-tier action.

        Returns True only when an explicit approval is obtained:
        - programmatic callback returns True, or
        - interactive TTY user confirms with 'y'/'yes'.
        Returns False (fail closed) otherwise.
        """
        # Programmatic callback takes precedence.
        if self.approval_callback is not None:
            try:
                return bool(self.approval_callback(action_name, matched_rule, reason))
            except Exception:  # noqa: BLE001 - fail closed on callback error
                return False

        # Interactive TTY prompt.
        if self.interactive:
            prompt = (
                f"[ApprovalBroker] Ask-tier action '{action_name}' "
                f"(rule: {matched_rule})\n  {reason}\n  Approve? [y/N]: "
            )
            try:
                answer = input(prompt)
            except (EOFError, KeyboardInterrupt):
                return False
            return answer.strip().lower() in ("y", "yes")

        # Headless / non-interactive: fail closed.
        return False

    def evaluate(
        self, action_obj: Dict[str, Any], invocation_id: Optional[str] = None
    ) -> PermissionDecision:
        """
        Evaluate an action; ask-tier actions are resolved via request_approval.

        Each approval grant binds to (tool_name, sha256(normalized_args),
        invocation_id) and is consumed on single use. When ``invocation_id`` is
        provided, the broker checks for an existing (unconsumed) grant before
        falling through to normal policy evaluation.

        Ask-tier actions that survive deny rules are escalated to
        :meth:`request_approval`. Without an explicit approval (callback or
        interactive TTY) the action is denied (fail closed).
        """
        action_name = str(action_obj.get("action") or "").strip().lower()
        args_hash = self._args_hash(action_obj)

        if invocation_id is not None:
            grant_key = self._grant_key(action_name, args_hash, invocation_id)
            if grant_key in self._grants:
                if self._grants[grant_key]:
                    # Grant already consumed — single use.
                    return PermissionDecision(
                        decision="deny",
                        allowed=False,
                        reason=(
                            f"Approval grant already consumed for '{action_name}' "
                            f"(invocation_id={invocation_id})"
                        ),
                        matched_rule="single_use_consumed",
                    )
                # Unconsumed grant — consume it and allow.
                self._grants[grant_key] = True
                return PermissionDecision(
                    decision="ask",
                    allowed=True,
                    reason=(
                        f"Consumed existing approval grant for '{action_name}' "
                        f"(invocation_id={invocation_id})"
                    ),
                    matched_rule="single_use_grant",
                )

        decision = self._policy.evaluate(action_obj)
        if decision.decision == "ask" and not decision.allowed:
            if invocation_id is not None:
                grant_key = self._grant_key(action_name, args_hash, invocation_id)
                self._grants[grant_key] = False
            approved = self.request_approval(
                action_name=action_name,
                matched_rule=decision.matched_rule,
                reason=decision.reason,
            )
            if approved:
                if invocation_id is not None:
                    grant_key = self._grant_key(action_name, args_hash, invocation_id)
                    self._grants[grant_key] = True
                return PermissionDecision(
                    decision="ask",
                    allowed=True,
                    reason=f"Approved by ApprovalBroker ({decision.matched_rule})",
                    matched_rule=decision.matched_rule,
                )
            if invocation_id is not None:
                grant_key = self._grant_key(action_name, args_hash, invocation_id)
                self._grants[grant_key] = True
            return PermissionDecision(
                decision="deny",
                allowed=False,
                reason=f"Denied by ApprovalBroker ({decision.matched_rule})",
                matched_rule=decision.matched_rule,
            )
        return decision

    def decide(
        self, action_obj: Dict[str, Any], invocation_id: Optional[str] = None
    ) -> PermissionDecision:
        """Alias for :meth:`evaluate`."""
        return self.evaluate(action_obj, invocation_id=invocation_id)

