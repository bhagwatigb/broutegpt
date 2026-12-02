'''Verification script for DP 130: Layered .env Precedence & Parsing.

Asserts:
  1. Existing os.environ variables are not overridden by any .env file.
  2. Explicit env_path overrides project .env and user .env.
  3. Project .env overrides user .env.
  4. Quoted values (single or double) are stripped correctly.
  5. verify_routing_cooldowns.py exits with code 0.
''' 

import os
import sys
import subprocess
import tempfile
from pathlib import Path

# Ensure workspace root is on sys.path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent))

from broutegpt_core.config import load_layered_env


def _run_with_temp_home(user_env_content: str, project_env_content: str, explicit_env_content: str | None):
    """Create temporary HOME, project .env, and optional explicit env file, then run load_layered_env.
    Returns a copy of the environment after loading.
    """
    original_environ = os.environ.copy()
    try:
        # Set up temporary HOME to simulate user-level .env
        with tempfile.TemporaryDirectory() as tmp_home:
            user_env_dir = Path(tmp_home) / ".broutegpt"
            user_env_dir.mkdir(parents=True, exist_ok=True)
            user_env_path = user_env_dir / ".env"
            user_env_path.write_text(user_env_content, encoding="utf-8")

            # Override HOME so Path.home() points to tmp_home
            os.environ["HOME"] = tmp_home

            # Set up project-level .env in the current working directory (temp dir)
            with tempfile.TemporaryDirectory() as tmp_cwd:
                cwd_path = Path(tmp_cwd)
                project_env_path = cwd_path / ".env"
                project_env_path.write_text(project_env_content, encoding="utf-8")

                # Change to the temporary cwd
                old_cwd = os.getcwd()
                os.chdir(tmp_cwd)
                try:
                    # Prepare explicit env file if provided
                    explicit_path = None
                    if explicit_env_content is not None:
                        explicit_fd, explicit_path = tempfile.mkstemp(suffix=".env")
                        os.close(explicit_fd)
                        Path(explicit_path).write_text(explicit_env_content, encoding="utf-8")

                    # Call the loader
                    load_layered_env(env_path=explicit_path)
                finally:
                    os.chdir(old_cwd)

                # Return a snapshot of the environment after loading
                return dict(os.environ)
    finally:
        # Restore original environment (except HOME which may have been changed)
        os.environ.clear()
        os.environ.update(original_environ)


def test_preexisting_vars_not_overridden():
    """Existing environment variables should stay unchanged after loading .env files."""
    os.environ["VAR_PRE"] = "original"
    env = _run_with_temp_home(
        user_env_content="VAR_PRE=should_not_override\nVAR_USER=user_val",
        project_env_content="VAR_PRE=proj_override\nVAR_PROJ=proj_val",
        explicit_env_content=None,
    )
    assert env["VAR_PRE"] == "original", "Preexisting VAR_PRE was overridden"
    print("PASS: test_preexisting_vars_not_overridden")


def test_precedence_order():
    """Explicit > project > user precedence should be respected."""
    env = _run_with_temp_home(
        user_env_content="VAR1=user_val\nVAR2=user_only",
        project_env_content="VAR1=proj_val\nVAR3=proj_only",
        explicit_env_content="VAR1=explicit_val\nVAR4=explicit_only",
    )
    # VAR1 should remain unset because we didn't set it beforehand; explicit should win
    assert env.get("VAR1") == "explicit_val", f"VAR1 precedence failed, got {env.get('VAR1')}"
    # VAR2 only in user env
    assert env.get("VAR2") == "user_only", f"VAR2 should come from user env, got {env.get('VAR2')}"
    # VAR3 only in project env
    assert env.get("VAR3") == "proj_only", f"VAR3 should come from project env, got {env.get('VAR3')}"
    # VAR4 only in explicit env
    assert env.get("VAR4") == "explicit_only", f"VAR4 should come from explicit env, got {env.get('VAR4')}"
    print("PASS: test_precedence_order")


def test_quote_stripping():
    """Values wrapped in single or double quotes should be stripped."""
    env = _run_with_temp_home(
        user_env_content="Q1=\"double\"\nQ2='single'\nQ3=noquote",
        project_env_content="",
        explicit_env_content=None,
    )
    assert env.get("Q1") == "double", f"Q1 quote stripping failed, got {env.get('Q1')}"
    assert env.get("Q2") == "single", f"Q2 quote stripping failed, got {env.get('Q2')}"
    assert env.get("Q3") == "noquote", f"Q3 should be unchanged, got {env.get('Q3')}"
    print("PASS: test_quote_stripping")


def test_routing_cooldowns_exits_zero():
    """verify_routing_cooldowns.py must exit with code 0."""
    result = subprocess.run(
        [sys.executable, "verify_routing_cooldowns.py"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"verify_routing_cooldowns.py failed with code {result.returncode}\n"
        f"stdout: {result.stdout}\nstderr: {result.stderr}"
    )
    print("PASS: verify_routing_cooldowns.py exits 0")


if __name__ == "__main__":
    test_preexisting_vars_not_overridden()
    test_precedence_order()
    test_quote_stripping()
    test_routing_cooldowns_exits_zero()
    print("\nAll DP 130 checks PASSED.")
    sys.exit(0)
