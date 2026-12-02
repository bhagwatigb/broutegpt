"""verify_dp141.py — Behavioral test for DP-032a: Startup Menu Options 1-10 & Option 9 Error Reroute.

Asserts:
  - All 10 menu options (1-10) are defined with non-empty descriptions.
  - _validate_menu_option accepts '1'..'10' and rejects invalid values.
  - _dispatch_menu_option exists, is callable, and delegates options 1-8 & 10
    to router.configure_non_interactive.
  - Option 9 reroutes to select_provider_interactive when custom model setup fails.
  - Option 9 succeeds normally when custom model setup succeeds.
  - verify_routing_cooldowns.py passes.
"""

import subprocess
import sys
from unittest.mock import MagicMock

from broutegpt_core.cli import (
    MENU_OPTION_DESCRIPTIONS,
    _validate_menu_option,
    _dispatch_menu_option,
)

def test_all_ten_options_defined():
    print("Running test_all_ten_options_defined...")
    for i in range(1, 11):
        key = str(i)
        assert key in MENU_OPTION_DESCRIPTIONS, f"Option {key} missing from MENU_OPTION_DESCRIPTIONS"
        desc = MENU_OPTION_DESCRIPTIONS[key]
        assert isinstance(desc, str) and len(desc.strip()) > 0, f"Option {key} has empty description"

def test_validate_menu_option_accepts_valid():
    print("Running test_validate_menu_option_accepts_valid...")
    for i in range(1, 11):
        assert _validate_menu_option(str(i)) is True, f"Failed to validate valid option {i}"

def test_validate_menu_option_rejects_invalid():
    print("Running test_validate_menu_option_rejects_invalid...")
    invalid_inputs = ["0", "11", "-1", "abc", "", "1.5", None]
    for inv in invalid_inputs:
        assert _validate_menu_option(inv) is False, f"Incorrectly accepted invalid option {inv!r}"

def test_dispatch_menu_option_exists_and_callable():
    print("Running test_dispatch_menu_option_exists_and_callable...")
    assert callable(_dispatch_menu_option), "_dispatch_menu_option is not callable"

def test_option_9_reroute_on_error():
    print("Running test_option_9_reroute_on_error...")
    mock_router = MagicMock(
        spec=["configure_non_interactive", "_prompt_custom_model", "select_provider_interactive"]
    )
    mock_router._prompt_custom_model.side_effect = RuntimeError("custom model unavailable")

    _dispatch_menu_option("9", mock_router)

    mock_router._prompt_custom_model.assert_called_once()
    mock_router.select_provider_interactive.assert_called_once()
    mock_router.configure_non_interactive.assert_not_called()

def test_option_9_success_path():
    print("Running test_option_9_success_path...")
    mock_router = MagicMock(
        spec=["configure_non_interactive", "_prompt_custom_model", "select_provider_interactive"]
    )
    mock_router._prompt_custom_model.return_value = True

    _dispatch_menu_option("9", mock_router)

    mock_router._prompt_custom_model.assert_called_once()
    mock_router.configure_non_interactive.assert_called_once_with("9")
    mock_router.select_provider_interactive.assert_not_called()

def test_options_1_8_and_10_delegate_to_router():
    print("Running test_options_1_8_and_10_delegate_to_router...")
    for opt in ["1", "2", "3", "4", "5", "6", "7", "8", "10"]:
        mock_router = MagicMock(spec=["configure_non_interactive"])
        _dispatch_menu_option(opt, mock_router)
        mock_router.configure_non_interactive.assert_called_once_with(opt)

def test_verify_routing_cooldowns_passes():
    print("Running verify_routing_cooldowns.py...")
    res = subprocess.run([sys.executable, "verify_routing_cooldowns.py"], capture_output=True, text=True)
    print("verify_routing_cooldowns.py stdout:", res.stdout)
    print("verify_routing_cooldowns.py stderr:", res.stderr)
    assert res.returncode == 0, f"verify_routing_cooldowns.py failed with exit code {res.returncode}"

if __name__ == "__main__":
    test_all_ten_options_defined()
    test_validate_menu_option_accepts_valid()
    test_validate_menu_option_rejects_invalid()
    test_dispatch_menu_option_exists_and_callable()
    test_option_9_reroute_on_error()
    test_option_9_success_path()
    test_options_1_8_and_10_delegate_to_router()
    test_verify_routing_cooldowns_passes()
    print("All DP-032a verification tests passed.")
    sys.exit(0)
