import subprocess
import sys
from unittest.mock import MagicMock
from broutegpt_core.cli import _dispatch_menu_option, MENU_OPTION_DESCRIPTIONS

def test_menu_options_6_to_10_dispatch():
    """Tests deterministic dispatch for options 6, 7, 8, 9, and 10."""
    # Test options 6, 7, 8, 10 (should delegate to configure_non_interactive)
    for opt in ['6', '7', '8', '10']:
        mock_router = MagicMock()
        _dispatch_menu_option(opt, mock_router)
        mock_router.configure_non_interactive.assert_called_once_with(opt)
        mock_router.select_provider_interactive.assert_not_called()

    # Test option 9 success path (_prompt_custom_model returns True)
    mock_router = MagicMock()
    mock_router._prompt_custom_model.return_value = True
    _dispatch_menu_option('9', mock_router)
    mock_router._prompt_custom_model.assert_called_once()
    mock_router.configure_non_interactive.assert_called_once_with('9')
    mock_router.select_provider_interactive.assert_not_called()

    # Test option 9 failure path (_prompt_custom_model returns False)
    mock_router = MagicMock()
    mock_router._prompt_custom_model.return_value = False
    _dispatch_menu_option('9', mock_router)
    mock_router._prompt_custom_model.assert_called_once()
    mock_router.configure_non_interactive.assert_not_called()
    mock_router.select_provider_interactive.assert_called_once()

    # Test option 9 exception path (_prompt_custom_model raises exception)
    mock_router = MagicMock()
    mock_router._prompt_custom_model.side_effect = Exception("Custom model error")
    _dispatch_menu_option('9', mock_router)
    mock_router._prompt_custom_model.assert_called_once()
    mock_router.configure_non_interactive.assert_not_called()
    mock_router.select_provider_interactive.assert_called_once()

    print("Menu options 6-10 dispatch tests passed successfully.")

def test_verify_routing_cooldowns_passes():
    res = subprocess.run([sys.executable, "verify_routing_cooldowns.py"], capture_output=True, text=True)
    print("verify_routing_cooldowns.py stdout:", res.stdout)
    print("verify_routing_cooldowns.py stderr:", res.stderr)
    assert res.returncode == 0, f"verify_routing_cooldowns.py failed with exit code {res.returncode}"
    print("verify_routing_cooldowns.py passed.")

if __name__ == "__main__":
    test_menu_options_6_to_10_dispatch()
    test_verify_routing_cooldowns_passes()
    print("All DP-032b verification tests passed.")
    sys.exit(0)
