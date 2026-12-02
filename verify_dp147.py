import unittest
from broutegpt_core.cli import main, run_chatbot_cli, run_doctor
from broutegpt_core.config import get_config_diagnostics, load_all_api_keys
from broutegpt_core.exporters import _validate_out_dir_path
from broutegpt_core.sources import resolve_safe_path, validate_source_url

class TestDP147(unittest.TestCase):
    def test_cli_exports(self):
        self.assertTrue(callable(main))
        self.assertTrue(callable(run_chatbot_cli))
        self.assertTrue(callable(run_doctor))

    def test_config_exports(self):
        self.assertTrue(callable(get_config_diagnostics))
        self.assertTrue(callable(load_all_api_keys))

    def test_exporters_exports(self):
        self.assertTrue(callable(_validate_out_dir_path))

    def test_sources_exports(self):
        self.assertTrue(callable(resolve_safe_path))
        self.assertTrue(callable(validate_source_url))

if __name__ == '__main__':
    unittest.main()
