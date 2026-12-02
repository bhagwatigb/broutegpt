import os
import datetime
import tempfile
from pathlib import Path
from broutegpt_core.exporters import (
    _validate_out_dir_path,
    _atomic_write_file,
    _export_chatbot_output,
)

class MockRouter:
    pass

def test_exporters_behavior():
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = Path(tmp_dir)
        router = MockRouter()

        # 1. Test Path Confinement & Traversal Attacks
        valid_file = out_dir / "sub" / "test.txt"
        receipt = _atomic_write_file(valid_file, "Hello atomic export", out_dir)
        print(f"Atomic write and receipt verified: {receipt}")
        assert receipt["bytes_written"] == len("Hello atomic export".encode("utf-8"))
        assert receipt["format"] == "txt"
        assert len(receipt["sha256"]) == 64

        # Test traversal outside out_dir
        traversal_file = out_dir / ".." / "outside.txt"
        try:
            _validate_out_dir_path(out_dir, traversal_file)
            raise AssertionError("Expected ValueError on path traversal")
        except ValueError as e:
            print(f"Path traversal successfully blocked: {e}")

        # 2. Test Markdown Export
        md_response = "Here is markdown output\n# Title\nSome content."
        saved_md = _export_chatbot_output(md_response, "md", out_dir, router)
        assert len(saved_md) == 1
        md_path, md_engine = saved_md[0]
        assert md_path.exists()
        assert md_path.read_text(encoding="utf-8") == md_response
        print(f"Markdown export verified: {md_path} ({md_engine})")

        # 3. Test JSON Export
        json_response = "Here is JSON:\n```json\n{\"status\": \"success\", \"code\": 200}\n```"
        saved_json = _export_chatbot_output(json_response, "json", out_dir, router)
        assert len(saved_json) == 1
        json_path, json_format = saved_json[0]
        assert json_path.exists()
        assert "success" in json_path.read_text(encoding="utf-8")
        print(f"JSON export verified: {json_path} ({json_format})")

        # 4. Test CSV Export
        csv_response = "Here is CSV:\n```csv\nname,score\nAlice,95\nBob,88\n```"
        saved_csv = _export_chatbot_output(csv_response, "csv", out_dir, router)
        assert len(saved_csv) == 1
        csv_path, csv_format = saved_csv[0]
        assert csv_path.exists()
        assert "Alice,95" in csv_path.read_text(encoding="utf-8")
        print(f"CSV export verified: {csv_path} ({csv_format})")

        # 5. Test Code Export with filename annotation
        code_response = "Here is Python code:\n```python\n# filename: custom_script.py\ndef greet():\n    print('Hello World')\n```"
        saved_code = _export_chatbot_output(code_response, "code", out_dir, router)
        assert len(saved_code) == 1
        code_path, code_engine = saved_code[0]
        assert code_path.exists()
        assert code_path.name == "custom_script.py"
        assert "def greet():" in code_path.read_text(encoding="utf-8")
        print(f"Code export verified: {code_path} ({code_engine})")

if __name__ == "__main__":
    test_exporters_behavior()
    print("verify_dp146.py PASSED successfully.")
