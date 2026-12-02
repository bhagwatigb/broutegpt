import os
import tempfile
from pathlib import Path
from broutegpt_core.exporters import _validate_out_dir_path, _atomic_write_file

def test_exporters():
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = Path(tmp_dir)
        
        # Test valid path confinement
        valid_path = out_dir / "test.txt"
        resolved = _validate_out_dir_path(out_dir, valid_path)
        assert resolved == valid_path.resolve()
        
        # Test path traversal attack blocked
        traversal_path = out_dir / "../outside.txt"
        try:
            _validate_out_dir_path(out_dir, traversal_path)
            raise AssertionError("Expected ValueError on path traversal")
        except ValueError as e:
            assert "Security error" in str(e)
            print(f"Path traversal successfully blocked: {e}")
            
        # Test atomic write and receipt
        receipt = _atomic_write_file(valid_path, "Hello atomic export!", out_dir)
        assert receipt["path"] == str(valid_path.resolve())
        assert receipt["format"] == "txt"
        assert receipt["bytes_written"] == len("Hello atomic export!".encode("utf-8"))
        assert len(receipt["sha256"]) == 64
        assert valid_path.read_text(encoding="utf-8") == "Hello atomic export!"
        print(f"Atomic write receipt test passed: {receipt}")

if __name__ == "__main__":
    test_exporters()
    print("verify_dp145.py PASSED successfully.")
