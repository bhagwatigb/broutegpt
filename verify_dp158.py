import subprocess
import sys
import unittest


class TestWave2FullRegressionGate(unittest.TestCase):
    def test_all_wave2_and_baseline_scripts_exit_zero(self):
        scripts = [
            "verify_dp1.py",
            "verify_dp148.py",
            "verify_dp149.py",
            "verify_dp150.py",
            "verify_dp151.py",
            "verify_dp152.py",
            "verify_dp153.py",
            "verify_dp154.py",
            "verify_dp155.py",
            "verify_dp156.py",
            "verify_dp157.py",
            "verify_routing_cooldowns.py",
        ]
        for script in scripts:
            res = subprocess.run([sys.executable, script], capture_output=True, text=True)
            self.assertEqual(
                res.returncode,
                0,
                f"{script} failed (exit={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )


if __name__ == "__main__":
    unittest.main()

