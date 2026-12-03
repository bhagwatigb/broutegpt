#!/usr/bin/env python3
"""run_baseline_tests.py

Executes all baseline tests and diagnostics required for DP 4:
  1. python3 verify_routing_cooldowns.py
  2. python3 -m unittest discover -s tests
  3. python3 verify_dp1.py
  4. python3 broutegpt.py --doctor --json
  5. python3 verify_dp2.py
  6. python3 verify_dp3.py

Saves results into baseline_test_results.json with cmd, exit_code, duration, stdout, stderr.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path


def run_cmd(cmd: list[str]) -> dict:
    start = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    duration = time.time() - start
    stdout = res.stdout
    stderr = res.stderr
    return {
        "cmd": cmd,
        "exit_code": res.returncode,
        "duration": duration,
        "stdout": stdout,
        "stderr": stderr,
        "stdout_tail": stdout[-1500:] if len(stdout) > 1500 else stdout,
        "stderr_tail": stderr[-800:] if len(stderr) > 800 else stderr,
    }


def main() -> int:
    commands = [
        ["python3", "verify_routing_cooldowns.py"],
        ["python3", "-m", "unittest", "discover", "-s", "tests"],
        ["python3", "verify_dp1.py"],
        ["python3", "broutegpt.py", "--doctor", "--json"],
        ["python3", "verify_dp2.py"],
        ["python3", "verify_dp3.py"],
    ]

    results = []
    for cmd in commands:
        print(f"Running: {' '.join(cmd)}")
        rec = run_cmd(cmd)
        results.append(rec)
        print(f"  -> exit code: {rec['exit_code']} (took {rec['duration']:.3f}s)")

    out_path = Path("baseline_test_results.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {len(results)} test records to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
