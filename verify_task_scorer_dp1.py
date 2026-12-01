import json
import subprocess
import sys
import tempfile
from pathlib import Path

from broutegpt_agent.task_model_scorer import TaskModelScorer


def main() -> int:
    print("Verifying DP 1: TaskModelScorer Isolation, Tier Separation & Persistence...")

    with tempfile.TemporaryDirectory() as tmp_root:
        root = Path(tmp_root)
        task_a = root / "task_alpha"
        task_b = root / "task_beta"
        task_a.mkdir()
        task_b.mkdir()

        catalog = {
            "deep": [
                ("nvidia", "nemotron-3-ultra"),
                ("moonlight", "moonlight-16b"),
                ("groq", "gpt-oss-20b"),
            ],
            "speed": [
                ("groq", "gpt-oss-20b"),
                ("gemini", "gemini-flash-lite-latest"),
            ],
        }

        scorer_a = TaskModelScorer(task_a, reset=True, models_by_tier=catalog)
        scorer_b = TaskModelScorer(task_b, reset=True, models_by_tier=catalog)

        # 1. Verify openly readable JSON file created in task_a/.broutegpt/
        assert scorer_a.store_path.is_file(), "task_model_scores.json missing"
        raw_data = json.loads(scorer_a.store_path.read_text(encoding="utf-8"))
        assert "scores" in raw_data and "models_snapshot" in raw_data
        print("  - Openly readable task_model_scores.json created: PASS")

        # 2. Award +1 to nemotron in task_a deep; verify task_b remains at 0 (no cross-task leak)
        s1 = scorer_a.record_step_progress("deep", "nvidia", "nemotron-3-ultra")
        assert s1 == 1
        assert scorer_b.get_score("deep", "nvidia", "nemotron-3-ultra") == 0, (
            "Cross-task score leak detected between task_a and task_b!"
        )
        print("  - Concurrent task directory isolation: PASS")

        # 3. Award +1 to gpt-oss-20b in speed; verify its deep score stays 0 (no cross-tier leak)
        sp1 = scorer_a.record_step_progress("speed", "groq", "gpt-oss-20b")
        assert sp1 == 1
        assert scorer_a.get_score("deep", "groq", "gpt-oss-20b") == 0, (
            "Cross-tier score leak detected from speed into deep!"
        )
        print("  - Separate speed vs deep ranking isolation: PASS")

        # 4. Award +1 to moonlight (1) and another +1 to nemotron (1+1=2) in deep; verify ordering
        scorer_a.record_step_progress("deep", "moonlight", "moonlight-16b")
        s2 = scorer_a.record_step_progress("deep", "nvidia", "nemotron-3-ultra")
        assert s2 == 2
        ranked_deep = scorer_a.rank_candidates("deep", catalog["deep"])
        assert ranked_deep[0] == ("nvidia", "nemotron-3-ultra"), f"Expected nemotron first, got {ranked_deep}"
        assert ranked_deep[1] == ("moonlight", "moonlight-16b"), f"Expected moonlight second, got {ranked_deep}"
        assert ranked_deep[2] == ("groq", "gpt-oss-20b"), f"Expected gpt-oss-20b third, got {ranked_deep}"
        print("  - Score-first candidate priority ordering (2 -> 1 -> 0): PASS")

        # 5. Simulate --resume (reset=False) preserves accumulated scores
        resumed_a = TaskModelScorer(task_a, reset=False, models_by_tier=catalog)
        assert resumed_a.get_score("deep", "nvidia", "nemotron-3-ultra") == 2
        assert resumed_a.get_score("speed", "groq", "gpt-oss-20b") == 1
        print("  - --resume score persistence: PASS")

        # 6. Simulate fresh --build (reset=True) refreshes scores to 0
        fresh_a = TaskModelScorer(task_a, reset=True, models_by_tier=catalog)
        assert fresh_a.get_score("deep", "nvidia", "nemotron-3-ultra") == 0
        assert fresh_a.get_score("speed", "groq", "gpt-oss-20b") == 0
        print("  - Fresh --build score reset to 0: PASS")

    # 7. Verify existing routing invariants remain intact
    cooldown_script = Path(__file__).resolve().parent / "verify_routing_cooldowns.py"
    if cooldown_script.is_file():
        res = subprocess.run([sys.executable, str(cooldown_script)], capture_output=True, text=True)
        assert res.returncode == 0, f"verify_routing_cooldowns.py failed:\n{res.stderr}"
        print("  - verify_routing_cooldowns.py exit 0: PASS")

    print("SUCCESS: DP 1 verified cleanly!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

