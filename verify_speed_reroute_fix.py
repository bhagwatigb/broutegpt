import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from broutegpt_agent.router_adapter import CloudFirstRouter
from broutegpt_agent.task_model_scorer import TaskModelScorer
from verify_routing_cooldowns import _make_seeded_router


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        base_router = _make_seeded_router(tmp_dir, local_models_enabled=False)
        base_router.models_by_option["3"] = [
            {
                "id": "openai/gpt-oss-120b",
                "provider": "groq",
                "input_limit": 131072,
                "output_limit": 8192,
                "vision": False,
                "chat": True,
                "est_tps": 320.0,
            }
        ]
        base_router.models_by_option["5"] = [
            {
                "id": "minimaxai/minimax-m3.1-flash",
                "provider": "nvidia",
                "input_limit": 1048576,
                "output_limit": 8192,
                "vision": False,
                "chat": True,
                "est_tps": 260.0,
            }
        ]

        scorer = TaskModelScorer(tmp_dir, reset=True)
        cr = CloudFirstRouter(router=base_router, task_scorer=scorer)

        # 1. Long 240k-token prompt must place 1M-context models ahead of 131k-context Groq
        huge_prompt = "x" * 960000  # ~240,000 tokens
        cands_long, _ = cr.get_cloud_candidates(prompt=huge_prompt, tier="speed")
        ids_long = [f"{m['provider']}:{m['id']}" for m in cands_long]
        assert ids_long[-1] == "groq:openai/gpt-oss-120b", f"Expected small-context groq last, got {ids_long}"

        # 2. Failed models get demoted (-1/-2) and winning model gets +1 so next step has 0 reroutes
        cr.record_step_failure("speed", "nvidia:minimaxai/minimax-m3.1-flash", error_category="ValueError")
        cr.record_step_failure("speed", "openrouter:particle-ai/particle-1:free", http_status="429")
        cr.record_step_progress("speed", "gemini:gemini-2.5-flash")

        cands_after, _ = cr.get_cloud_candidates(prompt="short prompt", tier="speed")
        winner_first = f"{cands_after[0]['provider']}:{cands_after[0]['id']}"
        assert winner_first == "gemini:gemini-2.5-flash", f"Expected gemini first after scoring, got {cands_after}"
        print(f"PASS: long_order={ids_long} | post_score_first={winner_first}")


if __name__ == "__main__":
    main()

