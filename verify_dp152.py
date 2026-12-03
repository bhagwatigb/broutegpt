import tempfile
import unittest
from pathlib import Path
from broutegpt_agent.event_stream import EventStream


class TestEventStreamWave2(unittest.TestCase):
    def test_corrupt_line_resilience_query_and_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / ".broutegpt"
            state.mkdir(parents=True, exist_ok=True)
            (state / "events.jsonl").write_text("CORRUPT_JSON_LINE\n", encoding="utf-8")

            es = EventStream(tmp)
            es.append("goal", "test goal", dp_index=0)
            es.append("note", "dp note", dp_index=152)

            stats = es.get_stream_stats()
            self.assertEqual(stats["total_events"], 2)
            self.assertEqual(stats["corrupt_lines_skipped"], 1)

            notes = es.query_events(kind="note", dp_id=152)
            self.assertEqual(len(notes), 1)
            self.assertEqual(notes[0].content, "dp note")


if __name__ == "__main__":
    unittest.main()

