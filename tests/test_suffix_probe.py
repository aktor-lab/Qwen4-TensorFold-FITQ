"""Check the replay prompts and response parsing without loading a model."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import suffix_probe as probe


class SuffixProbeTest(unittest.TestCase):
    def test_exact_run_and_request(self):
        for text, count in [(probe.SOURCE.replace("\n", "\r\n"), 162), ("unrelated", 0), ("", None)]:
            reply = {
                "choices": [{"message": {"content": text}, "finish_reason": "length"}],
                "usage": {"completion_tokens": 1600},
                "tensorfold": {"token_sha256": "hash", "tokens_per_second": 10.0},
                "speculative": {"tokens_per_round": 3.0, "acceptance_rate": 0.6},
            }
            with self.subTest(count=count), patch.object(probe, "get_json", return_value=reply) as get:
                if count is None:
                    with self.assertRaises(ValueError):
                        probe.probe("base", "model", *probe.CASES[1])
                    continue
                row = probe.probe("base", "model", *probe.CASES[1])
                self.assertEqual(row["longest_exact_run_lines"], count)
                url, body = get.call_args.args
                self.assertEqual(url, "base/chat/completions")
                self.assertEqual(body["temperature"], 0)
                self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
                self.assertEqual(body["max_tokens"], 1600)
                self.assertIn(probe.SOURCE, body["messages"][0]["content"])
                self.assertNotIn(probe.SOURCE, probe.CASES[0][1])


if __name__ == "__main__":
    unittest.main()
