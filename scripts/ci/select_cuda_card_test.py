"""Offline checks of select_cuda_card.py: no nvidia-smi, no GPU, no sleeping."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import select_cuda_card as selector  # noqa: E402


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def reader_of(*polls):
    """A reader returning each poll's cards in turn (the last one repeats)."""
    polls = list(polls)

    def read():
        return [dict(index=i, uuid=f"GPU-{i}", free_mib=free) for i, free in enumerate(polls.pop(0) if len(polls) > 1 else polls[0])]
    return read


class SelectTests(unittest.TestCase):
    def test_the_fitting_card_with_the_most_free_memory_wins_at_once(self):
        clock = Clock()
        card, record = selector.select(40000, 1024, 600, reader=reader_of([60000, 90000]),
                                       clock=clock, pause=clock.sleep, log=io.StringIO())
        self.assertEqual((card["index"], record["polls"], record["wait_seconds"]), (1, 1, 0.0))

    def test_a_short_card_is_skipped_when_the_other_fits(self):
        clock = Clock()
        card, record = selector.select(40000, 1024, 600, reader=reader_of([90000, 30000]),
                                       clock=clock, pause=clock.sleep, log=io.StringIO())
        self.assertEqual(card["index"], 0)
        self.assertIn("refusal", record["cards"][1])

    def test_a_tie_goes_to_the_lower_index(self):
        clock = Clock()
        card, _ = selector.select(1000, 0, 600, reader=reader_of([5000, 5000]),
                                  clock=clock, pause=clock.sleep, log=io.StringIO())
        self.assertEqual(card["index"], 0)

    def test_it_waits_for_either_card_until_one_fits(self):
        clock, log = Clock(), io.StringIO()
        card, record = selector.select(40000, 1024, 600, reader=reader_of([10000, 20000], [10000, 20000], [10000, 50000]),
                                       clock=clock, pause=clock.sleep, log=log)
        self.assertEqual((card["index"], record["polls"]), (1, 3))
        self.assertEqual(record["wait_seconds"], 2 * selector.POLL_SECONDS)
        # One notice for a repeated kind of refusal within a minute.
        self.assertEqual(log.getvalue().count("waiting"), 1)

    def test_it_gives_up_at_the_deadline(self):
        clock = Clock()
        card, record = selector.select(40000, 1024, 60, reader=reader_of([10000, 20000]),
                                       clock=clock, pause=clock.sleep, log=io.StringIO())
        self.assertIsNone(card)
        self.assertGreaterEqual(clock.now, 60)
        self.assertEqual(record["required_free_mib"], 41024)

    def test_a_failed_read_is_a_refusal_not_a_crash(self):
        clock = Clock()

        def broken():
            raise OSError("nvidia-smi not found")
        card, record = selector.select(1, 0, 30, reader=broken, clock=clock, pause=clock.sleep, log=io.StringIO())
        self.assertIsNone(card)
        self.assertIn("nvidia-smi failed", record["error"])

    def test_read_cards_parses_the_query(self):
        result = mock.Mock(stdout="0, GPU-aaa, 1200\n1, GPU-bbb, 97000\n")
        cards = selector.read_cards(run=lambda *a, **k: result)
        self.assertEqual(cards, [{"index": 0, "uuid": "GPU-aaa", "free_mib": 1200},
                                 {"index": 1, "uuid": "GPU-bbb", "free_mib": 97000}])
        with self.assertRaises(RuntimeError):
            selector.read_cards(run=lambda *a, **k: mock.Mock(stdout="0, GPU-aaa, [N/A]\n"))


class MainTests(unittest.TestCase):
    def run_main(self, argv, cards=None, override=""):
        with tempfile.TemporaryDirectory() as temp:
            env_file, receipt = Path(temp, "env"), Path(temp, "selection.json")
            env_file.write_text("", encoding="utf-8")
            patches = [mock.patch.dict(os.environ, {"GITHUB_ENV": str(env_file), "CUDA_GPU_OVERRIDE": override})]
            if cards is not None:
                patches.append(mock.patch.object(selector, "read_cards", reader_of(cards)))
            for patch in patches:
                patch.start()
            try:
                with mock.patch("sys.stdout", io.StringIO()), mock.patch("sys.stderr", io.StringIO()):
                    code = selector.main(argv + ["--receipt", str(receipt)])
            finally:
                for patch in patches:
                    patch.stop()
            return code, env_file.read_text(encoding="utf-8"), json.loads(receipt.read_text(encoding="utf-8"))

    def test_auto_writes_the_chosen_card_and_the_remaining_budget(self):
        code, env, receipt = self.run_main(["--need-mib", "28000", "--budget-minutes", "150"], cards=[20000, 60000])
        self.assertEqual(code, 0)
        for key in ("CUDA_VISIBLE_DEVICES=1", "NVIDIA_VISIBLE_DEVICES=1", "SCENEWORKS_GPU_ID=1",
                    "SCENEWORKS_CUDA_REMAINING_BUDGET_MINUTES=150.0"):
            self.assertIn(key, env.splitlines())
        self.assertEqual((receipt["rule"], receipt["chosen_index"]), (selector.RULE, 1))

    def test_an_override_names_its_card_without_reading_any(self):
        with mock.patch.object(selector, "read_cards", side_effect=AssertionError("read")):
            code, env, receipt = self.run_main(["--need-mib", "28000", "--budget-minutes", "60", "--override", "0"])
        self.assertEqual(code, 0)
        self.assertIn("SCENEWORKS_GPU_ID=0", env.splitlines())
        self.assertEqual(receipt["rule"], "override")

    def test_the_workflow_input_reaches_the_override_through_the_environment(self):
        with mock.patch.object(selector, "read_cards", side_effect=AssertionError("read")):
            code, env, _ = self.run_main(["--need-mib", "28000", "--budget-minutes", "60"], override="1")
        self.assertEqual(code, 0)
        self.assertIn("CUDA_VISIBLE_DEVICES=1", env.splitlines())


if __name__ == "__main__":
    unittest.main()
