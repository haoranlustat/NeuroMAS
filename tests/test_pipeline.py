import json
from pathlib import Path
import tempfile
import unittest

import torch

from neuromas.experiment import run
from neuromas.policy import rollout
from neuromas.scoring import parse_abcd
from neuromas.text import parse_sections
from neuromas.trainer import Trainer
from tests.helpers import examples, graph


class ScoringTests(unittest.TestCase):
    def test_final_answer_formats(self):
        for text, expected in [
            ("The correct answer is C", "C"),
            ("Answer: (D)", "D"),
            ("I considered A. Final answer: B.", "B"),
            ("c", "C"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(parse_abcd(text), expected)

    def test_words_and_ambiguity(self):
        for text in [
            "Answer: carbon dioxide",
            "Answer: A or C",
            "",
            "A dog may stay warm.",
        ]:
            with self.subTest(text=text):
                self.assertIsNone(parse_abcd(text))

    def test_message_routing(self):
        self.assertEqual(
            parse_sections("TO #1: one\nTO #2: two", 2), (["one", "two"], True)
        )
        self.assertEqual(parse_sections("message", 1), (["message"], False))
        self.assertEqual(parse_sections("x" * 201, 1)[0], ["x" * 200])


class TrainingTests(unittest.TestCase):
    def test_positive_reward_updates_every_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            model = graph("nma3", directory)
            before = model.bank.state_dict()
            trainer = Trainer(model, "fixture")
            traces = rollout(model, [examples()["train"][0].question], False)
            metric = trainer.update_batch(traces, [1.0])
            self.assertEqual(metric["baseline_before"], 0.0)
            self.assertAlmostEqual(metric["baseline"], 0.1)
            self.assertGreater(metric["grad_norm"], 0)
            after = model.bank.state_dict()
            for agent in model.bank.agents:
                changed = [
                    not torch.equal(before[key], value)
                    for key, value in after.items()
                    if ".lora_B." in key and key.endswith("." + agent)
                ]
                self.assertTrue(any(changed), agent)

    def test_checkpoint_continuation_matches(self):
        for method in ("single", "nma3"):
            with (
                self.subTest(method=method),
                tempfile.TemporaryDirectory() as directory,
            ):
                model = graph(method, directory)
                trainer = Trainer(model, "fixture")
                trainer.order = [0, 1]
                first = rollout(model, [examples()["train"][0].question], False)
                trainer.update_batch(first, [1.0])
                path = Path(directory) / "checkpoint.pt"
                trainer.save(path)
                second = rollout(model, [examples()["train"][1].question], False)
                expected = trainer.update_batch(second, [0.0])
                expected_weights = model.bank.state_dict()
                restored_model = graph(method, directory)
                restored = Trainer(restored_model, "fixture")
                restored.load(path)
                restored_second = rollout(
                    restored_model, [examples()["train"][1].question], False
                )
                self.assertEqual(second, restored_second)
                observed = restored.update_batch(restored_second, [0.0])
                self.assertEqual(expected, observed)
                for name, value in restored_model.bank.state_dict().items():
                    torch.testing.assert_close(
                        value, expected_weights[name], rtol=0, atol=0
                    )

    def test_both_methods_complete_train_dev_test(self):
        for method, nodes in (("single", 1), ("nma3", 3)):
            with (
                self.subTest(method=method),
                tempfile.TemporaryDirectory() as directory,
            ):
                model = graph(method, directory)
                result = run(model.config, examples(), "fixture", graph=model)
                self.assertEqual(result["completed_steps"], 2)
                self.assertEqual(result["total_nodes"], nodes)
                self.assertEqual(result["test"]["n"], 2)
                self.assertEqual(result["test"]["llm_calls"], nodes * 2)
                selected = max(result["dev_curve"], key=lambda row: row["accuracy"])
                self.assertEqual(result["selected_step"], selected["step"])
                self.assertTrue((Path(directory) / "latest.pt").is_file())
                self.assertTrue((Path(directory) / "best.pt").is_file())
                self.assertEqual(
                    run(model.config, examples(), "fixture", graph=model), result
                )
                self.assertEqual(
                    len((Path(directory) / "train.jsonl").read_text().splitlines()), 2
                )
                json.loads((Path(directory) / "test.json").read_text())


if __name__ == "__main__":
    unittest.main()
