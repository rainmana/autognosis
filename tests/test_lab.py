"""Deterministic integration tests. No downloads and no user model needed."""

import asyncio
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from autognosis.lab import (
    branch_file,
    compare,
    effect,
    evaluate,
    experiment,
    probes,
)
from autognosis.model import Brain, fingerprint


class Trials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(91)
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        folder = cls.root / "tiny"
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        tokenizer = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, pad_token="<pad>", eos_token="<eos>"
        )
        tok.save_pretrained(folder)
        net = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=len(tok),
                hidden_size=16,
                intermediate_size=48,
                num_attention_heads=2,
                num_key_value_heads=1,
                num_hidden_layers=4,
                max_position_embeddings=1024,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        )
        net.save_pretrained(folder)
        cls.brain = Brain(folder, "cpu", batch=4)
        cls.original = [cls.brain.weight(i).clone() for i in range(4)]
        cls.edit = {"layer": 1, "columns": [0, 3, 5], "factor": 0.0}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tearDown(self):
        for i, w in enumerate(self.original):
            self.assertTrue(torch.equal(w, self.brain.weight(i)))
            self.assertFalse(self.brain.layers[i].mlp.down_proj._forward_pre_hooks)

    def test_nested_rollback_after_exception(self):
        w = self.brain.weight(1)
        with (
            self.assertRaisesRegex(RuntimeError, "test abort"),
            self.brain.branch([dict(self.edit, factor=0.5)]),
        ):
            self.assertTrue(torch.equal(w[:, 0], self.original[1][:, 0] / 2))
            with self.brain.branch([self.edit]):
                self.assertEqual(float(w[:, 0].norm()), 0.0)
            self.assertTrue(torch.equal(w[:, 0], self.original[1][:, 0] / 2))
            raise RuntimeError("test abort")

    def test_bad_recipes(self):
        for e in [
            {"layer": -1},
            {"factor": float("nan")},
            {"columns": [-1]},
            {"columns": [48]},
            {"columns": [1, 1]},
            {"columns": []},
        ]:
            with (
                self.assertRaises(ValueError),
                self.brain.branch([self.edit, {**self.edit, **e}]),
            ):
                self.fail("Invalid recipe applied")

    def test_jacobian(self):
        v = self.brain.inspect("123 = ", 2, "1")
        self.assertAlmostEqual(sum(a for _, a in v["attention"]), 1.0, places=5)
        self.assertGreater(sum(abs(c["gradient"]) for c in v["channels"]), 0)
        self.assertFalse(any(p.grad is not None for p in self.brain.net.parameters()))

    def test_sham(self):
        sham = dict(self.edit, factor=1.0)
        p = {"edit": sham, "random_edit": sham, "prediction": "stable"}
        r = evaluate(self.brain, p, probes("addition", 8, random.Random(3)), 0)
        self.assertTrue(r["hit"])
        self.assertEqual(r["result"]["ci"], [0.0, 0.0])

    def test_paired(self):
        self.assertEqual(
            [effect(d) for d in [-0.051, -0.05, 0.05, 0.051]],
            ["lower", "stable", "stable", "higher"],
        )
        for task in ["addition", "recall", "copy"]:
            items = probes(task, 1000, random.Random(0))
            self.assertEqual(len({p for p, _ in items}), 1000)
        with self.assertRaises(ValueError):
            compare(
                [{"prompt": "a", "answer": "1"}], [{"prompt": "b", "answer": "1"}], 1
            )

    def test_end_to_end_and_resume(self):
        key = self.brain.identity
        a = self.root / "example"
        r = experiment(self.brain, a, 2, 6, 42, 3, evolve=True)
        self.assertEqual(len(r["rounds"]), 2)
        self.assertIn("rounds", (a / "index.html").read_text())
        p = json.loads((a / "round-01.plan.json").read_text())
        self.assertNotIn("result", p)
        self.assertFalse(set(p["edit"]["columns"]) & set(p["random_edit"]["columns"]))
        self.assertFalse(
            {x[0] for x in p["discovery"]}
            & {x["base"]["prompt"] for x in r["rounds"][0]["pairs"]}
        )
        edits = branch_file(self.brain, a / "round-01.branch.json")
        second = experiment(
            self.brain,
            self.root / "second",
            1,
            4,
            12,
            4,
            prior=a / "notebook.json",
            edits=edits,
        )
        self.assertEqual(len(second["prior"]), 2)
        self.assertEqual(second["original_branch"], edits)
        self.assertEqual(fingerprint(self.root / "tiny"), key)

    def test_wander(self):
        with patch.object(
            self.brain, "write", return_value="How are two adjacent vowels represented?"
        ):
            r = experiment(
                self.brain, self.root / "wander", 1, 5, 12, 3, forced="wander"
            )
            self.assertEqual(len(r["rounds"][0]["pairs"]), 5)
        with self.assertRaises(ValueError):
            experiment(
                self.brain,
                self.root / "invalid",
                1,
                6,
                0,
                2,
                forced="wander",
                evolve=True,
            )

    def test_inspection_exception_removes_hook(self):
        with self.assertRaises(ValueError):
            self.brain.inspect("", 1, "1")

    def test_mismatched_checkpoint(self):
        fake = self.root / "bad.json"
        fake.write_text('{"checkpoint":"different","edits":[]}')
        with self.assertRaises(ValueError):
            branch_file(self.brain, fake)

    def test_adoption_requires_confirmation_and_collateral(self):
        # Inject controlled scores to exercise both decision paths independently
        # of whether the tiny random network happens to improve.
        for damage in [False, True]:
            directory = self.root / ("vetoed" if damage else "accepted")
            initial = self.brain.score

            def fake(plan_brain, plan, items, seed):
                result = {"ci": [0.2, 0.5], "delta": 0.3, "observed": "higher"}
                return {
                    "plan": plan,
                    "result": result,
                    "control": {"delta": 0.0},
                    "hit": False,
                }

            calls = []

            def scores(items, initial=initial, calls=calls, damage=damage):
                out = initial(items)
                for i, x in enumerate(out):
                    x["logp"] = (
                        -2.0 if not calls else (-3.0 if damage and i >= 5 else -1.0)
                    )
                    x["correct"] = True
                calls.append(True)
                return out

            with (
                patch("autognosis.lab.evaluate", side_effect=fake),
                patch.object(self.brain, "score", side_effect=scores),
            ):
                r = experiment(self.brain, directory, 1, 5, 13, 3, evolve=True)
            self.assertEqual(r["rounds"][0]["adopted"], not damage)
            self.assertEqual(
                len(branch_file(self.brain, directory / "active.branch.json")),
                int(not damage),
            )

    def test_mcp(self):
        try:
            from autognosis.server import build
        except ModuleNotFoundError as e:
            if e.name == "mcp":
                self.skipTest("Install the mcp extra to test tools")
            raise
        app = build(self.brain, 2)

        async def session():
            self.assertEqual(len(await app.list_tools()), 5)
            await app.call_tool(
                "test_edit", dict(prompts=["123"], targets=["4"], **self.edit)
            )
            await app.call_tool("describe_model", {})
            with self.assertRaisesRegex(Exception, "budget"):
                await app.call_tool("describe_model", {})

        asyncio.run(session())


if __name__ == "__main__":
    unittest.main()
