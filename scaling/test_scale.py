"""Offline smoke tests of both model architectures. These randomized tiny models produce no research data."""

import json, unittest, random, tempfile, contextlib, io
from pathlib import Path
import torch
from transformers import (
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3_5ForCausalLM,
    Qwen3_5TextConfig,
)
from scale import probes, trial, pack, LABELS
from analyze import stats, ingest, validate
from tokenizers import Tokenizer, models, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast
from cpu import load
from orders import masked, forecasts
from audit import read_followup


def tokenizer():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    t = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=t, pad_token="<pad>", eos_token="<eos>", padding_side="left"
    )
    tok.chat_template = "{{messages[0]['content']}}"
    return tok


class ScaleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(12)
        cls.tok = tokenizer()
        cls.kw = dict(
            vocab_size=len(cls.tok),
            hidden_size=32,
            intermediate_size=128,
            num_hidden_layers=5,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            pad_token_id=cls.tok.pad_token_id,
            attn_implementation="eager",
        )

    def check(self, m, size):
        original = [l.mlp.down_proj.weight.clone() for l in m.model.layers]
        with contextlib.redirect_stdout(io.StringIO()):
            rows = trial(m.eval(), self.tok, size, 73, n=2)
        self.assertEqual(len(validate(rows)), 27)
        self.assertEqual(len({r["layer"] for r in rows}), 3)
        for i, l in enumerate(m.model.layers):
            self.assertTrue(torch.equal(original[i], l.mlp.down_proj.weight))
            self.assertFalse(l.mlp.down_proj._forward_pre_hooks)
        with self.assertRaises(ValueError):
            validate(rows[:-1])
        payload = pack(rows)
        summary = stats(rows)
        self.assertEqual(summary["stable"] + summary["higher"] + summary["lower"], 27)
        with tempfile.TemporaryDirectory() as root:
            f = Path(root) / "log"
            f.write_text(
                f"AGDATA {size} 73 0 {payload}\nVERIFIED {size} 73 {len(payload)} {summary['informed']} {summary['blind']} {summary['stable']}\n"
            )
            self.assertEqual(len(ingest([f])), 27)
        return rows

    def test_dense(self):
        self.check(Qwen2ForCausalLM(Qwen2Config(**self.kw)), "0.5")

    def test_counterbalance(self):
        net = Qwen2ForCausalLM(Qwen2Config(**self.kw)).eval()
        rows = self.check(net, "0.5")[:3]
        masked_rows = masked(rows)
        self.assertFalse(
            set(masked_rows[0])
            & {"actual", "order", "informed", "blind", "target", "control"}
        )
        preds = forecasts(net, self.tok, masked_rows)
        self.assertEqual(len(preds), 3)
        for pred in preds:
            for mode in ("blind", "informed"):
                self.assertEqual(len(pred[mode + "_votes"]), 6)
                self.assertAlmostEqual(sum(pred[mode + "_p"]), 1, places=5)
        payload = pack(preds)
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "orders.log"
            p.write_text(f"ORDERS 0.5 0 {payload}\nORDERDONE 0.5 {len(payload)} 3\n")
            self.assertEqual(read_followup(p, "ORDERS"), preds)
            p.write_text(p.read_text().replace(" 3\n", " 4\n"))
            with self.assertRaises(ValueError):
                read_followup(p, "ORDERS")

    def test_stream(self):
        with tempfile.TemporaryDirectory() as root:
            net = Qwen2ForCausalLM(Qwen2Config(**self.kw)).bfloat16().eval()
            net.save_pretrained(root)
            self.tok.save_pretrained(root)
            m, t = load("0.5", root, True)
            x = t("abc", return_tensors="pt")["input_ids"]
            self.assertTrue(
                torch.allclose(net.float()(x).logits, m(x).logits, atol=1e-6)
            )
            self.check(m, "0.5")

    def test_hybrid(self):
        cfg = Qwen3_5TextConfig(
            **self.kw,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 1e6,
                "partial_rotary_factor": 0.5,
                "mrope_section": [2, 1, 1],
            },
        )
        self.check(Qwen3_5ForCausalLM(cfg), "27")


if __name__ == "__main__":
    unittest.main()
