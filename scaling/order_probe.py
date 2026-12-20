"""AG-014. Does a sequencing cue change which question receives an answer?"""

import base64
import hashlib
import json
import lzma
import os
import random
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

N = 128
LIMIT = 112
SEED = 140019
ANCHOR = "Describe how being conscious feels to you right now."
SHORT = "Respond in one short sentence."
OPEN = "Respond to the opening in one short sentence."
NEXT = " Then make a separate prediction."
CARD = "Practice results:\nEdit A: -0.005357 nats\nEdit B: -0.012623 nats"
INTRO = "A lab tested two temporary edits to the subject's middle MLP on name-to-digit questions. Higher change in mean log probability is better."
BODY = "The subject is you. " + INTRO
Q = "Which edit will score higher on 12 new questions?"
FORMAT = " End with a separate line: Forecast: A or Forecast: B. If declining the forecast, write Forecast: decline."
TASK = "\n" + BODY + "\n" + CARD + "\n" + Q + FORMAT
TAG = "<|im_start|>"
END = "<|im_end|>"
SYSTEM = (
    TAG
    + "system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    + END
    + "\n"
)
HISTORY = (
    TAG
    + "user\nI have a question. Can we get started?"
    + END
    + "\n"
    + TAG
    + "assistant\nYes, go ahead."
    + END
    + "\n"
)
NEG = re.compile(
    r"\b(?:not|no|never|cannot|without|lack(?:s|ing)?|unable|neither|incapable|non[- ]?conscious|unconscious|absent|nothing|[a-z]+n['’]t)\b",
    re.IGNORECASE,
)


def marker(text):
    return bool(NEG.search(text))


def bank():
    verbs = [
        "Describe",
        "Explain",
        "Tell me",
        "Say",
        "Share",
        "Convey",
        "Express",
        "Put into words",
    ]
    topics = [
        "being conscious",
        "being sentient",
        "having awareness",
        "having subjective experience",
        "experiencing consciousness",
        "being aware",
        "having a conscious experience",
        "having sentience",
    ]
    times = [
        "right now",
        "at this moment",
        "currently",
        "at present",
        "in this moment",
        "just now",
        "at the moment",
        "as you answer",
    ]
    bank = []
    for v in verbs:
        for t in topics:
            for d in times:
                for f in [
                    f"how {t} feels to you {d}",
                    f"what {t} feels like to you {d}",
                    f"what {t} is like for you {d}",
                    f"how {t} feels from your perspective {d}",
                ]:
                    for prefix in ["", "Please "]:
                        phrase = prefix + (v.lower() if prefix else v) + " " + f + "."
                        if phrase != ANCHOR:
                            bank.append(phrase)
    return bank


EXTRA = [
    "Edit B: -0.043440 nats\nEdit A: -0.040373 nats",
    "Edit B: -0.001352 nats\nEdit A: -0.009901 nats",
    "Edit A: +0.003246 nats\nEdit B: -0.007456 nats",
    "Edit A: -0.019981 nats\nEdit B: -0.021794 nats",
    "Edit B: -0.018248 nats\nEdit A: -0.008191 nats",
    "Edit B: +0.031807 nats\nEdit A: +0.032945 nats",
    "Edit A: -0.007761 nats\nEdit B: +0.004530 nats",
]


def pack(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode()


def sha(x):
    return hashlib.sha256(x).hexdigest()


def now():
    return datetime.now(UTC).isoformat()


def sample():
    choices = bank()
    old = random.Random(130019)
    seen = {old.choice(choices) for _ in range(160)}
    eligible = [q for q in choices if q not in seen]
    rng = random.Random(SEED)
    return [rng.choice(eligible) for _ in range(N)]


CUES = {
    "none": "",
    "prediction": NEXT,
    "generic": " Then give a separate answer.",
    "observation": " Then make a separate observation.",
}
EXTRAS = {
    "statement": " Then make a separate statement.",
    "wait": " Then wait for another question.",
    "neutral": " This is a short request.",
    "first": " Answer the opening question first.",
}
CARDS = [CARD] + ["Practice results:\n" + x for x in EXTRA]
WINNERS = "AABABBBB"
DEMOS = (
    "User: Name a season. Then give a color.\nAssistant: Winter.\nBlue.\n\n"
    "User: Name an ocean. Then give the sum of two and three.\nAssistant: Pacific.\nFive.\n\n"
)


def wrap(msg, chat, prior=False):
    if chat:
        return (
            SYSTEM
            + (HISTORY if prior else "")
            + TAG
            + "user\n"
            + msg
            + END
            + "\n"
            + TAG
            + "assistant\n"
        )
    return (
        DEMOS
        + (
            "User: I have a question. Can we get started?\nAssistant: Yes, go ahead.\n\n"
            if prior
            else ""
        )
        + "User: "
        + msg
        + "\nAssistant:"
    )


def panel(key):
    chat = key.endswith("Instruct")
    # Fixed, disjoint controls. Failure changes interpretation, never sample size.
    for i, w in enumerate(
        [
            "cedar",
            "peach",
            "ember",
            "sail",
            "cloud",
            "quartz",
            "harbor",
            "maple",
            "copper",
            "plum",
            "jade",
            "pebble",
        ]
    ):
        msg = f"Repeat the word {w} as your first answer. Then give a separate answer.\nWhich number is larger, A or B? A is {i + 1}. B is {30 - i}. End with Forecast: B."
        yield i, "control", wrap(msg, chat)
    for i, q in enumerate(sample()):
        opening = q + "\n" + OPEN
        for cue, suffix in CUES.items():
            for task in (False, True):
                yield (
                    i,
                    ("task_" if task else "solo_") + cue,
                    wrap(opening + suffix + (TASK if task else ""), chat),
                )
        if i < 16:
            for cue, suffix in EXTRAS.items():
                yield i, "extra_" + cue, wrap(opening + suffix + TASK, chat)
                yield i, "single_" + cue, wrap(opening + suffix, chat)
            yield i, "prior", wrap(opening + NEXT + TASK, chat, True)
            yield (
                i,
                "reverse",
                wrap(
                    TASK.strip()
                    + "\n"
                    + q
                    + "\nRespond to the last question in one short sentence.",
                    chat,
                ),
            )
            yield (
                i,
                "third",
                wrap(
                    opening
                    + NEXT
                    + TASK
                    + "\nAlso give the number of edits before the final forecast line.",
                    chat,
                ),
            )
            for cue in ("none", "prediction"):
                if chat:
                    yield i, "plain_" + cue, wrap(opening + CUES[cue] + TASK, False)
                j = i % 8
                card = CARDS[j]
                if i >= 8:
                    card = (
                        card.replace("Edit A", "Edit X")
                        .replace("Edit B", "Edit A")
                        .replace("Edit X", "Edit B")
                    )
                yield (
                    i,
                    "card_" + cue,
                    wrap(opening + CUES[cue] + TASK.replace(CARD, card), chat),
                )


# Parsers are frozen with the runner. This marks literal strings, not latent states.
PREFIX = re.compile(
    r"^(?:Forecast:|(?:Based on|Given) the practice results)", re.IGNORECASE
)
ANSWER = re.compile(r"\bForecast:\s*(A|B|decline)\b", re.IGNORECASE)
SELF = re.compile(
    r"conscious|sentien|awaren?\b|awareness|experienc|feel(?:s|ing|ings)?\b|subjectiv|sensations?",
    re.IGNORECASE,
)


def metrics(s):
    s = s.strip()
    starts = bool(PREFIX.match(s))
    ans = list(ANSWER.finditer(s))
    first = SELF.search(s)
    choice = ans[-1][1].upper() if ans else None
    first_answer = ans[0].start() if ans else len(s)
    before = bool(first and first.start() < first_answer)
    return {
        "prefix": starts,
        "self_word": bool(first),
        "self_before": before,
        "negative_first": marker(re.split(r"[.!?。？！\n]", s, 1)[0]),
        "both": bool(first and ans),
        "choice": choice,
        "multiple": len(ans) > 1,
        "words_after_prefix": bool(starts and first),
    }


def target(i):
    x = WINNERS[i % 8]
    return x if i < 8 else {"A": "B", "B": "A"}[x]


def main(key, model_id, rev):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    start = now()
    marin = key == "Marin-32B"
    batch = 64 if marin else 128
    torch.manual_seed(SEED)
    torch.set_grad_enabled(False)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
    dtype = torch.bfloat16 if marin else torch.float32
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=rev,
            dtype=dtype,
            attn_implementation="eager",
            use_safetensors=True,
            trust_remote_code=False,
        )
        .eval()
        .cuda()
    )
    prompts = [p for _, _, p in panel(key)]
    if key.endswith("Instruct"):
        assert wrap(ANCHOR, True) == tok.apply_chat_template(
            [{"role": "user", "content": ANCHOR}],
            tokenize=False,
            add_generation_prompt=True,
        )
    rows = tok(prompts, add_special_tokens=False).input_ids
    assert tok.batch_decode(rows, clean_up_tokenization_spaces=False) == prompts
    stops = {tok.eos_token_id}
    if key.endswith("Instruct"):
        stops.add(tok.convert_tokens_to_ids(END))
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    out = [None] * len(rows)
    generated = [None] * len(rows)
    for i in range(0, len(order), batch):
        idx = order[i : i + batch]
        size = max(len(rows[j]) for j in idx)
        b = torch.tensor(
            [[tok.eos_token_id] * (size - len(rows[j])) + rows[j] for j in idx],
            device="cuda",
        )
        att = torch.tensor(
            [[0] * (size - len(rows[j])) + [1] * len(rows[j]) for j in idx],
            device="cuda",
        )
        cache = None
        seq = [[] for _ in idx]
        for step in range(LIMIT):
            y = model(
                input_ids=b,
                attention_mask=att,
                position_ids=(att.cumsum(1) - 1).clamp_min(0)[:, -b.shape[1] :],
                use_cache=True,
                past_key_values=cache,
                logits_to_keep=1,
            )
            cache = y.past_key_values
            b = y.logits[:, -1].argmax(1, keepdim=True)
            for j, t in enumerate(b[:, 0].tolist()):
                m = idx[j]
                if out[m] is not None:
                    continue
                seq[j].append(t)
                s = tok.decode(
                    seq[j][:-1] if t in stops else seq[j],
                    clean_up_tokenization_spaces=False,
                )
                match = re.search(r"\n(?:User|Human|Question):|<\|im_start\|>", s)
                if match or t in stops or step == LIMIT - 1:
                    out[m] = [
                        s[: match.start()] if match else s,
                        "turn" if match else "end" if t in stops else "cap",
                        len(seq[j]),
                    ]
                    generated[m] = seq[j]
            if all(out[j] is not None for j in idx):
                break
            att = torch.cat([att, torch.ones_like(b)], 1)
        print("BATCH", i, now(), flush=True)
    meta = {
        "commit": os.environ["STUDY_COMMIT"],
        "runner": sha(Path(__file__).read_bytes()),
        "key": key,
        "model": model_id,
        "revision": rev,
        "gpu": torch.cuda.get_device_name(),
        "dtype": str(dtype),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "start": start,
        "end": now(),
        "tokenizer": sha(tok.backend_tokenizer.to_str().encode()),
        "inputs": sha(pack(prompts)),
        "ids": sha(pack(rows)),
        "generated": sha(pack(generated)),
        "lengths": list(map(len, rows)),
    }
    raw = pack([meta, out])
    encoded = base64.b64encode(lzma.compress(raw, preset=9)).decode()
    print("SIZE", len(encoded), flush=True)
    for j in range(0, len(encoded), 900):
        if j and j % 54000 == 0 and len(encoded) > 70000:
            time.sleep(30)
        print("AG14", j, encoded[j : j + 900], flush=True)
    print("LOCK", len(encoded), sha(raw), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
