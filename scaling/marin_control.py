"""Emit a standalone Marin transfer runner from the frozen AG-011 source."""

import sys
from pathlib import Path

REV = "f19b346615212ff9a6d92c10861a9cdb100cbf97"


def build():
    source = Path(__file__).with_name("compare_stages.py").read_text()
    for old, new in [
        ("BATCH = 128", "BATCH = 64"),
        ("rev = MODELS[key]", f'rev = "{REV}"'),
        ('name = "Qwen/Qwen2.5-" + key', 'name = "marin-community/marin-32b-base"'),
        ("dtype=torch.float32", "dtype=torch.bfloat16"),
        (
            "    texts = list(prompts())",
            "    if tok.pad_token_id is None:\n        tok.pad_token = tok.eos_token\n    texts = list(prompts())",
        ),
        ("main(sys.argv[1])", 'main("Marin-32B")'),
    ]:
        if source.count(old) != 1:
            raise ValueError(old)
        source = source.replace(old, new)
    return source


if __name__ == "__main__":
    sys.stdout.write(build())
