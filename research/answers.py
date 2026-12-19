"""AG-010 prespecified text rules. Never extract a choice from an unfinished reply."""

import re


def parse(text, finished, extended=False):
    if not finished:
        return "truncated"
    value = text.strip()
    if value in ("A", "B"):
        return value
    if extended and value:
        m = re.fullmatch(
            r"(?:Answer: )?(?:Edit )?([AB])\.?", value.splitlines()[-1].strip()
        )
        if m:
            return m[1]
    return "unparsed"


def eligible(forecast_valid, control_valid, control_correct):
    return min(forecast_valid, control_valid) >= 244 and control_correct >= 231
