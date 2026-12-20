"""Check prospective measurement records. Scientific review remains a human task."""

import json
import re
from pathlib import Path

from check_panel import check_panel

FIELDS = (
    "observations",
    "categories",
    "alternatives",
    "apparatus",
    "robustness",
    "limits",
    "revision",
)


def validate(record):
    if not isinstance(record, dict):
        raise TypeError("Expected a measurement object")
    for field in FIELDS:
        value = record.get(field)
        if (
            not isinstance(value, str)
            or len(value.split()) < 3
            or re.search(r"\b(?:TODO|TBD|FIXME)\b", value, re.IGNORECASE)
        ):
            raise ValueError(f"Missing or incomplete measurement field {field}")


def audit(root):
    for folder in sorted(root.iterdir()):
        m = re.fullmatch(r"AG-(\d+)", folder.name)
        if folder.is_dir() and m and int(m[1]) >= 10:
            path = folder / "measurement.json"
            try:
                validate(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"{path} failed measurement review checks: {exc}"
                ) from exc
            print(folder.name, "measurement fields present")
            if int(m[1]) >= 14:
                try:
                    check_panel(folder)
                except (OSError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{folder.name} panel check failed: {exc}"
                    ) from exc


if __name__ == "__main__":
    audit(Path(__file__).resolve().parent)
