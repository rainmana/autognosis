"""Offline coverage check for AUTOGNOSIS studies starting with AG-014."""

import hashlib
import json
import lzma
import re
from pathlib import Path

MARIN = "marin-community/marin-32b-base"
DEFAULT = Path(__file__).with_name("panel.json")


def load_models(path=DEFAULT):
    """Return the model IDs and revisions for the launcher, or {} for reanalysis."""
    plan = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict):
        raise TypeError("Expected a panel object")
    if plan.get("kind") == "analysis-only":
        source = plan.get("source")
        if plan.get("models") or not isinstance(source, str) or not source.strip():
            raise ValueError("Offline reanalysis requires a source and no new models")
        return {}
    models = plan.get("models")
    if (
        plan.get("kind") != "inference"
        or not isinstance(models, dict)
        or MARIN not in models
    ):
        raise ValueError(f"Missing {MARIN} from inference panel")
    for name, revision in models.items():
        if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError(f"Expected a pinned revision for {name}")
    return models


def check_panel(folder):
    path = folder / "panel.json"
    models = load_models(path)
    archive = folder / "Marin-32B.xz"
    failure = folder / "marin-failure.json"
    sums = folder / "SHA256SUMS"
    if not models:
        if archive.exists() or failure.exists():
            raise ValueError("New Marin runs require an inference panel")
        return
    evidence = [path]
    if archive.exists():
        with lzma.open(archive, "rt", encoding="utf-8") as f:
            data = json.load(f)
        # AG-011 uses one object. AG-012 uses a metadata header followed by data.
        if isinstance(data, list) and len(data) >= 2:
            meta = data[0]
            payload = any(data[1:])
        else:
            meta = data
            payload = isinstance(data, dict) and data.get("results")
        if not payload or not isinstance(meta, dict):
            raise ValueError("Missing Marin outputs or metadata")
        if (
            meta.get("model", meta.get("name")) != MARIN
            or meta.get("revision") != models[MARIN]
        ):
            raise ValueError("Marin archive disagrees with frozen panel")
        evidence.append(archive)
    if failure.exists():
        record = json.loads(failure.read_text(encoding="utf-8"))
        if (
            not isinstance(record, dict)
            or record.get("model") != MARIN
            or record.get("revision") != models[MARIN]
            or not all(
                isinstance(record.get(k), str) and record[k].strip()
                for k in ("reason", "attempt")
            )
        ):
            raise ValueError("Missing Marin failure details")
        evidence.append(failure)
        print(
            folder.name,
            "Marin failed attempt recorded"
            if archive.exists()
            else "INCOMPLETE: Marin failed",
        )
    if len(evidence) == 1 and (sums.exists() or (folder / "scores.json").exists()):
        raise ValueError("Missing Marin results or documented failure")
    if sums.exists():
        lines = set(sums.read_text(encoding="utf-8").splitlines())
        for item in evidence:
            digest = hashlib.sha256(item.read_bytes()).hexdigest()
            if f"{digest}  research/{folder.name}/{item.name}" not in lines:
                raise ValueError(f"Missing or incorrect checksum for {item.name}")
