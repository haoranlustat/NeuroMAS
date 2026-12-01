"""Load fixed ARC examples and verify their content fingerprint."""

from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json


@dataclass(frozen=True)
class Example:
    id: str
    question: str
    answer: str


def load_splits(directory):
    splits = {}
    ids, questions = ({}, {})
    for name in ("train", "dev", "test"):
        rows = []
        for line in (Path(directory) / f"{name}.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            ex = Example(**json.loads(line))
            if any(
                (not isinstance(v, str) or not v.strip() for v in asdict(ex).values())
            ):
                raise ValueError(
                    "Every example requires nonempty string id/question/answer"
                )
            q = " ".join(ex.question.split()).casefold()
            if ex.id in ids:
                raise ValueError(
                    f"Duplicate example ID: {ex.id} ({ids[ex.id]}, {name})"
                )
            if q in questions:
                raise ValueError(
                    f"Duplicate question across examples: {ex.id} ({questions[q]}, {name})"
                )
            ids[ex.id] = name
            questions[q] = name
            rows.append(ex)
        if not rows:
            raise ValueError(f"Empty split: {name}")
        splits[name] = rows
    encoded = {name: [asdict(ex) for ex in rows] for name, rows in splits.items()}
    fingerprint = hashlib.sha256(
        json.dumps(encoded, sort_keys=True).encode()
    ).hexdigest()
    return (splits, fingerprint)
