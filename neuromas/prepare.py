"""Reconstruct the fixed ARC splits from their public source and ordered IDs."""

from pathlib import Path
import hashlib
import json
import re
import unicodedata

from huggingface_hub import hf_hub_download
import pyarrow.parquet as parquet

from .data import load_splits

MANIFEST = Path(__file__).resolve().parents[1] / "data" / "arc_ids.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(output="data/arc", source_dir=None):
    manifest = json.loads(MANIFEST.read_text())
    output = Path(output)
    payloads = {}
    seen_ids, seen_stems = set(), set()
    for split, spec in manifest["splits"].items():
        filename = f'{spec["source"]}-00000-of-00001.parquet'
        if source_dir is None:
            raw = Path(
                hf_hub_download(
                    repo_id=manifest["dataset"],
                    repo_type="dataset",
                    revision=manifest["revision"],
                    filename=f'{manifest["configuration"]}/{filename}',
                )
            )
        else:
            raw = Path(source_dir) / filename
        if sha256(raw) != spec["source_sha256"]:
            raise ValueError(f"Source checksum differs: {split}")
        source = {row["id"]: row for row in parquet.read_table(raw).to_pylist()}
        rows = []
        if len(spec["ids"]) != spec["n"]:
            raise ValueError(f"Incorrect number of IDs: {split}")
        for identifier in spec["ids"]:
            row = source[identifier]
            labels, texts = row["choices"]["label"], row["choices"]["text"]
            if len(texts) != 4 or row["answerKey"] not in labels:
                raise ValueError(f"Invalid four-choice example: {identifier}")
            stem = re.sub(
                r"\W+", " ", unicodedata.normalize("NFKC", row["question"]).casefold()
            ).strip()
            if identifier in seen_ids or stem in seen_stems:
                raise ValueError(f"Duplicate example: {identifier}")
            seen_ids.add(identifier)
            seen_stems.add(stem)
            rows.append(
                dict(
                    id=identifier,
                    question=row["question"]
                    + "\n"
                    + "\n".join(
                        f"{letter}. {text}" for letter, text in zip("ABCD", texts)
                    ),
                    answer="ABCD"[labels.index(row["answerKey"])],
                )
            )
        payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
        if hashlib.sha256(payload).hexdigest() != spec["sha256"]:
            raise ValueError(f"Reconstructed split checksum differs: {split}")
        target = output / f"{split}.jsonl"
        if target.exists() and target.read_bytes() != payload:
            raise ValueError(f"Existing data differs: {target}")
        payloads[target] = payload
    output.mkdir(parents=True, exist_ok=True)
    for target, payload in payloads.items():
        if not target.exists():
            target.write_bytes(payload)
    _, fingerprint = load_splits(output)
    if fingerprint != manifest["fingerprint"]:
        raise ValueError("Data fingerprint differs")
    return fingerprint


def verified_splits(directory):
    manifest = json.loads(MANIFEST.read_text())
    for split, spec in manifest["splits"].items():
        if sha256(Path(directory) / f"{split}.jsonl") != spec["sha256"]:
            raise ValueError(f"Split checksum differs: {split}")
    splits, fingerprint = load_splits(directory)
    if fingerprint != manifest["fingerprint"]:
        raise ValueError("Data fingerprint differs")
    return splits, fingerprint
