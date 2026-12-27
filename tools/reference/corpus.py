"""Freeze disjoint WikiText-2 raw samples for Phase 8.1 before calibration.

WikiText by Merity et al., from Wikipedia contributors (CC BY-SA 3.0).
https://huggingface.co/datasets/Salesforce/wikitext
"""

import argparse
import hashlib
import io
import json
import re
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ARCHIVE = "wikitext-2-raw-v1.zip"
REVISION = "927b3642933080f1b0e811e2f916e14c292992f9"
URL = f"https://huggingface.co/datasets/ggml-org/ci/resolve/{REVISION}/{ARCHIVE}"
ARCHIVE_SHA256 = "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11"
LENGTH = {"calibration": 512, "dev": 512, "heldout": 1024, "long": 4096}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def split_documents(data, *, confirmation=False, extended=False):
    def articles(source, minimum):
        text = archive.read(f"wikitext-2-raw/wiki.{source}.raw").decode()
        # Top-level headings have a blank line after them, unlike equations.
        docs = re.split(r"(?m)(?=^ = [^=\n].*? = \n $)", text)[1:]
        return sorted(
            (doc for doc in docs if len(doc.split()) >= minimum),
            key=lambda doc: digest(doc.encode()),
        )

    with ZipFile(io.BytesIO(data)) as archive:
        test = articles("test", 880)
        long = [doc for doc in test if len(doc.split()) >= 5000][:4]
        validation = articles("valid", 512)
        splits = {
            "calibration": articles("train", 512)[:128],
            "dev": validation[:20],
            "heldout": [doc for doc in test if doc not in long][:50],
            "long": long,
        }
    if [len(group) for group in splits.values()] != [128, 20, 50, 4]:
        raise ValueError("incomplete WikiText-2 splits")
    if confirmation:
        splits["confirmation"] = validation[20:30]
        if len(splits["confirmation"]) != 10:
            raise ValueError("incomplete confirmation sample")
    if extended:
        splits["extended"] = validation[30:]
    titles = [doc.split("\n", 1)[0] for group in splits.values() for doc in group]
    if len(set(titles)) != len(titles):
        raise ValueError("overlapping WikiText-2 documents")
    return splits


def extended_sequences(directory, tokenizer):
    """Reserve disjoint validation articles beyond dev and confirmation."""
    data = verify((directory / ARCHIVE).read_bytes())
    articles = iter(split_documents(data, extended=True)["extended"])
    windows = []
    for start in (8192, 16384):
        # A scored step needs the label immediately after the input position.
        length = start + 128 + 1
        ids = []
        for text in articles:
            ids.extend(tokenizer.encode(text, add_special_tokens=False))
            if len(ids) >= length:
                break
        if len(ids) < length:
            raise ValueError("not enough disjoint validation tokens")
        windows.append(ids[:length])
    return windows


def verify(data):
    if digest(data) != ARCHIVE_SHA256:
        raise ValueError("WikiText-2 archive checksum mismatch")
    return data


def documents(directory):
    return split_documents(verify((Path(directory) / ARCHIVE).read_bytes()))


def split_info(split, group):
    return {
        "documents": len(group),
        "max_tokens": LENGTH[split],
        "sha256": digest(json.dumps(group).encode()),
    }


def manifest(directory):
    return {
        name: split_info(name, group) for name, group in documents(directory).items()
    }


def sequences(directory, tokenizer, split):
    if split == "confirmation":
        # Preserve the Phase 8.1 manifest and verify the complete source archive.
        data = verify((Path(directory) / ARCHIVE).read_bytes())
        group = split_documents(data, confirmation=True)[split]
        return [
            tokenizer.encode(
                doc, add_special_tokens=False, truncation=True, max_length=512
            )
            for doc in group
        ]
    group = documents(directory)[split]
    frozen = json.loads((Path(directory) / "manifest.json").read_text())
    if frozen["splits"].get(split) != split_info(split, group):
        raise ValueError(f"{split} samples differ from the frozen manifest")
    batch = [
        tokenizer.encode(
            doc, add_special_tokens=False, truncation=True, max_length=LENGTH[split]
        )
        for doc in group
    ]
    if sum(len(ids) - 1 for ids in batch) < {"dev": 10000, "heldout": 50000}.get(
        split, 0
    ):
        raise ValueError(f"too few scored {split} tokens")
    return batch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    directory = parser.parse_args().output
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / ARCHIVE
    if not archive.exists():
        with urlopen(URL, timeout=120) as response:
            archive.write_bytes(verify(response.read(5_000_000)))
    report = {
        "url": URL,
        "archive_sha256": ARCHIVE_SHA256,
        "splits": manifest(directory),
    }
    encoded = json.dumps(report, indent=2) + "\n"
    path = directory / "manifest.json"
    if path.exists() and path.read_text() != encoded:
        raise ValueError("refusing to replace a different frozen corpus")
    path.write_text(encoded)
    print(encoded, end="")
