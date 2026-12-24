"""Offline tests for the pinned WikiText sampler."""

from io import BytesIO
from zipfile import ZipFile

import corpus
import pytest


def sample_archive(duplicate=False, additional=0):
    data = BytesIO()
    with ZipFile(data, "w") as z:
        for name, count in (("train", 128), ("valid", 20 + additional), ("test", 54)):
            docs = []
            for i in range(count):
                title = "train" if duplicate and i == 0 else name
                text = "sample " * (5000 if name == "test" and i < 4 else 1100)
                docs.append(f" = {title} {i} = \n \n {text}\n \n")
            z.writestr(f"wikitext-2-raw/wiki.{name}.raw", "".join(docs))
    return data.getvalue()


def test_disjoint_documents_and_frozen_sampling():
    data = sample_archive()
    splits = corpus.split_documents(data)
    assert {name: len(docs) for name, docs in splits.items()} == {
        "calibration": 128,
        "dev": 20,
        "heldout": 50,
        "long": 4,
    }
    assert len({text for docs in splits.values() for text in docs}) == 202
    assert corpus.split_documents(data) == splits


def test_duplicate_document_rejected():
    with pytest.raises(ValueError, match="overlap"):
        corpus.split_documents(sample_archive(duplicate=True))


def test_reject_corrupt_archive(tmp_path):
    (tmp_path / corpus.ARCHIVE).write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        corpus.manifest(tmp_path)


def test_frozen_samples_must_match_the_manifest(tmp_path, monkeypatch):
    data = sample_archive()
    monkeypatch.setattr(corpus, "ARCHIVE_SHA256", corpus.digest(data))
    (tmp_path / corpus.ARCHIVE).write_bytes(data)
    (tmp_path / "manifest.json").write_text('{"splits": {}}')
    with pytest.raises(ValueError, match="manifest"):
        corpus.sequences(tmp_path, None, "dev")


def test_confirmation_is_independent_and_preserves_phase81_splits():
    data = sample_archive(additional=10)
    legacy = corpus.split_documents(data)
    extended = corpus.split_documents(data, confirmation=True)
    extra = extended.pop("confirmation")
    assert len(extra) == 10
    assert extended == legacy
    assert not set(extra).intersection(
        text for group in legacy.values() for text in group
    )
    with pytest.raises(ValueError, match="incomplete"):
        corpus.split_documents(sample_archive(), confirmation=True)
