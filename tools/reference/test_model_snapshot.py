"""Exercise the download boundary without network access or real weights."""

import hashlib

import model_snapshot as snapshot
import pytest


@pytest.fixture
def models(tmp_path, monkeypatch):
    directory = tmp_path / "SmolLM2"
    directory.mkdir()
    for name in snapshot.SMOL_HASHES:
        (directory / name).write_bytes(name.encode())
        monkeypatch.setitem(
            snapshot.SMOL_HASHES, name, hashlib.sha256(name.encode()).hexdigest()
        )
    return tmp_path


def test_verified_snapshot_is_reusable_offline(models):
    snapshot.provision(models)
    assert (
        snapshot.validate(models, "SmolLM2", False)
        == snapshot.SMOL_HASHES["model.safetensors"]
    )


@pytest.mark.parametrize(
    "bad", ["missing", "symlink", "corrupt", "adapter", "extra", "template"]
)
def test_reject_invalid_snapshot(models, bad):
    folder = models / "SmolLM2"
    tokenizer = folder / "tokenizer.json"
    if bad == "missing":
        tokenizer.unlink()
    elif bad == "symlink":
        original = tokenizer.rename(models / "original")
        tokenizer.symlink_to(original)
    elif bad == "corrupt":
        (folder / "model.safetensors").write_bytes(b"bad")
    elif bad == "adapter":
        (folder / "adapter_config.json").touch()
    elif bad == "template":
        (folder / "chat_template.jinja").touch()
    else:
        (folder / "model-0001.safetensors").touch()
    with pytest.raises(ValueError, match="nonregular|checksum mismatch|unexpected"):
        snapshot.provision(models)


@pytest.mark.parametrize("status, attempts", [(None, 3), (503, 3), (429, 3), (404, 1)])
def test_pinned_download_and_retry(tmp_path, monkeypatch, status, attempts):
    from requests import Response

    calls = []
    monkeypatch.setattr(snapshot.time, "sleep", lambda _: None)

    def offline(repo, *, revision, local_dir, allow_patterns):
        assert repo == "HuggingFaceTB/SmolLM2-135M-Instruct"
        assert revision == snapshot.REVISIONS["SmolLM2"]
        assert local_dir == tmp_path / "SmolLM2"
        assert set(allow_patterns) == set(snapshot.SMOL_HASHES)
        calls.append(repo)
        if status:
            response = Response()
            response.status_code = status
            raise snapshot.HTTPError(response=response)
        raise snapshot.Timeout()

    monkeypatch.setattr(snapshot, "snapshot_download", offline)
    with pytest.raises(snapshot.HTTPError if status else snapshot.Timeout):
        snapshot.provision(tmp_path)
    assert len(calls) == attempts
