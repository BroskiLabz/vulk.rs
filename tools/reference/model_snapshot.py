"""Pinned checkpoint identities and integrity checks shared with the T4 suite."""

import argparse
import hashlib
import time
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from requests.exceptions import ConnectionError, HTTPError, Timeout

QWEN_REVISIONS = {
    "0.5B": "7ae557604adf67be50417f59c2c2f167def9a775",
    "3B": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
}


REVISIONS = {**QWEN_REVISIONS, "SmolLM2": "12fd25f77366fa6b3b4b768ec3050bf629380bac"}
SMOL_HASHES = {
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "generation_config.json": "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
    "special_tokens_map.json": "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52",
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
}


def validate(models, size, download):
    if size == "SmolLM2":
        files = SMOL_HASHES
        repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
    else:
        repo = f"Qwen/Qwen2.5-{size}-Instruct"
        files = {}
        for entry in Path(__file__).with_name("SHA256SUMS").read_text().splitlines():
            digest, relative = entry.split()
            if relative.startswith(size + "/"):
                files[Path(relative).name] = digest
        if not files:
            raise ValueError(f"no checksums for {size}")
    folder = models / size
    if folder.is_symlink():
        raise ValueError(f"unexpected symlink at {folder}")
    if download:
        snapshot_download(
            repo,
            revision=REVISIONS[size],
            local_dir=models / size,
            allow_patterns=list(files),
        )
    # Transformers may prefer a single stale file over the requested index,
    # or follow an adapter configuration to a different base model.
    actual = {p.name for p in folder.glob("model*.safetensors*")}
    if actual - files.keys() or (folder / "adapter_config.json").exists():
        raise ValueError(f"unexpected checkpoint or adapter in {folder}")
    source = hashlib.sha256()
    for name, digest in sorted(files.items()):
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing or nonregular {size}/{name}")
        checksum = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(1024 * 1024):
                checksum.update(chunk)
                if name.endswith(".safetensors"):
                    source.update(chunk)
        if checksum.hexdigest() != digest:
            raise ValueError(f"checksum mismatch for {size}/{name}")
    return source.hexdigest()


def provision(models):
    folder = models / "SmolLM2"
    download = not folder.exists()
    for attempt in range(3):
        try:
            validate(models, "SmolLM2", download)
            break
        except (ConnectionError, Timeout, LocalEntryNotFoundError, HTTPError) as error:
            status = getattr(error.response, "status_code", None)
            if attempt == 2 or (status and status < 500 and status not in (408, 429)):
                raise
            time.sleep(2**attempt)
    # An additional template or tokenizer file could override the pinned JSON.
    for entry in folder.iterdir():
        if entry.is_symlink() or (
            entry.name not in SMOL_HASHES and entry.name != ".cache"
        ):
            raise ValueError(f"unexpected snapshot entry {entry}")
    print(
        f"SmolLM2 {REVISIONS['SmolLM2']} verified ({'download' if download else 'local'})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    provision(parser.parse_args().models)
