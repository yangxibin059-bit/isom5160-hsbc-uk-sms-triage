"""Match deployed classifier files to the files produced by fine-tuning."""

import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download

FILES = ("config.json", "model.safetensors", "special_tokens_map.json", "tokenizer.json",
         "tokenizer_config.json", "vocab.txt")


def fingerprints(directory: Path) -> dict[str, str]:
    result = {}
    for name in FILES:
        digest = hashlib.sha256()
        with (directory / name).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        result[name] = digest.hexdigest()
    return result


def verified_model(local: Path, repository: str | None, expected: dict[str, str]) -> str:
    # A public repository can move. Only accept the exact trained weights and tokenizer.
    folder = Path(snapshot_download(repo_id=repository, allow_patterns=list(FILES),
                                    token=False)) if repository else local
    if fingerprints(folder) != expected:
        raise ValueError("The checkpoint differs from the files recorded after training")
    return str(folder)
