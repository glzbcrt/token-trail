"""Explicitly fetch and verify the original pinned Hugging Face model assets."""

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
FILES = (
    "config.json", "generation_config.json", "tokenizer_config.json",
    "tokenizer.json", "vocab.json", "merges.txt", "model.safetensors",
    "LICENSE", "README.md",
)
TOKENIZER_FILES = (
    "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt",
    "LICENSE", "README.md",
)


def hashes(path, size):
    sha256 = hashlib.sha256()
    git_blob = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            sha256.update(chunk)
            git_blob.update(chunk)
    return sha256.hexdigest(), git_blob.hexdigest()


def matches(path, description):
    if not path.is_file() or path.stat().st_size != description["size"]:
        return None
    sha256, git_blob = hashes(path, description["size"])
    lfs = description.get("lfs")
    expected = (lfs.get("sha256") or lfs.get("oid")) if lfs else description["blobId"]
    actual = sha256 if lfs else git_blob
    return sha256 if actual == expected else None


def prepare(directory, tokenizer_only=False):
    api = f"https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true"
    with urllib.request.urlopen(api, timeout=60) as response:
        metadata = json.load(response)
    if metadata["sha"] != REVISION:
        raise ValueError("Hugging Face returned an unexpected model revision")
    descriptions = {item["rfilename"]: item for item in metadata["siblings"]}
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "asset-manifest.json"
    manifest = {"model": MODEL, "revision": REVISION, "files": {}}
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing["model"] != MODEL or existing["revision"] != REVISION:
            raise ValueError("Existing asset manifest identifies a different model or revision")
        # Preserve records for weights when augmenting an already prepared model.
        manifest["files"].update(existing["files"])
    for filename in TOKENIZER_FILES if tokenizer_only else FILES:
        description = descriptions[filename]
        target = directory / filename
        verified = matches(target, description)
        if verified:
            print(f"Verified existing {filename}", flush=True)
        else:
            if target.exists():
                raise ValueError(
                    f"{target} does not match the pinned asset; remove it explicitly "
                    "or choose a different directory"
                )
            temporary = directory / f"{filename}.part"
            if temporary.exists():
                raise ValueError(f"Remove the incomplete download {temporary} before retrying")
            print(f"Downloading {filename} ({description['size']:,} bytes)", flush=True)
            try:
                url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{filename}"
                with urllib.request.urlopen(url, timeout=60) as response, temporary.open("xb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                verified = matches(temporary, description)
                if verified is None:
                    raise ValueError(f"Downloaded {filename} failed size/hash verification")
                temporary.rename(target)
            finally:
                if temporary.exists():
                    temporary.unlink()
        manifest["files"][filename] = {
            "size": description["size"],
            "sha256": verified,
            "upstream_git_blob": description["blobId"],
        }
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Prepared {MODEL} at revision {REVISION}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--tokenizer-only", action="store_true",
                        help="Prepare tokenizer assets and license without model weights")
    arguments = parser.parse_args()
    try:
        prepare(arguments.model_dir, arguments.tokenizer_only)
    except (OSError, ValueError, KeyError) as error:
        print(f"Asset preparation failed: {error}", file=sys.stderr)
        sys.exit(1)
