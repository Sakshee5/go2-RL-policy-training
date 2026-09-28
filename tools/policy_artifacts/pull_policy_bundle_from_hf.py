#!/usr/bin/env python3
"""Pull a policy bundle directory from the shared Hugging Face bucket."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import sync_bucket

DEFAULT_BUCKET = "tfortunato/go2_dog_training_v1"


def token(token_file: Path | None) -> str | None:
    """Use the existing Hugging Face login unless an override file is explicit."""
    if token_file is None:
        return None
    for line in token_file.expanduser().read_text().splitlines():
        key, separator, value = line.partition("=")
        if separator and key.removeprefix("export ").strip() == "HF_TOKEN":
            return value.strip().strip("'\"")
    raise RuntimeError(f"No HF_TOKEN in {token_file}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="Local directory to receive model.ts, policy.yaml, and checkpoint.pt.")
    parser.add_argument("--experiment", required=True, help="Experiment family, e.g. go2-posture-v5.")
    parser.add_argument("--release", required=True, help="Release name in the bucket.")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--token-file", type=Path, help="Optional HF_TOKEN env file; defaults to the existing HF login.")
    args = parser.parse_args()

    source = f"hf://buckets/{args.bucket}/experiments/{args.experiment}/{args.release}"
    destination = args.destination.expanduser().resolve()
    sync_bucket(source, str(destination), token=token(args.token_file), verbose=True)
    print(f"Downloaded {source} to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
