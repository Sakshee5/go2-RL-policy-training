#!/usr/bin/env python3
"""Push a policy bundle directory to the shared Hugging Face bucket."""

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
    parser.add_argument("bundle", type=Path, help="Directory containing model.ts, policy.yaml, and checkpoint.pt.")
    parser.add_argument("--experiment", required=True, help="Experiment family, e.g. go2-posture-v5.")
    parser.add_argument("--release", help="Release name; defaults to the bundle directory name.")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--token-file", type=Path, help="Optional HF_TOKEN env file; defaults to the existing HF login.")
    args = parser.parse_args()

    bundle = args.bundle.expanduser().resolve()
    if not bundle.is_dir():
        raise FileNotFoundError(bundle)
    release = args.release or bundle.name
    destination = f"hf://buckets/{args.bucket}/experiments/{args.experiment}/{release}"
    sync_bucket(str(bundle), destination, token=token(args.token_file), verbose=True)
    print(f"Uploaded {bundle} to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
