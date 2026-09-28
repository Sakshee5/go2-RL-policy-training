# Policy artifact transfer

One maintained copy of the inherited Hugging Face policy-bundle utilities.

From the monorepo root, inspect the download arguments with:

```sh
./scripts/go2 artifacts python tools/policy_artifacts/pull_policy_bundle_from_hf.py --help
```

The download script requires a destination, experiment, and release. Authentication uses the existing Hugging Face login or an explicitly supplied token file. Preserve bundle metadata/provenance alongside the model. The uploader remains available for existing workflows, but no publication is part of this migration.
