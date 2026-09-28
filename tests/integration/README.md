# Installed-environment pipeline checks

After setting up all three environments, run from the repository root:

```sh
python3 -m unittest discover -s tests/integration -v
```

The orchestrator uses only the standard library. Missing environments, dependencies,
or policy files are failures, never skips. Workers run with Python isolated mode,
without `PYTHONPATH` or `GO2_REPO_ROOT`, from temporary directories outside the
checkout. Packages must be installed in their respective environments.

Training uses `.venv-cu128` by default, matching bootstrap. Set `GO2_TRAIN_EXTRA=cpu`
if you installed the CPU-only `.venv`. These numerical integration checks explicitly
hide CUDA devices so their CPU reference comparisons remain deterministic.

Coverage:

- Export a deterministic marking actor in training and load that exact bundle in
  deployment. Compare eight sequential synthetic DDS states against training's
  NumPy observation/action ABI, including motor ordering, reference interpolation,
  phase, previous action, clipping, and reset.
- Load and infer with both shipped policy bundles on CPU, with synthetic input and
  no DDS initialization or SDK imports.
- Resolve shared motion data and load the packaged Go2 XML and its meshes through
  MuJoCo in all three environments, independently of the working directory.

These are offline interface and packaging smoke checks, not behavioral or hardware
validation. They do not train, contact services, publish commands, or prove that a
policy will remain stable in simulation or on a robot. Asset checks cover the
installed environments; wheel archive contents require a separate wheel build.

## Explicit DDS loopback

After `scripts/bootstrap.sh` installs the runtime and native CycloneDDS dependency:

```sh
CYCLONEDDS_HOME="$PWD/third_party/cyclonedds/install" \
  robots/go2/runtime/.venv/bin/python -I tests/integration/dds_loopback.py
```

This separately invoked check uses the actual controller in a PTY, real DDS on
`lo` in domain 121, and headless deployment MuJoCo physics with PD recomputed every
5 ms. It gates physics on the first LowCmd, types the marking command, verifies
all playback transitions, and injects a pause and simulation reset after playback.
It fails if transitions or reset diagnostics are missing, the controller crashes,
or the simulated robot falls (tilt >= 1 rad, base height <= 0.18 m, or any non-foot
floor contact). JSON results and controller logs default to `outputs/validation/`.

Use an unused domain with `--domain-id` when running concurrently. This command
never selects a physical network interface or hardware mode. It is intentionally
excluded from automatic unittest discovery because it starts real DDS processes.
