# CUDA-preferred defaults

2026-09-28, following the user's request to prefer CUDA with CPU fallback.

- `scripts/bootstrap.sh train` and `scripts/go2 train` now select the locked `cu128` environment (`.venv-cu128`) by default.
- The project-owned training entrypoint keeps MJLab's GPU 0 default when CUDA is available. When unavailable, it supplies `--gpu-ids None` rather than letting upstream index an empty device list. Explicit `--gpu-ids` selections are preserved, including explicit CPU execution.
- `GO2_TRAIN_EXTRA=cpu` retains the smaller CPU-only environment. CPU fallback in the CUDA environment does not require a second installation.
- Marking pretraining checks prefer CUDA automatically. Deployment controller/dry-run already had this behavior: omit `--device` for automatic selection, or pass `--device cuda:0` / `--device cpu` explicitly.
- Native MuJoCo interactive simulation, animator IK, portable policy exports, and CPU reference evaluations retain their intended CPU implementations. The policy inference device does not move the native simulator onto CUDA.

Validation: four device-selection regressions and three cross-environment integration tests passed. A one-iteration V5 run in the CPU-only environment selected CPU without an explicit `--gpu-ids` argument. The CUDA environment installed successfully; two nominal and two randomized-environment steps also completed using its automatic CPU fallback.

GPU execution could not be verified in this session. Outside the normal sandbox, NVIDIA-SMI detected the RTX 5000 Ada GPU, but a direct `libcuda.so.1` call returned `cuInit(0) = 999`, and Torch 2.7.1+cu128 reported CUDA unavailable. No CUDA visibility override was set. This does not establish the cause; no driver restart or changes to active processes were attempted.

Check availability from the operator terminal:

```sh
./scripts/go2 deploy python -c 'import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU fallback")'
```

Once CUDA initializes successfully, the normal controller invocation with no `--device` selects `cuda:0`. Explicit CUDA requests do not silently fall back, and training failures after launch are not automatically retried on CPU.
