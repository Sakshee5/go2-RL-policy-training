"""Self-contained exporter for the frozen marking v1 deployment contract."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from .abi import ACTION_DIM, ACTION_SCALE, JOINT_LOWER, JOINT_UPPER, OBS_DIM, STANDING_Q
from .reference import FOOT_NAMES, JOINT_NAMES, MotionReference
from .task import ENTRY_HOLD_S, POLICY_DT, SOURCE_DURATION_S, TIME_SCALE, EXIT_HOLD_S

POLICY_YAML = ("model: model.ts\nobservation_adapter: go2_marking_v1\n"
               "action_adapter: go2_marking_correction_v1\nmetadata: metadata.json\nreference: reference.npz\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _actor_output(actor: object, inputs: object):
    return actor(inputs)  # type: ignore[operator]


def export_marking_policy(actor: object, output_dir: str | Path, reference_path: str | Path) -> Path:
    """Export a deterministic ``Nx56 -> Nx12`` actor and authoritative reference.

    The actor may be any callable torch module, which deliberately keeps fake
    actor tests and post-training checkpoint adapters on the same export path.
    """
    import torch

    reference_path = Path(reference_path).resolve()
    MotionReference.load(reference_path)  # schema validation before mutating output
    if not reference_path.is_file() or reference_path.suffix != ".npz":
        raise ValueError("export requires the authoritative NPZ reference")
    if abs(MotionReference.load(reference_path).duration - SOURCE_DURATION_S) > 1e-8:
        raise ValueError("marking v1 requires the frozen 4.3-second source")
    if getattr(actor, "obs_normalization", False):
        raise ValueError("marking v1 forbids running observation normalization")
    for name, module in actor.named_modules():
        if "normaliz" in name.lower() and not isinstance(module, torch.nn.Identity):
            raise ValueError("marking v1 forbids non-identity observation normalizers")
    actor = actor.cpu().eval()
    if _sha256(reference_path) != "8d690c4796a5b006f44396eae67354a54afa4d940b7f319e834748956efbc5f0":
        raise ValueError("marking v1 requires the frozen source NPZ hash")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        if hasattr(actor, "eval"):
            actor.eval()  # type: ignore[union-attr]
        generator = torch.Generator(device="cpu").manual_seed(20260911)
        inputs = torch.randn(5, OBS_DIM, generator=generator)
        with torch.no_grad():
            eager = _actor_output(actor, inputs)
        if not isinstance(eager, torch.Tensor) or eager.shape != (5, ACTION_DIM):
            raise ValueError("actor must map batch Nx56 to batch Nx12")
        if not torch.isfinite(eager).all():
            raise ValueError("actor output must be finite")
        scripted = actor if isinstance(actor, torch.jit.ScriptModule) else torch.jit.script(actor)
        with torch.no_grad():
            parity = scripted(inputs)
        if parity.shape != eager.shape or not torch.allclose(eager, parity, rtol=1e-5, atol=1e-6):
            raise ValueError("eager and TorchScript actor outputs differ")
        for batch in (1, 17):
            other = torch.randn(batch, OBS_DIM, generator=generator)
            with torch.no_grad():
                expected, actual = actor(other), scripted(other)
            if actual.shape != (batch, ACTION_DIM) or not torch.isfinite(actual).all() or not torch.allclose(expected, actual, rtol=1e-5, atol=1e-6):
                raise ValueError("export parity failed on held-out batch")
        scripted.save(str(output_dir / "model.ts"))
        (output_dir / "policy.yaml").write_text(POLICY_YAML)
        metadata = {
            "format_version": 1, "obs_dim": OBS_DIM, "action_dim": ACTION_DIM,
            "joint_names": list(JOINT_NAMES), "foot_names": list(FOOT_NAMES),
            "standing_q": STANDING_Q.tolist(), "action_scale": ACTION_SCALE,
            "joint_limits": np.stack((JOINT_LOWER, JOINT_UPPER), axis=-1).tolist(),
            "kp": [20.0, 20.0, 40.0] * 4, "kd": [1.0, 1.0, 2.0] * 4,
            "effort_limits": [23.5, 23.5, 45.0] * 4, "policy_dt": POLICY_DT,
            "entry_hold_s": ENTRY_HOLD_S, "exit_hold_s": EXIT_HOLD_S,
            "time_scale": TIME_SCALE, "source_duration": SOURCE_DURATION_S,
            "source_sha256": _sha256(reference_path), "observation_normalization": "none",
        }
        (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        shutil.copy2(reference_path, output_dir / "reference.npz")
        provenance_path = reference_path.with_name("provenance.json")
        provenance = json.loads(provenance_path.read_text()) if provenance_path.is_file() else {}
        provenance["source_sha256"] = metadata["source_sha256"]
        provenance["model_sha256"] = _sha256(output_dir / "model.ts")
        (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    except Exception:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise
    return output_dir


def load_checkpoint_actor(checkpoint: str | Path, agent_config: str | Path) -> Any:
    """Load the pinned RSL-RL 5.4 MLP actor, without constructing an optimizer/env.

    The accompanying saved params/agent.yaml is required; never guess activation
    or silently discard normalizer state from an arbitrary checkpoint.
    """
    import copy
    import torch
    import yaml
    from tensordict import TensorDict
    from rsl_rl.models import MLPModel

    # MJLab writes asdict(runner_cfg) with yaml.dump, which tags tuples.
    # Permit that one sequence tag without enabling Python object construction.
    class AgentConfigLoader(yaml.SafeLoader):
        pass
    AgentConfigLoader.add_constructor("tag:yaml.org,2002:python/tuple",
        lambda loader, node: loader.construct_sequence(node))
    config = yaml.load(Path(agent_config).read_text(), Loader=AgentConfigLoader)
    actor_cfg = copy.deepcopy(config["actor"])
    if actor_cfg.get("class_name") != "MLPModel" or actor_cfg.get("obs_normalization", False):
        raise ValueError("expected marking MLPModel with observation normalization disabled")
    if config.get("obs_groups", {}).get("actor") != ["actor"]:
        raise ValueError("expected the single marking actor observation group")
    actor_cfg.pop("class_name")
    allowed = {"hidden_dims", "activation", "obs_normalization", "distribution_cfg"}
    for key in tuple(actor_cfg):
        if key not in allowed:
            if actor_cfg[key] not in (None, 256, 1):
                raise ValueError(f"unsupported actor configuration: {key}")
            del actor_cfg[key]
    actor = MLPModel(TensorDict({"actor": torch.zeros(1, OBS_DIM)}, batch_size=[1]),
                     {"actor": ["actor"]}, "actor", ACTION_DIM, **actor_cfg)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "actor_state_dict" not in payload:
        raise ValueError("expected an RSL-RL 5.4 PPO actor_state_dict checkpoint")
    actor.load_state_dict(payload["actor_state_dict"], strict=True)
    actor.eval()
    exported = actor.as_jit().cpu().eval()
    inputs = torch.randn(19, OBS_DIM, generator=torch.Generator().manual_seed(51))
    with torch.no_grad():
        expected = actor(TensorDict({"actor": inputs}, batch_size=[19]))
        actual = exported(inputs)
    if not torch.allclose(expected, actual, rtol=1e-5, atol=1e-6):
        raise ValueError("checkpoint actor/export wrapper parity failed")
    return exported
