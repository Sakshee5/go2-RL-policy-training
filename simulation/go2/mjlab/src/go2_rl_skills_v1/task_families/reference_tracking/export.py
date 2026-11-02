"""Exporters for the shared reference-correction deployment contract."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from .abi import ACTION_DIM, ACTION_SCALE, JOINT_LOWER, JOINT_UPPER, OBS_DIM, STANDING_Q
from robot_types.reference import FOOT_NAMES, JOINT_NAMES
from .task import POLICY_DT


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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

    AgentConfigLoader.add_constructor(
        "tag:yaml.org,2002:python/tuple",
        lambda loader, node: loader.construct_sequence(node),
    )
    config = yaml.load(Path(agent_config).read_text(), Loader=AgentConfigLoader)
    actor_cfg = copy.deepcopy(config["actor"])
    if actor_cfg.get("class_name") != "MLPModel" or actor_cfg.get(
        "obs_normalization", False
    ):
        raise ValueError(
            "expected reference MLPModel with observation normalization disabled"
        )
    if config.get("obs_groups", {}).get("actor") != ["actor"]:
        raise ValueError("expected the single reference actor observation group")
    actor_cfg.pop("class_name")
    allowed = {"hidden_dims", "activation", "obs_normalization", "distribution_cfg"}
    for key in tuple(actor_cfg):
        if key not in allowed:
            if actor_cfg[key] not in (None, 256, 1):
                raise ValueError(f"unsupported actor configuration: {key}")
            del actor_cfg[key]
    actor = MLPModel(
        TensorDict({"actor": torch.zeros(1, OBS_DIM)}, batch_size=[1]),
        {"actor": ["actor"]},
        "actor",
        ACTION_DIM,
        **actor_cfg,
    )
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


def export_reference_policy(
    actor: object,
    output_dir: str | Path,
    reference_path: str | Path,
    *,
    action_name: str,
    timing,
    playback_mode: str = "once",
    provenance: dict | None = None,
    action_scale: float = ACTION_SCALE,
) -> Path:
    """Export any named Go2 action using the validated reference-correction ABI."""
    from dataclasses import asdict
    import torch
    from robot_types.reference_policy import (
        OBSERVATION_ADAPTER,
        ACTION_ADAPTER,
        EXTENDED_ACTION_ADAPTER,
        KP,
        KD,
        EFFORT_LIMITS,
        validate_reference_policy_metadata,
    )

    action_adapter = ACTION_ADAPTER if action_scale == 0.25 else EXTENDED_ACTION_ADAPTER
    reference_path = Path(reference_path).resolve()
    output_dir = Path(output_dir).resolve()
    source_hash = _sha256(reference_path)
    source_provenance = {**(provenance or {}), "source_sha256": source_hash}
    metadata = {
        "format_version": 1,
        "action_name": action_name,
        "playback_mode": playback_mode,
        "obs_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
        "observation_normalization": "none",
        "joint_names": list(JOINT_NAMES),
        "foot_names": list(FOOT_NAMES),
        "standing_q": STANDING_Q.tolist(),
        "joint_limits": np.stack((JOINT_LOWER, JOINT_UPPER), -1).tolist(),
        "kp": list(KP),
        "kd": list(KD),
        "effort_limits": list(EFFORT_LIMITS),
        "action_scale": action_scale,
        "policy_dt": POLICY_DT,
        "source_sha256": source_hash,
        **asdict(timing),
    }
    validate_reference_policy_metadata(
        metadata, reference_path, source_provenance, action_adapter=action_adapter
    )
    if getattr(actor, "obs_normalization", False):
        raise ValueError("reference correction forbids observation normalization")
    for name, module in actor.named_modules():
        if "normaliz" in name.lower() and not isinstance(module, torch.nn.Identity):
            raise ValueError(
                "reference correction forbids non-identity observation normalizers"
            )
    actor = actor.cpu().eval()
    scripted = (
        actor if isinstance(actor, torch.jit.ScriptModule) else torch.jit.script(actor)
    )
    generator = torch.Generator(device="cpu").manual_seed(20261028)
    for batch in (1, 5, 17):
        inputs = torch.randn(batch, OBS_DIM, generator=generator)
        with torch.inference_mode():
            expected, actual = actor(inputs), scripted(inputs)
        if (
            not isinstance(actual, torch.Tensor)
            or actual.shape != (batch, ACTION_DIM)
            or not torch.isfinite(actual).all()
            or not isinstance(expected, torch.Tensor)
            or not torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)
        ):
            raise ValueError(
                "reference actor must map Nx56 to finite Nx12 with TorchScript parity"
            )
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        scripted.save(str(output_dir / "model.ts"))
        metadata["model_sha256"] = _sha256(output_dir / "model.ts")
        source_provenance["model_sha256"] = metadata["model_sha256"]
        config = (
            f"model: model.ts\nobservation_adapter: {OBSERVATION_ADAPTER}\n"
            f"action_adapter: {action_adapter}\nmetadata: metadata.json\nreference: reference.npz\n"
        )
        (output_dir / "policy.yaml").write_text(config)
        (output_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n"
        )
        (output_dir / "provenance.json").write_text(
            json.dumps(source_provenance, indent=2, sort_keys=True) + "\n"
        )
        shutil.copy2(reference_path, output_dir / "reference.npz")
    except Exception:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise
    return output_dir


def _load_reference_field(env_config: str | Path, field: str, *, fields=None):
    """Construct selected plain data only, never serialized callbacks or enums."""
    import yaml

    loader = yaml.SafeLoader(Path(env_config).read_text())
    try:
        node = loader.get_single_node()
        for key in ("actions", "correction", field):
            if (
                not isinstance(node, yaml.MappingNode)
                or node.tag != "tag:yaml.org,2002:map"
            ):
                if node is not None:
                    loader.construct_object(node)
                raise ValueError(
                    "saved environment lacks reference-correction configuration"
                )
            selected = [value for name, value in node.value if name.value == key]
            if len(selected) != 1:
                raise ValueError(
                    "saved environment lacks unique reference-correction configuration"
                )
            node = selected[0]
        if fields is None:
            return loader.construct_object(node, deep=True)
        if (
            not isinstance(node, yaml.MappingNode)
            or node.tag != "tag:yaml.org,2002:map"
        ):
            loader.construct_object(node)
            raise ValueError("saved correction timing must be a mapping")
        return {
            name.value: loader.construct_object(value, deep=True)
            for name, value in node.value
            if name.value in fields
        }
    finally:
        loader.dispose()


def load_reference_timing(env_config: str | Path):
    """Read saved correction timing without importing serialized callbacks."""
    from robot_types.reference_policy import ReferencePlaybackCfg

    fields = (
        "source_duration",
        "time_scale",
        "entry_hold_s",
        "exit_hold_s",
        "cycle_count",
        "cycle_hold_s",
        "loop_start_s",
        "loop_end_s",
    )
    try:
        return ReferencePlaybackCfg(
            **_load_reference_field(env_config, "timing", fields=fields)
        )
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(
            "saved environment lacks a reference-correction timing schedule"
        ) from error


def load_reference_action_scale(env_config: str | Path) -> float:
    """Recover the trained correction range instead of guessing from current defaults."""
    scale = _load_reference_field(env_config, "action_scale")
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or scale not in (0.25, 0.35, 0.4)
    ):
        raise ValueError("unsupported saved correction scale")
    return float(scale)
