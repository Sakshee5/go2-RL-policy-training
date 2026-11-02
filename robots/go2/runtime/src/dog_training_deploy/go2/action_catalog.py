"""Resolve named action bundles from a small deployment-owned catalog."""

from pathlib import Path

import yaml


def resolve_action_bundle(name: str, catalog: Path) -> Path:
    catalog = catalog.expanduser().resolve()
    payload = yaml.safe_load(catalog.read_text())
    if not isinstance(payload, dict) or set(payload) != {"actions"}:
        raise ValueError("action catalog must contain exactly an actions mapping")
    actions = payload["actions"]
    if not isinstance(actions, dict) or not all(
        isinstance(key, str) and key and isinstance(value, str) and value
        for key, value in actions.items()
    ):
        raise ValueError("action catalog entries must map names to bundle paths")
    if name not in actions:
        raise ValueError(f"Unknown action {name!r}; available actions: {', '.join(sorted(actions))}")
    return (catalog.parent / actions[name]).resolve()
