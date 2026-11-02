"""Pure NumPy actor observation/action ABI for reference-correction policies."""

from __future__ import annotations
import numpy as np

OBS_DIM = 56
ACTION_DIM = 12
ACTION_SCALE = 0.25
STANDING_Q = np.array(
    [-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8], dtype=np.float32
)
JOINT_LOWER = np.array(
    [
        -1.0472,
        -1.5708,
        -2.7227,
        -1.0472,
        -1.5708,
        -2.7227,
        -1.0472,
        -0.5236,
        -2.7227,
        -1.0472,
        -0.5236,
        -2.7227,
    ],
    dtype=np.float32,
)
JOINT_UPPER = np.array(
    [
        1.0472,
        3.4907,
        -0.83776,
        1.0472,
        3.4907,
        -0.83776,
        1.0472,
        4.5379,
        -0.83776,
        1.0472,
        4.5379,
        -0.83776,
    ],
    dtype=np.float32,
)


def _v(x, n, name):
    a = np.asarray(x, dtype=np.float32)
    if a.shape[-1:] != (n,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must have finite trailing shape {n}")
    return a


def build_observation(gyro, gravity, q, dq, previous_action, reference_q, phase):
    """Build float32 ``(...,56)`` observation; phase is wrapped by sin/cos."""
    g = _v(gyro, 3, "gyro")
    gr = _v(gravity, 3, "gravity")
    q = _v(q, 12, "q")
    dq = _v(dq, 12, "dq")
    pa = np.clip(_v(previous_action, 12, "previous_action"), -1, 1)
    rq = _v(reference_q, 12, "reference_q")
    p = np.asarray(phase, dtype=np.float32)
    if not np.all(np.isfinite(p)):
        raise ValueError("phase must be finite")
    shape = np.broadcast_shapes(
        g.shape[:-1],
        gr.shape[:-1],
        q.shape[:-1],
        dq.shape[:-1],
        pa.shape[:-1],
        rq.shape[:-1],
        p.shape,
    )
    vals = [
        np.broadcast_to(g, shape + (3,)),
        np.broadcast_to(gr, shape + (3,)),
        np.broadcast_to(q - rq, shape + (12,)),
        np.broadcast_to(dq * 0.05, shape + (12,)),
        np.broadcast_to(pa, shape + (12,)),
        np.sin(2 * np.pi * np.broadcast_to(p, shape))[..., None],
        np.cos(2 * np.pi * np.broadcast_to(p, shape))[..., None],
        np.broadcast_to(rq - STANDING_Q, shape + (12,)),
    ]
    out = np.concatenate(vals, axis=-1)
    if out.shape[-1] != OBS_DIM:
        raise AssertionError("observation ABI size mismatch")
    return out.astype(np.float32, copy=False)


def action_targets(action, reference_q, *, action_scale=ACTION_SCALE):
    """Convert normalized correction to hard-clipped joint position targets."""
    if action_scale not in (0.25, 0.35, 0.4):
        raise ValueError("unsupported correction scale")
    a = _v(action, 12, "action")
    r = _v(reference_q, 12, "reference_q")
    a, r = np.broadcast_arrays(a, r)
    if np.any((a < -1) | (a > 1)):
        a = np.clip(a, -1, 1)
    return np.clip(r + action_scale * a, JOINT_LOWER, JOINT_UPPER).astype(np.float32)
