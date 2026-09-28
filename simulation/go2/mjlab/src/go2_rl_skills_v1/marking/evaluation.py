"""Whole-episode diagnostic and safety reporting for Go2 marking."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable
import math
import numpy as np

GATES = {
    "completion_rate": 0.95, "disturbed_completion_rate": 0.80,
    "roll_rmse": 0.15, "rl_joint_rmse": 0.20, "clearance_ratio": 0.70,
    "height_rmse": 0.04, "support_slip_rms": 0.10, "xy_drift": 0.20,
    "return_stance_joint_rmse": 0.12, "return_gyro_norm": 0.25,
    "return_joint_speed_rms": 0.5, "effort_saturation_fraction": 0.05,
}


def _finite(value: Any) -> bool:
    try:
        return bool(np.all(np.isfinite(np.asarray(value, dtype=float))))
    except (TypeError, ValueError):
        return False


def _mean(records: list[dict[str, Any]], key: str) -> float:
    values = [float(record[key]) for record in records if key in record and _finite(record[key])]
    return float(np.mean(values)) if values else None


def _report(records: list[dict[str, Any]], disturbed: bool) -> dict[str, Any]:
    completed = [bool(row.get("completed", False)) for row in records]
    report: dict[str, Any] = {"episodes": len(records), "rejected_episodes": 0,
                              "completion_rate": float(np.mean(completed)) if records else 0.0}
    keys = ("roll_rmse", "rl_joint_rmse", "clearance_ratio", "height_rmse", "support_slip_rms",
            "xy_drift", "return_stance_joint_rmse", "return_gyro_norm",
            "return_joint_speed_rms", "effort_saturation_fraction")
    report.update({key: _mean(records, key) for key in keys})
    bad: list[int] = []
    for index, row in enumerate(records):
        # Evaluators may provide arrays / a direct boolean; both cause a rejection.
        invalid = bool(row.get("nan", False) or row.get("fell", False) or row.get("hard_limit_excursion", False))
        invalid |= any(key not in row or not _finite(row[key]) for key in keys)
        invalid |= any(not _finite(value) for value in row.values() if isinstance(value, (float, int, np.ndarray)))
        if invalid:
            bad.append(index)
    report["rejected_episodes"] = len(bad)
    report["rejected_indices"] = bad
    gates = {**GATES}
    completion_key = "disturbed_completion_rate" if disturbed else "completion_rate"
    comparable = {key: (report[key] if report[key] is not None else (-math.inf if key == "clearance_ratio" else math.inf)) for key in keys}
    report["gates"] = {
        "completion": report["completion_rate"] >= gates[completion_key],
        "sample_count": len(records) >= (1 if disturbed else 20),
        "no_rejected": not bad,
        "roll_rmse": comparable["roll_rmse"] <= gates["roll_rmse"],
        "rl_joint_rmse": comparable["rl_joint_rmse"] <= gates["rl_joint_rmse"],
        "clearance_ratio": comparable["clearance_ratio"] >= gates["clearance_ratio"],
        "height_rmse": comparable["height_rmse"] <= gates["height_rmse"],
        "support_slip_rms": comparable["support_slip_rms"] <= gates["support_slip_rms"],
        "xy_drift": comparable["xy_drift"] <= gates["xy_drift"],
        "return_stance_joint_rmse": comparable["return_stance_joint_rmse"] <= gates["return_stance_joint_rmse"],
        "return_gyro_norm": comparable["return_gyro_norm"] <= gates["return_gyro_norm"],
        "return_joint_speed_rms": comparable["return_joint_speed_rms"] <= gates["return_joint_speed_rms"],
        "effort_saturation_fraction": comparable["effort_saturation_fraction"] <= gates["effort_saturation_fraction"],
    }
    report["diagnostic_targets"] = {key: value for key, value in report["gates"].items()
                                     if key not in {"completion", "sample_count", "no_rejected"}}
    report["safety_checks"] = {key: report["gates"][key]
                               for key in ("completion", "sample_count", "no_rejected")}
    report["accepted"] = all(report["safety_checks"].values())
    report["motion_intent_review"] = "pending rendered episode review with user"
    report["accepted_means"] = "safety/sample checks only; numerical fidelity targets are diagnostics"
    return report


def evaluate_episodes(episodes: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Report every supplied whole episode, split by finite-force disturbance.

    Each record has ``disturbed`` and ``completed`` plus the named metrics in
    the frozen contract.  ``fell``, ``nan``, and ``hard_limit_excursion`` are
    retained as rejected records rather than filtered out of aggregate output.
    """
    groups: dict[bool, list[dict[str, Any]]] = defaultdict(list)
    for row in episodes:
        if not isinstance(row, dict):
            raise TypeError("episode records must be dictionaries")
        groups[bool(row.get("disturbed", False))].append(row)
    nominal = _report(groups[False], disturbed=False)
    disturbed = _report(groups[True], disturbed=True)
    perturbations = defaultdict(list)
    for row in groups[True]:
        import json
        perturbations[json.dumps(row.get("push", "unspecified"), sort_keys=True)].append(row)
    return {"nominal": nominal, "disturbed": disturbed,
            "by_perturbation": {key: _report(rows, True) for key, rows in perturbations.items()},
            "accepted": nominal["accepted"] and disturbed["accepted"],
            "gates": GATES.copy()}


def run_native_evaluation(actor, reference_path, *, nominal_episodes=20,
                          include_disturbances=True, seed=20260911, video_path=None):
    """Run complete, deterministic native-MuJoCo episodes of the training scene.

    This is an independent CPU physics evaluator, not the batched MuJoCo-Warp
    backend. It executes no optimizer and makes no DDS/hardware connection.
    Forces are applied to base_link for exactly .10s, in world coordinates.
    """
    import mujoco
    import torch
    from mjlab.scene import Scene
    from go2_rl_skills_v1.tasks.go2.marking import go2_marking_env_cfg
    from .abi import build_observation, action_targets, JOINT_LOWER, JOINT_UPPER
    from .reference import MotionReference, JOINT_NAMES, FOOT_NAMES
    from .task import MarkingTaskCfg

    cfg = go2_marking_env_cfg(play=True)
    model = Scene(cfg.scene, device="cpu").compile()
    cfg.sim.mujoco.apply(model)  # exact inherited walking-training options
    data, expected_data = mujoco.MjData(model), mujoco.MjData(model)
    names = [f"robot/{n}" for n in JOINT_NAMES]
    joint_ids = np.array([model.joint(n).id for n in names])
    q_ids, v_ids = model.jnt_qposadr[joint_ids], model.jnt_dofadr[joint_ids]
    base_id = model.body("robot/base_link").id
    terrain_id = model.body("terrain").id
    feet = np.array([model.geom(f"robot/{n}_foot_collision").id for n in FOOT_NAMES])
    feet_set = set(feet.tolist())
    actuator_ids = np.array([next(i for i in range(model.nu)
        if model.actuator_trnid[i, 0] == j) for j in joint_ids])
    effort_limits = np.array([23.5, 23.5, 45.] * 4)
    reference = MotionReference.load(reference_path)
    timing = MarkingTaskCfg()
    source_start = reference.sample(0.)
    reference_peak_clearance = float(reference.sample(reference.timestamps)["foot_height_errors"][:, 2].max())
    rng = np.random.default_rng(seed)
    scenarios = [None] * nominal_episodes
    if include_disturbances:
        scenarios += [(force, phase, axis, sign)
                      for force in (5., 10.) for phase in (.25, .50, .75)
                      for axis in (0, 1) for sign in (-1., 1.)]
    rows = []
    frames = []
    renderer = None
    if video_path:
        renderer = mujoco.Renderer(model, height=480, width=640)

    def roll(quat):
        w, x, y, z = quat
        return math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y))

    def rotate_yaw(quat, yaw):
        w, x, y, z = quat
        c, s = math.cos(yaw/2), math.sin(yaw/2)
        return np.array((c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w))

    try:
        for episode_index, disturbance in enumerate(scenarios):
            mujoco.mj_resetData(model, data)
            anchor = rng.uniform(-.05, .05, 2)
            yaw = rng.uniform(-math.pi, math.pi)
            data.qpos[:3] = cfg.scene.entities["robot"].init_state.pos
            data.qpos[:2] = anchor
            data.qpos[3:7] = rotate_yaw(source_start["base_quaternions_wxyz"], yaw)
            data.qpos[q_ids] = source_start["joint_positions"] + rng.uniform(-.025, .025, 12)
            mujoco.mj_forward(model, data)
            previous = np.zeros(12, np.float32)
            foot_previous = data.geom_xpos[feet].copy()
            samples = []
            fell = invalid = excursion = False
            push_steps = 0
            failure_reason = None
            first_xy = data.qpos[:2].copy()
            for step in range(round(timing.episode_duration_s / .02)):
                elapsed = step * .02
                phase = float(np.clip((elapsed - .5) / 6.45, 0., 1.))
                ref = reference.sample(phase * reference.duration)
                qref = ref["joint_positions"]
                quat = data.qpos[3:7]
                rotation = np.zeros(9)
                mujoco.mju_quat2Mat(rotation, quat)
                gravity = rotation.reshape(3, 3).T @ np.array((0., 0., -1.))
                obs = build_observation(data.qvel[3:6], gravity,
                        data.qpos[q_ids], data.qvel[v_ids], previous, qref, phase)
                with torch.inference_mode():
                    output = actor(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
                if not isinstance(output, torch.Tensor) or output.shape != (1, 12) or not torch.isfinite(output).all():
                    invalid = True
                    failure_reason = "invalid_policy_output"
                    break
                raw = output[0].detach().cpu().numpy()
                data.ctrl[actuator_ids] = action_targets(raw, qref)
                previous = np.clip(raw, -1., 1.)
                for substep in range(4):
                    data.xfrc_applied[:] = 0.
                    if disturbance:
                        force, push_phase, axis, sign = disturbance
                        push_start = .5 + push_phase * 6.45
                        t = elapsed + substep * .005
                        if push_start <= t < push_start + .10:
                            data.xfrc_applied[base_id, axis] = force * sign
                            push_steps += 1
                    mujoco.mj_step(model, data)
                    # A foot-intent flag never substitutes for measured contact.
                    for contact_index, contact in enumerate(data.contact):
                        if contact.dist <= model.geom_margin[contact.geom1] + model.geom_margin[contact.geom2]:
                            g1, g2 = int(contact.geom1), int(contact.geom2)
                            b1, b2 = model.geom_bodyid[[g1, g2]]
                            if (b1 == terrain_id and b2 != terrain_id and g2 not in feet_set) or (b2 == terrain_id and b1 != terrain_id and g1 not in feet_set):
                                contact_force = np.zeros(6)
                                mujoco.mj_contactForce(model, data, contact_index, contact_force)
                                if np.linalg.norm(contact_force[:3]) > 10.:
                                    fell = True
                                    failure_reason = "nonfoot_contact"
                if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
                    invalid = True
                    break
                measured = data.qpos[q_ids]
                metric_phase = float(np.clip((elapsed + .02 - .5) / 6.45, 0., 1.))
                ref = reference.sample(metric_phase * reference.duration)
                qref = ref["joint_positions"]
                excursion |= bool(np.any(measured < JOINT_LOWER - 1e-5) or np.any(measured > JOINT_UPPER + 1e-5))
                # Reference FK uses the task model and source pose, independently
                # of achieved feet, and is compared at the same elapsed time.
                expected_data.qpos[:] = data.qpos
                expected_data.qpos[:3] = ref["base_positions"]
                expected_data.qpos[3:7] = ref["base_quaternions_wxyz"]
                expected_data.qpos[q_ids] = qref
                mujoco.mj_forward(model, expected_data)
                foot_now = data.geom_xpos[feet].copy()
                grounded = ref["grounded"]
                slip = (foot_now[:, :2] - foot_previous[:, :2]) / .02
                foot_previous = foot_now
                source_height = expected_data.geom_xpos[feet[2], 2] - .022
                actual_height = foot_now[2, 2] - .022
                rotation = np.zeros(9)
                mujoco.mju_quat2Mat(rotation, data.qpos[3:7])
                tilt = math.acos(float(np.clip(rotation[8], -1., 1.)))
                if tilt > math.radians(70) or data.qpos[2] < .12:
                    fell = True
                    failure_reason = "tilt_or_low_base"
                samples.append({
                    "roll_error": math.atan2(math.sin(roll(data.qpos[3:7])-roll(ref["base_quaternions_wxyz"])), math.cos(roll(data.qpos[3:7])-roll(ref["base_quaternions_wxyz"]))),
                    "rl_error": measured[6:9] - qref[6:9],
                    "source_height": source_height, "height": actual_height,
                    "slip_square": float(np.mean(np.sum(slip[grounded]**2, axis=-1))) if np.any(grounded) else 0.,
                    "drift": float(np.linalg.norm(data.qpos[:2]-first_xy)),
                    "stand_rmse": float(np.sqrt(np.mean((measured-source_start["joint_positions"])**2))),
                    "gyro": float(np.linalg.norm(data.qvel[3:6])),
                    "dq_rms": float(np.sqrt(np.mean(data.qvel[v_ids]**2))),
                    "saturated": float(np.mean(np.abs(data.actuator_force[actuator_ids]) >= .99*effort_limits)),
                    "time": (step+1)*.02,
                })
                if renderer is not None and episode_index == 0 and step % 2 == 0:
                    renderer.update_scene(data)
                    frames.append(renderer.render().copy())
                if fell:
                    break
            # Failed records retain explicit finite sentinel metrics, never vanish
            # from the denominator or become non-standard JSON NaN values.
            final_window = [s for s in samples if s["time"] >= timing.episode_duration_s-.30-1e-8]
            completed = len(samples) == round(timing.episode_duration_s/.02) and not (fell or invalid or excursion)
            def rms(key):
                return float(np.sqrt(np.mean([np.asarray(s[key])**2 for s in samples]))) if samples else 1e6
            row = {"disturbed": disturbance is not None, "completed": completed,
                "fell": bool(fell), "failure_reason": failure_reason, "nan": bool(invalid), "hard_limit_excursion": bool(excursion),
                "roll_rmse": rms("roll_error"), "rl_joint_rmse": rms("rl_error"),
                "clearance_ratio": max((s["height"] for s in samples), default=0.) / max(reference_peak_clearance, 1e-6),
                "height_rmse": float(np.sqrt(np.mean([(s["height"]-s["source_height"])**2 for s in samples]))) if samples else 1e6,
                "support_slip_rms": float(np.sqrt(np.mean([s["slip_square"] for s in samples]))) if samples else 1e6,
                "xy_drift": max((s["drift"] for s in samples), default=1e6),
                "return_stance_joint_rmse": max((s["stand_rmse"] for s in final_window), default=1e6),
                "return_gyro_norm": max((s["gyro"] for s in final_window), default=1e6),
                "return_joint_speed_rms": max((s["dq_rms"] for s in final_window), default=1e6),
                "effort_saturation_fraction": float(np.mean([s["saturated"] for s in samples])) if samples else 1.,
                "steps": len(samples), "seed": seed, "episode_index": episode_index,
                "push": None if disturbance is None else {"force_n": disturbance[0], "source_phase": disturbance[1], "axis": "xy"[disturbance[2]], "sign": disturbance[3], "duration_s": .10, "applied_duration_s": push_steps*.005, "applied_impulse_ns": disturbance[0]*push_steps*.005}}
            rows.append(row)
    finally:
        if renderer:
            renderer.close()
    if video_path and frames:
        import imageio.v3 as iio
        iio.imwrite(video_path, np.stack(frames), fps=25)
    return {"backend": "native_mujoco_cpu", "episodes": rows, "report": evaluate_episodes(rows)}
