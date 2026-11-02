"""Segmented tap clock and variable episode counts, specified before implementation."""
from dataclasses import replace
import numpy as np
import torch
import pytest
from mjlab.envs import ManagerBasedRlEnv
from go2_rl_skills_v1.tasks.go2.tap import go2_tap_cyclic_env_cfg
from go2_rl_skills_v1.task_families.reference_tracking.task import ReferenceEpisode


def test_tap_loop_does_not_repeat_entry_or_return_to_neutral():
    cfg = go2_tap_cyclic_env_cfg(play=True)
    timing = cfg.actions["correction"].timing
    assert timing.cycle_count == 5
    assert timing.loop_start_s == pytest.approx(.6)
    assert timing.loop_end_s == pytest.approx(1.4)
    episode = ReferenceEpisode.load(cfg.actions["correction"].reference_path, timing)
    initial = episode.sample(0.)["reference"]["joint_positions"]
    shifted = episode.sample(timing.entry_hold_s+.6)["reference"]["joint_positions"]
    assert not np.allclose(initial, shifted, atol=.01)
    for cycle in range(1,5):
        boundary = timing.cycle_window(cycle)[0]
        left = episode.sample(boundary-1e-6)["reference"]["joint_positions"]
        right = episode.sample(boundary+1e-6)["reference"]["joint_positions"]
        np.testing.assert_allclose(left, right, atol=1e-5)
        np.testing.assert_allclose(right, shifted, atol=1e-5)
    np.testing.assert_allclose(episode.sample(timing.episode_duration_s-.1)["reference"]["joint_positions"],initial)


def test_parallel_episodes_choose_counts_and_exit_at_their_own_boundary():
    cfg = go2_tap_cyclic_env_cfg(play=False)
    cfg.scene.num_envs = 16
    assert cfg.actions["correction"].cycle_count_range == (3,10)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        term = env.action_manager.get_term("correction")
        counts = term.cycle_counts.clone()
        assert counts.min() >= 3 and counts.max() <= 10
        assert counts.unique().numel() > 1
        for index, count in enumerate(counts.tolist()):
            timing = replace(term.timing, cycle_count=count)
            # Early exit, mid-return, and final hold must match a scalar clock.
            episode = ReferenceEpisode.load(term.cfg.reference_path,timing)
            for elapsed in (1.1+count*.8+.2, timing.episode_duration_s-.1):
                tick = round(elapsed/.02)
                env.episode_length_buf[index] = tick
                expected = episode.sample(tick*.02)
                np.testing.assert_allclose(term.reference_q()[index].cpu(), expected["reference"]["joint_positions"],atol=1e-5)
                assert term.phase()[index].item() == pytest.approx(expected["phase"],abs=1e-6)
        env.episode_length_buf[:] = term.episode_steps()-1
        assert not term.time_out().any()
        env.episode_length_buf[:] += 1
        assert term.time_out().all()
        assert cfg.terminations["time_out"].time_out
        torch.testing.assert_close(term.cycle_counts,counts)
        env.reset(env_ids=torch.tensor([0],device=env.device))
        torch.testing.assert_close(term.cycle_counts[1:], counts[1:])
    finally:
        env.close()
