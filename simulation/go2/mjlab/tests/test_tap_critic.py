"""Training-only drift information; specified before adding the critic term."""
from types import SimpleNamespace
import torch
from go2_rl_skills_v1.tasks.go2 import tap_terms
from go2_rl_skills_v1.tasks.go2 import tap


def test_critic_sees_accumulated_drift_without_recapturing_pending_anchors():
    feet = torch.zeros(2, 4, 3)
    feet[:, 0, 0] = .04
    anchor = torch.zeros(2, 4, 2)
    pending = torch.tensor([False, True])
    term = SimpleNamespace(foot_site_ids=torch.arange(4), stance_feet_xy=anchor,
        foot_anchor_pending=pending, reference_xy=lambda: torch.zeros(2, 2))
    data = SimpleNamespace(site_pos_w=feet, root_link_lin_vel_b=torch.tensor([[.12, 0., 0.]]*2),
        root_link_pos_w=torch.tensor([[.03, 0., .295]]*2))
    env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda _: term),
        scene={"robot": SimpleNamespace(data=data)})
    state = tap_terms.tap_critic_state(env)
    torch.testing.assert_close(state[0], torch.tensor([2., 0., 0., 1., 0., 0., 1.]))
    torch.testing.assert_close(state[1], torch.tensor([0., 0., 0., 1., 0., 0., 1.]))
    assert pending.tolist() == [False, True]
    assert not anchor.any()


def test_real_cpu_rollout_keeps_actor_abi_and_adds_finite_critic_state():
    from mjlab.envs import ManagerBasedRlEnv
    cfg = tap.go2_tap_cyclic_env_cfg(play=True)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (1, 56)
        assert obs["critic"].shape == (1, 63)
        assert env.action_manager.get_term("correction").foot_anchor_pending.item()
        obs, _, _, _, _ = env.step(torch.zeros(1, 12))
        assert torch.isfinite(obs["critic"]).all()
        torch.testing.assert_close(obs["critic"][:, :56], obs["actor"])
    finally:
        env.close()


def test_cyclic_reset_places_reference_supports_on_the_ground():
    from mjlab.envs import ManagerBasedRlEnv
    from robot_types.reference import MotionReference
    cfg = tap.go2_tap_cyclic_env_cfg(play=True)
    ref = MotionReference.load(cfg.actions["correction"].reference_path).sample(0.)
    torch.testing.assert_close(torch.tensor(cfg.scene.entities["robot"].init_state.pos),
        torch.tensor(ref["base_positions"], dtype=torch.float32))
    assert tap.go2_tap_env_cfg(play=True).scene.entities["robot"].init_state.pos[2] == .32
    cfg.events["reset_joints"].params["position_range"] = (0., 0.)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        term = env.action_manager.get_term("correction")
        heights = env.scene["robot"].data.site_pos_w[:, term.foot_site_ids, 2] - .022
        assert heights.abs().max().item() < .0003
    finally:
        env.close()


def test_cyclic_tap_targets_match_native_evaluator_and_preserve_single_tap_scale(monkeypatch):
    from mjlab.envs import ManagerBasedRlEnv
    from go2_rl_skills_v1.task_families.reference_tracking.abi import action_targets, STANDING_Q
    cfg=tap.go2_tap_cyclic_env_cfg(play=True)
    assert cfg.actions['correction'].action_scale==.4
    assert tap.go2_tap_env_cfg(play=True).actions['correction'].action_scale==.25
    env=ManagerBasedRlEnv(cfg,device='cpu')
    try:
        env.reset();term=env.action_manager.get_term('correction');captured=[]
        monkeypatch.setattr(term.robot,'set_joint_position_target',lambda target,**kwargs:captured.append(target.clone()))
        term.process_actions(torch.ones(1,12)*2);term.apply_actions()
        expected=action_targets(torch.ones(1,12).numpy()*2,STANDING_Q,action_scale=.4)
        torch.testing.assert_close(captured[0],torch.tensor(expected))
    finally:env.close()
