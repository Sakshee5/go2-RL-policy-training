"""Physical robustness coverage, specified before adding tap randomization."""
import torch
from go2_rl_skills_v1.tasks.go2.tap import go2_tap_cyclic_env_cfg


def test_training_varies_contact_friction_and_motor_response_without_changing_play():
    from mjlab.envs import ManagerBasedRlEnv
    play = go2_tap_cyclic_env_cfg(play=True)
    cfg = go2_tap_cyclic_env_cfg()
    assert 'tap_friction' not in play.events
    assert 'tap_gains' not in play.events
    assert 'tap_friction' in cfg.events
    assert 'tap_gains' in cfg.events
    cfg.scene.num_envs = 8
    env = ManagerBasedRlEnv(cfg, device='cpu')
    try:
        obs, _ = env.reset()
        friction = env.sim.model.geom_friction[..., 0]
        # Both sides share the sample, including if contact priorities change.
        assert friction.shape[0] == 8
        assert friction.min() >= .3 and friction.max() <= .8
        assert friction[:, 0].std() > .01
        torch.testing.assert_close(friction, friction[:, :1].expand_as(friction))
        default = env.sim.get_default_field('actuator_gainprm')[:, 0]
        ratios = env.sim.model.actuator_gainprm[..., 0] / default
        assert ratios.min() >= .8 and ratios.max() <= 1.2
        assert ratios.std() > .01
        torch.testing.assert_close(ratios, ratios[:, :1].expand_as(ratios))
        assert obs['actor'].shape == (8, 56)
        assert obs['critic'].shape == (8, 63)
        for _ in range(4):
            obs, rewards, _, _, _ = env.step(torch.zeros(8, 12))
            assert torch.isfinite(obs['actor']).all()
            assert torch.isfinite(rewards).all()
    finally:
        env.close()
