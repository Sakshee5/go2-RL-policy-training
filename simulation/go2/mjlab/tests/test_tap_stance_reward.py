"""Standing reward behavior specified before the return-pose refinement."""
from types import SimpleNamespace
import pytest
import torch
from go2_rl_skills_v1.tasks.go2 import tap_terms
from go2_rl_skills_v1.tasks.go2 import tap


def test_stance_cost_discourages_spread_supports_only_when_the_paw_is_down():
    target = torch.zeros(1,12)
    heights = torch.zeros(1,4)
    term = SimpleNamespace(joint_ids=torch.arange(12), reference_q=lambda: target,
                           foot_heights=lambda: heights)
    data = SimpleNamespace(joint_pos=target.clone())
    env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda _: term),
                          scene={"robot": SimpleNamespace(data=data)})
    assert tap_terms.tap_stance_cost(env).item() == 0.
    data.joint_pos[:] = .2
    assert tap_terms.tap_stance_cost(env).item() == pytest.approx(4.)
    heights[:,1] = .045
    assert tap_terms.tap_stance_cost(env).item() == 0.
