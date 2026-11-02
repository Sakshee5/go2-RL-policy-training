"""Reward behavior checks written before adding tap lift shaping."""
from types import SimpleNamespace
import pytest
import torch
from go2_rl_skills_v1.tasks.go2 import tap_terms
from go2_rl_skills_v1.tasks.go2 import tap


def test_tap_rewards_lifted_front_right_contact_and_keeps_supports(monkeypatch):
    expected_height = torch.tensor([[0., .045, 0., 0.]])
    term = SimpleNamespace(foot_heights=lambda: expected_height,
                          grounded=lambda: torch.tensor([[True,False,True,True]]))
    env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda _: term))
    contact = torch.tensor([[1.,0.,1.,1.]])
    monkeypatch.setattr(tap.mdp, "foot_contact", lambda *_: contact)
    correct = tap_terms.tap_contact_tracking(env, "feet")
    contact[:, 1] = 1.
    assert tap_terms.tap_contact_tracking(env, "feet") < correct
    expected_height[:, 1] = 0.
    assert tap_terms.tap_contact_tracking(env, "feet") == correct
    contact[:, 0] = 0.
    assert tap_terms.tap_contact_tracking(env, "feet") < correct


def test_tap_body_height_prefers_authored_standing_height_to_a_crouch():
    data = SimpleNamespace(root_link_pos_w=torch.tensor([[0.,0.,.295]]))
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})
    upright = tap_terms.tap_body_height_tracking(env)
    data.root_link_pos_w[:, 2] = .24
    assert tap_terms.tap_body_height_tracking(env) < upright
    assert upright.item() == pytest.approx(1.)
