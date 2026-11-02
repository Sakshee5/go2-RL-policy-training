"""Generic action export behavior specified before implementation."""
import hashlib
import json
import torch
import pytest
from go2_description import marking_reference
from robot_types.reference_policy import ReferencePlaybackCfg, validate_reference_policy_metadata
from go2_rl_skills_v1.task_families.reference_tracking.export import export_reference_policy

class Actor(torch.nn.Module):
    def forward(self, observation:torch.Tensor)->torch.Tensor:
        return observation[:,:12]*.1


def test_named_bundle_export_is_validated_and_preserves_actor_and_reference(tmp_path):
    path=export_reference_policy(Actor(),tmp_path/'bundle',marking_reference(),action_name='test_action',
        timing=ReferencePlaybackCfg(source_duration=4.3,cycle_count=3,cycle_hold_s=.3),playback_mode='cyclic')
    meta=json.loads((path/'metadata.json').read_text());provenance=json.loads((path/'provenance.json').read_text())
    validated=validate_reference_policy_metadata(meta,path/'reference.npz',provenance)
    assert validated.action_name == 'test_action'
    assert validated.timing.cycle_count == 3
    assert path == tmp_path / "bundle"
    assert {item.name for item in path.iterdir()} == {
        "policy.yaml", "model.ts", "metadata.json", "reference.npz", "provenance.json"
    }
    assert meta["format_version"] == 1
    assert meta["obs_dim"] == 56 and meta["action_dim"] == 12
    assert meta["observation_normalization"] == "none"
    assert (path / "reference.npz").read_bytes() == marking_reference().read_bytes()
    x=torch.randn(3,56)
    torch.testing.assert_close(torch.jit.load(str(path/'model.ts'))(x),Actor()(x))
    assert hashlib.sha256((path/'reference.npz').read_bytes()).hexdigest() == meta['source_sha256']


def test_bad_actor_does_not_leave_a_deployable_looking_partial_bundle(tmp_path):
    class Bad(torch.nn.Module):
        def forward(self, observation): return observation[:,:11]
    with pytest.raises(ValueError, match="Nx12"):
        export_reference_policy(Bad(),tmp_path/'bad',marking_reference(),action_name='bad',
           timing=ReferencePlaybackCfg(source_duration=4.3))
    assert not (tmp_path/'bad').exists()


def test_segmented_export_validates_seam_and_preserves_clock(tmp_path):
    from go2_rl_skills_v1.tasks.go2.tap import TAP_REFERENCE
    timing=ReferencePlaybackCfg(source_duration=1.9,loop_start_s=.6,loop_end_s=1.4,cycle_count=5)
    path=export_reference_policy(Actor(),tmp_path/'loop',TAP_REFERENCE,action_name='tap',timing=timing,playback_mode='cyclic')
    meta=json.loads((path/'metadata.json').read_text())
    provenance=json.loads((path/'provenance.json').read_text())
    result=validate_reference_policy_metadata(meta,path/'reference.npz',provenance)
    assert result.timing.loop_start_s == .6
    assert result.timing.episode_duration_s == pytest.approx(6.35)
    # A raised foot cannot be the loop's return seam.
    meta['loop_end_s']=.9
    with pytest.raises(ValueError,match='loop'):
        validate_reference_policy_metadata(meta,path/'reference.npz',provenance)


@pytest.mark.parametrize("scale", [.35, .4])
def test_extended_export_declares_v2_and_keeps_pd_gains(tmp_path, scale):
    import yaml
    path=export_reference_policy(Actor(),tmp_path/'extended',marking_reference(),action_name='tap',
        timing=ReferencePlaybackCfg(source_duration=4.3),playback_mode='once',action_scale=scale)
    manifest=yaml.safe_load((path/'policy.yaml').read_text());meta=json.loads((path/'metadata.json').read_text())
    assert manifest['action_adapter']=='go2_reference_correction_v2'
    assert meta['action_scale']==scale
    assert meta['kp']==[20.,20.,40.]*4
    validate_reference_policy_metadata(meta,path/'reference.npz',json.loads((path/'provenance.json').read_text()),action_adapter=manifest['action_adapter'])
