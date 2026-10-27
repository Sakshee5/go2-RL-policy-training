"""Known physical rotations independently verify the deployment observation ABI."""
import math

import pytest
import torch

from dog_training_deploy.go2.locomotion_runtime import projected_gravity_from_imu


@pytest.mark.parametrize("axis,angle", [
    ((1, 0, 0), 0),
    ((1, 0, 0), math.pi / 2),
    ((1, 0, 0), -math.pi / 2),
    ((0, 1, 0), math.pi / 2),
    ((0, 1, 0), -math.pi / 2),
    ((1, 0, 0), math.pi),
    ((0, 1, 0), math.pi),
])
def test_projected_gravity_matches_transposed_rotation_matrix(axis, angle):
    # Standard active rotation matrices, independently of the quaternion helper.
    """Check known physical rotations independently; a gravity sign or quaternion convention error corrupts every policy observation."""
    cosine, sine = math.cos(angle), math.sin(angle)
    if axis == (1, 0, 0):
        rotation = torch.tensor([[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]])
    else:
        rotation = torch.tensor([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]])
    expected = rotation.T @ torch.tensor([0.0, 0.0, -1.0])
    quaternion = torch.tensor([math.cos(angle / 2), *(component * math.sin(angle / 2) for component in axis)])
    for sign in (1, -1):
        actual = projected_gravity_from_imu(sign * quaternion)
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-7)
        torch.testing.assert_close(torch.linalg.vector_norm(actual), torch.tensor(1.0), atol=2e-7, rtol=2e-7)
