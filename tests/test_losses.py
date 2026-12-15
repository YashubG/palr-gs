"""CPU unit tests for the PALR maths: python -m pytest tests -q"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from palr.losses import (  # noqa: E402
    _aa_to_mat, _mat_to_aa, edge_strain, isometry_loss, knn_graph,
    sample_augmented_poses, skinning_affinity, volume_loss,
)


def rand_rot(n):
    return _aa_to_mat(torch.randn(n, 3) * 0.8)


def test_rodrigues_roundtrip():
    aa = torch.randn(500, 3)
    aa = aa / aa.norm(dim=-1, keepdim=True) * torch.rand(500, 1) * 3.0
    R = _aa_to_mat(aa)
    assert torch.allclose(R @ R.transpose(-1, -2), torch.eye(3).expand(500, 3, 3), atol=1e-5)
    assert torch.allclose(_aa_to_mat(_mat_to_aa(R)), R, atol=1e-4)


def test_knn_excludes_self():
    x = torch.randn(300, 3)
    idx = knn_graph(x, 5)
    assert idx.shape == (300, 5)
    assert not (idx == torch.arange(300)[:, None]).any()
    d = torch.cdist(x, x); d.fill_diagonal_(float("inf"))
    assert torch.equal(idx[:, 0], d.argmin(1))


def test_isometry_zero_for_rigid_motion():
    x = torch.randn(400, 3)
    idx = knn_graph(x, 6)
    R = rand_rot(1)[0]
    y = (x @ R.T + torch.tensor([1.0, -2.0, 0.5]))[None]
    assert isometry_loss(x, y, idx) < 1e-8
    assert isometry_loss(x, 1.1 * y, idx) > 1e-3  # scaling is penalised
    assert torch.allclose(edge_strain(x, 1.1 * y, idx).mean(), torch.tensor(0.1), atol=1e-3)


def test_isometry_gradient_flows():
    x = torch.randn(200, 3)
    idx = knn_graph(x, 4)
    y = (x * 1.2).clone().requires_grad_(True)
    isometry_loss(x, y[None], idx).backward()
    assert y.grad.abs().sum() > 0


def test_affinity_downweights_cross_bone_edges():
    W = torch.zeros(4, 2); W[:2, 0] = 1; W[2:, 1] = 1
    idx = torch.tensor([[1], [0], [3], [0]])
    a = skinning_affinity(W, idx, 0.2)
    assert a[0, 0] == 1 and a[3, 0] < 1e-10
    assert torch.all(skinning_affinity(W, idx, 0.0) == 1)


def test_volume_loss_detects_lbs_candy_wrapper():
    # LBS blend of two rotations about the same axis by +/- phi/2 -> det = cos^2(phi/2)
    for phi in [0.5, 1.0, 2.0]:
        Ra = _aa_to_mat(torch.tensor([[0, 0, phi / 2]]))
        Rb = _aa_to_mat(torch.tensor([[0, 0, -phi / 2]]))
        F = 0.5 * (Ra + Rb)
        det = torch.linalg.det(F)
        assert torch.allclose(det, torch.tensor([math.cos(phi / 2) ** 2]), atol=1e-5)
        assert torch.allclose(volume_loss(F[None]), torch.log(det).square(), atol=1e-5)
    assert volume_loss(rand_rot(10)[None]) < 1e-10  # pure rotations keep volume


def test_pose_augmentation_shapes_and_twist():
    theta = torch.zeros(2, 24, 3)
    J = torch.randn(24, 3)
    out = sample_augmented_poses(theta, J, sigma=0.0, twist_max=1.0, n_samples=3)
    assert out.shape == (6, 24, 3)
    assert torch.all(out[:, 0] == 0)  # root untouched
    # with sigma=0 the twist of joint 18 (elbow) is about the elbow->wrist axis
    ax = (J[20] - J[18]); ax = ax / ax.norm()
    a = out[:, 18]
    nz = a.norm(dim=-1) > 1e-4
    cos = (a[nz] / a[nz].norm(dim=-1, keepdim=True)) @ ax
    assert torch.allclose(cos.abs(), torch.ones_like(cos), atol=1e-4)
    out2 = sample_augmented_poses(theta, J, sigma=0.3, twist_max=0.0)
    assert out2[:, 1:].abs().sum() > 0
