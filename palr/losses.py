"""Core maths of PALR (pure PyTorch, no CUDA extensions needed).

Notation (matches the report):
    mu_i      canonical centre of Gaussian i                      (N,3)
    mu'_i     centre after skinning to pose theta                 (B,N,3)
    F_i       3x3 linear part of Gaussian i's blended transform   (B,N,3,3)
    W_i       skinning weights of Gaussian i                      (N,J)
    E         k-nearest-neighbour graph in canonical space

    L_iso = sum_{(i,j) in E} a_ij * ((|mu'_i - mu'_j| - d_ij) / (d_ij + eps))^2 / sum a_ij
    L_vol = mean_i (log |det F_i|)^2
    a_ij  = exp(-|W_i - W_j|^2 / tau^2)        (skinning affinity)
"""
from __future__ import annotations

import math
import torch

try:  # fast CUDA kNN when pytorch3d is available (it is inside the GART env)
    from pytorch3d.ops import knn_points as _p3d_knn
except Exception:  # pragma: no cover - CPU / test fallback
    _p3d_knn = None


@torch.no_grad()
def knn_graph(x: torch.Tensor, k: int, chunk: int = 4096) -> torch.Tensor:
    """Return (N,k) indices of the k nearest neighbours of every point (self excluded)."""
    n = x.shape[0]
    k = min(k, n - 1)
    if _p3d_knn is not None and x.is_cuda:
        _, idx, _ = _p3d_knn(x[None].float(), x[None].float(), K=k + 1, return_nn=False)
        return idx[0, :, 1:]
    out = []
    for s in range(0, n, chunk):
        d = torch.cdist(x[s : s + chunk].float(), x.float())
        d[torch.arange(d.shape[0]), torch.arange(s, s + d.shape[0])] = float("inf")
        out.append(d.topk(k, dim=1, largest=False).indices)
    return torch.cat(out, 0)


@torch.no_grad()
def skinning_affinity(W: torch.Tensor, nn_idx: torch.Tensor, tau: float) -> torch.Tensor:
    """a_ij = exp(-||W_i - W_j||^2 / tau^2); tau<=0 disables weighting (all ones)."""
    if tau <= 0:
        return torch.ones(nn_idx.shape, device=W.device, dtype=W.dtype)
    diff = W[:, None, :] - W[nn_idx]  # N,k,J
    return torch.exp(-(diff.square().sum(-1)) / (tau * tau))


def _edge_lengths(x: torch.Tensor, nn_idx: torch.Tensor) -> torch.Tensor:
    # x: (...,N,3) -> (...,N,k)
    return (x[..., :, None, :] - x[..., nn_idx, :]).norm(dim=-1)


def isometry_loss(
    mu_can: torch.Tensor,
    mu_posed: torch.Tensor,
    nn_idx: torch.Tensor,
    affinity: torch.Tensor | None = None,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Affinity-weighted relative edge-length change between canonical and posed space."""
    d0 = _edge_lengths(mu_can, nn_idx).detach()  # rest lengths are targets
    d1 = _edge_lengths(mu_posed, nn_idx)  # B,N,k
    r = (d1 - d0[None]) / (d0[None] + eps)
    if affinity is None:
        return r.square().mean()
    a = affinity[None].expand_as(r)
    return (a * r.square()).sum() / a.sum().clamp_min(1e-8)


def volume_loss(F: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Penalise local volume change of the blended linear transform: (log|det F|)^2."""
    det = torch.linalg.det(F.float())
    return torch.log(det.abs().clamp_min(eps)).square().mean()


@torch.no_grad()
def edge_strain(mu_can, mu_posed, nn_idx, eps: float = 1e-4) -> torch.Tensor:
    """Per-edge relative strain |d'-d|/d (used for evaluation)."""
    d0 = _edge_lengths(mu_can, nn_idx)
    d1 = _edge_lengths(mu_posed, nn_idx)
    return (d1 - d0[None]).abs() / (d0[None] + eps)


# ---------------------------------------------------------------------------
# Pose augmentation
# ---------------------------------------------------------------------------
# SMPL joint ids: 1 L_hip 2 R_hip 4 L_knee 5 R_knee 16 L_shoulder 17 R_shoulder
# 18 L_elbow 19 R_elbow 20 L_wrist 21 R_wrist ; child joints used for bone axes.
SMPL_TWIST_JOINTS = {1: 4, 2: 5, 4: 7, 5: 8, 16: 18, 17: 19, 18: 20, 19: 21, 20: 22, 21: 23}


def _aa_to_mat(aa: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula, (...,3) -> (...,3,3)."""
    angle = aa.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    axis = aa / angle
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    K = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*aa.shape[:-1], 3, 3)
    eye = torch.eye(3, device=aa.device, dtype=aa.dtype).expand_as(K)
    s, c = torch.sin(angle)[..., None], torch.cos(angle)[..., None]
    return eye + s * K + (1 - c) * (K @ K)


def _mat_to_aa(R: torch.Tensor) -> torch.Tensor:
    """Inverse Rodrigues, robust enough for |angle| < pi - 1e-3."""
    cos = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6)
    angle = torch.acos(cos)
    v = torch.stack(
        [R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1
    )
    scale = angle / (2 * torch.sin(angle)).clamp_min(1e-8)
    return v * scale[..., None]


@torch.no_grad()
def sample_augmented_poses(
    theta: torch.Tensor,
    joints_rest: torch.Tensor,
    sigma: float = 0.25,
    twist_max: float = 1.2,
    n_samples: int = 1,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw unseen poses around training poses.

    theta:       (B,24,3) training poses (axis-angle, SMPL order). Root is kept.
    joints_rest: (24,3) rest joints, used to get bone axes for twist augmentation.
    sigma:       std (rad) of isotropic axis-angle noise on body joints 1..23.
    twist_max:   max |twist| (rad) about the bone axis for limb joints (0 disables).
    returns      (B*n_samples, 24, 3)
    """
    th = theta.repeat(n_samples, 1, 1).clone()
    B = th.shape[0]
    dev, dt = th.device, th.dtype
    R = _aa_to_mat(th)  # B,24,3,3
    if sigma > 0:
        noise = torch.randn(B, 23, 3, device=dev, dtype=dt, generator=generator) * sigma
        R[:, 1:] = R[:, 1:] @ _aa_to_mat(noise)
    if twist_max > 0:
        for j, c in SMPL_TWIST_JOINTS.items():
            axis = joints_rest[c] - joints_rest[j]
            axis = axis / axis.norm().clamp_min(1e-8)
            phi = (torch.rand(B, 1, device=dev, dtype=dt, generator=generator) * 2 - 1) * twist_max
            R[:, j] = R[:, j] @ _aa_to_mat(axis[None].to(dt) * phi)
    return _mat_to_aa(R)
