"""PALR on top of GART's TGFitter.

The only change to the baseline is an extra term in the 3D regulariser:
    L = L_GART + lambda_iso * L_iso(theta~) + lambda_vol * L_vol(theta~)
where theta~ are augmented (unseen) poses drawn around the current training pose.
With LAMBDA_ISO = LAMBDA_VOL = 0 the fitter is exactly the GART baseline.
"""
from __future__ import annotations

import logging

import torch

from solver import TGFitter  # GART (third_party/GART must be on sys.path / cwd)

from .losses import (
    isometry_loss,
    knn_graph,
    sample_augmented_poses,
    skinning_affinity,
    volume_loss,
)

PALR_DEFAULTS = dict(
    LAMBDA_ISO=0.0,  # isometry (local rigidity) weight
    LAMBDA_VOL=0.0,  # volume preservation weight
    PALR_K=6,  # neighbours per Gaussian
    PALR_TAU=0.2,  # skinning-affinity bandwidth (<=0: unweighted)
    PALR_SIGMA=0.25,  # pose noise std (rad)
    PALR_TWIST=1.2,  # max twist about bone axis (rad); 0 disables
    PALR_N_POSES=1,  # augmented poses per step
    PALR_START=300,  # first step at which PALR is active
    PALR_EVERY=1,  # apply every n steps
    PALR_GRAPH_REFRESH=100,  # rebuild kNN graph every n steps (and whenever N changes)
    PALR_MAX_NODES=60000,  # random subset of Gaussians used per step (speed)
)


class PALRFitter(TGFitter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for k, v in PALR_DEFAULTS.items():
            if not hasattr(self, k):
                setattr(self, k, v)
        self._palr_step = 0
        self._palr_graph = None
        self._palr_graph_N = -1
        self._palr_graph_step = -(10**9)
        self._last_theta = None
        logging.info(
            "PALR config: "
            + ", ".join(f"{k}={getattr(self, k)}" for k in PALR_DEFAULTS)
        )

    @property
    def palr_enabled(self) -> bool:
        return (self.LAMBDA_ISO > 0) or (self.LAMBDA_VOL > 0)

    # remember the training pose of the current step
    def _fit_step(self, model, data_pack, *args, **kwargs):
        pose_base, pose_rest = data_pack[3], data_pack[4]
        self._last_theta = torch.cat([pose_base, pose_rest], 1).detach()
        return super()._fit_step(model, data_pack, *args, **kwargs)

    def _get_graph(self, model, sub_idx):
        xyz = model.get_x.detach()[sub_idx]
        need = (
            self._palr_graph is None
            or self._palr_graph_N != model.N
            or self._palr_step - self._palr_graph_step >= self.PALR_GRAPH_REFRESH
        )
        if need:
            nn_idx = knn_graph(xyz, self.PALR_K)
            W, _ = model.template.forward(None, xyz[None])
            W = W[0, :, : model.num_bones].detach()
            aff = skinning_affinity(W, nn_idx, self.PALR_TAU)
            self._palr_graph = (sub_idx, nn_idx, aff)
            self._palr_graph_N = model.N
            self._palr_graph_step = self._palr_step
        return self._palr_graph

    def palr_loss(self, model):
        dev = model.get_x.device
        zero = torch.zeros((), device=dev)
        if self._last_theta is None:
            return zero, zero
        N = model.N
        # node subset (kept fixed between graph refreshes so indices stay valid)
        if (
            self._palr_graph is None
            or self._palr_graph_N != N
            or self._palr_step - self._palr_graph_step >= self.PALR_GRAPH_REFRESH
        ):
            if N > self.PALR_MAX_NODES:
                sub_idx = torch.randperm(N, device=dev)[: self.PALR_MAX_NODES]
            else:
                sub_idx = torch.arange(N, device=dev)
        else:
            sub_idx = self._palr_graph[0]
        sub_idx, nn_idx, aff = self._get_graph(model, sub_idx)

        theta = sample_augmented_poses(
            self._last_theta.to(dev),
            model.template.J_canonical[0].to(dev),
            sigma=self.PALR_SIGMA,
            twist_max=self.PALR_TWIST,
            n_samples=self.PALR_N_POSES,
        )
        mu_can = model.get_x[sub_idx]
        l_iso, l_vol = zero, zero
        # GART's forward only supports batch size 1 (get_rot_action writes into an expanded tensor)
        for b in range(theta.shape[0]):
            trans = torch.zeros(1, 3, device=dev)
            mu, frame, _, _, _, _ = model(theta[b : b + 1], trans, additional_dict={}, active_sph_order=0)
            if self.LAMBDA_ISO > 0:
                l_iso = l_iso + isometry_loss(mu_can, mu[:, sub_idx], nn_idx, aff) / theta.shape[0]
            # frame = R_blend @ R_can and det(R_can)=1, so det(frame) = det(R_blend)
            if self.LAMBDA_VOL > 0:
                l_vol = l_vol + volume_loss(frame[:, sub_idx]) / theta.shape[0]
        return l_iso, l_vol

    def compute_reg3D(self, model):
        reg_loss, details = super().compute_reg3D(model)
        self._palr_step += 1
        if (
            self.palr_enabled
            and model.training
            and self._palr_step >= self.PALR_START
            and self._palr_step % self.PALR_EVERY == 0
        ):
            l_iso, l_vol = self.palr_loss(model)
            reg_loss = reg_loss + self.LAMBDA_ISO * l_iso + self.LAMBDA_VOL * l_vol
            details["palr_iso"] = l_iso.detach()
            details["palr_vol"] = l_vol.detach()
        return reg_loss, details
