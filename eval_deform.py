"""Geometry metrics for animation under UNSEEN motions (no 3D ground truth needed).

For a trained model (log dir written by train.py) we skin the Gaussians with
  (a) GART's held-out motion clips in novel_poses/*.npy (AIST dance, walking, eating, fencing)
      -- none of these poses are used during training or by PALR's augmentation,
  (b) a synthetic limb-twist sweep (twist each limb joint by phi in {0.5, 1.0, 1.5} rad),
and report:
  strain_mean / strain_p95 : relative change of kNN edge lengths |d'-d|/d (K=8, unweighted)
  tear_rate                : fraction of edges stretched/compressed by > 25 %
  logdet_abs               : mean |log det F_i|  (0 = volume preserved)
  collapse_rate            : fraction of Gaussians with det F_i < 0.7
All of these are also given for "joint" Gaussians (max skinning weight < 0.8).
NB: the evaluation graph (K=8, unweighted, no subsampling) and the motions differ from the
training-time regulariser (K=6, affinity-weighted, random augmented poses).

Run from third_party/GART:  python ../../eval_deform.py --log_dir logs/palr_logs/palr_full/male-3-casual
"""
import argparse
import glob
import json
import os
import os.path as osp
import sys

REPO = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, REPO)
sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402
import palr.compat  # noqa: E402,F401  (must precede GART imports)
import torch  # noqa: E402

from palr.fitter import PALRFitter  # noqa: E402
from palr.losses import SMPL_TWIST_JOINTS, _aa_to_mat, _mat_to_aa, edge_strain, knn_graph  # noqa: E402
from train import smpl_path_for  # noqa: E402

K_EVAL = 8
TEAR = 0.25
COLLAPSE = 0.7


@torch.no_grad()
def frame_metrics(model, theta, mu_can, nn_idx, joint_mask, chunk=1):
    # NB: GART's get_rot_action only supports batch size 1, so we skin one pose at a time
    acc = {k: [] for k in ["strain", "strain_j", "logdet", "logdet_j"]}
    for s in range(0, len(theta), chunk):
        th = theta[s : s + chunk]
        mu, fr, *_ = model(th, torch.zeros(len(th), 3, device=th.device), additional_dict={}, active_sph_order=0)
        st = edge_strain(mu_can, mu, nn_idx)  # B,N,k
        ld = torch.log(torch.linalg.det(fr.float()).abs().clamp_min(1e-6))  # B,N
        acc["strain"].append(st.flatten().cpu())
        acc["strain_j"].append(st[:, joint_mask].flatten().cpu())
        acc["logdet"].append(ld.flatten().cpu())
        acc["logdet_j"].append(ld[:, joint_mask].flatten().cpu())
    acc = {k: torch.cat(v) for k, v in acc.items()}

    def summ(st, ld):
        q = st if st.numel() <= 5_000_000 else st[torch.randint(0, st.numel(), (5_000_000,))]
        return {
            "strain_mean": float(st.mean()),
            "strain_p95": float(torch.quantile(q, 0.95)),
            "tear_rate": float((st > TEAR).float().mean()),
            "logdet_abs": float(ld.abs().mean()),
            "collapse_rate": float((ld < np.log(COLLAPSE)).float().mean()),
        }

    out = summ(acc["strain"], acc["logdet"])
    out.update({f"joint_{k}": v for k, v in summ(acc["strain_j"], acc["logdet_j"]).items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", required=True)
    ap.add_argument("--novel_pose_dir", default="novel_poses")
    ap.add_argument("--skip", type=int, default=2)
    args = ap.parse_args()

    cfg_name = osp.basename(osp.dirname(args.log_dir.rstrip("/")))
    seq = osp.basename(args.log_dir.rstrip("/"))
    prof = glob.glob(osp.join(args.log_dir, "*.yaml"))[0]
    dev = torch.device("cuda:0")
    fitter = PALRFitter(log_dir=args.log_dir, profile_fn=prof, mode="human",
                        template_model_path=smpl_path_for(seq), device=dev)
    model = fitter.load_saved_model()
    model.eval()

    mu_can = model.get_x.detach()
    nn_idx = knn_graph(mu_can, K_EVAL)
    W, _ = model.template.forward(None, mu_can[None])
    W = W[0, :, : model.num_bones]
    if model._w_correction_dc.shape[-1] > 0:
        W = W + model._w_correction_dc
    joint_mask = W.max(-1).values < 0.8

    results = {"config": cfg_name, "seq": seq, "n_gaussians": int(model.N),
               "joint_fraction": float(joint_mask.float().mean())}

    # (a) unseen motion clips
    clips = {}
    for fn in sorted(glob.glob(osp.join(args.novel_pose_dir, "*.npy"))):
        poses = np.load(fn, allow_pickle=True)[:: args.skip]
        th = torch.from_numpy(poses).float().to(dev).reshape(-1, 24, 3)
        th[:, 0] = 0.0
        clips[osp.basename(fn)[:-4]] = frame_metrics(model, th, mu_can, nn_idx, joint_mask)
    results["motions"] = clips
    keys = next(iter(clips.values())).keys()
    results["motions_mean"] = {k: float(np.mean([c[k] for c in clips.values()])) for k in keys}

    # (b) synthetic limb-twist stress test from the canonical (da-)pose
    can = _mat_to_aa(model.template.canonical_pose.detach())  # 24,3
    can[0] = 0.0
    J = model.template.J_canonical[0]
    twist = {}
    for phi in [0.5, 1.0, 1.5]:
        R = _aa_to_mat(can.clone())[None].repeat(1, 1, 1, 1)
        for j, c in SMPL_TWIST_JOINTS.items():
            ax = (J[c] - J[j]) / (J[c] - J[j]).norm()
            R[:, j] = R[:, j] @ _aa_to_mat(ax[None] * phi)
        th = _mat_to_aa(R)
        twist[f"phi={phi}"] = frame_metrics(model, th, mu_can, nn_idx, joint_mask)
    results["twist"] = twist

    out = osp.join(args.log_dir, "deform_metrics.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["motions_mean"], indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
