"""Train (and evaluate) GART baseline or GART+PALR on one People-Snapshot subject.

Run from inside third_party/GART (setup.sh does this for you):
    python ../../train.py --config baseline --seq male-3-casual
    python ../../train.py --config palr_full --seq male-3-casual

--config names a file in <repo>/profiles/<config>.yaml containing only PALR keys
(plus any GART overrides). It is merged on top of GART's people_30s profile.
"""
import argparse
import glob
import json
import logging
import os
import os.path as osp
import sys

REPO = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, REPO)
sys.path.insert(0, os.getcwd())  # GART root

import palr.compat  # noqa: E402,F401  (must precede GART imports)
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from palr.fitter import PALRFitter  # noqa: E402
from tools.gpu_monitor import GPUMonitor, update_json  # noqa: E402

import solver as gart_solver  # noqa: E402
from viz_utils import viz_human_all  # noqa: E402


def merged_profile(config, base, out_dir):
    base_cfg = OmegaConf.load(base)
    over = OmegaConf.load(osp.join(REPO, "profiles", f"{config}.yaml"))
    cfg = OmegaConf.merge(base_cfg, over)
    os.makedirs(out_dir, exist_ok=True)
    path = osp.join(out_dir, f"{config}.yaml")
    OmegaConf.save(cfg, path)
    return path


def smpl_path_for(seq):
    if seq.startswith("female"):
        return "./data/smpl_model/SMPL_FEMALE.pkl"
    if seq.startswith("male"):
        return "./data/smpl_model/SMPL_MALE.pkl"
    return "./data/smpl_model/SMPL_NEUTRAL.pkl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baseline")
    ap.add_argument("--seq", default="male-3-casual")
    ap.add_argument("--base_profile", default="./profiles/people/people_30s.yaml")
    ap.add_argument("--logbase", default="palr_logs")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no_eval", action="store_true", help="skip PSNR/SSIM/LPIPS test (slow TTO)")
    ap.add_argument("--viz", action="store_true", help="render GIFs incl. novel-pose animations")
    ap.add_argument("--retrain", action="store_true", help="ignore an existing checkpoint and train again")
    args = ap.parse_args()

    log_dir = osp.join("logs", args.logbase, f"{args.config}", args.seq)
    prof = merged_profile(args.config, args.base_profile, osp.join("logs", args.logbase, "_profiles"))
    extra = {} if args.seed is None else {"SEED": args.seed}
    fitter = PALRFitter(
        log_dir=log_dir,
        profile_fn=prof,
        mode="human",
        template_model_path=smpl_path_for(args.seq),
        device=torch.device("cuda:0"),
        FAST_TRAINING=True,
        **extra,
    )
    res_fn = osp.join(log_dir, "resources.json")
    update_json(res_fn, {"config": args.config, "seq": args.seq})

    data_provider, _ = fitter.prepare_real_seq(args.seq, "people_snapshot", split="train")
    ckpt, poses = osp.join(log_dir, "model.pth"), osp.join(log_dir, "training_poses.pth")
    prev = json.load(open(res_fn)) if osp.exists(res_fn) else {}
    if not args.retrain and osp.exists(ckpt) and osp.exists(poses) and "train_seconds" in prev:
        # resume: training already finished in an earlier (crashed / disconnected) run
        logging.info(f"[PALR] found finished training in {log_dir}, skipping training")
        data_provider.load_state_dict(torch.load(poses), strict=True)
        optimized_seq = data_provider
    else:
        with GPUMonitor() as mon:
            model, optimized_seq = fitter.run(data_provider)
        update_json(res_fn, {**mon.as_dict("train_"), "n_gaussians": int(model.N)})
        logging.info(f"[PALR] train done: {mon.as_dict('train_')} N={model.N}")

    fps = fitter.eval_fps(fitter.load_saved_model(), optimized_seq, rounds=10)
    update_json(res_fn, {"fps": round(float(fps), 2)})

    if args.viz and not glob.glob(osp.join(log_dir, "*human_viz", "novel_pose_*.gif")):
        viz_human_all(fitter, optimized_seq)

    if not args.no_eval:
        with GPUMonitor() as mon_e:
            gart_solver.tg_fitting_eval(fitter, "people_snapshot", args.seq, optimized_seq)
        update_json(res_fn, mon_e.as_dict("eval_"))
    print(json.dumps(json.load(open(res_fn)), indent=2))


if __name__ == "__main__":
    main()
