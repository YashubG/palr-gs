"""Run the whole experiment plan, resumable (finished runs are skipped).

Usage (from third_party/GART):
  python ../../scripts/run_all.py --main_subjects male-3-casual female-3-casual male-4-casual female-4-casual \
      --ablation_subjects male-3-casual female-3-casual [--ablation_tto]
"""
import argparse
import glob
import os
import os.path as osp
import subprocess
import sys
import time

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))
MAIN = ["baseline", "palr_full"]
ABL = ["palr_iso_only", "palr_vol_only", "palr_no_twist", "palr_no_affinity"]


def done(logbase, cfg, seq, need_img):
    d = osp.join("logs", logbase, cfg, seq)
    ok = osp.exists(osp.join(d, "deform_metrics.json")) and osp.exists(osp.join(d, "resources.json"))
    if need_img:
        ok = ok and bool(glob.glob(osp.join(d, "results_test*_evaluator_*.txt")))
    return ok


def run(cmd, logfile):
    print("  $", " ".join(cmd), flush=True)
    with open(logfile, "a") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        print(f"  !! failed (exit {p.returncode}); last lines of {logfile}:")
        print("".join(open(logfile).readlines()[-25:]))
    return p.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main_subjects", nargs="+", default=["male-3-casual", "female-3-casual", "male-4-casual", "female-4-casual"])
    ap.add_argument("--ablation_subjects", nargs="*", default=["male-3-casual", "female-3-casual"])
    ap.add_argument("--ablation_tto", action="store_true", help="also run PSNR/SSIM/LPIPS eval for ablations (slow)")
    ap.add_argument("--logbase", default="palr_logs")
    a = ap.parse_args()

    plan = []
    # interleave so that the most important runs (baseline vs full on subject 1) finish first
    for s in a.main_subjects:
        for c in MAIN:
            plan.append((c, s, True))
        if s in a.ablation_subjects:
            for c in ABL:
                plan.append((c, s, a.ablation_tto))
    for s in a.ablation_subjects:
        if s not in a.main_subjects:
            for c in ABL:
                plan.append((c, s, a.ablation_tto))

    t_all = time.time()
    for i, (c, s, img) in enumerate(plan):
        tag = f"[{i + 1}/{len(plan)}] {c} / {s}"
        if done(a.logbase, c, s, img):
            print(tag, "-- already done, skipping")
            continue
        print(tag, f"(elapsed {(time.time() - t_all) / 60:.1f} min)", flush=True)
        d = osp.join("logs", a.logbase, c, s)
        os.makedirs(d, exist_ok=True)
        lf = osp.join(d, "stdout.log")
        cmd = [sys.executable, osp.join(REPO, "train.py"), "--config", c, "--seq", s, "--logbase", a.logbase]
        if not img:
            cmd.append("--no_eval")
        if c in MAIN and s == a.main_subjects[0]:
            cmd.append("--viz")  # GIFs (training fit, spinning, unseen motions) for the report figure
        # train.py itself skips training when a finished checkpoint exists, so this only redoes
        # the missing evaluation steps after a crash or disconnect
        need_train_py = (not osp.exists(osp.join(d, "model.pth"))
                         or not osp.exists(osp.join(d, "fps.txt"))
                         or (img and not glob.glob(osp.join(d, "results_test*_evaluator_*.txt"))))
        if need_train_py:
            if not run(cmd, lf):
                continue
        run([sys.executable, osp.join(REPO, "eval_deform.py"), "--log_dir", d], lf)
    print(f"all runs finished in {(time.time() - t_all) / 60:.1f} min")
    subprocess.run([sys.executable, osp.join(REPO, "tools", "collect_results.py"), "--logbase", a.logbase])


if __name__ == "__main__":
    main()
