"""Side-by-side frames of baseline vs PALR under an unseen motion, for the report.

Usage (from third_party/GART): python ../../tools/make_figure.py --seq male-3-casual
Writes <repo>/report/fig_qual.png
"""
import argparse
import glob
import os.path as osp

import imageio.v2 as imageio
import numpy as np

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--seq", default="male-3-casual")
ap.add_argument("--logbase", default="palr_logs")
ap.add_argument("--clip", default="aist_demo")
ap.add_argument("--n", type=int, default=5)
a = ap.parse_args()

rows = []
for cfg in ["baseline", "palr_full"]:
    g = glob.glob(osp.join("logs", a.logbase, cfg, a.seq, "*human_viz", f"novel_pose_{a.clip}.gif"))
    if not g:
        raise SystemExit(f"no GIF for {cfg}; was train.py run with --viz?")
    frames = imageio.mimread(g[0], memtest=False)
    idx = np.linspace(0, len(frames) - 1, a.n + 2).astype(int)[1:-1]
    sel = [np.asarray(frames[i])[..., :3] for i in idx]
    h, w = sel[0].shape[:2]
    crop = [f[h // 8 : h - h // 16, w // 4 : w - w // 4] for f in sel]  # avatar is centred
    rows.append(np.concatenate(crop, 1))
imageio.imwrite(osp.join(REPO, "report", "fig_qual.png"), np.concatenate(rows, 0))
print("wrote report/fig_qual.png (top: GART baseline, bottom: GART+PALR)")
