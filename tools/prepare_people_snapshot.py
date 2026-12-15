"""Find People-Snapshot subjects in an input folder (zips or folders, any nesting), extract only
the needed subjects (password-protected zips supported via env PS_PASSWORD) and run GART's
(InstantAvatar) preprocessing.

Usage (from third_party/GART):
  PS_PASSWORD=... python ../../tools/prepare_people_snapshot.py <input_dir> <subject> [<subject> ...]
"""
import glob
import os
import os.path as osp
import subprocess
import sys

inp, subjects = sys.argv[1], sys.argv[2:]
PW = os.environ.get("PS_PASSWORD", "")
RAW = "/tmp/people_snapshot_raw"
os.makedirs(RAW, exist_ok=True)


def find_subject_dir(root, s):
    for d in glob.glob(osp.join(root, "**", s), recursive=True):
        if osp.isdir(d) and osp.exists(osp.join(d, f"{s}.mp4")):
            return d
    return None


def unzip(z, dest, patterns):
    cmd = ["unzip", "-q", "-o"] + (["-P", PW] if PW else []) + [z] + patterns + ["-d", dest]
    r = subprocess.run(cmd, capture_output=True, text=True)
    # exit 11 = "no matching files" (pattern not in this zip) -> fine
    if r.returncode not in (0, 1, 11):
        msg = r.stderr + r.stdout
        if "password" in msg.lower() or "incorrect" in msg.lower() or r.returncode == 82:
            raise SystemExit(f"!! {z} is password-protected: set PS_PASSWORD in the notebook settings "
                             f"(the password comes with the People-Snapshot download).")
        raise SystemExit(f"!! unzip failed ({r.returncode}) on {z}:\n{msg[-2000:]}")


zips = [z for z in glob.glob(osp.join(inp, "**", "*.zip"), recursive=True)
        if not any(k in osp.basename(z).lower() for k in ("smpl", "palr"))]
need = [s for s in subjects if not find_subject_dir(RAW, s) and not find_subject_dir(inp, s)]
for z in zips:
    if not need:
        break
    print("extracting", need, "from", z, flush=True)
    # outer dataset zip: extract only the needed subject folders
    unzip(z, RAW, [f"*{s}/*" for s in need])
    # per-subject inner zips (e.g. people_snapshot_public/male-3-casual.zip)
    for s in list(need):
        for inner in glob.glob(osp.join(RAW, "**", f"{s}*.zip"), recursive=True):
            unzip(inner, osp.dirname(inner), [])
    unzip(z, RAW, [f"*{s}.zip" for s in need])
    for s in list(need):
        for inner in glob.glob(osp.join(RAW, "**", f"{s}*.zip"), recursive=True):
            unzip(inner, osp.dirname(inner), [])
    need = [s for s in need if not find_subject_dir(RAW, s)]

ok = True
for s in subjects:
    if osp.exists(f"./data/people_snapshot/{s}/cameras.npz") and glob.glob(f"./data/people_snapshot/{s}/images/*.png"):
        print(f"[{s}] already prepared")
        continue
    d = find_subject_dir(RAW, s) or find_subject_dir(inp, s)
    if d is None:
        print(f"!! [{s}] NOT FOUND: expected a folder '{s}' containing '{s}.mp4', camera.pkl, masks.hdf5, reconstructed_poses.hdf5")
        ok = False
        continue
    print(f"[{s}] preprocessing from {d}", flush=True)
    subprocess.run([sys.executable, "utils/InstantAvatarPeopleProcessing.py", "--root", osp.dirname(d), "--subject", s], check=True)
sys.exit(0 if ok else 1)
