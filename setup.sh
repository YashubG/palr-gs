#!/usr/bin/env bash
# One-shot environment setup for Colab / Kaggle (Ubuntu + CUDA GPU, PyTorch preinstalled).
# Usage: bash setup.sh            (from the repo root)
# Env:   BUILD_PYTORCH3D=1        build the real pytorch3d (~20 min) instead of the bundled shim
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GART="$REPO/third_party/GART"
GART_COMMIT=16c11f8a5bb3ae249a9d04dc9d98c316e10f1126

echo "== [1/6] GART baseline @ $GART_COMMIT"
if [ ! -d "$GART/.git" ]; then
  mkdir -p "$REPO/third_party"
  git clone https://github.com/JiahuiLei/GART.git "$GART"
fi
git -C "$GART" checkout -q "$GART_COMMIT"

echo "== [2/6] Python dependencies"
pip install -q omegaconf transforms3d plyfile termcolor loguru kornia tensorboardX tensorboard \
  trimesh lpips torchmetrics pycocotools h5py "imageio[ffmpeg]" scikit-image scikit-learn opencv-python-headless ninja

echo "== [3/6] chumpy (only needed to read the official SMPL pickles and by a GART import)"
pip install -q --no-build-isolation chumpy
python "$REPO/tools/patch_chumpy.py"

echo "== [4/6] CUDA Gaussian rasteriser (GART's alpha/depth variant)"
RAST="$GART/lib_render/diff_gaussian_rasterization-alphadep"
grep -q "<cstdint>" "$RAST/cuda_rasterizer/rasterizer_impl.h" || \
  sed -i 's|#include <iostream>|#include <iostream>\n#include <cstdint>|' "$RAST/cuda_rasterizer/rasterizer_impl.h"
python -c "import diff_gaussian_rasterization" 2>/dev/null || pip install -q --no-build-isolation "$RAST"
python -c "import diff_gaussian_rasterization; print('rasteriser OK')"

echo "== [5/6] pytorch3d"
if python -c "import pytorch3d" 2>/dev/null; then
  echo "pytorch3d already installed"
elif [ "${BUILD_PYTORCH3D:-0}" = "1" ]; then
  pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@stable"
else
  # pure-PyTorch shim: rotation conversions + brute-force kNN (numerically equivalent, slightly slower)
  SITE=$(python -c "import site; print(site.getsitepackages()[0])")
  rm -rf "$SITE/pytorch3d" && cp -r "$REPO/tools/p3d_shim/pytorch3d" "$SITE/pytorch3d"
  echo "installed pytorch3d shim into $SITE"
fi

echo "== [6/6] GART import fixes"
# GART imports its dog (SMAL) config at import time, which reads this file; humans never use it.
mkdir -p "$GART/lib_gart/smal/smal_data"
[ -f "$GART/lib_gart/smal/smal_data/mean_dog_bone_lengths.txt" ] || \
  python -c "print('\n'.join(['0.1']*40))" > "$GART/lib_gart/smal/smal_data/mean_dog_bone_lengths.txt"
mkdir -p "$GART/data/smpl_model"
cd "$GART" && python -c "import sys; sys.path[:0]=['$REPO','.']; import palr.fitter; print('GART + PALR import OK')"
echo "== setup done"
