# PALR: Pose-Augmented Local Rigidity for Animatable 3D Gaussian Avatars

This is the final project for 3D Vision, **Problem 2: Animatable Radiance Primitives**.

A Gaussian avatar that is rigged with linear blend skinning (LBS) looks good in training poses. Under
*unseen* motions, though, it tears (neighbouring splats drift apart, giving "needles" and holes) and it loses volume at
twisting joints (the LBS "candy-wrapper" effect). **PALR** is a training-time regulariser that adds no
inference cost. At each step it skins the canonical Gaussians into a *randomly perturbed, never-observed* pose
(joint noise plus explicit twists about the bone axes) and penalises

* **local non-isometry:** a skinning-affinity-weighted relative change of kNN edge lengths,
  `L_iso = Σ a_ij ((‖μ'_i − μ'_j‖ − d_ij)/d_ij)² / Σ a_ij` with `a_ij = exp(−‖W_i − W_j‖²/τ²)`;
* **volume change** of every Gaussian's blended transform, `L_vol = mean_i (log |det A_i|)²`.

Both terms back-propagate into the canonical means *and* the learnable skinning-weight field. The model therefore
learns weights and positions that stay rigid and keep their volume under motions it never saw. The baseline is
[GART](https://github.com/JiahuiLei/GART) (CVPR 2024, MIT licence), pinned at commit `16c11f8`. With
`LAMBDA_ISO = LAMBDA_VOL = 0`, PALR is exactly GART, and a unit test checks this.

## Quick start (Colab or Kaggle, one GPU with 16 GB or less)
**Colab:** (https://drive.google.com/file/d/1Wtbkygso5c1rLwFhz4Y30HbMiVsKq4LO/view?usp=sharing)
1. Put `SMPL_python_v.1.0.0.zip` (or `v1.1.0`), the People-Snapshot data and `palr-gs.zip` in `MyDrive/palr_inputs/`.
2. Open `palr_colab.ipynb` in Colab, choose a GPU runtime and select **Run all**.
3. The last cell prints a RESULTS BLOCK and writes `results/summary.csv`, `report/results_tables.tex` and `report/fig_qual.png`.

Set `QUICK_TEST = True` for a check of about 20 minutes (one subject, baseline and full method only).

## Manual use
```bash
bash setup.sh                                    # clones GART, builds the rasteriser, installs deps
python tools/clean_smpl.py <smpl_unzipped> third_party/GART/data/smpl_model
cd third_party/GART
python ../../tools/prepare_people_snapshot.py <people_snapshot_dir> male-3-casual
python ../../train.py --config palr_full --seq male-3-casual        # train, FPS, PSNR/SSIM/LPIPS
python ../../eval_deform.py --log_dir logs/palr_logs/palr_full/male-3-casual   # unseen-motion geometry
python ../../scripts/run_all.py                                      # the full plan (resumable)
python ../../tools/collect_results.py                                # tables and results block
```

## Repository layout
| path | what |
|---|---|
| `palr/losses.py` | the method: kNN graph, skinning affinity, `L_iso`, `L_vol`, pose augmentation (pure PyTorch) |
| `palr/fitter.py` | `PALRFitter`, which subclasses GART's `TGFitter` and adds PALR to the 3D regulariser |
| `profiles/*.yaml` | the baseline, the full method and four ablations (merged over GART's `people_30s` profile) |
| `train.py` | trains and evaluates one subject; logs peak VRAM, GPU-hours, #Gaussians and FPS to `resources.json` |
| `eval_deform.py` | edge strain, tear rate, \|log det\| and collapse rate under 4 unseen motion clips and a limb-twist sweep |
| `scripts/run_all.py` | the experiment plan (main comparison and ablations), resumable |
| `tools/` | GPU monitor, SMPL converter (chumpy-free), data prep, result collector, figure maker, pytorch3d shim |
| `tests/` | CPU unit tests (`python -m pytest tests -q`) |
| `report/` | the 5-page report (LaTeX). `results_tables.tex` is generated automatically |

## Evaluation protocol
* **Image quality:** PSNR, SSIM and LPIPS on People-Snapshot held-out frames, using the Anim-NeRF/InstantAvatar split and GART's
  own evaluation code with test-time pose optimisation, so the numbers are comparable with GART and InstantAvatar.
* **Unseen motions (no 3D ground truth):** GART's held-out clips (`aist_demo`, `walking`, `eating`, `fencing`). Neither training nor
  PALR's augmentation uses any of these poses. We report mean and 95th-percentile kNN edge strain, the tear rate (edges with more than 25% strain),
  mean |log det A| and the collapse rate (det below 0.7), over all Gaussians and over "joint" Gaussians (max skinning weight below 0.8).
  The evaluation graph (K=8, unweighted, every Gaussian) is deliberately different from the training graph (K=6, weighted, subsampled).
* **Stress test:** every limb joint is twisted by φ ∈ {0.5, 1.0, 1.5} rad.
* **Cost:** peak `torch.cuda.max_memory_allocated`, peak `nvidia-smi` memory, GPU-hours, #Gaussians (cap 200k) and rendering FPS.

## Notes
* The SMPL model files are licensed separately and are **not** included. Get them from smpl.is.tue.mpg.de.
* `setup.sh` uses a small pure-PyTorch `pytorch3d` shim by default, which avoids a 20-minute build. Use `BUILD_PYTORCH3D=1` for the real package.
* GART's forward pass only supports batch size 1, so PALR skins its augmented poses one at a time.

## Licence
This code is MIT. GART is MIT (© Jiahui Lei), and its rasteriser is under the Inria/MPII Gaussian-Splatting licence (non-commercial).
