# ICCV 2027 paper — working outline

Status: draft 1 (2026-12-03). Benchmark / analysis paper (decided 2026-12-02). Deadline ~early March 2027 (not confirmed), so ~13 weeks.

## Working title

"Changing Noise Breaks Unsupervised Keypoints: A Benchmark and Analysis of Frame-Pair Keypoint Discovery"
(alternatives: "When Keypoints Chase Noise"; "Noise-Robust Unsupervised Keypoint Discovery: A Benchmark")

## One-paragraph story

Unsupervised keypoint methods that learn from frame pairs (BKinD) are trained on clean lab video, but real video (cheap cameras, low light, ultrasound) is noisy. We build a benchmark with four noise types at matched SSIM levels on animals (CalMS21), humans (MPI-INF-3DHP) and real-noise echocardiography (EchoNet-Dynamic). We find that BKinD collapses already at SSIM 0.98-0.95 under grain (sensor noise, speckle), while blur and H.264 at the same SSIM do no harm, so image-quality scores do not predict failure. A frozen-noise control shows the cause: damage that **differs between the two frames** fills the change target with fake motion (mouse/floor contrast 28 -> 3). Warping-based methods (FOMM) are robust to grain but weak even on clean video; image-redrawing methods (Jakab) fail even clean. Two simple changes, a coarse change target (4x averaging) and a foreground penalty, restore BKinD to near-clean accuracy at every level, and an off-the-shelf tracker at test time cuts jitter ~4x without retraining.

## Contributions

1. **Benchmark:** 3 domains, 4 noise types x 4 SSIM-matched levels, frozen-noise control, released corruption code (no corrupted copies of licensed data), standard metrics (no-bias regression error, contour, jitter, EF probe).
2. **Failure analysis:** sharp cliff for grain at SSIM 0.99->0.98; SSIM does not predict failure across types; frozen noise is harmless; change-target contrast explains it; per-seed coin flips near the edge.
3. **Method comparison:** change-map (BKinD) vs warping (FOMM) vs image redrawing (Jakab) vs single-image (AutoLink).
4. **Simple fix + tracker row:** ct4 + foreground penalty; test-time CoTracker3 soft blend.

## Sections and what fills them

| # | Section | Content | Status |
|---|---|---|---|
| 1 | Introduction | Story above, teaser figure | to write |
| 2 | Related work | Unsupervised keypoints (Jakab, Zhang, BKinD, FOMM, AutoLink, Transporter); robustness benchmarks (ImageNet-C, etc.); point tracking (CoTracker); echo landmarks | to write |
| 3 | Benchmark | Datasets, noise models, SSIM calibration (noise after resizing), frozen control, metrics, protocol (no test-set tuning) | data ready |
| 4 | Results: when do methods fail? | Main grid tables, SSIM-vs-error curves per type | seed 1 mostly done; seeds 2-3 running |
| 5 | Why: analysis | Frozen noise, change-target contrast figure, texture dependence, per-seed failures, FOMM/Jakab contrast | figures exist (`results/figures/`) |
| 6 | Simple fixes | ct4, foreground penalty, ablations (ct4 only / penalty only / both), multi-scale & temporal variants as negative results (supp.) | CalMS21 mostly done |
| 7 | Echo (real noise) | BKinD vs ct4, tracker row, landmark / contour / jitter / EF | seed 1 done |
| 8 | Limitations | Fixed cameras only, one animal dataset, MARS labels are noisy, crops from GT joints on 3DHP | to write |

## Figures

1. Teaser: same CalMS21 frame, clean vs sensor 0.95; BKinD keypoints collapsed vs fix on the mice.
2. Noise examples per type at each SSIM level (`results/noise_calibration/calms21/grid.png` as a start).
3. Error vs SSIM curves, one line per type, BKinD vs fix (the cliff).
4. Change-target maps clean / grain / blur / H.264 / frozen, with contrast ratios (`results/figures/ssim_target/`, `change_targets/`).
5. Echo qualitative: keypoints over a heartbeat, raw vs tracker row.

## Tables

1. CalMS21 main grid: rows BKinD, fix, fix + tracker, FOMM, AutoLink, Jakab (clean); columns clean + 4 types x 4 levels; nerr black / white, mean ± std (3 seeds).
2. MPI-INF-3DHP reduced grid (clean + 4 types x 0.98 / 0.95).
3. EchoNet: landmark nerr, PCK, contour, jitter, EF MAE.
4. Frozen vs per-frame noise (cause test).
5. Ablation of the fix.

## Gaps before writing results

- Seeds 2-3 for BKinD and the fix (Kaggle / Colab / pod).
- MPI-INF-3DHP: noise calibration at 128 px, foreground masks for the fix, FOMM loader.
- AutoLink on all cells; FOMM on the remaining cells.
- EchoNet seeds 2-3, tracker rows.
- A CalMS21 jitter metric in the main table (currently only on echo).
- Check ICCV 2027 dates and page limit when the call is out.

## Writing order (proposal)

1. Benchmark section (stable now).
2. Analysis section (results already exist).
3. Figures 2 and 4.
4. Results + fix once seed-1 grid is complete; fill seeds as they arrive.
5. Intro and abstract last.
