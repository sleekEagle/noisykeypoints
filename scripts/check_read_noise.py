"""Does a more realistic read noise change the sensor-noise benchmark? (CPU only.)

Our sensor noise uses 0.6 electrons of read noise (read = 0.6 / photons). Real sensors have ~1-3.
For each read noise in --electrons:
  1. Calibration: sweep photons on the calibration frames (calibrate_noise.py's sample and measure),
     solve the photon count for each benchmark SSIM (0.99 / 0.98 / 0.95 / 0.90).
  2. BKinD change target (fig_ssim_target_noise.py's measure): mean target on still floor vs on the
     mice and their ratio, on the same 150 pairs, at the solved photon counts.

    python scripts/check_read_noise.py --data /root/data/CalMS21_bkind/train --out /workspace/read_noise_check
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import calibrate_noise as C  # noqa: E402
import fig_ssim_target_noise as T  # noqa: E402
from dataloader.noise import apply_noise_pair  # noqa: E402

TARGETS = [0.99, 0.98, 0.95, 0.90]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--electrons', type=float, nargs='*', default=[0.6, 2.0])
    ap.add_argument('--pairs', type=int, default=150)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # 1. calibration sweep
    paths = C.sample_frames(a.data, 20)
    clean = [C.load(p, 256) for p in paths]
    photons = np.geomspace(200, 40000, 24)
    calib = {}
    for e in a.electrons:
        curve = []
        for n in photons:
            s, sd, psnr = C.measure(clean, paths, dict(type='poisson_gaussian', seed=0, photons=float(n),
                                                       read=e / n))
            curve.append(dict(value=float(n), ssim=s, psnr=psnr))
        solved = {t: C.solve(curve, t) for t in TARGETS}
        calib[e] = dict(curve=curve, solved=solved)
        print(f'read {e} e-: ' + '  '.join(f'SSIM {t}: {v:.0f} photons' for t, v in solved.items()), flush=True)

    # 2. change target on the same pairs as fig_ssim_target_noise.py
    videos = sorted(d for d in os.listdir(a.data) if os.path.isdir(os.path.join(a.data, d)))
    kp = np.load(os.path.join(a.data, 'keypoints.npz'))
    rng = np.random.default_rng(0)
    pairs = []
    while len(pairs) < a.pairs:
        v = videos[rng.integers(len(videos))]
        frames = {T.frame_no(f): os.path.join(a.data, v, f) for f in os.listdir(os.path.join(a.data, v))
                  if f.startswith('image_')}
        starts = [f for f in frames if f + 6 in frames]
        f = starts[rng.integers(len(starts))]
        pairs.append((v, f, frames[f], frames[f + 6]))

    conds = {'clean': None}
    for e in a.electrons:
        for t in TARGETS[1:]:
            conds[f'read{e}_ssim{int(t * 100)}'] = dict(type='poisson_gaussian', seed=0,
                                                       photons=calib[e]['solved'][t], read=e / calib[e]['solved'][t])
    S, W, H = T.S, T.W, T.H
    yy, xx = np.mgrid[0:S, 0:S]
    stats = {n: dict(still=[], mice=[], dark_still=[]) for n in conds}
    for v, f, pa, pb in pairs:
        ims = [Image.open(p).convert('RGB').resize((S, S), Image.BILINEAR) for p in (pa, pb)]
        clean_a = T.gray(ims[0])
        pts = np.concatenate([kp[f'{v}/keypoints'][f], kp[f'{v}/keypoints'][f + 6]], 0)
        px, py = (pts[:, 0] * S / W).reshape(-1), (pts[:, 1] * S / H).reshape(-1)
        d2 = np.min((xx[..., None] - px) ** 2 + (yy[..., None] - py) ** 2, axis=-1)
        mice, still = d2 < 10 ** 2, d2 > 30 ** 2
        dark = still & (clean_a < 0.15)
        for n, cfg in conds.items():
            na, nb = apply_noise_pair(ims, cfg, [pa, pb])
            t = T.bkind_target(T.gray(na), T.gray(nb))
            stats[n]['still'].append(float(t[still].mean()))
            stats[n]['mice'].append(float(t[mice].mean()))
            if dark.any():
                stats[n]['dark_still'].append(float(t[dark].mean()))
    summary = {}
    for n, st in stats.items():
        still, mice = np.mean(st['still']), np.mean(st['mice'])
        summary[n] = dict(still=still, mice=mice, ratio=mice / still,
                          dark_still=float(np.mean(st['dark_still'])) if st['dark_still'] else None)
        print(f"{n:18s} still {still:.3f}  mice {mice:.3f}  ratio {mice / still:5.1f}  "
              f"dark still {summary[n]['dark_still']:.3f}", flush=True)
    json.dump(dict(calibration={str(e): c for e, c in calib.items()}, target=summary),
              open(os.path.join(a.out, 'read_noise_check.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
