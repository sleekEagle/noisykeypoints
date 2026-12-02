"""Benchmark noise levels for MPI-INF-3DHP (128 px colour person crops), matched on SSIM like CalMS21's
BENCH_LEVELS (third_party/BKinD/dataloader/noise.py): SSIM 0.99 / 0.98 / 0.95 / 0.90 per noise type.

Frames are corrupted exactly as the loader does (dataloader/mpi3dhp_dataset.py: apply_noise_pair on the pair's
PIL crops, keyed by the crop paths; H.264 encodes A and B together); SSIM (piq, Gaussian 11 / 1.5) is measured on
the luminance of frame A, clean vs noisy, at 128 px, over --pairs fixed pairs of the training subjects. For each
type: sweep the strength, interpolate the target SSIMs (log parameter), round, re-measure. Also measures what
CalMS21's BENCH_LEVELS give here, for reference. Writes results/noise_calibration/mpi3dhp/bench.{json,txt}.

    python scripts/calibrate_bench_mpi3dhp.py --data /root/data/mpi3dhp
"""
import argparse
import json
import os
import sys

import numpy as np
import piq
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'third_party', 'BKinD'))
from dataloader.mpi3dhp_dataset import TRAIN_SUBJECTS, pair_paths  # noqa: E402
from dataloader.noise import BENCH_LEVELS, apply_noise_pair  # noqa: E402

TARGETS = [0.99, 0.98, 0.95, 0.90]
SWEEPS = {
    'poisson_gaussian': (np.geomspace(200, 200000, 22), lambda v: {'photons': float(v), 'read': 0.6 / float(v)}),
    'speckle': (np.geomspace(50, 50000, 22), lambda v: {'looks': float(v)}),
    'motion_blur': (np.geomspace(0.3, 8, 22), lambda v: {'length': float(v)}),
    'h264': (np.arange(8, 46, 2), lambda v: {'qp': int(round(v))}),
}


def lum(im):
    return np.asarray(im.convert('L'), dtype=np.float32) / 255.0


def measure(pairs, cfg):
    a, b = [], []
    for pa, pb in pairs:
        ims = [Image.open(p).convert('RGB') for p in (pa, pb)]
        noisy = apply_noise_pair(ims, cfg, [pa, pb])[0]
        a.append(lum(ims[0]))
        b.append(lum(noisy))
    a = torch.from_numpy(np.stack(a)[:, None])
    b = torch.from_numpy(np.stack(b)[:, None])
    ssim = piq.ssim(b, a, data_range=1.0, reduction='none', downsample=False).numpy()
    mse = ((a - b) ** 2).mean(dim=(1, 2, 3)).numpy()
    return float(ssim.mean()), float(np.mean(10 * np.log10(1 / np.maximum(mse, 1e-12))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/root/data/mpi3dhp')
    ap.add_argument('--pairs', type=int, default=200)
    a = ap.parse_args()
    z = np.load(os.path.join(a.data, 'pairs.npz'))
    idx = np.where(np.isin(z['subject'], TRAIN_SUBJECTS))[0]
    idx = idx[np.linspace(0, len(idx) - 1, a.pairs).round().astype(int)]
    pairs = [pair_paths(a.data, *(int(z[k][i]) for k in ('subject', 'seq', 'cam', 't', 'gap'))) for i in idx]
    out = os.path.join(ROOT, 'results', 'noise_calibration', 'mpi3dhp')
    os.makedirs(out, exist_ok=True)
    res = dict(pairs=len(pairs), size=128, targets=TARGETS, curves={}, levels={}, calms21_levels={})
    lines = [f'MPI-INF-3DHP benchmark noise levels, SSIM on luminance of frame A, {len(pairs)} pairs at 128 px']
    for t, (vals, make) in SWEEPS.items():
        curve = []
        for v in vals:
            s, p = measure(pairs, {'type': t, **make(v)})
            curve.append(dict(value=float(v), ssim=s, psnr=p))
            print(f'{t:17s} {v:10.4g}  SSIM {s:.4f}  PSNR {p:5.1f}', flush=True)
        res['curves'][t] = curve
        ss = np.array([c['ssim'] for c in curve])
        lv = np.log(np.array([c['value'] for c in curve]))
        o = np.argsort(ss)
        res['levels'][t] = []
        lines.append(f'\n{t}')
        for target in TARGETS:
            if not ss.min() <= target <= ss.max():
                res['levels'][t].append(None)
                lines.append(f'  SSIM {target}: out of range')
                continue
            v = float(np.exp(np.interp(target, ss[o], lv[o])))
            cands = [round(v)] if t == 'h264' else [float(f'{v:.3g}')]
            if t == 'h264':
                cands = sorted({int(np.floor(v)), int(np.ceil(v))})
            best = None
            for c in cands:
                params = make(c)
                if t == 'poisson_gaussian':
                    params['read'] = float(f"{params['read']:.4g}")
                s, p = measure(pairs, {'type': t, **params})
                if best is None or abs(s - target) < abs(best['ssim'] - target):
                    best = dict(params=params, ssim=s, psnr=p)
            res['levels'][t].append(best)
            lines.append(f"  SSIM {target}: {best['params']}  measured {best['ssim']:.3f}  PSNR {best['psnr']:.1f} dB")
        res['calms21_levels'][t] = []
        for i, params in enumerate(BENCH_LEVELS[t]):
            s, p = measure(pairs, {'type': t, **params})
            res['calms21_levels'][t].append(dict(params=params, ssim=s, psnr=p))
        lines.append('  CalMS21 levels here: ' + ', '.join(f"{c['ssim']:.3f}" for c in res['calms21_levels'][t]))
        json.dump(res, open(os.path.join(out, 'bench.json'), 'w'), indent=1)
    open(os.path.join(out, 'bench.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
