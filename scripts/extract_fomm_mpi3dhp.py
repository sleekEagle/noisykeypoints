"""Keypoints of a FOMM baseline run on MPI-INF-3DHP (third_party/first-order-model/train_calms21.py --dataset
mpi3dhp), for scoring with eval_mpi3dhp.py --keypoints: frame A of every pair in pairs.npz order (all subjects;
the scorer fits on S1-S6 and tests on S7-S8), noised as in that run's training. FOMM's kp_detector gives (x, y)
in [-1, 1], as BKinD and eval_mpi3dhp.py expect.

    python scripts/extract_fomm_mpi3dhp.py --run MPI3DHP_fomm_pg_ssim95_s1
    python scripts/eval_mpi3dhp.py --run MPI3DHP_fomm_pg_ssim95_s1 --keypoints <run>/fomm_keypoints.npz --out <run>/eval
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
import yaml
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'third_party', 'BKinD'))
sys.path.insert(0, os.path.join(REPO, 'third_party', 'first-order-model'))
from dataloader.mpi3dhp_dataset import pair_paths  # noqa: E402
from dataloader.noise import apply_noise_pair  # noqa: E402
from modules.keypoint_detector import KPDetector  # noqa: E402


class Frames(torch.utils.data.Dataset):
    def __init__(self, items, noise):
        self.items, self.noise = items, noise

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        pa, pb = self.items[i]
        ims = [Image.open(p).convert('RGB') for p in (pa, pb)]
        im = apply_noise_pair(ims, self.noise, [pa, pb])[0] if self.noise else ims[0]
        return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--runs', default='/workspace/runs')
    ap.add_argument('--data', default='/root/data/mpi3dhp')
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    d = os.path.join(a.runs, a.run)
    cfg = yaml.safe_load(open(os.path.join(d, 'mpi3dhp-128.yaml')))
    noise = cfg['noisykeypoints']['noise']
    ck = sorted(glob.glob(os.path.join(d, '*-checkpoint.pth.tar')))[-1]
    mp = cfg['model_params']
    kp = KPDetector(**mp['kp_detector_params'], **mp['common_params']).cuda().eval()
    state = torch.load(ck, map_location='cuda', weights_only=False)
    kp.load_state_dict(state['kp_detector'])
    z = np.load(os.path.join(a.data, 'pairs.npz'))
    items = [pair_paths(a.data, *(int(z[k][i]) for k in ('subject', 'seq', 'cam', 't', 'gap'))) for i in range(len(z['t']))]
    print(f'{a.run}: {ck} (epoch {state["epoch"]}), noise {noise}, {len(items)} frames', flush=True)
    dl = torch.utils.data.DataLoader(Frames(items, noise), batch_size=a.batch, num_workers=a.workers)
    ks, t0 = [], time.time()
    with torch.no_grad():
        for x in dl:
            ks.append(kp(x.cuda())['value'].float().cpu().numpy())
    k = np.concatenate(ks)
    out = os.path.join(d, 'fomm_keypoints.npz')
    np.savez_compressed(out, kpts=k, epoch=int(state['epoch']) + 1, method='fomm')
    print(f'wrote {out}: {k.shape} ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
