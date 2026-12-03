"""Keypoints of a FOMM baseline run on CalMS21 (third_party/first-order-model/train_calms21.py), for scoring
with eval_calms21.py --keypoints. Same frames and noise as eval_calms21.py's default (frame A of every training
pair, noised as in that run's training). FOMM's kp_detector gives (x, y) in [-1, 1] (same convention as BKinD).

    python scripts/extract_fomm_calms21.py --run CalMS21_fomm_pg_ssim95_s1
    python scripts/eval_calms21.py --run CalMS21_fomm_pg_ssim95_s1 --keypoints <run>/fomm_keypoints.npz --out <run>/eval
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
sys.path.insert(0, os.path.join(REPO, 'scripts'))
sys.path.insert(0, os.path.join(REPO, 'third_party', 'BKinD'))
sys.path.insert(0, os.path.join(REPO, 'third_party', 'first-order-model'))
from dataloader.noise import apply_noise_pair  # noqa: E402
from eval_calms21 import S, list_frames  # noqa: E402
from modules.keypoint_detector import KPDetector  # noqa: E402


class Frames(torch.utils.data.Dataset):
    def __init__(self, items, noise):
        self.items, self.noise = items, noise

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        v, f, pa, pb = self.items[i]
        ims = [Image.open(p).convert('RGB').resize((S, S), Image.BILINEAR) for p in (pa, pb)]
        im = apply_noise_pair(ims, self.noise, [pa, pb])[0] if self.noise else ims[0]
        return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--runs', default='/workspace/runs')
    ap.add_argument('--data', default='/root/data/CalMS21_bkind/train')
    ap.add_argument('--stride', type=int, default=7)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--out-name', default='fomm_keypoints.npz',
                    help='file in the run folder (e.g. fomm_keypoints_test.npz with --data .../test)')
    a = ap.parse_args()
    d = os.path.join(a.runs, a.run)
    cfg = yaml.safe_load(open(os.path.join(d, 'calms21-256.yaml')))
    noise = cfg['noisykeypoints']['noise']
    ck = sorted(glob.glob(os.path.join(d, '*-checkpoint.pth.tar')))[-1]
    mp = cfg['model_params']
    kp = KPDetector(**mp['kp_detector_params'], **mp['common_params']).cuda().eval()
    state = torch.load(ck, map_location='cuda', weights_only=False)
    kp.load_state_dict(state['kp_detector'])
    items = list_frames(a.data, a.stride)
    print(f'{a.run}: {ck} (epoch {state["epoch"]}), noise {noise}, {len(items)} frames', flush=True)
    dl = torch.utils.data.DataLoader(Frames(items, noise), batch_size=a.batch, num_workers=a.workers)
    ks, t0 = [], time.time()
    with torch.no_grad():
        for x in dl:
            ks.append(kp(x.cuda())['value'].float().cpu().numpy())
    k = np.concatenate(ks)
    out = os.path.join(d, a.out_name)
    np.savez_compressed(out, kpts=k, videos=np.array([v for v, *_ in items]), frames=np.array([f for _, f, *_ in items]),
                        epoch=int(state['epoch']) + 1, method='fomm')
    print(f'wrote {out}: {k.shape} ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
