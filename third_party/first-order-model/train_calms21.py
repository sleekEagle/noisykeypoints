"""noisykeypoints: train the official FOMM (First Order Motion Model, Siarohin et al. 2019) on CalMS21 as a
baseline, with our noise (third_party/BKinD/dataloader/noise.py) added to every loaded frame exactly as
BKinD's loader does (deterministic per frame, seeded by noise seed + video + frame; after resizing).

FOMM's own code is unchanged; this file replaces run.py for training: our dataset (2 random frames of a
video, FOMM's default sampling, with FOMM's flips), resume from the newest checkpoint in --out, only the
newest checkpoint kept, `TRAINING COMPLETE` at the end.

    python train_calms21.py --name CalMS21_fomm_pg_ssim95_s1 --noise '{"type": "poisson_gaussian", ...}' --seed 1
Writes <out>/<name>/{calms21-256.yaml, log.txt, train_log.txt (stdout), <epoch>-checkpoint.pth.tar, train-vis/}.
"""
import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use('Agg')
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'BKinD'))
from augmentation import AllAugmentationTransform  # noqa: E402
from dataloader.noise import apply_noise_pair  # noqa: E402
import logger as fomm_logger  # noqa: E402
from modules.discriminator import MultiScaleDiscriminator  # noqa: E402
from modules.generator import OcclusionAwareGenerator  # noqa: E402
from modules.keypoint_detector import KPDetector  # noqa: E402
from train import train  # noqa: E402


class CalMS21Frames(torch.utils.data.Dataset):
    """One item per video: two random frames of it (FOMM's sampling), noised, flipped, as float [0, 1] CHW."""

    def __init__(self, root, noise=None, flip_param=None):
        self.noise = noise
        self.videos = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        self.frames = {v: sorted(glob.glob(os.path.join(root, v, 'image_*.png'))) for v in self.videos}
        self.transform = AllAugmentationTransform(flip_param=flip_param) if flip_param else None

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, idx):
        rng = np.random.default_rng()
        v = self.videos[idx]
        paths = [self.frames[v][i] for i in np.sort(rng.choice(len(self.frames[v]), size=2, replace=True))]
        ims = [Image.open(p).convert('RGB') for p in paths]
        if self.noise:
            ims = apply_noise_pair(ims, self.noise, paths)
        clip = [np.asarray(im, dtype=np.float32) / 255.0 for im in ims]
        if self.transform is not None:
            clip = self.transform(clip)
        return dict(source=np.ascontiguousarray(clip[0].transpose(2, 0, 1), dtype=np.float32),
                    driving=np.ascontiguousarray(clip[1].transpose(2, 0, 1), dtype=np.float32), name=v)


def keep_newest(log_dir):
    """Patch FOMM's Logger to delete older checkpoints after saving (each is ~0.7 GB)."""
    orig = fomm_logger.Logger.save_cpk

    def save_cpk(self, emergent=False):
        orig(self, emergent)
        files = sorted(glob.glob(os.path.join(log_dir, '*-checkpoint.pth.tar')))
        for f in files[:-1]:
            os.remove(f)
    fomm_logger.Logger.save_cpk = save_cpk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--config', default=os.path.join(HERE, 'config', 'calms21-256.yaml'))
    ap.add_argument('--out', default='/workspace/runs')
    ap.add_argument('--data', default=None, help='overrides dataset_params.root_dir')
    ap.add_argument('--noise', default='null', help='JSON noise config as in BKinD configs (null = clean)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--repeats', type=int, default=None, help='smoke test: fewer repeats per epoch')
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    config = yaml.safe_load(open(a.config))
    tp = config['train_params']
    if a.epochs:
        tp['num_epochs'] = a.epochs
    if a.repeats:
        tp['num_repeats'] = a.repeats
    noise = json.loads(a.noise)
    log_dir = os.path.join(a.out, a.name)
    os.makedirs(log_dir, exist_ok=True)
    config['noisykeypoints'] = dict(name=a.name, noise=noise, seed=a.seed, method='fomm')
    yaml.safe_dump(config, open(os.path.join(log_dir, 'calms21-256.yaml'), 'w'))
    mp = config['model_params']
    generator = OcclusionAwareGenerator(**mp['generator_params'], **mp['common_params']).cuda()
    discriminator = MultiScaleDiscriminator(**mp['discriminator_params'], **mp['common_params']).cuda()
    kp_detector = KPDetector(**mp['kp_detector_params'], **mp['common_params']).cuda()
    dp = config['dataset_params']
    dataset = CalMS21Frames(a.data or dp['root_dir'], noise, dp['augmentation_params'].get('flip_param'))
    ck = sorted(glob.glob(os.path.join(log_dir, '*-checkpoint.pth.tar')))
    ck = ck[-1] if ck else None
    if ck and torch.load(ck, map_location='cpu', weights_only=False)['epoch'] + 1 >= tp['num_epochs']:
        print('already finished; TRAINING COMPLETE', flush=True)
        return
    print(f'{a.name}: {len(dataset)} videos, noise {noise}, resume {ck}', flush=True)
    keep_newest(log_dir)
    _load = torch.load
    torch.load = lambda *x, **k: _load(*x, **dict(k, weights_only=False))  # FOMM checkpoints hold numpy/epoch
    train(config, generator, discriminator, kp_detector, ck, log_dir, dataset, [0])
    print('TRAINING COMPLETE', flush=True)


if __name__ == '__main__':
    main()
