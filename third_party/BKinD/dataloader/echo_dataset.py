"""noisykeypoints: EchoNet-Dynamic loader for BKinD (frame pairs from the prepared videos).

The data folder is the output of scripts/prepare_echonet.py: videos/<name>.npz (or <name>.npy, the unpacked
copy kaggle_bkind.prepare_echonet makes on local disk; read by memory map, much faster) (frames uint8 (T, 112, 112),
grey, black outside the fan) and videos.json (split, fps, flags). Videos flagged 'size', 'no fan' or
'fan area' are left out.

Pairs: frame t with t + gap, gap = round(frame_gap_s * fps) (0.1 s = 5 frames at 50 fps); a pair starts
every `pair_stride` frames. Frames are resized to image_size (112 -> 128, bilinear, as BKinD's loaders),
then noised (dataloader/noise.py; None = clean), then BKinD's rotations and transforms as in
mouse_dataset.py. Noise is seeded from a virtual path <root>/<video>/image_<t:08d>.png, so each frame is
noised the same way in every epoch.

motion_mask (config, for the foreground penalty loss/fg_penalty.py): background = per-pixel median over all
frames of the video (fixed probe, short clips); the mask of a pair = max over A and B of
clip(blur(|frame - background|, sigma) / tau), computed at 112 px on the clean frames and resized to
image_size. Backgrounds are cached in <root>/backgrounds/clean.npz. Clean frames only for now.

tracks (config, for the track-agreement loss loss/track_loss.py): {dir, max_points}. dir holds
scripts/precompute_tracks_echo.py's <video>.npz (tracks of the same pairs, px at 112). Item 9 is then a
(max_points, 5) tensor: x_A, y_A, x_B, y_B in the keypoint coordinates, valid (a random subset of the
pair's tracks; zero rows when fewer). Keypoint coordinates: the 32 x 32 heatmap's cell centres span
[-1, 1], i.e. x128 = 1.5 + (u + 1) / 2 * 124, and 112 -> 128 is PIL's resize, x128 = (x112 + 0.5) * 128 / 112 - 0.5.
"""
import json
import os

import numpy as np
import torch
import torch.utils.data as data
import torchvision.transforms.functional as TF
from PIL import Image
from scipy.ndimage import gaussian_filter

from dataloader.data_utils import RandomRotation
from dataloader.noise import apply_noise_pair

EXCLUDE = {'size', 'no fan', 'fan area'}


def _frames(root, name):
    npy = os.path.join(root, 'videos', name + '.npy')  # unpacked copy (kaggle_bkind.prepare_echonet)
    return np.load(npy, mmap_mode='r') if os.path.exists(npy) else         np.load(os.path.join(root, 'videos', name + '.npz'))['frames']


def echo_backgrounds(root, names):
    """{video: (112, 112) float32 background in [0, 1]}, the per-pixel median over all frames of each video.
    Cached in <root>/backgrounds/clean.npz (computed once; write then rename, so runs sharing it are safe)."""
    from multiprocessing.pool import ThreadPool
    f = os.path.join(root, 'backgrounds', 'clean.npz')
    have = dict(np.load(f)) if os.path.exists(f) else {}
    todo = [n for n in names if n not in have]
    if todo:
        print(f'echo backgrounds: computing {len(todo)} videos', flush=True)
        with ThreadPool(8) as pool:
            bgs = pool.map(lambda n: np.median(np.asarray(_frames(root, n)), 0).astype(np.float16), todo)
        have.update(zip(todo, bgs))
        os.makedirs(os.path.dirname(f), exist_ok=True)
        tmp = f'{f}.{os.getpid()}.tmp.npz'
        np.savez(tmp, **have)
        os.replace(tmp, f)
    return {n: have[n].astype(np.float32) / 255 for n in names}


def echo_pairs(root, split, frame_gap_s=0.1, pair_stride=10):
    """[(video, t, t + gap)] for the usable videos of `split` (TRAIN / VAL / TEST)."""
    info = json.load(open(os.path.join(root, 'videos.json')))
    pairs = []
    for name, r in sorted(info.items()):
        if r['split'] != split or set(r['flags']) & EXCLUDE:
            continue
        gap = max(1, int(round(frame_gap_s * r['fps'])))
        pairs += [(name, t, t + gap) for t in range(0, r['frames'] - gap, pair_stride)]
    return pairs


class EchoDataset(data.Dataset):
    def __init__(self, root, transform=None, target_transform=None, image_size=(128, 128), split='TRAIN',
                 frame_gap_s=0.1, pair_stride=10, noise=None, rotation=True, motion_mask=None, tracks=None):
        self.root, self.split = root, split
        self.samples = echo_pairs(root, split, frame_gap_s, pair_stride)
        self.transform, self.target_transform = transform, target_transform
        self._image_size = image_size
        self.noise = noise
        self.rotation = rotation
        if rotation:
            self.transform_rot = RandomRotation(180)
        self.tracks = dict(tracks) if tracks else None
        if self.tracks:
            assert not noise, 'echo tracks: clean frames only for now'
            assert abs(image_size[0] - 128) < 1, 'echo tracks: the coordinate map assumes 128 px'
            print(f'tracks: {self.tracks}', flush=True)
        self.motion_mask = dict(motion_mask) if motion_mask else None
        self.backgrounds = None
        if self.motion_mask:
            assert not noise, 'echo motion_mask: clean frames only for now (backgrounds are from clean frames)'
            self.backgrounds = echo_backgrounds(root, sorted({s[0] for s in self.samples}))
            print(f'motion mask {self.motion_mask}: backgrounds of {len(self.backgrounds)} videos ready', flush=True)
        print(f'EchoNet {split}: {len(self.samples)} pairs from {len({s[0] for s in self.samples})} videos '
              f'(gap {frame_gap_s} s, a pair every {pair_stride} frames)', flush=True)

    def _path(self, name, t):  # virtual frame path: the noise seed and the sample names use it
        return os.path.join(self.root, name, f'image_{t:08d}.png')

    def __getitem__(self, index):
        name, t0, t1 = self.samples[index]
        frames = _frames(self.root, name)
        height, width = self._image_size[:2]
        paths = [self._path(name, t0), self._path(name, t1)]
        ims = [Image.fromarray(np.asarray(frames[t])).convert('RGB').resize((width, height), Image.BILINEAR) for t in (t0, t1)]
        image0, image1 = apply_noise_pair(ims, self.noise, paths)

        rot_image1 = self.target_transform(TF.rotate(image1, 90))
        rot_image2 = self.target_transform(TF.rotate(image1, 180))
        rot_image3 = self.target_transform(TF.rotate(image1, -90))
        image0 = self.transform(image0)
        image1 = self.target_transform(image1)

        mask = torch.ones((1, height, width))
        loss_mask = mask
        if self.backgrounds is not None:  # foreground: where A or B differs from the video's median frame
            bg = self.backgrounds[name]
            sigma, tau = float(self.motion_mask.get('sigma', 2.0)), float(self.motion_mask.get('tau', 0.1))
            fg = np.maximum(*[gaussian_filter(np.abs(np.asarray(frames[t], np.float32) / 255 - bg), sigma)
                              for t in (t0, t1)])
            fg = np.clip(fg / tau, 0, 1).astype(np.float32)
            fg = np.asarray(Image.fromarray(fg, 'F').resize((width, height), Image.BILINEAR))
            loss_mask = torch.from_numpy(fg.copy()).unsqueeze(0)
        out = (image0, image1, loss_mask, mask, rot_image1, rot_image2, rot_image3, paths[0], paths[1])
        if self.tracks:
            out = out + (self._tracks(name, t0),)
        return out

    def _tracks(self, name, t):
        n_max = int(self.tracks.get('max_points', 512))
        out = torch.zeros(n_max, 5)
        f = os.path.join(self.tracks['dir'], name + '.npz')
        if not os.path.exists(f):  # no tracks for this video (e.g. still being computed): no loss for this pair
            return out
        z = np.load(f)
        p = np.flatnonzero(z['frames'] == t)
        if not len(p):
            return out
        s, e = int(z['offsets'][p[0]]), int(z['offsets'][p[0] + 1])
        idx = np.arange(s, e)
        if len(idx) > n_max:
            idx = np.random.choice(idx, n_max, replace=False)
        if len(idx):
            ab = np.concatenate([z['a'][idx], z['b'][idx]], 1).astype(np.float32)   # px at 112
            x128 = (ab + 0.5) * 128 / 112 - 0.5
            out[:len(idx), :4] = torch.from_numpy((x128 - 1.5) / 62 - 1)
            out[:len(idx), 4] = 1
        return out

    def __len__(self):
        return len(self.samples)
