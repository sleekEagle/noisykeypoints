"""noisykeypoints: MPI-INF-3DHP pairs for BKinD (scripts/prepare_mpi3dhp.py output: 128 px person crops).

Each item is a pair (A, B) = frames t and t + 0.4 s of one camera, both cropped with A's box, already at the
network size. Noise (dataloader/noise.py) is added after loading, keyed by the crop's own path
(<S>_<Seq>_cam<c>_a|b / image_<frame>), so A and B get independent noise and the same frame always the same.
Returns the same tuple as mouse_dataset.MouseDataset: (A, B, loss_mask, mask, rot90(B), rot180(B), rot-90(B),
path A, path B). `subjects` picks the split (default train S1-S6; S7, S8 are held out for scoring).

motion_mask (config, for the foreground penalty loss/fg_penalty.py; dict(sigma, tau, recon=False)): loss_mask =
max over A, B of clip(blur(|grey noisy crop - background crop|, sigma px at 128) / tau), with the background
crops of scripts/prepare_mpi3dhp_bg.py (<root>/<S>_<Seq>_cam<c>_bg/image_<t>.png, same box as the pair).
"""
import os

import numpy as np
import torch
import torch.utils.data as data
import torchvision
import torchvision.transforms.functional as TF

from PIL import Image

from dataloader.background import foreground, to_gray
from dataloader.data_utils import default_loader
from dataloader.noise import apply_noise_pair

TRAIN_SUBJECTS = (1, 2, 3, 4, 5, 6)


def bg_path(path_a):
    """Background crop of a pair (scripts/prepare_mpi3dhp_bg.py), from frame A's crop path."""
    d, f = os.path.split(path_a)
    return os.path.join(d[:-2] + '_bg', f)


def pair_paths(root, s, q, c, t, gap):
    return (os.path.join(root, f'S{s}_Seq{q}_cam{c}_a', f'image_{t:06d}.png'),
            os.path.join(root, f'S{s}_Seq{q}_cam{c}_b', f'image_{t + gap:06d}.png'))


class MPI3DHPDataset(data.Dataset):
    def __init__(self, root, transform=None, target_transform=None, image_size=(128, 128), loader=default_loader,
                 noise=None, subjects=TRAIN_SUBJECTS, motion_mask=None):
        z = np.load(os.path.join(root, 'pairs.npz'))
        keep = np.isin(z['subject'], list(subjects))
        self.samples = [pair_paths(root, *(int(z[k][i]) for k in ('subject', 'seq', 'cam', 't', 'gap')))
                        for i in np.where(keep)[0]]
        self.transform, self.target_transform = transform, target_transform
        self.loader, self.noise = loader, noise
        self._image_size = image_size
        self.motion_mask = dict(motion_mask) if motion_mask else None
        if self.motion_mask:
            assert os.path.exists(os.path.join(root, 'BG_DONE')),                 f'{root}: no backgrounds (run scripts/prepare_mpi3dhp_bg.py)'
        print(f'MPI-INF-3DHP: {len(self.samples)} pairs, subjects {list(subjects)}, noise {noise}', flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        p0, p1 = self.samples[index]
        h, w = self._image_size[:2]
        im0 = torchvision.transforms.Resize((h, w))(self.loader(p0))
        im1 = torchvision.transforms.Resize((h, w))(self.loader(p1))
        im0, im1 = apply_noise_pair([im0, im1], self.noise, [p0, p1])
        rots = [self.target_transform(TF.rotate(im1, d)) for d in (90, 180, -90)]
        image0, image1 = self.transform(im0), self.target_transform(im1)
        mask = torch.ones((1, h, w))
        loss_mask = mask
        if self.motion_mask:  # foreground: where A or B differs from the background crop
            bg = np.asarray(Image.open(bg_path(p0)).resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
            sigma, tau = float(self.motion_mask.get('sigma', 1.0)), float(self.motion_mask.get('tau', 0.1))
            fg = np.maximum(*[foreground(to_gray(im), bg, sigma, tau) for im in (im0, im1)])
            loss_mask = torch.from_numpy(fg).float().unsqueeze(0)
        return (image0, image1, loss_mask, mask, rots[0], rots[1], rots[2], p0, p1)
