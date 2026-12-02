"""noisykeypoints: MPI-INF-3DHP pairs for BKinD (scripts/prepare_mpi3dhp.py output: 128 px person crops).

Each item is a pair (A, B) = frames t and t + 0.4 s of one camera, both cropped with A's box, already at the
network size. Noise (dataloader/noise.py) is added after loading, keyed by the crop's own path
(<S>_<Seq>_cam<c>_a|b / image_<frame>), so A and B get independent noise and the same frame always the same.
Returns the same tuple as mouse_dataset.MouseDataset: (A, B, loss_mask, mask, rot90(B), rot180(B), rot-90(B),
path A, path B). `subjects` picks the split (default train S1-S6; S7, S8 are held out for scoring).
"""
import os

import numpy as np
import torch
import torch.utils.data as data
import torchvision
import torchvision.transforms.functional as TF

from dataloader.data_utils import default_loader
from dataloader.noise import apply_noise_pair

TRAIN_SUBJECTS = (1, 2, 3, 4, 5, 6)


def pair_paths(root, s, q, c, t, gap):
    return (os.path.join(root, f'S{s}_Seq{q}_cam{c}_a', f'image_{t:06d}.png'),
            os.path.join(root, f'S{s}_Seq{q}_cam{c}_b', f'image_{t + gap:06d}.png'))


class MPI3DHPDataset(data.Dataset):
    def __init__(self, root, transform=None, target_transform=None, image_size=(128, 128), loader=default_loader,
                 noise=None, subjects=TRAIN_SUBJECTS):
        z = np.load(os.path.join(root, 'pairs.npz'))
        keep = np.isin(z['subject'], list(subjects))
        self.samples = [pair_paths(root, *(int(z[k][i]) for k in ('subject', 'seq', 'cam', 't', 'gap')))
                        for i in np.where(keep)[0]]
        self.transform, self.target_transform = transform, target_transform
        self.loader, self.noise = loader, noise
        self._image_size = image_size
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
        return (image0, image1, mask, mask, rots[0], rots[1], rots[2], p0, p1)
