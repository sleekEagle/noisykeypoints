"""noisykeypoints: train / extract the official AutoLink (He et al., NeurIPS 2022; MIT; vendored from upstream 3fbde11)
as a benchmark baseline on our datasets, with our noise (third_party/BKinD/dataloader/noise.py).

AutoLink's own encoder, decoder and perceptual loss (models/encoder.py, models/decoder.py, utils_/loss.py) and its
settings: 20k steps, batch 64, AdamW lr 1e-4 (weight decay 1e-3, as its code), mixed precision, 80% of a 16 x 16
grid masked, edge thickness 5e-5 (paper Sec. 3.3), sklr 512, random horizontal flips, images in [-1, 1]. Only the
training loop is ours (plain PyTorch instead of pytorch-lightning 1.5, which does not run with our torch), and the
decoder draws its edge map at the image's size (CalMS21 frames are 256 px; the detector itself always looks at the
frame resized to 128, as in the official code).

Data: frame A of every training pair, exactly as BKinD sees it (same pairs, resize, noise via apply_noise_pair on
the pair, keyed by path), so all methods see the same noisy frames.
  --dataset calms21   CalMS21_bkind/train pairs (i, i+6), 256 px
  --dataset mpi3dhp   prepared 128 px crop pairs, training subjects S1-S6

    python train_ours.py --name CalMS21_autolink_clean_s1 --dataset calms21 --data /root/data/CalMS21_bkind/train
    python train_ours.py --name ... --extract     # keypoints for eval_calms21.py / eval_mpi3dhp.py --keypoints
Writes <out>/<name>/{autolink.pt, log.txt, samples/step_*.png}; --extract writes <out>/<name>/autolink_keypoints.npz.
"""
import argparse
import json
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, 'third_party', 'BKinD'))
sys.path.insert(0, os.path.join(REPO, 'scripts'))

# AutoLink's model files import pytorch_lightning only for type hints; a stub avoids installing the old version
_pl = types.ModuleType('pytorch_lightning')
_pl.utilities = types.SimpleNamespace(parsing=types.SimpleNamespace(AttributeDict=dict))
_pl.LightningModule = types.SimpleNamespace(hparams=dict)
sys.modules.setdefault('pytorch_lightning', _pl)

from dataloader.noise import apply_noise_pair  # noqa: E402
from models.decoder import Decoder  # noqa: E402
from models.encoder import Encoder  # noqa: E402
from utils_.loss import VGGPerceptualLoss  # noqa: E402


class HP(dict):
    __getattr__ = dict.__getitem__


def calms21_pairs(data):
    out = []
    for v in sorted(d for d in os.listdir(data) if os.path.isdir(os.path.join(data, d))):
        frames = {int(f[6:14]): os.path.join(data, v, f) for f in os.listdir(os.path.join(data, v))
                  if f.startswith('image_') and f.endswith('.png')}
        out += [(frames[f], frames[f + 6]) for f in sorted(frames) if f % 7 == 0 and f + 6 in frames]
    return out, 256


def mpi3dhp_pairs(data, subjects=(1, 2, 3, 4, 5, 6)):
    from dataloader.mpi3dhp_dataset import pair_paths
    z = np.load(os.path.join(data, 'pairs.npz'))
    idx = np.where(np.isin(z['subject'], list(subjects)))[0]
    return [pair_paths(data, *(int(z[k][i]) for k in ('subject', 'seq', 'cam', 't', 'gap'))) for i in idx], 128


class FramesA(torch.utils.data.Dataset):
    def __init__(self, pairs, size, noise, flip):
        self.pairs, self.size, self.noise, self.flip = pairs, size, noise, flip

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        pa, pb = self.pairs[i]
        ims = [Image.open(p).convert('RGB').resize((self.size, self.size), Image.BILINEAR) for p in (pa, pb)]
        im = apply_noise_pair(ims, self.noise, [pa, pb])[0] if self.noise else ims[0]
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)
        if self.flip and np.random.rand() < 0.5:
            x = x.flip(-1)
        return x


def build(hp, dev):
    return Encoder(hp).to(dev), Decoder(hp).to(dev)


def save_sample(path, img, kp):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = min(8, len(img))
    fig, ax = plt.subplots(1, n, figsize=(2 * n, 2))
    for j in range(n):
        im = (img[j].permute(1, 2, 0).cpu().numpy() + 1) / 2
        s = im.shape[0]
        ax[j].imshow(np.clip(im, 0, 1))
        k = (kp[j].cpu().numpy() + 1) / 2 * (s - 1)
        ax[j].scatter(k[:, 1], k[:, 0], c=np.arange(len(k)), cmap='gist_rainbow', s=12)
        ax[j].axis('off')
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--dataset', choices=['calms21', 'mpi3dhp'], required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', default='/workspace/runs')
    ap.add_argument('--noise', default='null', help='JSON noise config (null = clean)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--n_parts', type=int, default=10)
    ap.add_argument('--missing', type=float, default=0.8)
    ap.add_argument('--block', type=int, default=16)
    ap.add_argument('--thick', type=float, default=5e-5)
    ap.add_argument('--sklr', type=float, default=512)
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--extract', action='store_true')
    ap.add_argument('--extract-name', default='autolink_keypoints.npz',
                    help='--extract: file in the run folder (e.g. autolink_keypoints_test.npz with --data .../test)')
    ap.add_argument('--stride', type=int, default=1, help='--extract: every n-th pair')
    a = ap.parse_args()
    dev = 'cuda'
    d = os.path.join(a.out, a.name)
    os.makedirs(os.path.join(d, 'samples'), exist_ok=True)
    ck_path = os.path.join(d, 'autolink.pt')
    noise = json.loads(a.noise)
    if a.extract:
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        a2 = ck['args']
        hp = HP(n_parts=a2['n_parts'], missing=a2['missing'], block=a2['block'], thick=a2['thick'], sklr=a2['sklr'])
        enc, _ = build(hp, dev)
        enc.load_state_dict(ck['encoder'])
        enc.eval()
        noise = ck['noise']
        if a2['dataset'] == 'calms21':
            pairs, size = calms21_pairs(a.data)
        else:
            from dataloader.mpi3dhp_dataset import pair_paths
            z = np.load(os.path.join(a.data, 'pairs.npz'))
            pairs = [pair_paths(a.data, *(int(z[k][i]) for k in ('subject', 'seq', 'cam', 't', 'gap')))
                     for i in range(len(z['t']))]
            size = 128
        pairs = pairs[::a.stride]
        dl = torch.utils.data.DataLoader(FramesA(pairs, size, noise, False), batch_size=256, num_workers=a.workers)
        ks = []
        with torch.no_grad():
            for x in dl:
                ks.append(enc({'img': x.to(dev)})['keypoints'].float().cpu().numpy()[..., ::-1])   # (y, x) -> (x, y)
        k = np.ascontiguousarray(np.concatenate(ks))
        vid = [os.path.basename(os.path.dirname(pa)) for pa, _ in pairs]
        fr = [int(os.path.basename(pa).split('_')[-1].split('.')[0]) for pa, _ in pairs]
        np.savez_compressed(os.path.join(d, a.extract_name), kpts=k, videos=np.array(vid), frames=np.array(fr),
                            epoch=int(ck['step']), method='autolink')
        print(f'wrote {d}/{a.extract_name}: {k.shape}', flush=True)
        return

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    hp = HP(n_parts=a.n_parts, missing=a.missing, block=a.block, thick=a.thick, sklr=a.sklr)
    enc, dec = build(hp, dev)
    vgg = VGGPerceptualLoss().to(dev).eval()
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-3)
    scaler = torch.amp.GradScaler('cuda')
    step = 0
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        enc.load_state_dict(ck['encoder'])
        dec.load_state_dict(ck['decoder'])
        opt.load_state_dict(ck['opt'])
        scaler.load_state_dict(ck['scaler'])
        step = ck['step']
        print(f'resumed at step {step}', flush=True)
    if step >= a.steps:
        print('TRAINING COMPLETE', flush=True)
        return
    pairs, size = calms21_pairs(a.data) if a.dataset == 'calms21' else mpi3dhp_pairs(a.data)
    dl = torch.utils.data.DataLoader(FramesA(pairs, size, noise, True), batch_size=a.batch, shuffle=True,
                                     num_workers=a.workers, drop_last=True, persistent_workers=True,
                                     worker_init_fn=lambda w: np.random.seed((a.seed * 1000 + w + step) % 2 ** 32))
    log = open(os.path.join(d, 'log.txt'), 'a')
    print(f'{a.name}: {a.dataset}, {len(pairs)} frames at {size} px, noise {noise}, {vars(hp)}', file=log, flush=True)
    t0, run = time.time(), []
    enc.train()
    dec.train()

    def save():
        torch.save(dict(encoder=enc.state_dict(), decoder=dec.state_dict(), opt=opt.state_dict(),
                        scaler=scaler.state_dict(), step=step, args=vars(a), noise=noise), ck_path + '.tmp')
        os.replace(ck_path + '.tmp', ck_path)

    while step < a.steps:
        for x in dl:
            x = x.to(dev, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16):
                out = dec(enc({'img': x}, need_masked_img=True))
                loss = vgg(out['img'].float(), x)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            run.append(loss.item())
            if step % 200 == 0:
                msg = (f'step {step}/{a.steps}  loss {np.mean(run[-200:]):.4f}  alpha {dec.alpha.item():.3f}  '
                       f'({(time.time() - t0) / 200:.3f} s/step)')
                print(msg, flush=True)
                print(msg, file=log, flush=True)
                t0 = time.time()
            if step % 2000 == 0 or step == a.steps:
                save_sample(os.path.join(d, 'samples', f'step_{step:06d}.png'), x.detach(), out['keypoints'].detach().float())
                save()
            if step >= a.steps:
                break
    save()
    print('TRAINING COMPLETE', flush=True)


if __name__ == '__main__':
    main()
