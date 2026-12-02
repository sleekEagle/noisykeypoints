"""Score trained MPI-INF-3DHP runs (BKinD / ct4 on the 128 px person crops of scripts/prepare_mpi3dhp.py).

1. Run the keypoint network on frame A of every pair (noised exactly as in the run's training: config noise,
   keyed by the crop path). --stride N uses every N-th pair.
2. Fit a linear map without bias (as BKinD: no intercept, no regularisation) from the K discovered keypoints to
   the 17 ground-truth joints, both in [-1, 1] crop coordinates, on the training subjects (S1-S6), and apply it
   to the held-out subjects S7, S8.
3. Report on S7-S8: mean joint error in px at 128 and as % of the crop side (BKinD's Human3.6M metric: error
   normalised by image size), PCK@0.05 / 0.1 of the crop side, per-joint error, and the 'mean pose' floor
   (predict the training mean in every frame; a collapsed model gives about this). --source gt = joints as input
   (sanity, ~0), random = random keypoints.

Writes <runs>/<run>/eval/metrics.{json,txt}, keypoints.npz; appends to <runs>/eval_mpi3dhp_summary.tsv.

    python scripts/eval_mpi3dhp.py --run MPI3DHP_clean_s1 [--data /root/data/mpi3dhp]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BK = os.path.join(REPO, 'third_party', 'BKinD')
sys.path.insert(0, BK)
sys.path.insert(0, os.path.join(REPO, 'scripts'))
from dataloader.mpi3dhp_dataset import TRAIN_SUBJECTS, pair_paths  # noqa: E402
from dataloader.noise import apply_noise_pair  # noqa: E402

S = 128
TEST_SUBJECTS = (7, 8)


def run_config(run, runs_dir):
    import yaml
    for p in (os.path.join(BK, 'config', f'kaggle_{run}.yaml'), os.path.join(runs_dir, run, 'config.yaml')):
        if os.path.exists(p):
            return yaml.safe_load(open(p)), p
    return {}, None


class Frames:
    def __init__(self, items, noise):
        self.items, self.noise = items, noise

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import torch
        pa, pb = self.items[i]
        ims = [Image.open(p).convert('RGB') for p in (pa, pb)]
        im = apply_noise_pair(ims, self.noise, [pa, pb])[0] if self.noise else ims[0]
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return (torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1) - mean) / std


def extract(ckpt, items, noise, nkpts, batch, workers):
    import torch
    from model.kpt_detector import Model
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in ck['state_dict'].items()}
    model = Model(nkpts, pretrained=False, output_shape=(S // 4, S // 4))
    md = model.state_dict()
    model.load_state_dict({k: v for k, v in sd.items() if k in md and v.shape == md[k].shape})
    dev = os.environ.get('EVAL_DEVICE', 'cuda')
    model = model.to(dev).eval()
    dl = torch.utils.data.DataLoader(Frames(items, noise), batch_size=batch, num_workers=workers)
    ks, cs, t0 = [], [], time.time()
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16 if dev == 'cuda' else torch.bfloat16):
        for i, x in enumerate(dl):
            out = model(x.to(dev, non_blocking=True))
            ks.append(torch.stack(out[0], dim=-1).float().cpu().numpy())
            cs.append(out[5].float().cpu().numpy())
            if i % 100 == 0:
                print(f'  {i * batch}/{len(items)} frames, {time.time() - t0:.0f} s', flush=True)
    return np.concatenate(ks), np.concatenate(cs), ck.get('epoch')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', nargs='+', default=['source'])
    ap.add_argument('--runs', default='/workspace/runs')
    ap.add_argument('--data', default='/root/data/mpi3dhp')
    ap.add_argument('--source', default='model', choices=['model', 'gt', 'random'])
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--nkpts', type=int, default=10)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--eval-noise', default=None, help="'clean' to score on clean frames")
    ap.add_argument('--summary', default=None)
    ap.add_argument('--keypoints', default=None, help='npz with kpts (N_pairs, K, 2) in [-1, 1] in pairs.npz order '
                    '(other methods: AutoLink, FOMM); scored instead of running a checkpoint')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    z = np.load(os.path.join(a.data, 'pairs.npz'))
    idx = np.arange(0, len(z['t']), a.stride)
    subj = z['subject'][idx]
    items = [pair_paths(a.data, *(int(z[k][i]) for k in ('subject', 'seq', 'cam', 't', 'gap'))) for i in idx]
    Y = z['joints_a'][idx] / S * 2 - 1                                              # (N, 17, 2) in [-1, 1]
    tr, te = np.isin(subj, TRAIN_SUBJECTS), np.isin(subj, TEST_SUBJECTS)
    names = [str(n) for n in z['joint_names']]
    summary = a.summary or os.path.join(a.runs, 'eval_mpi3dhp_summary.tsv')
    for run in a.run:
        cfg, cfg_path = run_config(run, a.runs) if a.source == 'model' else ({}, None)
        noise = None if a.eval_noise == 'clean' else cfg.get('noise')
        out = a.out or (os.path.join(a.runs, run, 'eval' + ('_clean' if a.eval_noise == 'clean' else ''))
                        if a.source == 'model' else os.path.join(a.runs, 'eval_mpi3dhp_sanity', a.source))
        os.makedirs(out, exist_ok=True)
        epoch, conf = None, None
        if a.source == 'model' and a.keypoints:
            kz = np.load(a.keypoints, allow_pickle=True)
            X = kz['kpts'][idx]
            epoch = int(kz['epoch']) if 'epoch' in kz else None
        elif a.source == 'model':
            print(f'== {run}: noise {noise} ({cfg_path}), {len(items)} frames', flush=True)
            X, conf, epoch = extract(os.path.join(a.runs, run, 'checkpoint.pth.tar'), items, noise, a.nkpts,
                                     a.batch, a.workers)
        elif a.source == 'gt':
            X = Y.copy()
        else:
            X = np.random.default_rng(0).uniform(-1, 1, (len(Y), a.nkpts, 2))
        Xf, Yf = X.reshape(len(X), -1), Y.reshape(len(Y), -1)
        W, *_ = np.linalg.lstsq(Xf[tr], Yf[tr], rcond=None)                      # no bias
        pred = (Xf[te] @ W).reshape(-1, 17, 2)
        err = np.linalg.norm((pred - Y[te]) * S / 2, axis=-1)                       # (Nte, 17) px at 128
        floor = np.linalg.norm((Y[tr].mean(0)[None] - Y[te]) * S / 2, axis=-1)
        m = dict(run=run, epoch=epoch, noise=noise, frames_train=int(tr.sum()), frames_test=int(te.sum()),
                 err_px=float(err.mean()), err_pct=float(err.mean() / S * 100),
                 pck05=float((err <= 0.05 * S).mean()), pck10=float((err <= 0.1 * S).mean()),
                 floor_err_px=float(floor.mean()), floor_pct=float(floor.mean() / S * 100),
                 per_joint_px={n: float(e) for n, e in zip(names, err.mean(0))},
                 kpt_spread_px=float(np.std(X[te] * S / 2, axis=0).mean()))
        json.dump(m, open(os.path.join(out, 'metrics.json'), 'w'), indent=1)
        line = (f"{run}\tepoch {epoch}\terror {m['err_px']:.2f} px ({m['err_pct']:.2f}% of 128)\t"
                f"PCK@0.05 {m['pck05']:.3f} PCK@0.1 {m['pck10']:.3f}\tspread {m['kpt_spread_px']:.1f} px\t"
                f"(floor {m['floor_err_px']:.2f} px, {m['floor_pct']:.2f}%)")
        open(os.path.join(out, 'metrics.txt'), 'w').write(line + '\n' + json.dumps(m['per_joint_px']) + '\n')
        if a.source == 'model':
            np.savez_compressed(os.path.join(out, 'keypoints.npz'), kpts=X, subject=subj, **({} if conf is None else dict(conf=conf)))
            with open(summary, 'a') as f:
                f.write(line + '\n')
        print(line, flush=True)


if __name__ == '__main__':
    main()
