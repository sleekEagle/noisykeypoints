"""Train the built-in point tracker (model/point_tracker.py) on EchoNet-Dynamic, keypoint detector frozen.

Supervision: the precomputed CoTracker3 tracks (scripts/precompute_tracks_echo.py, <tracks>/<video>.npz):
for each loader pair (t, t + gap) the positions of ~1,000 grid points in both frames. The tracker sees
frames A and B, the points' positions in A, and must predict their positions in B (distillation). Pairs
are flipped (B -> A) half the time, so it also learns to track backwards. Features come from the frozen
detector of --run (default EchoNet_ct4_clean_s1) plus the tracker's own small CNN.

Each epoch is scored on fixed VAL pairs (end-point error vs CoTracker3, px at 112, all points and points
that move > 2 px, next to 'no motion'), and on the ED -> ES landmark check (apex, annulus, outline traced
on one frame, tracked by chaining pairs of `gap` frames to the other traced frame, error vs the tracing),
next to CoTracker3's own check (<tracks>/check.tsv) on the same videos.

    python scripts/train_tracker_echo.py --name trk_ct4 [--epochs 8] [--limit 50 --val-videos 20 (smoke test)]
Writes /workspace/trackers/<name>/{tracker.pt, log.txt, val.json}. --check-only re-scores a saved tracker.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'third_party', 'BKinD'))
from model.kpt_detector import Model  # noqa: E402
from model.point_tracker import PointTracker  # noqa: E402

EXCLUDE = {'size', 'no fan', 'fan area'}
S = 128
PX = 62 * 112 / 128        # 1 unit of [-1, 1] keypoint coordinates = 54.25 px at 112
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def px112_to_unit(x):
    return ((x + 0.5) * 128 / 112 - 0.5 - 1.5) / 62 - 1


def frames_of(data, v):
    return np.load(os.path.join(data, 'videos', v + '.npy'), mmap_mode='r')


class Pairs(torch.utils.data.Dataset):
    def __init__(self, data, tracks, videos, n_pts, flip, seed=None):
        self.data, self.tracks, self.n_pts, self.flip, self.seed = data, tracks, n_pts, flip, seed
        self.items = []
        for v in videos:
            f = os.path.join(tracks, v + '.npz')
            if os.path.exists(f):
                z = np.load(f)
                g = int(z['gap'])
                self.items += [(v, p, int(t), g) for p, t in enumerate(z['frames'])]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        v, p, t, g = self.items[i]
        rng = np.random.default_rng(None if self.seed is None else self.seed + i)
        z = np.load(os.path.join(self.tracks, v + '.npz'))
        s, e = int(z['offsets'][p]), int(z['offsets'][p + 1])
        idx = np.arange(s, e)
        if len(idx) > self.n_pts:
            if self.flip:  # training: favour points that move (most barely move in 0.1 s)
                d = np.linalg.norm(z['b'][idx].astype(np.float32) - z['a'][idx].astype(np.float32), axis=1)
                w = 0.05 + np.clip(d, 0, 3)
                idx = rng.choice(idx, self.n_pts, replace=False, p=w / w.sum())
            else:
                idx = rng.choice(idx, self.n_pts, replace=False)
        a = px112_to_unit(z['a'][idx].astype(np.float32))
        b = px112_to_unit(z['b'][idx].astype(np.float32))
        fr = frames_of(self.data, v)
        A, B = np.array(fr[t]), np.array(fr[t + g])
        if self.flip and rng.random() < 0.5:
            A, B, a, b = B, A, b, a
        pts = np.zeros((self.n_pts, 4), np.float32)
        pts[:len(idx), :2], pts[:len(idx), 2:] = a, b
        valid = np.zeros(self.n_pts, bool)
        valid[:len(idx)] = True
        return torch.from_numpy(np.stack([A, B])), torch.from_numpy(pts), torch.from_numpy(valid)


def to_input(x):
    """(B, ..., 112, 112) uint8 -> (B*..., 3, 128, 128) normalised, as the loader (bilinear up to 128)."""
    x = x.reshape(-1, 1, 112, 112).float().div(255)
    x = F.interpolate(x, size=(S, S), mode='bilinear', align_corners=False).clamp(0, 1).expand(-1, 3, -1, -1)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def load_detector(ckpt, dev):
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in ck['state_dict'].items()}
    m = Model(10, pretrained=False, output_shape=(S // 4, S // 4))
    md = m.state_dict()
    m.load_state_dict({k: v for k, v in sd.items() if k in md and v.shape == md[k].shape})
    for q in m.parameters():
        q.requires_grad_(False)
    return m.to(dev).eval()


def feats(det, trk, img):
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        fm = det.kptNet(det.encoder(img))[0][-1]
    return trk.features(fm.float(), img)


def epe(trk, det, loader, dev):
    trk.eval()
    err, still, mov = [], [], []
    with torch.no_grad():
        for x, pts, valid in loader:
            x, pts, valid = x.to(dev), pts.to(dev), valid.to(dev)
            img = to_input(x)
            f = feats(det, trk, img).reshape(x.shape[0], 2, -1, S // 4, S // 4)
            pred = trk(f[:, 0], f[:, 1], pts[..., :2], valid)[-1]
            d = ((pred - pts[..., 2:]).norm(dim=-1) * PX)[valid]
            n = ((pts[..., :2] - pts[..., 2:]).norm(dim=-1) * PX)[valid]
            err.append(d.cpu()), still.append(n.cpu())
    trk.train()
    e, n = torch.cat(err).numpy(), torch.cat(still).numpy()
    m = n > 2
    return dict(epe=float(e.mean()), epe_median=float(np.median(e)), epe_moving=float(e[m].mean()),
                nomotion_moving=float(n[m].mean()), moving_share=float(m.mean()), points=int(len(e)))


def check_ed_es(trk, det, data, videos, info, tracks, dev):
    """Track the traced apex / annulus / outline from the first traced frame to the other by chaining pairs."""
    lab = np.load(os.path.join(data, 'labels.npz'))
    cot = {}
    cf = os.path.join(tracks, 'check.tsv')
    if os.path.exists(cf):
        for line in open(cf):
            r = line.split('\t')
            cot[r[0]] = [float(x) for x in r[1:4]]
    trk.eval()
    rows = []
    with torch.no_grad():
        for v in videos:
            if f'{v}/frames' not in lab.files:
                continue
            fr = [int(x) for x in lab[f'{v}/frames']]
            j0, j1 = (0, 1) if fr[0] <= fr[1] else (1, 0)
            s, e = fr[j0], fr[j1]
            if e - s < 1:
                continue
            lm, ct = lab[f'{v}/landmarks'], lab[f'{v}/contour']
            P0 = np.concatenate([lm[j0], ct[j0]]).astype(np.float32)
            P1 = np.concatenate([lm[j1], ct[j1]])
            g = max(1, int(round(0.1 * info[v]['fps'])))
            stops = list(range(s, e, g)) + [e]
            video = torch.from_numpy(np.array(frames_of(data, v)[stops])).to(dev)
            f = feats(det, trk, to_input(video))
            p = torch.from_numpy(px112_to_unit(P0))[None].to(dev)
            for k in range(len(stops) - 1):
                p = trk(f[k:k + 1], f[k + 1:k + 2], p)[-1]
            u = p[0].cpu().numpy()
            out = ((u + 1) * 62 + 1.5 + 0.5) * 112 / 128 - 0.5                 # back to px at 112
            err = np.linalg.norm(out - P1, axis=1)
            stay = np.linalg.norm(P0 - P1, axis=1)
            rows.append([err[0], err[1:3].mean(), err[3:].mean(), stay[0], stay[1:3].mean(), stay[3:].mean()]
                        + (cot.get(v, [np.nan] * 3)))
    trk.train()
    r = np.array(rows)
    has = ~np.isnan(r[:, 6])
    return dict(videos=len(r), ours_apex_annulus_outline=r[:, :3].mean(0).round(2).tolist(),
                nomotion=r[:, 3:6].mean(0).round(2).tolist(),
                cotracker3=r[has, 6:9].mean(0).round(2).tolist(), cotracker3_videos=int(has.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--run', default='EchoNet_ct4_clean_s1', help='frozen detector')
    ap.add_argument('--runs', default='/workspace/runs')
    ap.add_argument('--data', default='/root/data/echonet')
    ap.add_argument('--tracks', default='/root/data/echonet_tracks')
    ap.add_argument('--out', default='/workspace/trackers')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--points', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--limit', type=int, default=None, help='TRAIN videos (smoke test)')
    ap.add_argument('--val-videos', type=int, default=300)
    ap.add_argument('--max-steps', type=int, default=None, help='steps per epoch (smoke test)')
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--no-cnn', action='store_true', help='ablation: no own image CNN, detector features only')
    a = ap.parse_args()
    dev = 'cuda'
    torch.manual_seed(1)
    out = os.path.join(a.out, a.name)
    os.makedirs(out, exist_ok=True)
    info = json.load(open(os.path.join(a.data, 'videos.json')))
    split = lambda s: sorted(v for v, r in info.items() if r['split'] == s and not set(r['flags']) & EXCLUDE)
    train_v = list(np.random.default_rng(0).permutation(split('TRAIN')))[:a.limit]
    val_v = list(np.random.default_rng(0).permutation(split('VAL')))[:a.val_videos]
    det = load_detector(os.path.join(a.runs, a.run, 'checkpoint.pth.tar'), dev)
    trk = PointTracker(cnn=not a.no_cnn).to(dev)
    log = open(os.path.join(out, 'log.txt'), 'a')

    def say(s):
        print(s, flush=True)
        log.write(s + '\n')
        log.flush()

    val_dl = torch.utils.data.DataLoader(Pairs(a.data, a.tracks, val_v, 512, False, seed=0), batch_size=a.batch,
                                         num_workers=a.workers)
    if a.check_only:
        trk.load_state_dict(torch.load(os.path.join(out, 'tracker.pt'), map_location=dev)['tracker'])
        res = dict(val=epe(trk, det, val_dl, dev), ed_es=check_ed_es(trk, det, a.data, val_v, info, a.tracks, dev))
        say(json.dumps(res))
        return
    ds = Pairs(a.data, a.tracks, train_v, a.points, True)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=True)
    steps = min(len(dl), a.max_steps or len(dl))
    opt = torch.optim.AdamW(trk.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps,
                                                pct_start=max(0.05, 3 / (a.epochs * steps)))
    say(f'{a.name}: detector {a.run}, {len(ds)} TRAIN pairs ({len(train_v)} videos), {steps} steps/epoch, '
        f'{len(val_dl.dataset)} VAL pairs, tracker {sum(p.numel() for p in trk.parameters()) / 1e6:.2f} M params')
    hist = []
    for ep in range(a.epochs):
        t0, run = time.time(), []
        for i, (x, pts, valid) in enumerate(dl):
            if i >= steps:
                break
            x, pts, valid = x.to(dev, non_blocking=True), pts.to(dev), valid.to(dev)
            img = to_input(x)
            f = feats(det, trk, img).reshape(x.shape[0], 2, -1, S // 4, S // 4)
            preds = trk(f[:, 0], f[:, 1], pts[..., :2], valid)
            n = len(preds)
            loss = sum(0.8 ** (n - 1 - k) * (p - pts[..., 2:]).abs().sum(-1)[valid].mean() for k, p in enumerate(preds))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trk.parameters(), 1.0)
            opt.step()
            sched.step()
            run.append(((preds[-1] - pts[..., 2:]).norm(dim=-1)[valid].mean() * PX).item())
            if i % 200 == 0:
                say(f'epoch {ep} step {i}/{steps}  loss {loss.item():.4f}  train EPE {np.mean(run[-200:]):.2f} px  '
                    f'({(time.time() - t0) / (i + 1):.3f} s/step)')
        torch.save(dict(tracker=trk.state_dict(), epoch=ep + 1, detector=a.run, args=vars(a)),
                   os.path.join(out, 'tracker.pt'))
        res = dict(epoch=ep + 1, minutes=(time.time() - t0) / 60, val=epe(trk, det, val_dl, dev),
                   ed_es=check_ed_es(trk, det, a.data, val_v, info, a.tracks, dev))
        hist.append(res)
        json.dump(hist, open(os.path.join(out, 'val.json'), 'w'), indent=1)
        say('VAL ' + json.dumps(res))
    say('done')


if __name__ == '__main__':
    main()
