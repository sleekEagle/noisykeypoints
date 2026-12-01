"""Train the 8-frame tracker (model/point_tracker.py ClipTracker) on EchoNet-Dynamic, keypoint detector frozen.

Supervision: CoTracker3 clip tracks (scripts/precompute_tracks_echo.py --clip 8 -> <tracks>/<video>.npz):
per clip of 8 frames (t, t + step, ..., step = 2 at 50 fps) the positions and visibility of ~1,000 grid
points in all 8 frames. Each training point gets a random query frame among the frames where it is
visible (so the tracker learns to track forward and backward from any frame); the loss is L1 on the other
visible frames, summed over the iterations with weights 0.8^(n-1-k), as CoTracker. Points that move are
oversampled (most barely move).

Per epoch: VAL EPE vs CoTracker3 (px at 112, all and moving > 2 px, next to 'no motion'), and the ED -> ES
landmark check: the traced apex / annulus / outline tracked from the first traced frame to the other by
chaining clips (frames s, s + step, ...; each clip starts where the last ended), next to CoTracker3's own
check (<pair tracks>/check.tsv) and the pairwise tracker's (same videos, from its val.json if given).

    python scripts/train_clip_tracker_echo.py --name trk8_ct4 [--epochs 8] [--limit 50 --val-videos 20 --max-steps 50]
Writes /workspace/trackers/<name>/{tracker.pt, log.txt, val.json}. --check-only re-scores a saved tracker.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'scripts'))
sys.path.insert(0, os.path.join(REPO, 'third_party', 'BKinD'))
from model.point_tracker import ClipTracker  # noqa: E402
from train_tracker_echo import EXCLUDE, PX, S, feats, frames_of, load_detector, px112_to_unit, to_input  # noqa: E402


class Clips(torch.utils.data.Dataset):
    def __init__(self, data, tracks, videos, n_pts, train, seed=None):
        self.data, self.tracks, self.n_pts, self.train, self.seed = data, tracks, n_pts, train, seed
        self.items = []
        for v in videos:
            f = os.path.join(tracks, v + '.npz')
            if os.path.exists(f):
                z = np.load(f)
                st = int(z['step'])
                self.items += [(v, p, int(t), st) for p, t in enumerate(z['frames'])]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        v, p, t, st = self.items[i]
        rng = np.random.default_rng(None if self.seed is None else self.seed + i)
        z = np.load(os.path.join(self.tracks, v + '.npz'))
        s, e = int(z['offsets'][p]), int(z['offsets'][p + 1])
        xy = z['xy'][s:e].astype(np.float32)                                 # (M, T, 2) px at 112
        vis = z['vis'][s:e]                                                  # (M, T)
        M, T = vis.shape
        idx = np.arange(M)
        if M > self.n_pts:
            if self.train:  # favour points that move
                d = np.linalg.norm(xy - xy[:, :1], axis=-1).max(1)
                w = 0.05 + np.clip(d, 0, 3)
                idx = rng.choice(idx, self.n_pts, replace=False, p=w / w.sum())
            else:
                idx = rng.choice(idx, self.n_pts, replace=False)
        xy, vis = xy[idx], vis[idx]
        if self.train:  # random visible query frame per point
            r = rng.random(vis.shape) * vis
            tq = r.argmax(1)
        else:
            tq = np.zeros(len(idx), np.int64)                                 # clip start (visible by construction)
        fr = frames_of(self.data, v)
        clip = np.stack([np.array(fr[t + k * st]) for k in range(T)])
        n = len(idx)
        pts = np.zeros((self.n_pts, T, 2), np.float32)
        pts[:n] = px112_to_unit(xy)
        vv = np.zeros((self.n_pts, T), bool)
        vv[:n] = vis
        q = np.zeros(self.n_pts, np.int64)
        q[:n] = tq
        valid = np.zeros(self.n_pts, bool)
        valid[:n] = True
        return torch.from_numpy(clip), torch.from_numpy(pts), torch.from_numpy(vv), torch.from_numpy(q), \
            torch.from_numpy(valid)


def clip_feats(det, trk, x):
    B, T = x.shape[:2]
    return feats(det, trk, to_input(x)).reshape(B, T, -1, S // 4, S // 4)


def query_pos(pts, tq):
    return torch.gather(pts, 2, tq[:, :, None, None].expand(-1, -1, 1, 2))[:, :, 0]


def run_clip(trk, fc, q, tq, valid=None, iters=None, grow=False):
    """Final estimates (B, N, T, 2). grow (queries at frame 0 only): track frames 0-1, then 0-3, then 0-7, ...;
    each longer pass starts from the previous answers, new frames from the last answered frame."""
    T = fc.shape[1]
    if not grow:
        return trk(fc, q, tq, valid, iters=iters)[-1]
    p, L = None, 2
    while True:
        L = min(L, T)
        init = q[:, :, None].expand(-1, -1, L, -1).clone()
        if p is not None:
            n = p.shape[2]
            init[:, :, :n] = p
            init[:, :, n:] = p[:, :, -1:]
        p = trk(fc[:, :L], q, tq, valid, init=init, iters=iters)[-1]
        if L == T:
            return p
        L *= 2


def epe(trk, det, loader, dev, iters=None, grow=False):
    trk.eval()
    err, still = [], []
    with torch.no_grad():
        for x, pts, vis, tq, valid in loader:
            x, pts, vis, tq, valid = [y.to(dev) for y in (x, pts, vis, tq, valid)]
            q = query_pos(pts, tq)
            pred = run_clip(trk, clip_feats(det, trk, x), q, tq, valid, iters, grow)
            m = vis & valid[..., None] & (torch.arange(pts.shape[2], device=dev) != tq[..., None])
            err.append(((pred - pts).norm(dim=-1) * PX)[m].cpu())
            still.append(((q[:, :, None] - pts).norm(dim=-1) * PX)[m].cpu())
    trk.train()
    e, n = torch.cat(err).numpy(), torch.cat(still).numpy()
    mv = n > 2
    return dict(epe=float(e.mean()), epe_median=float(np.median(e)), epe_moving=float(e[mv].mean()),
                nomotion_moving=float(n[mv].mean()), moving_share=float(mv.mean()), points=int(len(e)))


def check_ed_es(trk, det, data, videos, info, pair_tracks, T, step_s, dev, iters=None, grow=False):
    """Traced apex / annulus / outline from the first traced frame to the other, by chaining clips of T frames."""
    lab = np.load(os.path.join(data, 'labels.npz'))
    cot = {}
    cf = os.path.join(pair_tracks, 'check.tsv')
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
            st = max(1, int(round(step_s * info[v]['fps'])))
            stops = list(range(s, e, st)) + [e]
            video = torch.from_numpy(np.array(frames_of(data, v)[stops])).to(dev)
            f = feats(det, trk, to_input(video))                                # (L, C, H, W)
            p = torch.from_numpy(px112_to_unit(P0))[None].to(dev)
            k = 0
            while k < len(stops) - 1:
                c = f[k:k + T][None]                                             # up to T frames, starting at k
                out = run_clip(trk, c, p, torch.zeros(p.shape[:2], dtype=torch.long, device=dev), None, iters, grow)
                p = out[:, :, -1]
                k += c.shape[1] - 1
            u = p[0].cpu().numpy()
            pos = ((u + 1) * 62 + 1.5 + 0.5) * 112 / 128 - 0.5
            err = np.linalg.norm(pos - P1, axis=1)
            stay = np.linalg.norm(P0 - P1, axis=1)
            rows.append([err[0], err[1:3].mean(), err[3:].mean(), stay[0], stay[1:3].mean(), stay[3:].mean()]
                        + cot.get(v, [np.nan] * 3))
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
    ap.add_argument('--tracks', default='/root/data/echonet_tracks8')
    ap.add_argument('--pair-tracks', default='/workspace/tracks_echo/clean', help='for CoTracker3 check.tsv')
    ap.add_argument('--out', default='/workspace/trackers')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--points', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--limit', type=int, default=None, help='TRAIN videos (smoke test)')
    ap.add_argument('--val-videos', type=int, default=300)
    ap.add_argument('--max-steps', type=int, default=None, help='steps per epoch (smoke test)')
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--no-cnn', action='store_true')
    ap.add_argument('--test-iters', type=int, default=None, help='--check-only: update steps (default as trained)')
    ap.add_argument('--grow', action='store_true', help='--check-only: grow the clip 2 -> 4 -> 8 frames, warm start')
    a = ap.parse_args()
    dev = 'cuda'
    torch.manual_seed(1)
    out = os.path.join(a.out, a.name)
    os.makedirs(out, exist_ok=True)
    info = json.load(open(os.path.join(a.data, 'videos.json')))
    settings = json.load(open(os.path.join(a.tracks, 'settings.json')))
    T, step_s = settings['clip'], settings['clip_step_s']
    split = lambda s: sorted(v for v, r in info.items() if r['split'] == s and not set(r['flags']) & EXCLUDE)
    train_v = list(np.random.default_rng(0).permutation(split('TRAIN')))[:a.limit]
    val_v = list(np.random.default_rng(0).permutation(split('VAL')))[:a.val_videos]
    det = load_detector(os.path.join(a.runs, a.run, 'checkpoint.pth.tar'), dev)
    trk = ClipTracker(cnn=not a.no_cnn).to(dev)
    log = open(os.path.join(out, 'log.txt'), 'a')

    def say(s):
        print(s, flush=True)
        log.write(s + '\n')
        log.flush()

    val_dl = torch.utils.data.DataLoader(Clips(a.data, a.tracks, val_v, 512, False, seed=0), batch_size=a.batch,
                                         num_workers=a.workers)
    if a.check_only:
        trk.load_state_dict(torch.load(os.path.join(out, 'tracker.pt'), map_location=dev)['tracker'])
        say('CHECK ' + json.dumps(dict(iters=a.test_iters or trk.iters, grow=a.grow,
                                       val=epe(trk, det, val_dl, dev, a.test_iters, a.grow),
                                       ed_es=check_ed_es(trk, det, a.data, val_v, info, a.pair_tracks, T, step_s,
                                                         dev, a.test_iters, a.grow))))
        return
    ds = Clips(a.data, a.tracks, train_v, a.points, True)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=True)
    steps = min(len(dl), a.max_steps or len(dl))
    opt = torch.optim.AdamW(trk.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps,
                                                pct_start=max(0.05, 3 / (a.epochs * steps)))
    say(f'{a.name}: detector {a.run}, clips of {T} frames (step {step_s} s), {len(ds)} TRAIN clips '
        f'({len(train_v)} videos), {steps} steps/epoch, {len(val_dl.dataset)} VAL clips, '
        f'tracker {sum(p.numel() for p in trk.parameters()) / 1e6:.2f} M params')
    hist = []
    for ep in range(a.epochs):
        t0, run = time.time(), []
        for i, (x, pts, vis, tq, valid) in enumerate(dl):
            if i >= steps:
                break
            x, pts, vis, tq, valid = [y.to(dev, non_blocking=True) for y in (x, pts, vis, tq, valid)]
            preds = trk(clip_feats(det, trk, x), query_pos(pts, tq), tq, valid)
            m = vis & valid[..., None] & (torch.arange(pts.shape[2], device=dev) != tq[..., None])
            n = len(preds)
            loss = sum(0.8 ** (n - 1 - k) * (p - pts).abs().sum(-1)[m].mean() for k, p in enumerate(preds))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trk.parameters(), 1.0)
            opt.step()
            sched.step()
            run.append(((preds[-1] - pts).norm(dim=-1)[m].mean() * PX).item())
            if i % 200 == 0:
                say(f'epoch {ep} step {i}/{steps}  loss {loss.item():.4f}  train EPE {np.mean(run[-200:]):.2f} px  '
                    f'({(time.time() - t0) / (i + 1):.3f} s/step)')
        torch.save(dict(tracker=trk.state_dict(), epoch=ep + 1, detector=a.run, args=vars(a), clip=T,
                        clip_step_s=step_s), os.path.join(out, 'tracker.pt'))
        res = dict(epoch=ep + 1, minutes=(time.time() - t0) / 60, val=epe(trk, det, val_dl, dev),
                   ed_es=check_ed_es(trk, det, a.data, val_v, info, a.pair_tracks, T, step_s, dev))
        hist.append(res)
        json.dump(hist, open(os.path.join(out, 'val.json'), 'w'), indent=1)
        say('VAL ' + json.dumps(res))
    say('done')


if __name__ == '__main__':
    main()
