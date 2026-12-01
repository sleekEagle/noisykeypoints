"""Train our point trackers on CalMS21 (frozen BKinD/ct4 detector), 2-frame (PointTracker) or 8-frame (ClipTracker).

Supervision: CoTracker3 clip tracks (scripts/precompute_tracks.py --clip 8 -> <tracks>/<video>.npz): clips of
8 consecutive frames i..i+7 (i = 0, 7, 14, ...; every other 63-frame window), all grid points visible at i, with
positions and visibility in all 8 frames, px at 256, frames noised as in training (noise in settings.json).
  --frames 2   PointTracker on frames (i, i + 6) of each clip = BKinD's training pair (flipped half the time)
  --frames 8   ClipTracker on the whole clip (random visible query frame per point)
Moving points are oversampled. Features: the frozen detector's 64 x 64 globalNet map (+ the tracker's CNN).
Videos --val-videos (default mouse057, mouse058) are held out.

Per epoch, on the held-out videos:
  epe6    CoTracker3 points from frame i to i + 6 (both trackers; px at 256; all and moving > 4 px; no motion)
  mars    the 14 MARS keypoints (both mice) of frame f (every 70th frame) tracked to f + 6 and f + 24
          (2-frame: chained pairs of 6 frames; 8-frame: chained clips 0-7, 7-14, 14-21, 21-24), error vs MARS at
          that frame, px at 256, per mouse, next to 'no motion' and CoTracker3 offline on the same 25 frames
          (computed once, cached in <tracks>/mars_cotracker.json). MARS is itself a tracker: read as relative.

    python scripts/train_tracker_calms21.py --name trkc8_ct4_clean --frames 8 --run CalMS21_ct4_clean_s1 \\
        --tracks /workspace/tracks/clips8/clean
Writes /workspace/trackers/<name>/{tracker.pt, log.txt, val.json}.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'third_party', 'BKinD'))
from dataloader.noise import apply_noise_pair  # noqa: E402
from model.kpt_detector import Model  # noqa: E402
from model.point_tracker import ClipTracker, PointTracker  # noqa: E402

S, G, GAP = 256, 64, 6
PX = 126.0                      # 1 unit of [-1, 1] = 126 px at 256 (64 cells, 4 px apart, centres 1.5 .. 253.5)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
VAL = ['mouse057_task1_annotator1', 'mouse058_task1_annotator1']


def px_to_unit(x):
    return (x - 1.5) / PX - 1


def unit_to_px(u):
    return (u + 1) * PX + 1.5


def load_frames(data, v, idx, noise):
    paths = [os.path.join(data, v, f'image_{int(f):08d}.png') for f in idx]
    ims = [Image.open(p).convert('RGB') for p in paths]
    if noise:
        ims = apply_noise_pair(ims, noise, paths)
    return np.stack([np.asarray(im)[..., 0] for im in ims])                    # (T, 256, 256) uint8 grey


def to_input(x):
    """(..., 256, 256) uint8 grey -> (N, 3, 256, 256) ImageNet-normalised (as the mouse loader)."""
    x = x.reshape(-1, 1, S, S).float().div(255).expand(-1, 3, -1, -1)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def load_detector(ckpt, dev):
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in ck['state_dict'].items()}
    m = Model(10, pretrained=False, output_shape=(G, G))
    md = m.state_dict()
    m.load_state_dict({k: v for k, v in sd.items() if k in md and v.shape == md[k].shape})
    for q in m.parameters():
        q.requires_grad_(False)
    return m.to(dev).eval()


def feats(det, trk, img, chunk=64):
    out = []
    for i in range(0, len(img), chunk):
        x = img[i:i + chunk]
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            fm = det.kptNet(det.encoder(x))[0][-1]
        out.append(trk.features(fm.float(), x))
    return torch.cat(out)


def unpack(tracks, cache):
    """Each video's compressed npz -> <cache>/<video>.{xy,vis,offsets,frames}.npy (memory-mapped by the loader)."""
    os.makedirs(cache, exist_ok=True)
    for f in sorted(os.listdir(tracks)):
        if not f.endswith('.npz') or f.endswith('.tmp.npz'):
            continue
        v = f[:-4]
        if os.path.exists(os.path.join(cache, v + '.frames.npy')):
            continue
        z = np.load(os.path.join(tracks, f))
        for k in ('xy', 'vis', 'offsets', 'frames'):                              # frames last = complete
            np.save(os.path.join(cache, f'{v}.{k}.npy'), z[k])


class Clips(torch.utils.data.Dataset):
    def __init__(self, data, cache, videos, noise, n_pts, n_frames, train, seed=None):
        self.data, self.cache, self.noise, self.n_pts, self.T, self.train, self.seed = \
            data, cache, noise, n_pts, n_frames, train, seed
        self.items, self.mm = [], {}
        for v in videos:
            fr = np.load(os.path.join(cache, v + '.frames.npy'))
            self.items += [(v, p, int(t)) for p, t in enumerate(fr)]

    def arrays(self, v):
        if v not in self.mm:
            ld = lambda k: np.load(os.path.join(self.cache, f'{v}.{k}.npy'), mmap_mode='r')
            self.mm[v] = (ld('xy'), ld('vis'), np.load(os.path.join(self.cache, f'{v}.offsets.npy')))
        return self.mm[v]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        v, p, t = self.items[i]
        rng = np.random.default_rng(None if self.seed is None else self.seed + i)
        XY, VIS, off = self.arrays(v)
        s, e = int(off[p]), int(off[p + 1])
        xy, vis = np.array(XY[s:e], np.float32), np.array(VIS[s:e])              # (M, 8, 2), (M, 8)
        fidx = [0, GAP] if self.T == 2 else list(range(xy.shape[1]))
        xy, vis = xy[:, fidx], vis[:, fidx]
        if self.T == 2:
            keep = vis[:, 1]
            xy, vis = xy[keep], vis[keep]
        idx = np.arange(len(xy))
        if len(idx) > self.n_pts:
            if self.train:  # favour points that move
                d = np.linalg.norm(xy - xy[:, :1], axis=-1).max(1)
                w = 0.05 + np.clip(d, 0, 6)
                idx = rng.choice(idx, self.n_pts, replace=False, p=w / w.sum())
            else:
                idx = rng.choice(idx, self.n_pts, replace=False)
        xy, vis = xy[idx], vis[idx]
        fr = load_frames(self.data, v, [t + f for f in fidx], self.noise)
        if self.T == 2 and self.train and rng.random() < 0.5:                   # B -> A
            fr, xy, vis = fr[::-1].copy(), xy[:, ::-1].copy(), vis[:, ::-1].copy()
        tq = (rng.random(vis.shape) * vis).argmax(1) if self.train and self.T > 2 else np.zeros(len(idx), np.int64)
        n, T = len(idx), len(fidx)
        pts = np.zeros((self.n_pts, T, 2), np.float32)
        pts[:n] = px_to_unit(xy)
        vv = np.zeros((self.n_pts, T), bool)
        vv[:n] = vis
        q = np.zeros(self.n_pts, np.int64)
        q[:n] = tq
        valid = np.zeros(self.n_pts, bool)
        valid[:n] = True
        return (torch.from_numpy(fr), torch.from_numpy(pts), torch.from_numpy(vv), torch.from_numpy(q),
                torch.from_numpy(valid))


def predict(trk, f, pts, tq, valid):
    """f (B, T, C, H, W). Returns estimates (B, N, T, 2) (pairwise: [query, prediction in frame 1])."""
    if isinstance(trk, ClipTracker):
        q = torch.gather(pts, 2, tq[:, :, None, None].expand(-1, -1, 1, 2))[:, :, 0]
        return trk(f, q, tq, valid)
    outs = trk(f[:, 0], f[:, 1], pts[:, :, 0], valid)
    return [torch.stack([pts[:, :, 0], o], 2) for o in outs]


def epe6(trk, det, loader, dev):
    trk.eval()
    err, still = [], []
    with torch.no_grad():
        for x, pts, vis, tq, valid in loader:
            x, pts, vis, tq, valid = [y.to(dev) for y in (x, pts, vis, tq, valid)]
            B, T = x.shape[:2]
            f = feats(det, trk, to_input(x)).reshape(B, T, -1, G, G)
            k = 1 if T == 2 else GAP
            pred = predict(trk, f, pts, tq, valid)[-1][:, :, k]
            m = vis[:, :, k] & valid
            err.append(((pred - pts[:, :, k]).norm(dim=-1) * PX)[m].cpu())
            still.append(((pts[:, :, 0] - pts[:, :, k]).norm(dim=-1) * PX)[m].cpu())
    trk.train()
    e, n = torch.cat(err).numpy(), torch.cat(still).numpy()
    mv = n > 4
    return dict(epe=float(e.mean()), epe_moving=float(e[mv].mean()), nomotion_moving=float(n[mv].mean()),
                moving_share=float(mv.mean()), points=int(len(e)))


def mars_points(kp, f):
    """MARS keypoints of frame f -> (14, 2) px at 256 (pixel centres at integers); rows 0-6 black, 7-13 white."""
    k = kp[f].transpose(0, 2, 1).reshape(14, 2)                                    # (mouse, part, xy)
    return np.stack([(k[:, 0] + 0.5) * S / 1024 - 0.5, (k[:, 1] + 0.5) * S / 570 - 0.5], 1)


def mars_segments(data, videos, mars, every=70, span=24):
    z = np.load(mars)
    out = []
    for v in videos:
        kp = z[f'{v}/keypoints']
        n = len([f for f in os.listdir(os.path.join(data, v)) if f.startswith('image_')])
        for f in range(0, min(n, len(kp)) - span, every):
            out.append((v, f, mars_points(kp, f), mars_points(kp, f + GAP), mars_points(kp, f + span)))
    return out


def mars_errors(pos6, pos24, segs):
    r = {}
    for name, k, P in (('6', 3, pos6), ('24', 4, pos24)):
        e = np.stack([np.linalg.norm(p - s[k], axis=1) for p, s in zip(P, segs)])   # (S, 14)
        r[f'black_{name}'] = float(e[:, :7].mean())
        r[f'white_{name}'] = float(e[:, 7:].mean())
    return r


def check_mars(trk, det, data, segs, noise, dev, span=24):
    trk.eval()
    p6, p24 = [], []
    with torch.no_grad():
        for v, f, P0, _, _ in segs:
            fr = torch.from_numpy(load_frames(data, v, range(f, f + span + 1), noise)).to(dev)
            F_ = feats(det, trk, to_input(fr))                                     # (25, C, G, G)
            p = torch.from_numpy(px_to_unit(P0)).float()[None].to(dev)
            if isinstance(trk, ClipTracker):
                k, at6 = 0, None
                while k < span:
                    c = F_[k:k + 8][None]
                    out = trk(c, p, torch.zeros(p.shape[:2], dtype=torch.long, device=dev))[-1]
                    if k == 0:
                        at6 = out[:, :, GAP]
                    p = out[:, :, -1]
                    k += c.shape[1] - 1
            else:
                at6 = None
                for k in range(0, span, GAP):
                    p = trk(F_[k:k + 1], F_[k + GAP:k + GAP + 1], p)[-1]
                    if k == 0:
                        at6 = p
            p6.append(unit_to_px(at6[0].cpu().numpy()))
            p24.append(unit_to_px(p[0].cpu().numpy()))
    trk.train()
    return mars_errors(p6, p24, segs)


def mars_reference(data, segs, noise, cache, span=24):
    """No motion and CoTracker3 offline (all 25 frames at once) on the same segments; cached."""
    if os.path.exists(cache):
        return json.load(open(cache))
    model = torch.hub.load('facebookresearch/co-tracker', 'cotracker3_offline').cuda().eval()
    p6, p24 = [], []
    for v, f, P0, _, _ in segs:
        fr = load_frames(data, v, range(f, f + span + 1), noise)
        vid = torch.from_numpy(fr).cuda().float()[None, :, None].expand(-1, -1, 3, -1, -1)
        q = torch.from_numpy(np.concatenate([np.zeros((14, 1)), P0], 1)).float()[None].cuda()
        with torch.no_grad():
            tr, _ = model(vid, queries=q)
        tr = tr[0].float().cpu().numpy()
        p6.append(tr[GAP])
        p24.append(tr[span])
    ref = dict(nomotion=mars_errors([s[2] for s in segs], [s[2] for s in segs], segs),
               cotracker3=mars_errors(p6, p24, segs), segments=len(segs))
    json.dump(ref, open(cache, 'w'), indent=1)
    del model
    torch.cuda.empty_cache()
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--frames', type=int, choices=[2, 8], required=True)
    ap.add_argument('--run', default='CalMS21_ct4_clean_s1', help='frozen detector')
    ap.add_argument('--runs', default='/workspace/runs')
    ap.add_argument('--data', default='/root/data/CalMS21_allframes/train')
    ap.add_argument('--mars', default='/root/data/CalMS21_bkind/train/keypoints.npz')
    ap.add_argument('--tracks', required=True, help='<...>/clips8/<noise key>')
    ap.add_argument('--cache', default=None, help='unpacked tracks (default /root/data/track_cache/<tracks dir>)')
    ap.add_argument('--out', default='/workspace/trackers')
    ap.add_argument('--val-videos', nargs='+', default=VAL)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch', type=int, default=None, help='default 32 (2 frames) / 8 (8 frames)')
    ap.add_argument('--points', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--max-steps', type=int, default=None)
    ap.add_argument('--val-clips', type=int, default=600)
    ap.add_argument('--mars-every', type=int, default=70)
    ap.add_argument('--no-cnn', action='store_true')
    a = ap.parse_args()
    dev = 'cuda'
    torch.manual_seed(1)
    out = os.path.join(a.out, a.name)
    os.makedirs(out, exist_ok=True)
    settings = json.load(open(os.path.join(a.tracks, 'settings.json')))
    noise = settings['noise']
    videos = sorted(f[:-4] for f in os.listdir(a.tracks) if f.endswith('.npz') and not f.endswith('.tmp.npz'))
    train_v = [v for v in videos if v not in a.val_videos]
    val_v = [v for v in videos if v in a.val_videos]
    batch = a.batch or (32 if a.frames == 2 else 8)
    cache = a.cache or os.path.join('/root/data/track_cache', os.path.basename(os.path.normpath(a.tracks)))
    unpack(a.tracks, cache)
    log = open(os.path.join(out, 'log.txt'), 'a')

    def say(s):
        print(s, flush=True)
        log.write(s + '\n')
        log.flush()

    det = load_detector(os.path.join(a.runs, a.run, 'checkpoint.pth.tar'), dev)
    trk = (PointTracker(grid=G, cnn=not a.no_cnn) if a.frames == 2 else ClipTracker(grid=G, cnn=not a.no_cnn)).to(dev)
    ds = Clips(a.data, cache, train_v, noise, a.points, a.frames, True)
    val = Clips(a.data, cache, val_v, noise, 512, a.frames, False, seed=0)
    val = torch.utils.data.Subset(val, np.linspace(0, len(val) - 1, min(a.val_clips, len(val))).astype(int))
    val_dl = torch.utils.data.DataLoader(val, batch_size=batch, num_workers=a.workers)
    segs = mars_segments(a.data, val_v, a.mars, a.mars_every)
    ref = mars_reference(a.data, segs, noise, os.path.join(a.tracks, f'mars_cotracker_every{a.mars_every}.json'))
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=True, prefetch_factor=4)
    steps = min(len(dl), a.max_steps or len(dl))
    opt = torch.optim.AdamW(trk.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps,
                                                pct_start=min(0.3, max(0.05, 3 / (a.epochs * steps))))
    say(f'{a.name}: {a.frames}-frame tracker, detector {a.run}, noise {noise}, {len(ds)} TRAIN clips '
        f'({len(train_v)} videos), {steps} steps/epoch, {len(val)} VAL clips, {len(segs)} MARS segments '
        f'({val_v}), {sum(p.numel() for p in trk.parameters()) / 1e6:.2f} M params')
    say('MARS reference ' + json.dumps(ref))
    hist = []
    for ep in range(a.epochs):
        t0, run = time.time(), []
        for i, (x, pts, vis, tq, valid) in enumerate(dl):
            if i >= steps:
                break
            x, pts, vis, tq, valid = [y.to(dev, non_blocking=True) for y in (x, pts, vis, tq, valid)]
            B, T = x.shape[:2]
            f = feats(det, trk, to_input(x)).reshape(B, T, -1, G, G)
            preds = predict(trk, f, pts, tq, valid)
            m = vis & valid[..., None] & (torch.arange(T, device=dev) != tq[..., None])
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
        torch.save(dict(tracker=trk.state_dict(), epoch=ep + 1, detector=a.run, args=vars(a), noise=noise),
                   os.path.join(out, 'tracker.pt'))
        res = dict(epoch=ep + 1, minutes=(time.time() - t0) / 60, epe6=epe6(trk, det, val_dl, dev),
                   mars=check_mars(trk, det, a.data, segs, noise, dev), mars_ref=ref)
        hist.append(res)
        json.dump(hist, open(os.path.join(out, 'val.json'), 'w'), indent=1)
        say('VAL ' + json.dumps(res))
    say('done')


if __name__ == '__main__':
    main()
