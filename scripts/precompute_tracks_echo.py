"""Precompute CoTracker3 point tracks on EchoNet-Dynamic, for a keypoint track-agreement loss (idea A).

Frames: the prepared EchoNet videos (scripts/prepare_echonet.py; grey 112 x 112, black outside the fan),
clean (real speckle only). Pairs are the echo loader's: (t, t + gap), gap = round(0.1 s x fps), a pair
every 10 frames (dataloader/echo_dataset.py echo_pairs).

Each video is cut into windows of --win frames (consecutive windows overlap by >= gap frames, so every
pair lies inside one window). In each window a --grid x --grid grid of points (px at 112) inside the
fan (eroded 2 px) is placed on 3 frames (first, middle, last) and tracked through the window by
CoTracker3 offline (forward and backward; frames shown as 3-channel uint8, the model resizes them).
For every pair, all tracks visible in both frames are saved (still points too: the loss can filter by
displacement). Output <out>/clean/<video>.npz:
    frames  (P,)    pair start frame t
    offsets (P+1,)  points of pair p are rows offsets[p]:offsets[p+1]
    a, b    (M, 2)  float16 (x, y) in px at 112 (pixel j's centre at j) in frame t / t + gap
    gap, size       the pair gap (frames) and 112
plus <out>/clean/settings.json. Finished videos are skipped, so a stopped run can be restarted.

Clip mode (--clip 8, for the 8-frame tracker): instead of pairs, for every pair start t the clip of 8 frames
t, t + step, ..., t + 7 step (step = round(--clip-step-s x fps), 2 at 50 fps) is saved: all tracks visible
at frame t with their positions in all 8 frames and visibility. Output <out>/clips8/<video>.npz:
    frames  (P,)        clip start frame t
    offsets (P+1,)      points of clip p are rows offsets[p]:offsets[p+1]
    xy      (M, 8, 2)   float16 px at 112;  vis (M, 8) bool
    step, size

Check (videos with tracings, --check): the apex, 2 annulus corners and the 40 outline points of the
first traced frame (ED or ES) are tracked to the other traced frame and compared with the tracing there.
Error in px and / LV length, next to the 'no motion' baseline (points assumed to stay put). Written to
<out>/clean/check.tsv (one row per video) and printed as a running mean.

    python scripts/precompute_tracks_echo.py --split VAL --limit 100 --check     # quick quality / speed check
    python scripts/precompute_tracks_echo.py --split TRAIN                        # all usable TRAIN videos
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from scipy.ndimage import binary_erosion

EXCLUDE = {'size', 'no fan', 'fan area'}
SIZE = 112


def track(model, frames, queries, chunk):
    """frames (T, 112, 112) uint8; queries (N, 3) = (frame, x, y). Returns tracks (T, N, 2), visible (T, N)."""
    v = torch.from_numpy(np.ascontiguousarray(frames)).cuda().float()[None, :, None].expand(-1, -1, 3, -1, -1)
    q = torch.from_numpy(queries).float()[None].cuda()
    trs, viss = [], []
    for i in range(0, q.shape[1], chunk):
        with torch.no_grad():
            tr, vis = model(v, queries=q[:, i:i + chunk])
        trs.append(tr[0].float().cpu())
        viss.append(vis[0].float().cpu())
    return torch.cat(trs, 1).numpy(), torch.cat(viss, 1).numpy() > 0.5


def windows(n, gap, win, stride):
    """[(start, end, pair starts)] covering pairs t = 0, stride, ... (t + gap < n) with windows of <= win frames."""
    step = max(stride, (win - gap) // stride * stride)
    pairs = list(range(0, n - gap, stride))
    out = []
    for s in range(0, max(1, n - gap), step):
        ts = [t for t in pairs if s <= t < s + step]
        if ts:
            out.append((s, min(n, max(s + win, ts[-1] + gap + 1)), ts))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prepared', default='/workspace/data/echonet_dynamic/prepared', help='videos.json, labels.npz, fans')
    ap.add_argument('--frames', default='/root/data/echonet/videos', help='unpacked <video>.npy (else the prepared npz)')
    ap.add_argument('--out', default='/workspace/tracks_echo')
    ap.add_argument('--split', default='TRAIN')
    ap.add_argument('--limit', type=int, default=None, help='first N videos of a fixed random order')
    ap.add_argument('--win', type=int, default=96)
    ap.add_argument('--grid', type=int, default=24)
    ap.add_argument('--frame-gap-s', type=float, default=0.1)
    ap.add_argument('--pair-stride', type=int, default=10)
    ap.add_argument('--chunk', type=int, default=1024)
    ap.add_argument('--check', action='store_true', help='also track the traced landmarks ED <-> ES')
    ap.add_argument('--clip', type=int, default=0, help='save clips of this many frames instead of pairs')
    ap.add_argument('--clip-step-s', type=float, default=0.04, help='clip frame step in seconds')
    a = ap.parse_args()

    out = os.path.join(a.out, f'clips{a.clip}' if a.clip else 'clean')
    os.makedirs(out, exist_ok=True)
    json.dump(dict(vars(a), model='cotracker3_offline (torch.hub facebookresearch/co-tracker)', size=SIZE),
              open(os.path.join(out, 'settings.json'), 'w'), indent=1)
    info = json.load(open(os.path.join(a.prepared, 'videos.json')))
    names = sorted(n for n, r in info.items() if r['split'] == a.split and not set(r['flags']) & EXCLUDE)
    names = list(np.random.default_rng(0).permutation(names))[:a.limit]
    labels = np.load(os.path.join(a.prepared, 'labels.npz')) if a.check else None
    print(f'{a.split}: {len(names)} videos -> {out}', flush=True)

    model = torch.hub.load('facebookresearch/co-tracker', 'cotracker3_offline').cuda().eval()
    g = (np.arange(a.grid) + 0.5) * SIZE / a.grid - 0.5
    gx, gy = np.meshgrid(g, g)
    grid = np.stack([gx.ravel(), gy.ravel()], 1)

    check_f = open(os.path.join(out, 'check.tsv'), 'a') if a.check else None
    checks = []
    t0 = time.time()
    for vi, name in enumerate(names):
        dst = os.path.join(out, name + '.npz')
        if os.path.exists(dst) and not a.check:
            continue
        npy = os.path.join(a.frames, name + '.npy')
        z = np.load(os.path.join(a.prepared, 'videos', name + '.npz'))
        frames = np.load(npy) if os.path.exists(npy) else z['frames']
        fan = binary_erosion(z['fan'].astype(bool), iterations=2)
        pts = grid[fan[np.clip(np.round(grid[:, 1]).astype(int), 0, SIZE - 1),
                       np.clip(np.round(grid[:, 0]).astype(int), 0, SIZE - 1)]]
        n = len(frames)
        gap = max(1, int(round(a.frame_gap_s * info[name]['fps'])))
        step = max(1, int(round(a.clip_step_s * info[name]['fps'])))
        tv = time.time()
        if a.clip and not os.path.exists(dst):
            span = (a.clip - 1) * step
            if n <= span:
                continue
            starts, counts, xys, viss = [], [], [], []
            for s, e, ts in windows(n, span, a.win, a.pair_stride):
                qf = sorted({0, (e - s) // 2, e - s - 1})
                q = np.concatenate([np.concatenate([np.full((len(pts), 1), f), pts], 1) for f in qf]).astype(np.float32)
                tr, vis = track(model, frames[s:e], q, a.chunk)
                for t in ts:
                    idx = t - s + np.arange(a.clip) * step
                    keep = vis[t - s]
                    starts.append(t)
                    counts.append(int(keep.sum()))
                    xys.append(tr[idx][:, keep].transpose(1, 0, 2))
                    viss.append(vis[idx][:, keep].T)
            offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
            tmp = dst + '.tmp.npz'
            np.savez_compressed(tmp, frames=np.array(starts, np.int32), offsets=offsets, step=step, size=SIZE,
                                xy=np.concatenate(xys).astype(np.float16), vis=np.concatenate(viss))
            os.replace(tmp, dst)
        elif not os.path.exists(dst):
            starts, counts, pa, pb = [], [], [], []
            for s, e, ts in windows(n, gap, a.win, a.pair_stride):
                qf = sorted({0, (e - s) // 2, e - s - 1})
                q = np.concatenate([np.concatenate([np.full((len(pts), 1), f), pts], 1) for f in qf]).astype(np.float32)
                tr, vis = track(model, frames[s:e], q, a.chunk)
                for t in ts:
                    keep = vis[t - s] & vis[t - s + gap]
                    starts.append(t)
                    counts.append(int(keep.sum()))
                    pa.append(tr[t - s, keep])
                    pb.append(tr[t - s + gap, keep])
            offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
            tmp = dst + '.tmp.npz'
            np.savez_compressed(tmp, frames=np.array(starts, np.int32), offsets=offsets, gap=gap, size=SIZE,
                                a=np.concatenate(pa).astype(np.float16), b=np.concatenate(pb).astype(np.float16))
            os.replace(tmp, dst)
        msg = ''
        if a.check and f'{name}/frames' in labels.files:
            fr = [int(f) for f in labels[f'{name}/frames']]                       # [ED, ES]
            j0, j1 = (0, 1) if fr[0] <= fr[1] else (1, 0)
            lm, ct = labels[f'{name}/landmarks'], labels[f'{name}/contour']
            P0 = np.concatenate([lm[j0], ct[j0]]).astype(np.float32)             # 43 points at the first traced frame
            P1 = np.concatenate([lm[j1], ct[j1]])
            s, e = fr[j0], fr[j1] + 1
            if e - s >= 2:
                tr, _ = track(model, frames[s:e], np.concatenate([np.zeros((len(P0), 1), np.float32), P0], 1), a.chunk)
                length = np.linalg.norm(lm[j1][0] - lm[j1][1:].mean(0))
                err = np.linalg.norm(tr[-1] - P1, axis=1)
                still = np.linalg.norm(P0 - P1, axis=1)
                row = [err[0], err[1:3].mean(), err[3:].mean(), still[0], still[1:3].mean(), still[3:].mean(), length, e - s - 1]
                checks.append(row)
                check_f.write(name + '\t' + '\t'.join(f'{x:.3f}' for x in row) + '\n')
                check_f.flush()
                c = np.mean(checks, 0)
                msg = (f'  | check mean over {len(checks)}: tracked apex {c[0]:.2f} / annulus {c[1]:.2f} / outline '
                       f'{c[2]:.2f} px, no-motion {c[3]:.2f} / {c[4]:.2f} / {c[5]:.2f} px (LV length {c[6]:.1f} px)')
        if vi % 20 == 0 or msg and vi % 5 == 0:
            el = time.time() - t0
            print(f'{vi + 1}/{len(names)} {name}: {n} frames, {len(pts)} grid points, {time.time() - tv:.1f} s '
                  f'(total {el / 60:.1f} min){msg}', flush=True)
    if checks:
        c = np.mean(checks, 0)
        print(f'CHECK {len(checks)} videos: tracked apex {c[0]:.2f} / annulus {c[1]:.2f} / outline {c[2]:.2f} px; '
              f'no motion {c[3]:.2f} / {c[4]:.2f} / {c[5]:.2f} px; LV length {c[6]:.1f} px', flush=True)
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
