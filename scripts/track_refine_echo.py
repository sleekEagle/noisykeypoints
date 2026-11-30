"""Test-time clean-up of a trained EchoNet model's keypoints with CoTracker3 (echo version of track_refine.py).

Input: <run>/eval_echo_val/all_keypoints.npz from `eval_echonet.py --run <run> --save-kpts` (every frame's
keypoints in [-1, 1] and confidence = heatmap peak, for the 1,500 fit TRAIN videos and the VAL videos).
Each video is cut into windows of --win frames. In each window, for each keypoint, its --anchors most
confident frames are anchors: CoTracker3 (offline) tracks the detected position at each anchor through
the window (forward and backward) on the frames (grey 112 px, clean). Confidence is divided by its median
over the video for that keypoint (cn = 1 is a typical frame). Variants, as in track_refine.py:
  raw      the detector alone
  track1   the track from the single most confident anchor
  tracks   mean of the anchor tracks, weighted by anchor cn x visibility
  fuse     weighted mean of the detection (weight cn) and the anchor tracks
  gate     the detection where cn >= --gate, else `tracks`
Writes <out>/<variant>.npz (same keys as all_keypoints.npz); score each with
    python scripts/eval_echonet.py --run <run> --keypoints <out>/<variant>.npz --tag track_<variant>

    python scripts/track_refine_echo.py --run EchoNet_ct4_clean_s1
"""
import argparse
import json
import os
import time

import numpy as np
import torch

P = 112
VARIANTS = ['raw', 'track1', 'tracks', 'fuse', 'gate']


def to_px(u):  # same convention as eval_echonet.py
    return (u + 1) / 2 * P


def to_unit(p):
    return p / P * 2 - 1


def windows(n, win):
    starts = list(range(0, n, win))
    if len(starts) > 1 and n - starts[-1] < win // 2:
        starts.pop()  # a short last piece joins the window before it
    return list(zip(starts, starts[1:] + [n]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--runs', default='/workspace/runs')
    ap.add_argument('--data', default='/root/data/echonet')
    ap.add_argument('--kpts', default=None, help='default <runs>/<run>/eval_echo_val/all_keypoints.npz')
    ap.add_argument('--out', default=None, help='default <runs>/<run>/track_refine')
    ap.add_argument('--win', type=int, default=32)
    ap.add_argument('--anchors', type=int, default=3)
    ap.add_argument('--gate', type=float, default=1.0)
    ap.add_argument('--limit', type=int, default=None, help='first N videos (quick test)')
    a = ap.parse_args()
    kp_path = a.kpts or os.path.join(a.runs, a.run, 'eval_echo_val', 'all_keypoints.npz')
    out = a.out or os.path.join(a.runs, a.run, 'track_refine')
    os.makedirs(out, exist_ok=True)
    z = np.load(kp_path)
    videos = sorted(k for k in z.files if not k.endswith('__conf'))[:a.limit]
    print(f'{len(videos)} videos from {kp_path}', flush=True)
    tracker = torch.hub.load('facebookresearch/co-tracker', 'cotracker3_offline').cuda().eval()

    res = {k: {} for k in VARIANTS}
    far, t0 = [], time.time()
    for vi, v in enumerate(videos):
        npy = os.path.join(a.data, 'videos', v + '.npy')
        frames = np.load(npy) if os.path.exists(npy) else np.load(os.path.join(a.data, 'videos', v + '.npz'))['frames']
        det, conf = z[v].astype(np.float32), z[v + '__conf'].astype(np.float32)   # (T, K, 2), (T, K)
        T, K = conf.shape
        med = np.median(conf, 0) + 1e-8
        outs = {k: np.empty_like(det) for k in VARIANTS}
        for s, e in windows(T, a.win):
            d, c = det[s:e], conf[s:e]
            n = e - s
            A = min(a.anchors, n)
            top = np.argsort(-c, 0)[:A].T                                     # (K, A) anchor frames
            kk = np.arange(K)[:, None].repeat(A, 1)
            q = np.concatenate([top[..., None].astype(np.float32), to_px(d[top, kk])], -1).reshape(1, K * A, 3)
            vid = torch.from_numpy(np.ascontiguousarray(frames[s:e])).cuda().float()[None, :, None].expand(-1, -1, 3, -1, -1)
            with torch.no_grad():
                tr, vis = tracker(vid, queries=torch.from_numpy(q).cuda())
            trk = to_unit(tr[0].float().cpu().numpy()).reshape(n, K, A, 2)
            vis = (vis[0].float().cpu().numpy() > 0.5).reshape(n, K, A)
            cn = c / med
            an = np.broadcast_to((c[top, kk] / med[:, None])[None], (n, K, A))
            w = an * vis + 1e-6
            tracks = (w[..., None] * trk).sum(2) / w.sum(2)[..., None]
            wf = np.concatenate([cn[..., None], an * vis], -1) + 1e-6
            allp = np.concatenate([d[:, :, None], trk], 2)
            outs['raw'][s:e] = d
            outs['track1'][s:e] = trk[:, :, 0]
            outs['tracks'][s:e] = tracks
            outs['fuse'][s:e] = (wf[..., None] * allp).sum(2) / wf.sum(2)[..., None]
            outs['gate'][s:e] = np.where((cn >= a.gate)[..., None], d, tracks)
            far.append(np.stack([cn.ravel(), np.linalg.norm((d - tracks) * P / 2, axis=-1).ravel()], 1))
        for k in VARIANTS:
            res[k][v] = outs[k]
        if vi % 100 == 0:
            print(f'{vi + 1}/{len(videos)} {v}: {T} frames ({(time.time() - t0) / 60:.1f} min)', flush=True)
    rep = {}
    for k in VARIANTS:
        np.savez(os.path.join(out, f'{k}.npz'), **res[k])
        acc = np.concatenate([np.linalg.norm(np.diff(to_px(p), 2, axis=0), axis=-1).ravel()
                              for p in res[k].values() if len(p) >= 3])
        rep[k] = dict(jitter_px=float(acc.mean()))
    far = np.concatenate(far)
    qs = np.quantile(far[:, 0], [0.25, 0.5, 0.75])
    bins = np.digitize(far[:, 0], qs)
    rep['far_from_tracks_by_conf_quartile'] = [float((far[bins == b, 1] > 3).mean()) for b in range(4)]  # > 3 px at 112
    rep['median_px_from_tracks_by_conf_quartile'] = [float(np.median(far[bins == b, 1])) for b in range(4)]
    rep.update(run=a.run, win=a.win, anchors=a.anchors, gate_threshold=a.gate, videos=len(videos))
    json.dump(rep, open(os.path.join(out, 'report.json'), 'w'), indent=1)
    print(json.dumps(rep), f'({(time.time() - t0) / 60:.1f} min)', flush=True)


if __name__ == '__main__':
    main()
