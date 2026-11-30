"""Test-time clean-up of a trained EchoNet model's keypoints with OUR built-in tracker (instead of CoTracker3).

Same recipe as track_refine_echo.py: windows of --win frames; per keypoint its --anchors most confident
frames are anchors; each anchor's detection is tracked through the window, here by chaining our pairwise
tracker frame to frame (forward from the anchor, backward to the window start). The tracker sees all
anchors of a window together (its attention across points). No visibility, so anchors are weighted by
confidence only. Writes <run>/<out>/{raw,track1,tracks,fuse}.npz + report.json; then
    python scripts/gate_sweep_echo.py --run <run> --refine <out>      # gate / soft blend variants
and score each with eval_echonet.py --keypoints.

    python scripts/track_refine_echo_ours.py --run EchoNet_ct4_clean_s1 --tracker trk_ct4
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
from model.point_tracker import PointTracker  # noqa: E402
from train_tracker_echo import feats, load_detector, to_input  # noqa: E402
from track_refine_echo import windows  # noqa: E402

P = 112


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--tracker', required=True, help='name under --trackers')
    ap.add_argument('--runs', default='/workspace/runs')
    ap.add_argument('--trackers', default='/workspace/trackers')
    ap.add_argument('--data', default='/root/data/echonet')
    ap.add_argument('--out', default=None, help='default track_refine_<tracker>')
    ap.add_argument('--win', type=int, default=32)
    ap.add_argument('--anchors', type=int, default=3)
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    dev = 'cuda'
    out = os.path.join(a.runs, a.run, a.out or f'track_refine_{a.tracker}')
    os.makedirs(out, exist_ok=True)
    ck = torch.load(os.path.join(a.trackers, a.tracker, 'tracker.pt'), map_location=dev)
    targs = ck.get('args', {})
    det = load_detector(os.path.join(a.runs, targs.get('run', a.run), 'checkpoint.pth.tar'), dev)
    trk = PointTracker(cnn=not targs.get('no_cnn', False)).to(dev).eval()
    trk.load_state_dict(ck['tracker'])
    z = np.load(os.path.join(a.runs, a.run, 'eval_echo_val', 'all_keypoints.npz'))
    videos = sorted(k for k in z.files if not k.endswith('__conf'))[:a.limit]
    print(f'{len(videos)} videos, tracker {a.tracker} (epoch {ck.get("epoch")}, detector {targs.get("run")})', flush=True)
    names = ['raw', 'track1', 'tracks', 'fuse']
    res = {k: {} for k in names}
    far, t0 = [], time.time()
    for vi, v in enumerate(videos):
        frames = np.load(os.path.join(a.data, 'videos', v + '.npy'))
        det_k, conf = z[v].astype(np.float32), z[v + '__conf'].astype(np.float32)   # (T, K, 2), (T, K)
        T, K = conf.shape
        med = np.median(conf, 0) + 1e-8
        with torch.no_grad():
            fr = torch.from_numpy(frames).to(dev)
            F_all = torch.cat([feats(det, trk, to_input(fr[i:i + 256])) for i in range(0, T, 256)])
        outs = {k: np.empty_like(det_k) for k in names}
        groups = {}
        for s, e in windows(T, a.win):
            groups.setdefault(e - s, []).append(s)
        for n, starts in groups.items():
            G, A = len(starts), min(a.anchors, n)
            d = np.stack([det_k[s:s + n] for s in starts])                      # (G, n, K, 2)
            c = np.stack([conf[s:s + n] for s in starts])                        # (G, n, K)
            top = np.argsort(-c, 1)[:, :A]                                       # (G, A, K) anchor frames
            af = top.transpose(0, 2, 1).reshape(G, K * A)                        # (G, N)
            gi = np.arange(G)[:, None]
            start = d[gi, af, np.repeat(np.arange(K), A)[None]]                  # (G, N, 2)
            Fw = torch.stack([F_all[s:s + n] for s in starts])                   # (G, n, C, H, W)
            af_t = torch.from_numpy(af).to(dev)
            st = torch.from_numpy(start).to(dev)
            fwd, bwd = [None] * n, [None] * n
            with torch.no_grad():
                p = st.clone()
                for t in range(n):
                    if t > 0:
                        new = trk(Fw[:, t - 1], Fw[:, t], p)[-1]
                        p = torch.where((af_t < t)[..., None], new, p)
                    fwd[t] = p
                p = st.clone()
                for t in range(n - 1, -1, -1):
                    if t < n - 1:
                        new = trk(Fw[:, t + 1], Fw[:, t], p)[-1]
                        p = torch.where((af_t > t)[..., None], new, p)
                    bwd[t] = p
            tt = torch.arange(n, device=dev)[None, :, None]
            pos = torch.where((tt >= af_t[:, None])[..., None], torch.stack(fwd, 1), torch.stack(bwd, 1))
            trk_p = pos.cpu().numpy().reshape(G, n, K, A, 2)
            cn = c / med
            an = (np.take_along_axis(c, top, 1) / med).transpose(0, 2, 1)[:, None]   # (G, 1, K, A)
            w = np.broadcast_to(an, (G, n, K, A)) + 1e-6
            tracks = (w[..., None] * trk_p).sum(3) / w.sum(3)[..., None]
            wf = np.concatenate([cn[..., None], np.broadcast_to(an, (G, n, K, A))], -1) + 1e-6
            allp = np.concatenate([d[:, :, :, None], trk_p], 3)
            fuse = (wf[..., None] * allp).sum(3) / wf.sum(3)[..., None]
            for g, s in enumerate(starts):
                outs['raw'][s:s + n] = d[g]
                outs['track1'][s:s + n] = trk_p[g, :, :, 0]
                outs['tracks'][s:s + n] = tracks[g]
                outs['fuse'][s:s + n] = fuse[g]
            far.append(np.stack([cn.ravel(), np.linalg.norm((d - tracks) * P / 2, axis=-1).ravel()], 1))
        for k in names:
            res[k][v] = outs[k]
        if vi % 100 == 0:
            print(f'{vi + 1}/{len(videos)} {v}: {T} frames ({(time.time() - t0) / 60:.1f} min)', flush=True)
    rep = {}
    for k in names:
        np.savez(os.path.join(out, f'{k}.npz'), **res[k])
        acc = np.concatenate([np.linalg.norm(np.diff((p + 1) / 2 * P, 2, axis=0), axis=-1).ravel()
                              for p in res[k].values() if len(p) >= 3])
        rep[k] = dict(jitter_px=float(acc.mean()))
    far = np.concatenate(far)
    qs = np.quantile(far[:, 0], [0.25, 0.5, 0.75])
    bins = np.digitize(far[:, 0], qs)
    rep['far_from_tracks_by_conf_quartile'] = [float((far[bins == b, 1] > 3).mean()) for b in range(4)]
    rep['median_px_from_tracks_by_conf_quartile'] = [float(np.median(far[bins == b, 1])) for b in range(4)]
    rep.update(run=a.run, tracker=a.tracker, win=a.win, anchors=a.anchors, videos=len(videos))
    json.dump(rep, open(os.path.join(out, 'report.json'), 'w'), indent=1)
    print(json.dumps(rep), f'({(time.time() - t0) / 60:.1f} min)', flush=True)


if __name__ == '__main__':
    main()
