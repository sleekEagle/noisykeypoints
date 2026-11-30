"""Correct only low-confidence detections with CoTracker3 tracks (CPU; after track_refine_echo.py).

Inputs: <run>/eval_echo_val/all_keypoints.npz (detections + confidence) and <run>/track_refine/tracks.npz
(confidence-weighted mean of the anchor tracks). Confidence is divided by its median over the video for
that keypoint (cn = 1 is a typical frame), as in track_refine_echo.py. Variants:
  gate_q10 / gate_q25   use the track only where cn is in the lowest 10% / 25% of that video's keypoint
  soft_p1 / soft_p2     blend: w = min(cn, 1) ** p; keypoint = w * detection + (1 - w) * track
                        (median and above = detection; lower confidence leans on the track, no switching)
Writes <run>/track_refine/<variant>.npz; score with
    python scripts/eval_echonet.py --run <run> --keypoints <file> --tag track_<variant>

    python scripts/gate_sweep_echo.py --run EchoNet_ct4_clean_s1
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--run', required=True)
ap.add_argument('--runs', default='/workspace/runs')
ap.add_argument('--refine', default='track_refine', help='folder (in the run) holding tracks.npz')
a = ap.parse_args()
base = os.path.join(a.runs, a.run)
z = np.load(os.path.join(base, 'eval_echo_val', 'all_keypoints.npz'))
tr = np.load(os.path.join(base, a.refine, 'tracks.npz'))
videos = sorted(tr.files)
res = {k: {} for k in ['gate_q10', 'gate_q25', 'soft_p1', 'soft_p2']}
share = {k: [] for k in res}
for v in videos:
    det, conf, trk = z[v].astype(np.float32), z[v + '__conf'].astype(np.float32), tr[v].astype(np.float32)
    cn = conf / (np.median(conf, 0) + 1e-8)                                 # (T, K)
    for q in (10, 25):
        low = cn < np.percentile(cn, q, axis=0)
        res[f'gate_q{q}'][v] = np.where(low[..., None], trk, det)
        share[f'gate_q{q}'].append(low.mean())
    for p in (1, 2):
        w = np.minimum(cn, 1.0) ** p
        res[f'soft_p{p}'][v] = w[..., None] * det + (1 - w[..., None]) * trk
        share[f'soft_p{p}'].append(1 - w.mean())
rep = {}
for k, d in res.items():
    np.savez(os.path.join(base, a.refine, f'{k}.npz'), **d)
    acc = np.concatenate([np.linalg.norm(np.diff((p + 1) / 2 * 112, 2, axis=0), axis=-1).ravel()
                          for p in d.values() if len(p) >= 3])
    rep[k] = dict(jitter_px=float(acc.mean()), track_share=float(np.mean(share[k])))
json.dump(rep, open(os.path.join(base, a.refine, 'report_gate.json'), 'w'), indent=1)
print(json.dumps(rep, indent=1))
