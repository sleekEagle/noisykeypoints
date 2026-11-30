"""Which frame does JHMDB joint row t belong to? (CPU)

For each clip with more frames than joint rows, try offsets o = 0 .. extra: correlate the joints' motion
between rows t and t+1 (mean joint displacement) with the image change between frames t+o and t+o+1
(mean absolute grey difference inside the joints' bounding box, widened 20 px). The offset with the
highest correlation wins. Prints how often each offset wins, the extra-frame counts, and the mean
correlation per offset (over clips where that offset exists).

    python scripts/check_jhmdb_offset.py --jhmdb /workspace/data/jhmdb/JHMDB [--clips 300]
"""
import argparse
import collections
import os

import numpy as np
import scipy.io as sio
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--jhmdb', default='/workspace/data/jhmdb/JHMDB')
ap.add_argument('--clips', type=int, default=300)
ap.add_argument('--max-offset', type=int, default=12)
a = ap.parse_args()

ls = lambda *p: sorted(f for f in os.listdir(os.path.join(*p)) if not f.startswith('.'))
clips = [(act, c) for act in ls(a.jhmdb, 'joint_positions') for c in ls(a.jhmdb, 'joint_positions', act)]
extra = collections.Counter()
rng = np.random.default_rng(0)
order = rng.permutation(len(clips))
wins, corr_by = collections.Counter(), collections.defaultdict(list)
done = 0
for i in order:
    act, c = clips[i]
    pos = sio.loadmat(os.path.join(a.jhmdb, 'joint_positions', act, c, 'joint_positions.mat'))['pos_img']  # (2, 15, n)
    n = pos.shape[2]
    frames = ls(a.jhmdb, 'frames', act, c)
    extra[len(frames) - n] += 1
    if done >= a.clips or len(frames) < n:
        continue
    jm = np.linalg.norm(np.diff(pos, axis=2), axis=0).mean(0)                                   # (n-1,)
    x0, y0 = np.clip(pos[0].min() - 20, 0, None), np.clip(pos[1].min() - 20, 0, None)
    x1, y1 = pos[0].max() + 20, pos[1].max() + 20
    ims = np.stack([np.asarray(Image.open(os.path.join(a.jhmdb, 'frames', act, c, f)).convert('L'), np.float32)
                    for f in frames])
    box = ims[:, int(y0):int(y1) + 1, int(x0):int(x1) + 1]
    ch = np.abs(np.diff(box, axis=0)).mean((1, 2))                                              # (F-1,)
    best, bo = -2, None
    for o in range(0, min(a.max_offset, len(frames) - n) + 1):
        r = np.corrcoef(jm, ch[o:o + n - 1])[0, 1]
        if np.isfinite(r):
            corr_by[o].append(r)
            if r > best:
                best, bo = r, o
    if bo is not None:
        wins[bo] += 1
        done += 1
print('extra frames per clip (frames - joint rows):', sorted(extra.items()))
print(f'best offset over {done} clips:', sorted(wins.items()))
print('mean correlation by offset:', {o: round(float(np.mean(v)), 3) for o, v in sorted(corr_by.items())})
