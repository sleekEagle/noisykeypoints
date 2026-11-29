"""Check a background-subtraction foreground mask on EchoNet-Dynamic (CPU; run on the pod).

Background = per-pixel median over all frames of the video (fixed probe, short clips). Foreground of a
pair (t, t + gap) = max over the two frames of clip(blur(|frame - bg|, sigma) / tau). Reports, for VAL
videos at the traced ED / ES frames: share of the fan that is foreground (mean mask value), and the mask
value at the apex, the two annulus corners and the 40 outline points. Writes a sheet of examples.

python scripts/check_echo_fg.py [--root /workspace/data/echonet_dynamic/prepared] [--n 200]
"""
import argparse
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

p = argparse.ArgumentParser()
p.add_argument('--root', default='/workspace/data/echonet_dynamic/prepared')
p.add_argument('--n', type=int, default=200)
p.add_argument('--out', default='/workspace/echo_fg_check')
p.add_argument('--sigmas', type=float, nargs='+', default=[2.0])
p.add_argument('--taus', type=float, nargs='+', default=[0.03, 0.05, 0.1, 0.2])
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

info = json.load(open(os.path.join(a.root, 'videos.json')))
lab = np.load(os.path.join(a.root, 'labels.npz'))
names = sorted(n for n, r in info.items() if r['split'] == 'VAL' and not set(r['flags']) & {'size', 'no fan', 'fan area'}
               and f'{n}/frames' in lab.files)
rng = np.random.default_rng(0)
names = list(rng.choice(names, min(a.n, len(names)), replace=False))


def at(m, pts):  # mask value at (x, y) points, px at 112
    return map_coordinates(m, [pts[:, 1], pts[:, 0]], order=1, mode='nearest')


res = {(s, t): dict(area=[], apex=[], annulus=[], contour=[]) for s in a.sigmas for t in a.taus}
examples = []
for i, n in enumerate(names):
    z = np.load(os.path.join(a.root, 'videos', n + '.npz'))
    fr, fan = z['frames'].astype(np.float32) / 255, z['fan'].astype(bool)
    bg = np.median(fr, 0)
    gap = max(1, int(round(0.1 * info[n]['fps'])))
    for j, t in enumerate(lab[f'{n}/frames']):
        t = int(t)
        t2 = min(t + gap, len(fr) - 1)
        lm, ct = lab[f'{n}/landmarks'][j], lab[f'{n}/contour'][j]
        for s in a.sigmas:
            d = [gaussian_filter(np.abs(fr[k] - bg), s) for k in (t, t2)]
            for tau in a.taus:
                m = np.clip(np.maximum(*d) / tau, 0, 1)
                r = res[(s, tau)]
                r['area'].append(m[fan].mean())
                r['apex'].append(at(m, lm[:1])[0])
                r['annulus'] += list(at(m, lm[1:]))
                r['contour'].append(at(m, ct).mean())
                if len(examples) < 8 and s == a.sigmas[0] and tau == 0.1 and j == 0:
                    examples.append((fr[t], m, lm, ct))

lines = ['sigma tau | fan area | apex | annulus | contour   (mean mask value; 1 = foreground)']
summ = {}
for (s, tau), r in res.items():
    v = {k: float(np.mean(x)) for k, x in r.items()}
    lo = {k + '_p10': float(np.percentile(x, 10)) for k, x in r.items() if k != 'area'}
    summ[f'{s}_{tau}'] = dict(v, **lo)
    lines.append(f'{s:4.1f} {tau:5.2f} | {v["area"]:.3f} | {v["apex"]:.3f} (p10 {lo["apex_p10"]:.2f}) | '
                 f'{v["annulus"]:.3f} (p10 {lo["annulus_p10"]:.2f}) | {v["contour"]:.3f} (p10 {lo["contour_p10"]:.2f})')
txt = '\n'.join(lines)
print(f'{len(names)} VAL videos, ED + ES frames\n' + txt)
open(os.path.join(a.out, 'summary.txt'), 'w').write(txt + '\n')
json.dump(summ, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, len(examples), figsize=(2.2 * len(examples), 4.6))
for k, (f, m, lm, ct) in enumerate(examples):
    for row, img in enumerate((f, m)):
        ax[row, k].imshow(img, cmap='gray', vmin=0, vmax=1)
        ax[row, k].plot(ct[:, 0], ct[:, 1], 'c-', lw=0.6)
        ax[row, k].plot(lm[:, 0], lm[:, 1], 'r.', ms=5)
        ax[row, k].axis('off')
fig.suptitle('frame (ED) / foreground mask, sigma 2, tau 0.1; cyan = LV outline, red = apex + annulus')
fig.tight_layout()
fig.savefig(os.path.join(a.out, 'sheet.png'), dpi=110)
