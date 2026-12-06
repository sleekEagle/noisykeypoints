"""MPI-INF-3DHP backgrounds for the foreground penalty (our fix = ct4 + loss/fg_penalty.py), CPU, pod.

As on CalMS21 (dataloader/background.py): fixed studio cameras, so the per-pixel median over many frames of a
stretch of video is a picture of the studio without the person, and a frame's foreground = where it differs from
that background (after a light blur). No labels are used (not the dataset's green-screen FG masks, not the joints).

Per subject / sequence / camera: every `--step-s` seconds a frame is decoded, made grey (mean of R, G, B, as
background.to_gray) and shrunk 4x to 512 x 512. The background of each `--seg-s` second segment is the median of
the samples within +-`--window-s` seconds of its middle (local in time: chairs and props move between parts of a
sequence). For every prepared pair (scripts/prepare_mpi3dhp.py pairs.npz), the background of frame A's segment is
cropped with the pair's box (the same box as both frames' crops; box / 4 at 512) and resized to 128, grey PNG:
    <data>/<S>_<Seq>_cam<c>_bg/image_<t:06d>.png
The loader (dataloader/mpi3dhp_dataset.py, config motion_mask) compares the (noisy) A and B crops with it.

Backgrounds come from the clean video. On CalMS21 they come from the noisy training frames; the median of
~100 frames removes per-frame noise either way (CalMS21 check: noisy vs clean mask IoU 0.89), and noise here is
added to 128 px crops, which cannot be redone on the 2048 px frames. Say so in the paper.

Licence: non-commercial research, no redistribution. Write only to the private volume / pod local disk.

    python scripts/prepare_mpi3dhp_bg.py --root /workspace/data/mpi_inf_3dhp --data /root/data/mpi3dhp
    python scripts/prepare_mpi3dhp_bg.py --data /root/data/mpi3dhp --check 400   # mask area, joints inside
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'scripts'))
from prepare_mpi3dhp import NUM_FRAMES  # noqa: E402

SIZE, SMALL = 128, 512


def job(args):
    root, data, s, q, cam, idx_t, idx_box, step_s, window_s, seg_s = args
    name = f'S{s}_Seq{q}_cam{cam}'
    out = os.path.join(data, name + '_bg')
    done = os.path.join(out, 'DONE')
    if os.path.exists(done):
        return name, 0
    os.makedirs(out, exist_ok=True)
    F = NUM_FRAMES[(s, q)]
    fps = 50 if F > 9000 else 25
    step, window, seg = int(round(step_s * fps)), window_s * fps, int(round(seg_s * fps))
    cap = cv2.VideoCapture(os.path.join(root, f'S{s}', f'Seq{q}', 'imageSequence', f'video_{cam}.avi'))
    ts, imgs = [], []
    for t in range(F):
        if t % step:
            if not cap.grab():
                break
            continue
        ok, img = cap.read()
        if not ok:
            break
        g = img.astype(np.float32).mean(-1)
        imgs.append(cv2.resize(g, (SMALL, SMALL), interpolation=cv2.INTER_AREA).astype(np.uint8))
        ts.append(t)
    cap.release()
    ts, imgs = np.array(ts), np.stack(imgs)
    scale = SMALL / 2048
    bgs = {}
    for t, box in zip(idx_t, idx_box):
        k = int(t) // seg
        if k not in bgs:
            mid = k * seg + seg / 2
            near = np.abs(ts - mid) <= window
            bgs[k] = Image.fromarray(np.median(imgs[near], axis=0).astype(np.uint8))
        x0, y0, side = (float(v) * scale for v in box)
        bgs[k].crop((int(round(x0)), int(round(y0)), int(round(x0 + side)), int(round(y0 + side)))).resize(
            (SIZE, SIZE), Image.BILINEAR).save(os.path.join(out, f'image_{int(t):06d}.png'))
    open(done, 'w').write(json.dumps(dict(samples=len(ts), segments=len(bgs), fps=fps)))
    return name, len(idx_t)


def check(data, n, sigma, tau):
    """Mask area and share of ground-truth joints inside the mask (> 0.5), clean and noisy, on n pairs of S1-S6."""
    sys.path.insert(0, os.path.join(REPO, 'third_party', 'BKinD'))
    from dataloader.background import foreground, to_gray
    from dataloader.mpi3dhp_dataset import TRAIN_SUBJECTS, bg_path, pair_paths
    from dataloader.noise import apply_noise_pair
    from run_specs import bench_mpi
    z = np.load(os.path.join(data, 'pairs.npz'))
    idx = np.where(np.isin(z['subject'], TRAIN_SUBJECTS))[0]
    idx = idx[np.linspace(0, len(idx) - 1, n).round().astype(int)]
    conds = [('clean', None)] + [(f'{k} {s}', bench_mpi(k, s, 1)['overrides']['noise'])
                                 for k, s in [('pg', 95), ('sp', 95), ('blur', 95), ('h264', 95)]]
    res = {}
    for cname, noise in conds:
        area, inside = [], []
        for i in idx:
            pa, pb = pair_paths(data, *(int(z[k][i]) for k in ('subject', 'seq', 'cam', 't', 'gap')))
            ims = [Image.open(p).convert('RGB') for p in (pa, pb)]
            if noise:
                ims = apply_noise_pair(ims, noise, [pa, pb])
            bg = np.asarray(Image.open(bg_path(pa)), dtype=np.float32) / 255.0
            m = np.maximum(*[foreground(to_gray(im), bg, sigma, tau) for im in ims])
            area.append(m.mean())
            j = np.clip(np.round(z['joints_a'][i]).astype(int), 0, SIZE - 1)
            inside.append((m[j[:, 1], j[:, 0]] > 0.5).mean())
        res[cname] = dict(area=float(np.mean(area)), joints_inside=float(np.mean(inside)))
        print(f'{cname:10s} mask area {res[cname]["area"]:.3f}  joints inside {res[cname]["joints_inside"]:.3f}',
              flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/workspace/data/mpi_inf_3dhp')
    ap.add_argument('--data', default='/root/data/mpi3dhp', help='prepared crops (pairs.npz); _bg folders go here')
    ap.add_argument('--step-s', type=float, default=1.0)
    ap.add_argument('--window-s', type=float, default=60.0)
    ap.add_argument('--seg-s', type=float, default=10.0)
    ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--check', type=int, default=0, help='only check the masks on this many pairs')
    ap.add_argument('--sigma', type=float, default=1.0, help='--check: blur in px at 128 (CalMS21: 2 at 256)')
    ap.add_argument('--tau', type=float, default=0.1)
    a = ap.parse_args()
    if a.check:
        res = check(a.data, a.check, a.sigma, a.tau)
        json.dump(dict(pairs=a.check, sigma=a.sigma, tau=a.tau, results=res),
                  open(os.path.join(a.data, f'bg_check_s{a.sigma:g}_t{a.tau:g}.json'), 'w'), indent=1)
        return
    z = np.load(os.path.join(a.data, 'pairs.npz'))
    jobs = []
    for s, q, c in sorted({(int(s), int(q), int(c)) for s, q, c in zip(z['subject'], z['seq'], z['cam'])}):
        sel = (z['subject'] == s) & (z['seq'] == q) & (z['cam'] == c)
        jobs.append((a.root, a.data, s, q, c, z['t'][sel], z['box'][sel], a.step_s, a.window_s, a.seg_s))
    t0 = time.time()
    with Pool(a.procs) as p:
        for i, (name, n) in enumerate(p.imap_unordered(job, jobs)):
            print(f'{i + 1}/{len(jobs)} {name}: {n} backgrounds ({(time.time() - t0) / 60:.1f} min)', flush=True)
    open(os.path.join(a.data, 'BG_DONE'), 'w').write(json.dumps(vars(a)))
    print(f'done ({(time.time() - t0) / 60:.1f} min)', flush=True)


if __name__ == '__main__':
    main()
