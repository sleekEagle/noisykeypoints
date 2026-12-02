"""MPI-INF-3DHP training set -> BKinD-ready 128 px person crops of frame pairs (CPU, pod).

Licence: non-commercial research, no redistribution of the data or modified copies. Write the output only to
the private volume (or the pod's local disk); release only this code.

Follows BKinD's Human3.6M protocol (dataloader/h36m_dataset.py + data_utils.pil_box_loader): pairs (t, t + gap),
gap = 0.4 s (10 frames at 25 fps, 20 at 50 fps), a pair every `gap` frames; both frames are cropped with frame
A's box = the 17 ground-truth joints' bounding box, made square, widened by 30% on each side (1.6x), then resized
to 128 x 128 (PIL bilinear). Fixed studio cameras, so the crop is a still window. The 8 VNect cameras
(0, 1, 2, 4, 5, 6, 7, 8). Frame rate is 50 fps for the sequences with ~12k frames (S1 Seq2, S3, S5), else 25
(util/mpii_get_sequence_info.m); only the first num_frames annotation rows are used (README). Pairs whose
joints (A or B) lie more than 25% outside the 2048 image are skipped (a few annotations are broken, joints
thousands of px away); the number skipped per camera is saved as `skipped`.

Output <out>/:
    <S>_<Seq>_cam<c>_a/image_<t:06d>.png        frame A crops (noise is added later, in the loader)
    <S>_<Seq>_cam<c>_b/image_<t+gap:06d>.png    frame B crops (same box as A)
    pairs.npz  subject, seq, cam, t, gap (N,), joints_a, joints_b (N, 17, 2) px in the 128 crop, box (N, 4)
               x0, y0, side in the 2048 image (written last: no pairs.npz = incomplete)

    python scripts/prepare_mpi3dhp.py --root /workspace/data/mpi_inf_3dhp --out /workspace/data/mpi_inf_3dhp/bkind128
"""
import argparse
import os
import time
from multiprocessing import Pool

import cv2
import numpy as np
import scipy.io as sio
from PIL import Image

NUM_FRAMES = {(1, 1): 6416, (1, 2): 12430, (2, 1): 6502, (2, 2): 6081, (3, 1): 12488, (3, 2): 12283,
              (4, 1): 6171, (4, 2): 6675, (5, 1): 12820, (5, 2): 12312, (6, 1): 6188, (6, 2): 6145,
              (7, 1): 6239, (7, 2): 6320, (8, 1): 6468, (8, 2): 6054}
CAMERAS = [0, 1, 2, 4, 5, 6, 7, 8]
RELEVANT = np.array([8, 6, 15, 16, 17, 10, 11, 12, 24, 25, 26, 19, 20, 21, 5, 4, 7]) - 1   # util/mpii_get_joint_set.m
JOINTS = ['head_top', 'neck', 'r_shoulder', 'r_elbow', 'r_wrist', 'l_shoulder', 'l_elbow', 'l_wrist', 'r_hip',
          'r_knee', 'r_ankle', 'l_hip', 'l_knee', 'l_ankle', 'pelvis', 'spine', 'head']
SIZE = 128


def box_of(j):
    """BKinD's crop of the joints' box: square, then x0 = left - 0.3 side, side' = 1.6 side (pil_box_loader)."""
    left, top = j.min(0)
    right, bottom = j.max(0)
    w, h = right - left, bottom - top
    if h < w:
        c = (top + bottom) / 2
        top = int(round(c - w / 2))
        side = w
    else:
        c = (left + right) / 2
        left = int(round(c - h / 2))
        side = h
    return np.array([left - 0.3 * side, top - 0.3 * side, 1.6 * side], np.float64)


def crop(img, box):
    x0, y0, s = box
    pil = Image.fromarray(img[..., ::-1])                                      # BGR -> RGB
    return pil.crop((int(round(x0)), int(round(y0)), int(round(x0 + s)), int(round(y0 + s)))).resize(
        (SIZE, SIZE), Image.BILINEAR)


def to_crop(j, box):
    return (j - box[:2]) / box[2] * SIZE


def job(args):
    root, out, s, q, cam = args
    F = NUM_FRAMES[(s, q)]
    gap = 20 if F > 9000 else 10
    name = f'S{s}_Seq{q}_cam{cam}'
    done = os.path.join(out, name + '.npz')
    if os.path.exists(done):
        return done
    ann = sio.loadmat(os.path.join(root, f'S{s}', f'Seq{q}', 'annot.mat'))
    j2 = ann['annot2'][cam, 0][:F].reshape(F, 28, 2)[:, RELEVANT].astype(np.float64)
    lo, hi = -0.25 * 2048, 1.25 * 2048
    ok = np.isfinite(j2).all((1, 2)) & ((j2 >= lo) & (j2 <= hi)).all((1, 2))           # (F,)
    all_starts = list(range(0, F - gap, gap))
    starts = [t for t in all_starts if ok[t] and ok[t + gap]]
    want_a = {t: i for i, t in enumerate(starts)}
    want_b = {t + gap: i for i, t in enumerate(starts)}
    boxes = [box_of(j2[t]) for t in starts]
    da, db = os.path.join(out, name + '_a'), os.path.join(out, name + '_b')
    os.makedirs(da, exist_ok=True)
    os.makedirs(db, exist_ok=True)
    cap = cv2.VideoCapture(os.path.join(root, f'S{s}', f'Seq{q}', 'imageSequence', f'video_{cam}.avi'))
    t = 0
    while t < F:
        if t not in want_a and t not in want_b:
            if not cap.grab():
                break
            t += 1
            continue
        ok, img = cap.read()
        if not ok:
            break
        if t in want_a:
            crop(img, boxes[want_a[t]]).save(os.path.join(da, f'image_{t:06d}.png'))
        if t in want_b:
            crop(img, boxes[want_b[t]]).save(os.path.join(db, f'image_{t:06d}.png'))
        t += 1
    cap.release()
    keep = [i for i, t0 in enumerate(starts) if os.path.exists(os.path.join(da, f'image_{t0:06d}.png'))
            and os.path.exists(os.path.join(db, f'image_{t0 + gap:06d}.png'))]
    n = len(keep)
    np.savez(done + '.tmp.npz', subject=np.full(n, s), seq=np.full(n, q), cam=np.full(n, cam),
             t=np.array(starts)[keep], gap=np.full(n, gap),
             joints_a=np.stack([to_crop(j2[starts[i]], boxes[i]) for i in keep]).astype(np.float32),
             joints_b=np.stack([to_crop(j2[starts[i] + gap], boxes[i]) for i in keep]).astype(np.float32),
             box=np.stack([boxes[i] for i in keep]).astype(np.float32),
             skipped=np.full(n, len(all_starts) - len(starts)))
    os.replace(done + '.tmp.npz', done)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/workspace/data/mpi_inf_3dhp')
    ap.add_argument('--out', default='/workspace/data/mpi_inf_3dhp/bkind128')
    ap.add_argument('--subjects', type=int, nargs='+', default=list(range(1, 9)))
    ap.add_argument('--cameras', type=int, nargs='+', default=CAMERAS)
    ap.add_argument('--procs', type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(a.root, a.out, s, q, c) for s in a.subjects for q in (1, 2) for c in a.cameras]
    t0 = time.time()
    with Pool(a.procs) as p:
        for i, f in enumerate(p.imap_unordered(job, jobs)):
            print(f'{i + 1}/{len(jobs)} {os.path.basename(f)} ({(time.time() - t0) / 60:.1f} min)', flush=True)
    parts = [np.load(os.path.join(a.out, f'S{s}_Seq{q}_cam{c}.npz')) for _, _, s, q, c in jobs]
    keys = parts[0].files
    np.savez(os.path.join(a.out, 'pairs.npz'), joint_names=np.array(JOINTS),
             **{k: np.concatenate([p[k] for p in parts]) for k in keys})
    print(f'pairs.npz: {sum(len(p["t"]) for p in parts)} pairs ({(time.time() - t0) / 60:.1f} min)', flush=True)


if __name__ == '__main__':
    main()
