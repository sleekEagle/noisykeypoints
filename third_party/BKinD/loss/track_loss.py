"""noisykeypoints: track-agreement loss (idea A). A keypoint should move from frame A to frame B the way the
image moves there, as measured by precomputed CoTracker3 point tracks of the pair.

For each keypoint k of A, the motion at its position is a Gaussian-weighted mean of the tracked points'
displacements (B - A) near it (sigma in the keypoint coordinates). The loss is the L1 distance between the
keypoint in B and (keypoint in A + that motion), averaged over keypoints that have tracked points nearby
(total kernel weight >= min_weight; e.g. keypoints off the echo fan have none). The motion itself is not
differentiated (it is a fixed target given A's keypoint), so the loss pulls A's and B's keypoints together
along the tracked motion; it cannot be met by moving the motion field.

Config:  track_loss: {weight: 1.0, sigma: 0.05, min_weight: 0.5}  (needs `tracks`; sigma 0.05 ~ 3 px at 128)
"""
import torch


def track_agreement(ka, kb, tracks, sigma=0.05, min_weight=0.5):
    """ka, kb: (B, K, 2) keypoints of A and B in [-1, 1]; tracks: (B, N, 5) = x_A, y_A, x_B, y_B (same
    coordinates), valid. Returns (loss scalar, share of keypoints with tracks nearby)."""
    ka, kb, tracks = ka.float(), kb.float(), tracks.float()
    a, b, valid = tracks[..., 0:2], tracks[..., 2:4], tracks[..., 4]
    d2 = ((ka.detach()[:, :, None, :] - a[:, None]) ** 2).sum(-1)             # (B, K, N)
    w = torch.exp(-d2 / (2 * sigma ** 2)) * valid[:, None]
    ws = w.sum(-1)                                                            # (B, K)
    motion = (w[..., None] * (b - a)[:, None]).sum(2) / ws.clamp(min=1e-6)[..., None]
    use = (ws >= min_weight).float()
    err = (kb - ka - motion.detach()).abs().sum(-1)                          # (B, K)
    return (err * use).sum() / use.sum().clamp(min=1.0), use.mean()
