"""noisykeypoints: a small built-in point tracker (CoTracker-style) on top of a frozen keypoint detector.

Two frames A, B. Features: the frozen detector's finest keypoint-network map (globalNet, 256 ch at 1/4
resolution) through a trainable 1x1 projection, concatenated with a small trainable CNN on the frame
(also 1/4 resolution), then a 3x3 fuse conv. For each query point (in A) the tracker keeps an estimate of
its position in B (starts at the query position) and updates it `iters` times:
  correlation  dot product of the query's feature (sampled in A) with B's features in a (2r+1)^2 window
               around the estimate, on 3 pyramid levels (B's map averaged down 1x, 2x, 4x)
  attention    a transformer over all query points of the pair (points move together), whose input per
               point is [correlation, query feature, current displacement]
  update       the transformer output -> a position change (last layer zero-initialised: starts at no motion)
Positions are in BKinD's [-1, 1] keypoint coordinates at 128 px, which map onto the 32x32 feature grid with
align_corners=True (x128 = 1.5 + (u + 1) / 2 * 124, cell j at x128 = 1.5 + 4 j).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def sample(fmap, pts):
    """fmap (B, C, H, W), pts (B, M, 2) in [-1, 1] -> (B, M, C)."""
    return F.grid_sample(fmap, pts[:, :, None], mode='bilinear', align_corners=True)[..., 0].transpose(1, 2)


class PointTracker(nn.Module):
    def __init__(self, in_ch=256, feat=128, d=192, layers=3, heads=4, iters=4, radius=3, levels=3, grid=32,
                 cnn=True):
        super().__init__()
        self.iters, self.radius, self.levels, self.grid = iters, radius, levels, grid
        # cnn=False (ablation): detector features only, projected to all `feat` channels
        self.proj = nn.Conv2d(in_ch, feat // 2 if cnn else feat, 1)
        self.cnn = None if not cnn else nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.GroupNorm(4, 32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1), nn.GroupNorm(8, 64), nn.ReLU(inplace=True),
            nn.Conv2d(64, feat // 2, 3, 1, 1))
        self.fuse = nn.Conv2d(feat, feat, 3, 1, 1)
        w = 2 * radius + 1
        r = torch.arange(-radius, radius + 1, dtype=torch.float32)
        dy, dx = torch.meshgrid(r, r, indexing='ij')
        self.register_buffer('offsets', torch.stack([dx, dy], -1).reshape(-1, 2), persistent=False)  # (w*w, 2) cells
        self.inp = nn.Sequential(nn.Linear(levels * w * w + feat + 2, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def features(self, fm, img):
        """fm: frozen detector map (B, 256, 32, 32); img: the normalised frame (B, 3, 128, 128)."""
        if self.cnn is None:
            return self.fuse(self.proj(fm))
        return self.fuse(torch.cat([self.proj(fm), self.cnn(img)], 1))

    def forward(self, fa, fb, q, valid=None):
        """fa, fb (B, C, H, W) tracker features of A and B; q (B, N, 2) query points in A; valid (B, N) bool.
        Returns the list of position estimates in B after each iteration, each (B, N, 2)."""
        B, N, _ = q.shape
        C = fa.shape[1]
        cell = 2.0 / (self.grid - 1)
        qf = sample(fa, q)                                                       # (B, N, C)
        pyr = [fb] + [F.avg_pool2d(fb, 2 ** l) for l in range(1, self.levels)]
        pad = None if valid is None else ~valid
        p, outs = q.clone(), []
        for _ in range(self.iters):
            p = p.detach()
            corr = []
            for l, fl in enumerate(pyr):
                pos = p[:, :, None] + self.offsets * cell * 2 ** l               # (B, N, w*w, 2)
                fs = sample(fl, pos.reshape(B, -1, 2)).reshape(B, N, -1, C)
                corr.append((fs * qf[:, :, None]).sum(-1) / C ** 0.5)
            disp = (p - q) / cell
            h = self.tf(self.inp(torch.cat(corr + [qf, disp], -1)), src_key_padding_mask=pad)
            p = p + self.out(h) * cell
            outs.append(p)
        return outs
