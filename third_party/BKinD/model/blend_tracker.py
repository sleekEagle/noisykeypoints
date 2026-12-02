"""noisykeypoints: detect + track, blended (option 3 of the detect + track + decode plan).

For a training pair (A, B) the detector finds keypoints in both frames, as in BKinD. Frame A's keypoints are
also carried to B by our frozen 8-frame tracker (model/point_tracker.py ClipTracker, trained by
scripts/train_tracker_calms21.py) over the clip A, A+1, ..., A+7 (B = A+6). B's keypoints that the decoder and
the losses see are a blend:
    kp_B = w * detection_B + (1 - w) * (kp_A + tracked motion A -> B),   w = min(c / c_ref, 1) ** power
where c is B's detection confidence (heatmap peak) and c_ref a running mean of it per keypoint: confident
detections are kept, unsure ones lean on the track. The tracked motion and w carry no gradient, so the loss
trains the detector through A's and B's detections (the track part moves with kp_A).
The tracker's features come from a frozen copy of the detector it was trained with (args 'run' in tracker.pt),
so they do not drift while the detector is fine-tuned.
"""
import os

import torch

from model.kpt_detector import Model as Detector
from model.point_tracker import ClipTracker

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class BlendTracker:
    def __init__(self, cfg, device, image_size=256):
        ck = torch.load(cfg['tracker'], map_location='cpu', weights_only=False)
        targs = ck['args']
        self.grid = image_size // 4
        self.trk = ClipTracker(grid=self.grid, cnn=not targs.get('no_cnn', False))
        self.trk.load_state_dict(ck['tracker'])
        self.trk = self.trk.to(device).eval()
        det_ck = torch.load(os.path.join(cfg.get('runs', '/workspace/runs'), targs['run'], 'checkpoint.pth.tar'),
                            map_location='cpu', weights_only=False)
        sd = {k[7:] if k.startswith('module.') else k: v for k, v in det_ck['state_dict'].items()}
        self.det = Detector(10, pretrained=False, output_shape=(self.grid, self.grid))
        md = self.det.state_dict()
        self.det.load_state_dict({k: v for k, v in sd.items() if k in md and v.shape == md[k].shape})
        self.det = self.det.to(device).eval()
        for m in (self.trk, self.det):
            for p in m.parameters():
                p.requires_grad_(False)
        self.gap = int(cfg.get('gap', 6))
        self.power = float(cfg.get('power', 1.0))
        self.momentum = float(cfg.get('momentum', 0.99))
        self.c_ref = None
        self.fc = None
        self.stats = {}
        print(f"blend tracker: {cfg['tracker']} (epoch {ck.get('epoch')}), features from {targs['run']}, "
              f"gap {self.gap}, power {self.power}", flush=True)

    @torch.no_grad()
    def prepare(self, clip):
        """clip (B, n, H, W) uint8 grey -> tracker features of every frame, kept for hook()."""
        B, n, H, W = clip.shape
        x = clip.reshape(-1, 1, H, W).float().div(255).expand(-1, 3, -1, -1)
        x = (x - MEAN.to(x.device)) / STD.to(x.device)
        with torch.autocast('cuda', dtype=torch.float16):
            fm = self.det.kptNet(self.det.encoder(x))[0][-1]
        self.fc = self.trk.features(fm.float(), x).reshape(B, n, -1, self.grid, self.grid)

    def hook(self, kp_a, kp_b, conf_b):
        with torch.autocast('cuda', enabled=False):
            a = torch.stack([kp_a[0].float(), kp_a[1].float()], -1)                 # (B, K, 2)
            b = torch.stack([kp_b[0].float(), kp_b[1].float()], -1)
            c = conf_b.detach().float()                                             # (B, K)
            with torch.no_grad():
                q = a.detach()
                p = self.trk(self.fc, q, torch.zeros(q.shape[:2], dtype=torch.long, device=q.device))[-1]
                motion = p[:, :, self.gap] - q
                m = c.mean(0)
                self.c_ref = m if self.c_ref is None else self.momentum * self.c_ref + (1 - self.momentum) * m
                w = (c / self.c_ref.clamp(min=1e-8)).clamp(max=1.0) ** self.power   # (B, K)
            tracked = a + motion
            out = w[..., None] * b + (1 - w[..., None]) * tracked
            px = (b - tracked).detach().norm(dim=-1).mean() * (self.grid - 1) * 2   # px at 256 (4 px per cell)
            self.stats = dict(w=float(w.mean()), det_vs_track_px=float(px))
            return out[..., 0], out[..., 1]
