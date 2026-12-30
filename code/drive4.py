"""drive4.py - driving from camera sequences: future bird's-eye view, planning, occupancy forecasting; first-pass check (S-train).

    python p4/drive4.py --model fiery
    # future vehicle map: fiery powerbev stretchbev beverse     planning: st_p3 vad genad law     occupancy: vidar drive_occworld cam4docc driveworld
Data: data/p4_drv.npz (KITTI tracking, one front camera 128 x 416, prep_p4drv.py; the papers use nuScenes with six cameras). Input: images of now, -0.5 s and
-1 s with the car motion between them. Targets 0.5, 1, 1.5 and 2 s ahead. Sequences 0-15 train, 16-20 val.
Future vehicle map: vehicle area in the present car frame, 0.8 m cells, 51.2 x 51.2 m, metric IoU over the 4 steps. Occupancy: cells hit by the future scan
(0.8 x 0.8 x 0.5 m, in the frame of the future car, its motion given), metric IoU. Reference of both: the best constant map of the train sequences.
Planning: way points of the car, metric mean distance to the driven way points in m (lower is better), reference = mean way points of the train
sequences; continuing the last 0.5 s is reported for information (it needs the measured speed, which the models get only through the alignment of the past
images). Open loop. Pass: loss decreased and better than the reference. Compact re-implementations of the main idea of each paper, not the authors' code.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cambev4 import Net as Cam, bev_target
from fusion3d import C, Img
from p4common import DATA, finish, gpu_note, guarded, loss_decreased, make_run, seed
from seq4 import warp

NOTES = {
    "fiery": "FIERY (Hu et al. 2021): lifted camera features aligned over time, 3D temporal convolution, conditional variational latent for the future, "
             "convolutional GRU roll-out, centre and flow heads",
    "powerbev": "PowerBEV (Li et al. 2023): parallel multi-scale 2D convolutions over the stacked frames, only two outputs: segmentation and backward flow",
    "stretchbev": "StretchBEV (Akan & Guney 2022): residual updates of a latent state with an own stochastic variable per future step",
    "beverse": "BEVerse (Zhang et al. 2022): iterative flow for the future states (warp by predicted flow, then refine) in a multi-task bird's-eye-view model. "
               "Workshop: detection heatmap as second task, no map",
    "st_p3": "ST-P3 (Hu et al. 2022): dual-pathway prediction of future maps, sampled trajectories scored by a learned cost volume, GRU refinement with the front "
             "camera feature",
    "vad": "VAD (Jiang et al. 2023): vectorised agents with motion, an ego query that attends to the agents and the bird's-eye view, collision constraint. "
           "Workshop: no vectorised map",
    "genad": "GenAD (Zheng et al. 2024): instance tokens of agents and ego, trajectories generated from a structural latent space (variational) by a GRU",
    "law": "LAW (Li et al. 2024): planning from view latents with a latent world model that predicts the next latent from the present one and the planned way points; "
           "no perception labels",
    "vidar": "ViDAR (Yang et al. 2023): camera history encoder, latent rendering of the bird's-eye-view features along the rays, autoregressive future decoder "
             "conditioned on the car motion. Workshop: occupied cells instead of point clouds",
    "drive_occworld": "Drive-OccWorld (Yang et al. 2024): memory queue with action- and semantic-conditional normalisation, autoregressive occupancy and flow",
    "cam4docc": "Cam4DOcc baseline (Ma et al. 2024): aligned voxel features of the past frames, 3D convolution network that predicts future occupancy and flow "
                "end to end",
    "driveworld": "DriveWorld (Min et al. 2024): memory state-space model with a deterministic history and a stochastic latent (dynamic memory) and a separate static "
                  "scene path",
}
MAP, PLAN, OCC = ("fiery", "powerbev", "stretchbev", "beverse"), ("st_p3", "vad", "genad", "law"), ("vidar", "drive_occworld", "cam4docc", "driveworld")
G, T, K = 64, 4, 3                                                                                          # cells, future steps, input frames


def c2(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.GroupNorm(8, o), nn.ReLU(True))


def unet(i, o=C):
    return Small(i, o)


class Small(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.a, self.b, self.c, self.d = c2(i, 96), nn.Sequential(c2(96, 160, 2), c2(160, 160)), nn.Sequential(c2(160, 160, 2), c2(160, 160)), c2(320, 160)
        self.e = c2(256, o)

    def forward(self, x):
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)                      # noqa: E731
        a = self.a(x)
        b = self.b(a)
        return self.e(torch.cat([a, up(self.d(torch.cat([b, up(self.c(b))], 1)))], 1))


class GRU(nn.Module):
    def __init__(self, i, h):
        super().__init__()
        self.g, self.c = nn.Conv2d(i + h, 2 * h, 3, 1, 1), nn.Conv2d(i + h, h, 3, 1, 1)

    def forward(self, x, h):
        r, z = torch.sigmoid(self.g(torch.cat([x, h], 1))).chunk(2, 1)
        return (1 - z) * h + z * torch.tanh(self.c(torch.cat([x, r * h], 1)))


def rel(a, b):
    """pose b seen from a; poses [.. 3] x y yaw"""
    c, s, d = a[..., 2].cos(), a[..., 2].sin(), b - a
    return torch.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]], -1)


def flow_of(m):
    """cell flow that reads the frame 'a' at the cells of frame 'b' for m = rel(a, b) [B 3]"""
    g = (torch.arange(G, device=m.device) + 0.5) * 0.8
    x, y = torch.meshgrid(g, g - 25.6, indexing="ij")
    c, s = m[:, 2].cos()[:, None, None], m[:, 2].sin()[:, None, None]
    return torch.stack([(c * x - s * y + m[:, 0, None, None] - x) / 0.8, (s * x + c * y + m[:, 1, None, None] - y) / 0.8], 1).float()


def move_boxes(b, m):
    """boxes of frame 'b' -> frame 'a', m = rel(a, b) [B 3]"""
    c, s = m[:, 2].cos()[:, None], m[:, 2].sin()[:, None]
    o = b.clone()
    o[..., 1], o[..., 2] = c * b[..., 1] - s * b[..., 2] + m[:, 0, None], s * b[..., 1] + c * b[..., 2] + m[:, 1, None]
    o[..., 7] = b[..., 7] + m[:, 2, None]
    return o


def kl(m1, l1, m2, l2):
    return 0.5 * (l2 - l1 + (l1.exp() + (m1 - m2) ** 2) / l2.exp() - 1).sum(1).mean()


def seg_loss(o, y, w=4.0):
    o = o.float()
    p = torch.sigmoid(o)
    return F.binary_cross_entropy_with_logits(o, y, pos_weight=torch.tensor(w, device=o.device)) + 1 - 2 * ((p * y).sum() + 1) / (p.sum() + y.sum() + 1)


class Net(nn.Module):
    def __init__(self, m, traj=None, pre=True):
        super().__init__()
        self.m, self.img = m, Img(pre)
        self.dep, self.red = nn.Conv2d(C, 48, 1), nn.Conv2d(C, C, 1)
        self.bev = c2(C, C)
        L = 32
        if m == "fiery":
            self.t3 = nn.Sequential(nn.Conv3d(C, C, (3, 3, 3), 1, (0, 1, 1)), nn.GroupNorm(8, C), nn.ReLU(True))
            self.f = unet(C)
        elif m == "cam4docc":
            self.f = nn.Sequential(c2(C * K, 192), Small(192, 192))
        elif m == "powerbev":
            self.f = unet(C * K, 128)
        else:
            self.f = unet(C * K)
        if m in ("fiery", "stretchbev", "driveworld"):
            self.pr, self.po = nn.Conv2d(C, 2 * L, 3, 1, 1), nn.Conv2d(C + (T if m == "fiery" else 8 if m == "driveworld" else 1), 2 * L, 3, 1, 1)
        if m in ("fiery", "beverse", "st_p3"):
            self.gru = GRU(L if m == "fiery" else C, C)
        if m == "fiery":
            self.rf = nn.Sequential(c2(C, C), c2(C, C))
        if m == "powerbev":
            self.hs, self.hf = nn.Conv2d(128, T, 1), nn.Conv2d(128, 2 * T, 1)
        if m == "stretchbev":
            self.up = nn.Sequential(c2(C + L, C), nn.Conv2d(C, C, 3, 1, 1))
        if m == "beverse":
            self.fl, self.rf, self.det = nn.Conv2d(C, 2, 3, 1, 1), nn.Sequential(c2(C, C), c2(C, C)), nn.Conv2d(C, 3, 1)
        if m in MAP + ("st_p3",):
            self.seg, self.ctr, self.off = nn.Conv2d(C, 1, 1), nn.Conv2d(C, 1, 1), nn.Conv2d(C, 2, 1)
        if m == "st_p3":
            self.g2, self.cost = GRU(C, C), nn.Conv2d(C, 1, 1)
            self.register_buffer("bank", traj)
            self.pg, self.po_, self.fc = nn.GRUCell(2 + 2, 128), nn.Linear(128, 2), nn.Linear(C, 128)
        if m in ("vad", "genad"):
            self.aq, self.eq = nn.Parameter(torch.randn(1, 48, 128) * 0.02), nn.Parameter(torch.randn(1, 1, 128) * 0.02)
            self.pb, self.ib = nn.Parameter(torch.randn(1, 256, 128) * 0.02), nn.Conv2d(C, 128, 4, 4)
            self.dl = nn.ModuleList([nn.TransformerDecoderLayer(128, 8, 512, 0.0, batch_first=True, norm_first=True) for _ in range(3)])
            self.ac, self.ab = nn.Linear(128, 1), nn.Linear(128, 2)
        if m == "vad":
            self.am, self.ex = nn.Linear(128, 2 * T), nn.ModuleList([nn.MultiheadAttention(128, 8, batch_first=True) for _ in range(2)])
            self.ep = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 2 * T))
        if m == "genad":
            self.zp, self.zq = nn.Linear(128, 64), nn.Linear(128 + 2 * T, 64)
            self.gr, self.wo = nn.GRUCell(32, 128), nn.Linear(128, 2)
        if m == "law":
            self.vq, self.vp = nn.Parameter(torch.randn(1, 32, 128) * 0.02), nn.Parameter(torch.randn(1, K * 104, 128) * 0.02)
            self.vi = nn.Linear(C, 128)
            self.vd = nn.ModuleList([nn.TransformerDecoderLayer(128, 8, 512, 0.0, batch_first=True, norm_first=True) for _ in range(3)])
            self.wp, self.mo = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2 * T)), nn.Linear(3 * (K - 1), 128)
            self.wm = nn.TransformerEncoder(nn.TransformerEncoderLayer(128, 8, 512, 0.0, batch_first=True, norm_first=True), 2)
            self.wa = nn.Linear(2 * T, 128)
        if m in OCC:
            self.ego = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 2 * C))
            self.occ = nn.Sequential(c2(C, 96), nn.Conv2d(96, 8, 1))
        if m == "vidar":
            self.ray, self.fd = nn.Conv2d(C, 1, 1), nn.Sequential(c2(2 * C, C), c2(C, C), c2(C, C))
        if m == "drive_occworld":
            self.sem, self.fd, self.fl = nn.Conv2d(8, 2 * C, 1), nn.Sequential(c2(2 * C, C), c2(C, C), c2(C, C)), nn.Conv2d(C, 2, 1)
        if m == "cam4docc":
            self.v3 = nn.Sequential(nn.Conv3d(24, 48, 3, 1, 1), nn.GroupNorm(8, 48), nn.ReLU(True), nn.Conv3d(48, 48, 3, 1, 1), nn.GroupNorm(8, 48), nn.ReLU(True))
            self.vo, self.vf = nn.Conv3d(48, T, 1), nn.Conv3d(48, 2 * T, 1)
        if m == "driveworld":
            self.gru, self.st = GRU(L + C, C), nn.Sequential(c2(C, C), c2(C, C))
            self.zi, self.mix = nn.Conv2d(L, L, 1), c2(2 * C, C)
        self.L = L

    # ---------------------------------------------------------------- camera history -> bird's-eye view of the present frame
    def lift(self, im, P):
        f, _ = self.img(im)
        g = F.avg_pool2d(f, 2)
        de, v = self.dep(g).float().softmax(1), self.red(g).float()
        q = Cam.rays(self, P, *g.shape[-2:])
        i, j = (q[..., 0] / 0.8).floor().long(), ((q[..., 1] + 25.6) / 0.8).floor().long()
        ok = (i >= 0) & (i < G) & (j >= 0) & (j < G) & (q[..., 2] > -4) & (q[..., 2] < 2)
        w = (de[:, :, None] * v[:, None]).permute(0, 1, 3, 4, 2)[ok]
        k = (torch.arange(len(im), device=im.device)[:, None, None, None] * G * G + i * G + j)[ok]
        o = torch.zeros(len(im) * G * G, C, device=im.device).index_add_(0, k, w)
        return self.bev(o.view(-1, G, G, C).permute(0, 3, 1, 2)), f

    def history(self, d):
        """bird's-eye-view features of the 3 input frames (oldest first) in the present frame"""
        B = len(d["im"])
        h, f = self.lift(d["im"].flatten(0, 1), d["P"].repeat_interleave(K, 0))
        h = h.view(B, K, C, G, G)
        x = [warp(h[:, i], flow_of(rel(d["pose"][:, i], d["pose"][:, K - 1]))).to(h.dtype) if i < K - 1 else h[:, i] for i in range(K)]
        return x, f.view(B, K, *f.shape[1:])[:, -1]

    def maps(self, hs):
        h = torch.cat(hs, 0)
        o = [self.seg(h), self.ctr(h), self.off(h)]
        return [v.float().view(len(hs), -1, *v.shape[1:]).transpose(0, 1) for v in o]                            # [B T c G G]

    # ---------------------------------------------------------------- one call for training (y = targets) and test
    def forward(self, d, y=None):
        """-> prediction, loss (0 without targets)"""
        m, B, dev = self.m, len(d["im"]), d["im"].device
        zero = torch.zeros((), device=dev)
        if m == "law":
            return self.law(d, y)
        x, front = self.history(d)
        L, extra = zero, zero
        if m == "fiery":
            s = self.f(self.t3(torch.stack(x, 2))[:, :, 0])
        else:
            s = self.f(torch.cat(x, 1))
        if m in MAP or m == "st_p3":
            seg = d.get("seg")
            if m == "powerbev":
                o, fl = self.hs(s).float(), self.hf(s).float().view(B, T, 2, G, G)
                if y is not None:
                    prev = torch.cat([d["seg0"][:, None], seg[:, :-1]], 1)                                          # backward flow has to carry the last map to the next one
                    wp = warp(prev.flatten(0, 1)[:, None], fl.flatten(0, 1)).view(B, T, G, G)
                    L = seg_loss(o, seg) + ((wp - seg).abs() * seg).sum() / seg.sum().clamp_min(1) + 0.01 * fl.abs().mean()
                return torch.sigmoid(o), L
            hs, h = [], s
            if m == "fiery":
                mu, lv = self.pr(s).mean((2, 3)).float().chunk(2, 1)
                z = mu
                if y is not None:
                    mq, lq = self.po(torch.cat([s, seg], 1)).mean((2, 3)).float().chunk(2, 1)
                    lv, lq = lv.clamp(-5, 5), lq.clamp(-5, 5)
                    z = mq + (lq / 2).exp() * torch.randn_like(mq)
                    extra = 0.01 * kl(mq, lq, mu, lv)
                z = z[..., None, None].expand(-1, -1, G, G)
                for _ in range(T):
                    h = self.gru(z.to(h.dtype), h)
                    hs.append(self.rf(h))
            elif m == "stretchbev":
                for t in range(T):
                    mu, lv = self.pr(h).float().chunk(2, 1)
                    z = mu
                    if y is not None:
                        mq, lq = self.po(torch.cat([h, seg[:, t:t + 1]], 1)).float().chunk(2, 1)
                        lv, lq = lv.clamp(-5, 5), lq.clamp(-5, 5)
                        z = mq + (lq / 2).exp() * torch.randn_like(mq)
                        extra = extra + 0.02 * kl(mq, lq, mu, lv) / T
                    h = h + self.up(torch.cat([h, z.to(h.dtype)], 1))
                    hs.append(h)
            elif m == "beverse":
                for _ in range(T):
                    h = warp(h, self.fl(h).float()).to(s.dtype)
                    h = h + self.rf(self.gru(s, h))
                    hs.append(h)
                if y is not None:
                    extra = 0.5 * seg_loss(self.det(s), d["det"], 10.0)
            else:                                                                                               # st_p3: two pathways
                a, b = s, x[-1]
                for _ in range(T):
                    a, b = self.gru(s, a), self.g2(x[-1], b)
                    hs.append(a + b)
            o, ct, of = self.maps(hs)
            if y is not None:
                L = seg_loss(o[:, :, 0], seg) + extra + 0.5 * F.mse_loss(torch.sigmoid(ct[:, :, 0]), d["ctr"]) * 10 + \
                    ((of - d["off"]).abs().sum(2) * seg).sum() / seg.sum().clamp_min(1) * 0.1
            if m in MAP:
                return torch.sigmoid(o[:, :, 0]), L
            c = self.cost(torch.cat(hs, 0)).float().view(T, B, 1, G, G)                                           # cost of a trajectory = sum over its way points
            n = len(self.bank)
            g = torch.stack([self.bank[..., 1] / 25.6, self.bank[..., 0] / 25.6 - 1], -1)                             # [n T 2], order y x
            cs = sum(F.grid_sample(c[t], g[None, :, t:t + 1].expand(B, -1, -1, -1), align_corners=False)[:, 0, :, 0] for t in range(T))
            occ = sum(F.grid_sample(torch.sigmoid(o[:, t]).detach(), g[None, :, t:t + 1].expand(B, -1, -1, -1), align_corners=False)[:, 0, :, 0] for t in range(T))
            tot = cs + 2 * occ
            k = tot.argmin(1)
            if y is not None:
                e = (self.bank[None] - y[:, None]).norm(dim=-1).mean(-1)
                p = e.argmin(1)
                L = 0.5 * L + F.relu(tot.gather(1, p[:, None]) - tot + e.clamp_max(5)).mean() + F.cross_entropy(-tot, p) * 0.5       # max-margin
            w0 = self.bank[k]
            q, w, out = self.fc(front.float().mean((2, 3))).tanh(), torch.zeros(B, 2, device=dev), []
            for t in range(T):
                q = self.pg(torch.cat([w, w0[:, t]], 1) / 10, q)
                w = w0[:, t] + self.po_(q).float()
                out.append(w)
            w = torch.stack(out, 1)
            if y is not None:
                L = L + F.l1_loss(w, y)
            assert n
            return w, L
        if m in ("vad", "genad"):
            mem = self.ib(s).flatten(2).transpose(1, 2) + self.pb
            q = torch.cat([self.aq, self.eq], 1).expand(B, -1, -1)
            for ly in self.dl:
                q = ly(q, mem)
            a, e = q[:, :-1], q[:, -1:]
            cls, pos = self.ac(a).float()[..., 0], torch.sigmoid(self.ab(a).float()) * 51.2 - torch.tensor([0, 25.6], device=dev)
            if m == "vad":
                mot = self.am(a).float().view(B, -1, T, 2)
                u, _ = self.ex[0](e, a, a, need_weights=False)
                v, _ = self.ex[1](e + u, mem, mem, need_weights=False)
                w = self.ep(torch.cat([e + u, v], -1)).float().view(B, T, 2)
                if y is not None:
                    L = self.agents(d, cls, pos, mot) + F.l1_loss(w, y)
                    fut = pos[:, :, None] + mot                                                                 # keep 2 m distance to confident agents
                    dist = (fut - w[:, None]).norm(dim=-1)
                    L = L + 0.1 * (F.relu(2 - dist) * (torch.sigmoid(cls) > 0.5).float()[..., None]).mean()
                return w, L
            al = torch.cat([a, e], 1)
            mu, lv = self.zp(al).float().chunk(2, -1)
            z = mu
            if y is not None:
                r, tr, mk = self.match(d, cls, pos)
                full = torch.zeros(B, 49, T, 2, device=dev)
                full[:, :48], full[:, 48] = tr, y
                mq, lq = self.zq(torch.cat([al.float(), full.flatten(2) / 10], -1)).float().chunk(2, -1)
                lv, lq = lv.clamp(-5, 5), lq.clamp(-5, 5)
                on = torch.cat([mk, torch.ones(B, 1, dtype=torch.bool, device=dev)], 1)
                z = torch.where(on[..., None], mq + (lq / 2).exp() * torch.randn_like(mq), mu)
                extra = 0.01 * kl(mq[on], lq[on], mu[on], lv[on])
            h, w, out = al.flatten(0, 1).float(), 0.0, []
            for _ in range(T):
                h = self.gr(z.flatten(0, 1).float(), h)
                w = w + self.wo(h).float()
                out.append(w)
            tj = torch.stack(out, 1).view(B, 49, T, 2)
            if y is not None:
                L = self.agents(d, cls, pos, None, r) + F.l1_loss(tj[:, 48], y) + ((tj[:, :48] - tr).abs().mean((2, 3)) * mk).sum() / mk.sum().clamp_min(1) * 0.5 + extra
            return tj[:, 48], L
        # ---------------------------------------------------------------------------------- occupancy forecasting
        ego = rel(torch.cat([d["pose"][:, K - 1:K], d["fpose"][:, :-1]], 1), d["fpose"])                               # step from one future frame to the next
        sc = torch.tensor([5.0, 1.0, 0.2], device=dev)
        if m == "cam4docc":
            v = self.v3(s.view(B, 24, 8, G, G))                                                                   # 24 features x 8 heights
            o, fl = self.vo(v).float(), self.vf(v).float().view(B, T, 2, 8, G, G)
            out = []
            for t in range(T):                                                                                 # own frame: moved with the known car motion and the predicted flow
                r_ = flow_of(rel(d["pose"][:, K - 1], d["fpose"][:, t]))
                out.append(warp(o[:, t], r_ + fl[:, t].mean(2)))
            o = torch.stack(out, 1)
            if y is not None:
                L = seg_loss(o, y, 3.0) + 0.01 * fl.abs().mean()
            return torch.sigmoid(o), L
        out, h = [], s
        if m == "vidar":                                                                                      # latent rendering: weight along the ray by conditional probability
            g = (torch.arange(G, device=dev) + 0.5) * 0.8
            X, Y = torch.meshgrid(g, g - 25.6, indexing="ij")
            r, az = (X ** 2 + Y ** 2).sqrt(), torch.atan2(Y, X)
            pg = torch.stack([(az / (np.pi / 2)), r / 29 - 1], -1)[None].expand(B, -1, -1, -1)                     # cartesian cell -> polar map (range, azimuth)
            R, A = torch.meshgrid((torch.arange(72, device=dev) + 0.5) / 72 * 58, ((torch.arange(96, device=dev) + 0.5) / 48 - 1) * np.pi / 2, indexing="ij")
            cg = torch.stack([(R * A.sin()) / 25.6, (R * A.cos()) / 25.6 - 1], -1)[None].expand(B, -1, -1, -1)
            pol = F.grid_sample(torch.cat([h.float(), self.ray(h).float()], 1), cg, align_corners=False)
            p = torch.sigmoid(pol[:, -1:] - 2)
            free = torch.cat([torch.ones_like(p[:, :, :1]), torch.cumprod(1 - p + 1e-6, 2)[:, :, :-1]], 2)
            wgt = p * free
            ray = (pol[:, :-1] * wgt).sum(2, keepdim=True)                                                     # expected feature of the ray, spread by the probability
            h = h + F.grid_sample((ray * wgt + pol[:, :-1] * wgt) * 4, pg, align_corners=False).to(h.dtype)
        if m == "driveworld":
            stat, L_, dy = self.st(s), self.L, s
        o = self.occ(h).float()
        mem_ = [h]
        for t in range(T):
            e = ego[:, t]
            a, b = self.ego((e / sc).to(h.dtype))[..., None, None].chunk(2, 1)
            if m == "driveworld":
                dy = warp(dy, flow_of(e)).to(s.dtype)
                mu, lv = self.pr(dy).float().chunk(2, 1)
                z = mu
                if y is not None:
                    mq, lq = self.po(torch.cat([dy, y[:, t].to(dy.dtype)], 1)).float().chunk(2, 1)
                    lv, lq = lv.clamp(-5, 5), lq.clamp(-5, 5)
                    z = mq + (lq / 2).exp() * torch.randn_like(mq)
                    extra = extra + 0.02 * kl(mq, lq, mu, lv) / T
                dy = self.gru(torch.cat([self.zi(z.to(dy.dtype)), dy * (1 + a) + b], 1), dy)
                st = warp(stat, flow_of(rel(d["pose"][:, K - 1], d["fpose"][:, t]))).to(s.dtype)
                h = self.mix(torch.cat([dy, st], 1))
            else:
                w = warp(h, flow_of(e)).to(s.dtype)
                q = sum(warp(v, flow_of(e)) for v in mem_[-3:]).to(s.dtype) / min(3, len(mem_)) if m == "drive_occworld" else w
                q = q * (1 + a) + b
                if m == "drive_occworld":                                                                      # semantic-conditional normalisation with the last occupancy
                    u, v = self.sem(warp(torch.sigmoid(o), flow_of(e)).to(s.dtype)).chunk(2, 1)
                    q = q * (1 + u) + v
                h = w + self.fd(torch.cat([w, q], 1))
                if m == "drive_occworld":
                    mem_ = [warp(v, flow_of(e)).to(s.dtype) for v in mem_[-2:]] + [h]
                    h = warp(h, self.fl(h).float()).to(s.dtype)
            o = self.occ(h).float()
            out.append(o)
        o = torch.stack(out, 1)
        if y is not None:
            L = seg_loss(o, y, 3.0) + extra
        return torch.sigmoid(o), L

    # ---------------------------------------------------------------- agents of vad / genad
    def match(self, d, cls, pos):
        """Hungarian matching of the agent queries with the boxes -> index lists, future offsets, matched mask"""
        from scipy.optimize import linear_sum_assignment
        idx, tr, mk = [], torch.zeros(*cls.shape, T, 2, device=cls.device), torch.zeros_like(cls, dtype=torch.bool)
        for i in range(len(cls)):
            g = torch.where(d["a_ok"][i])[0]
            if not len(g):
                idx.append(None)
                continue
            c = torch.cdist(pos[i].detach(), d["a_pos"][i][g], p=1) - 5 * torch.sigmoid(cls[i].detach())[:, None]
            r, k = (torch.from_numpy(v).to(cls.device) for v in linear_sum_assignment(c.cpu().numpy()))
            idx.append((r, g[k]))
            tr[i, r], mk[i, r] = d["a_fut"][i][g[k]], d["a_mot"][i][g[k]]
        return idx, tr, mk

    def agents(self, d, cls, pos, mot=None, idx=None):
        r, tr, mk = self.match(d, cls, pos) if idx is None else (idx, None, None)
        y, lp, n = torch.zeros_like(cls), 0.0, 0
        for i, v in enumerate(r):
            if v is not None:
                y[i, v[0]] = 1
                lp, n = lp + (pos[i][v[0]] - d["a_pos"][i][v[1]]).abs().sum(), n + len(v[0])
        o = F.binary_cross_entropy_with_logits(cls, y, pos_weight=torch.tensor(3.0, device=cls.device)) + 0.1 * lp / max(1, n)
        return o if mot is None else o + 0.3 * ((mot - tr).abs().mean((2, 3)) * mk).sum() / mk.sum().clamp_min(1)

    # ---------------------------------------------------------------- law: latents of the views, no bird's-eye view
    def latent(self, im, mo):
        B, k = im.shape[:2]
        f, _ = self.img(im.flatten(0, 1))
        t = self.vi(F.adaptive_avg_pool2d(f, (4, 26)).flatten(2).transpose(1, 2)).view(B, k * 104, 128) + self.vp
        q = self.vq.expand(B, -1, -1) + self.mo(mo.flatten(1).to(t.dtype))[:, None]
        for ly in self.vd:
            q = ly(q, t)
        return q

    def law(self, d, y):
        sc = torch.tensor([5.0, 1.0, 0.2], device=d["im"].device)
        z = self.latent(d["im"], rel(d["pose"][:, :-1], d["pose"][:, 1:]) / sc)
        w = self.wp(z.mean(1)).float().view(-1, T, 2)
        if y is None:
            return w, None
        with torch.no_grad():                                                                                  # latent of the frame 0.5 s later
            nx = self.latent(torch.cat([d["im"][:, 1:], d["fim"][:, None]], 1),
                             rel(torch.cat([d["pose"][:, 1:]], 1), torch.cat([d["pose"][:, 2:], d["fpose"][:, :1]], 1)) / sc)
        p = self.wm(z + self.wa((w / 10).flatten(1).to(z.dtype))[:, None])
        return w, F.l1_loss(w, y) + 0.2 * F.mse_loss(p.float(), nx.float())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--max-min", type=float, default=240)
    ap.add_argument("--no-pre", action="store_true")
    a = ap.parse_args()
    run, m = make_run(f"drv4_{a.model}", "P4_DRIVE", "S-train", a.max_min), a.model

    def go():
        s = seed()
        rng, dev = np.random.default_rng(s), torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp, z = dev.type == "cuda", np.load(DATA / "p4_drv.npz")
        sq, fr, N = z["seq"], z["frame"], len(z["seq"])
        J, PM, BX, OC = (torch.from_numpy(z[k]).to(dev) for k in ("img", "P", "b", "occ"))
        pose = torch.from_numpy(z["pose"]).to(dev)
        i = np.arange(N)
        lo, hi = i - 5 * (K - 1), i + 5 * T
        ok = (lo >= 0) & (hi < N)
        ok[ok] &= (sq[lo[ok]] == sq[hi[ok]]) & (fr[hi[ok]] - fr[lo[ok]] == 5 * (K - 1 + T))                              # no gap inside the window
        tr, va = i[ok & (sq < 16)], i[ok & (sq >= 16)][::3]
        if not len(tr) or not len(va):
            raise RuntimeError("no windows")
        bit = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=dev)

        def get(i):
            t = torch.from_numpy(i).to(dev)
            f = t[:, None] + 5 * torch.arange(1, T + 1, device=dev)
            p = pose[t[:, None] - 5 * torch.arange(K - 1, -1, -1, device=dev)]
            d = dict(im=J[t[:, None] - 5 * torch.arange(K - 1, -1, -1, device=dev)], P=PM[t], pose=p, fpose=pose[f])
            o = p[:, -1:].clone()
            d["pose"], d["fpose"] = (d["pose"] - o * torch.tensor([1, 1, 0], device=dev)).float(), (d["fpose"] - o * torch.tensor([1, 1, 0], device=dev)).float()
            r = rel(d["pose"][:, -1:], d["fpose"])                                                                 # future car poses in the present frame
            if m == "law":
                d["fim"] = J[f[:, 0]]
            if m in PLAN:
                y = r[..., :2]
            if m in MAP or m == "st_p3":
                b = torch.stack([move_boxes(BX[f[:, k]], r[:, k]) for k in range(T)], 1)
                d["seg"] = torch.stack([bev_target(b[:, k]) for k in range(T)], 1)
                d["seg0"] = bev_target(BX[t])
                g = (torch.arange(G, device=dev) + 0.5) * 0.8
                X, Y = torch.meshgrid(g, g - 25.6, indexing="ij")
                q = b.flatten(0, 1)
                dd = (X - q[..., 1, None, None]) ** 2 + (Y - q[..., 2, None, None]) ** 2 + 1e4 * (q[..., 0] != 0)[..., None, None]
                mn, k = dd.min(1)
                d["ctr"] = torch.exp(-mn / 4).view(-1, T, G, G)
                cx = torch.stack([q[..., 1].gather(1, k.flatten(1)).view_as(X.expand(len(q), -1, -1)) - X,
                                  q[..., 2].gather(1, k.flatten(1)).view_as(X.expand(len(q), -1, -1)) - Y], 1).clamp(-5, 5)
                d["off"] = cx.view(-1, T, 2, G, G)
                if m in MAP:
                    y = d["seg"]
                if m == "beverse":
                    b0 = BX[t]
                    e = torch.exp(-((X - b0[..., 1, None, None]) ** 2 + (Y - b0[..., 2, None, None]) ** 2) / 1.5)
                    d["det"] = torch.stack([(e * (b0[..., 0] == c)[..., None, None]).amax(1) for c in range(3)], 1)
            if m in ("vad", "genad"):
                b0 = BX[t]
                d["a_ok"], d["a_pos"] = b0[..., 0] >= 0, b0[..., 1:3]
                fu, okm = [], d["a_ok"].clone()
                for k in range(T):                                                                                # same track in the future frame
                    b1 = move_boxes(BX[f[:, k]], r[:, k])
                    eq = (b0[:, :, None, 8] == b1[:, None, :, 8]) & (b0[:, :, None, 0] >= 0) & (b1[:, None, :, 0] >= 0)
                    okm &= eq.any(2)
                    fu.append(b1[..., 1:3].gather(1, eq.float().argmax(2)[..., None].expand(-1, -1, 2)) - b0[..., 1:3])
                d["a_fut"], d["a_mot"] = torch.stack(fu, 2) * okm[..., None, None], okm
            if m in OCC:
                y = ((OC[f][..., None] & bit) > 0).float().view(len(i), T, G, G, 8).permute(0, 1, 4, 2, 3)
            return d, y

        def aug(d):
            d["im"] = (d["im"].float() * (0.8 + 0.4 * torch.rand(len(d["im"]), 1, 1, 1, 1, device=dev))).clamp(0, 255)
            return d
        # reference
        prior = 0.0
        with torch.no_grad():
            sub = tr[:: max(1, len(tr) // 1500)]
            for k in range(0, len(sub), 16):
                prior = prior + get(sub[k:k + 16])[1].sum(0) / len(sub)
        bank = None
        if m == "st_p3":
            Y = torch.cat([get(tr[k:k + 64])[1] for k in range(0, len(tr), 64)])
            g = torch.Generator(dev).manual_seed(777)
            bank = Y[torch.randperm(len(Y), device=dev, generator=g)[:512]].float()                               # sampled trajectories of the train sequences
        thr = torch.linspace(0, 1, 41, device=dev)[1:-1]

        def test(fn):
            I, U = torch.zeros(2, 39, T, device=dev), torch.zeros(2, 39, T, device=dev)
            with torch.no_grad():
                for h, w in [(h, w) for h, u in enumerate(np.array_split(va, 2)) for w in np.array_split(u, max(1, len(u) // 8))]:
                    d, y = get(w)
                    p = fn(d, y)
                    if m in PLAN:
                        I[h, 0] += (p - y).norm(dim=-1).sum(0)
                        U[h, 0] += len(w)
                        continue
                    for n, t in enumerate(thr):
                        k, q = (p > t).flatten(2), (y > 0).flatten(2)
                        I[h, n] += (k & q).sum((0, 2)).float()
                        U[h, n] += (k | q).sum((0, 2)).float()
            if m in PLAN:
                return I.sum(0)[0] / U.sum(0)[0]
            r = I / U.clamp_min(1)
            return r[1, r[0].mean(1).argmax()]
        ref = test(lambda d, y: prior.expand_as(y) if m in PLAN else (prior / prior.max().clamp_min(1e-6)).expand_as(y))
        torch.manual_seed(s)
        net = Net(m, bank, not a.no_pre).to(dev)
        enc = {id(p) for p in net.img.parameters()}
        opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in enc]}, {"params": [p for p in net.parameters() if id(p) in enc]}], 4e-4,
                                weight_decay=0.01)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, [4e-4, 1e-4], total_steps=a.steps + 1, pct_start=0.1)
        for step in range(a.steps):
            d, y = get(rng.choice(tr, a.bs))
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                _, loss = net(aug(d), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
            sch.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                break
        net.eval()

        def model(d, y, other=False):
            if other:
                d = dict(d, im=d["im"].roll(max(1, len(y) // 2), 0))
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                return net(d)[0].float()
        v, o = test(model), test(lambda d, y: model(d, y, True))
        ex = f"with the images of other frames {o.mean().item():.4f}"
        if m in PLAN:
            cv = test(lambda d, y: rel(d["pose"][:, 1], d["pose"][:, 2])[:, None, :2] * torch.arange(1, T + 1, device=dev)[None, :, None])
            ex += f"; continuing the last 0.5 s {cv.mean().item():.3f} m (uses the measured speed)"
        val, rf = v.mean().item(), ref.mean().item()
        conv = loss_decreased(run)
        good = conv and (val < rf if m in PLAN else val > rf)
        rn = "the mean trajectory" if m in PLAN else "the constant map"
        return finish(run, "pass" if good else "fail", f"converged, better than {rn}" if good else ("no loss decrease" if not conv else f"not better than {rn}"),
                      {"MAP": "val IoU of the vehicle area, 0.5-2 s ahead", "PLAN": "val way point error in m, 0.5-2 s ahead (lower is better)",
                       "OCC": "val IoU of occupied cells, 0.5-2 s ahead"}["MAP" if m in MAP else "PLAN" if m in PLAN else "OCC"], round(val, 4), round(rf, 4),
                      f"{NOTES[m]}; per step {[round(t, 3) for t in v.tolist()]}, reference {[round(t, 3) for t in ref.tolist()]}; {ex}; {len(tr)} train / {len(va)} val "
                      f"windows, {step + 1} steps, batch {a.bs}{gpu_note()}")
    guarded(run, NOTES[m], go)


if __name__ == "__main__":
    main()
