"""cambev4.py - camera-only bird's-eye-view and 3D occupancy models, first-pass check (S-train).

    python p4/cambev4.py --model lss      # lss bevformer monoscene voxformer
Data: data/p4_fus.npz (KITTI object, one front camera 128 x 416). Labels made here from the LiDAR scan and the 3D boxes; the scan is
never an input. lss, bevformer: vehicle area in the bird's-eye view, 0.8 m cells, 51.2 x 51.2 m, metric IoU. monoscene, voxformer:
occupancy of 0.8 x 0.8 x 0.5 m cells (single scan, not the accumulated SemanticKITTI labels), metric IoU of occupied cells inside the
camera view. Reference: the best constant map (cell frequency on the train scans with the best threshold). Pass: loss decreased and
IoU above the reference. Compact re-implementations of the main idea of each paper, not the authors' code.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fusion3d import C, Img, load, pick, uv
from p4common import finish, gpu_note, guarded, loss_decreased, make_run, seed

NOTES = {
    "lss": "Lift, Splat, Shoot (Philion & Fidler 2020): depth distribution per image cell lifts the features to 3D, sum pooling into "
           "the bird's-eye view. Workshop: one camera, depth from the bird's-eye-view loss only",
    "bevformer": "BEVFormer (Li et al. 2022): bird's-eye-view queries read image features at projected reference heights with learned "
                 "offsets (deformable attention). Workshop: one camera, one time step (no temporal attention)",
    "monoscene": "MonoScene (Cao & de Charette 2022): features of every image scale placed along the line of sight, 3D U-Net, "
                 "scene-class affinity loss. Workshop: occupied / free instead of 20 classes, no relation prior",
    "voxformer": "VoxFormer (Li et al. 2023): sparse queries at voxels proposed from predicted depth, cross-attention to the image, "
                 "mask tokens for the rest and voxel self-attention. Workshop: depth trained with projected LiDAR points",
}
G, Z = 64, 8                                                                            # 0.8 m cells; 8 x 0.5 m


def bev_target(b):
    """vehicle boxes -> [B 64 64]"""
    g = (torch.arange(G, device=b.device) + 0.5) * 0.8
    x, y = torch.meshgrid(g, g - 25.6, indexing="ij")
    d = torch.stack([x, y], -1)[None, None] - b[..., None, None, 1:3]
    c, s = b[..., 7].cos()[..., None, None], b[..., 7].sin()[..., None, None]
    u, v = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]
    k = (u.abs() < b[..., 4, None, None] / 2) & (v.abs() < b[..., 5, None, None] / 2) & (b[..., 0, None, None] == 0)
    return k.any(1).float()


def occ_target(p):
    q = torch.stack([p[..., 0] / 0.8, (p[..., 1] + 25.6) / 0.8, (p[..., 2] + 3) / 0.5], -1).floor().long()
    ok = ((q >= 0) & (q < torch.tensor([G, G, Z], device=p.device))).all(-1)
    k = (torch.arange(len(p), device=p.device)[:, None] * G * G * Z + q[..., 0] * G * Z + q[..., 1] * Z + q[..., 2])[ok]
    o = torch.zeros(len(p) * G * G * Z, device=p.device)
    o[k] = 1
    return o.view(-1, G, G, Z)


def centres(dev, z=None):
    g = (torch.arange(G, device=dev) + 0.5) * 0.8
    zs = torch.tensor(z, device=dev) if z else (torch.arange(Z, device=dev) + 0.5) * 0.5 - 3
    x, y, w = torch.meshgrid(g, g - 25.6, zs, indexing="ij")
    return torch.stack([x, y, w], -1).reshape(1, -1, 3)


def c2(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


def c3(i, o, s=1):
    return nn.Sequential(nn.Conv3d(i, o, 3, s, 1, bias=False), nn.BatchNorm3d(o), nn.ReLU(True))


class BEVNet(nn.Module):
    def __init__(self, i=C):
        super().__init__()
        self.a, self.b, self.c = nn.Sequential(c2(i, 96), c2(96, 96)), nn.Sequential(c2(96, 192, 2), c2(192, 192)), c2(288, 96)
        self.o = nn.Conv2d(96, 1, 1)

    def forward(self, x):
        x = self.a(x)
        return self.o(self.c(torch.cat([x, F.interpolate(self.b(x), scale_factor=2, mode="bilinear", align_corners=False)], 1)))[:, 0].float()


class Vox3(nn.Module):
    def __init__(self, i=C):
        super().__init__()
        self.a, self.b, self.c = c3(i, 48), nn.Sequential(c3(48, 96, 2), c3(96, 96)), nn.Sequential(c3(96, 128, 2), c3(128, 128))
        self.d, self.e, self.o = c3(224, 96), c3(144, 48), nn.Conv3d(48, 1, 1)

    def forward(self, x):
        x = self.a(x)
        y = self.b(x)
        up = lambda t, r: F.interpolate(t, size=r.shape[2:], mode="nearest")                                       # noqa: E731
        y = self.d(torch.cat([up(self.c(y), y), y], 1))
        return self.o(self.e(torch.cat([up(y, x), x], 1)))[:, 0].float()


class Net(nn.Module):
    def __init__(self, m, pre=True):
        super().__init__()
        self.m, self.img = m, Img(pre)
        if m == "lss":
            self.dep, self.bev = nn.Conv2d(C, 48, 1), BEVNet()
        elif m == "bevformer":
            self.q = nn.Parameter(torch.randn(1, G * G, C) * 0.02)
            self.off, self.w = nn.ModuleList([nn.Linear(C, 4 * 4 * 2) for _ in range(3)]), nn.ModuleList([nn.Linear(C, 16) for _ in range(3)])
            self.ff = nn.ModuleList([nn.Sequential(nn.LayerNorm(C), nn.Linear(C, 4 * C), nn.GELU(), nn.Linear(4 * C, C)) for _ in range(3)])
            self.n, self.sa = nn.ModuleList([nn.LayerNorm(C) for _ in range(3)]), nn.ModuleList([c2(C, C) for _ in range(3)])
            self.bev = BEVNet()
            for o in self.off:
                nn.init.zeros_(o.weight)
                nn.init.uniform_(o.bias, -0.03, 0.03)
        elif m == "monoscene":
            self.net = Vox3()
        else:
            self.dep, self.q = nn.Conv2d(C, 48, 1), nn.Parameter(torch.randn(1, C, G, G, Z) * 0.02)
            self.ca, self.mask, self.net = nn.Linear(C, C), nn.Parameter(torch.randn(C) * 0.02), Vox3()

    def rays(self, P, h, w):
        """metric points of the image cells at 48 depths 2 .. 49 m: [B 48 h w 3], velodyne frame"""
        v, u = torch.meshgrid((torch.arange(h, device=P.device) + 0.5) / h * 2 - 1, (torch.arange(w, device=P.device) + 0.5) / w * 2 - 1,
                              indexing="ij")
        d = torch.arange(48, device=P.device).float() + 2
        y = torch.stack([u, v, torch.ones_like(u)], -1)[None] * d[:, None, None, None]
        return ((y.view(1, -1, 3) - P[:, None, :, 3]) @ torch.inverse(P[:, :, :3].float()).transpose(1, 2)).view(len(P), 48, h, w, 3)

    def forward(self, im, P):
        f, z = self.img(im)
        B, x = len(im), {}
        if self.m in ("lss", "voxformer"):
            g = F.avg_pool2d(f, 2) if self.m == "lss" else f
            de = self.dep(g).float()
            x["depth"] = de
        if self.m == "lss":
            h, w = g.shape[-2:]
            q = self.rays(P, h, w)
            i, j = (q[..., 0] / 0.8).floor().long(), ((q[..., 1] + 25.6) / 0.8).floor().long()
            ok = (i >= 0) & (i < G) & (j >= 0) & (j < G) & (q[..., 2] > -4) & (q[..., 2] < 2)
            v = (de.softmax(1)[:, :, None] * g.float()[:, None]).permute(0, 1, 3, 4, 2)[ok]
            k = (torch.arange(B, device=P.device)[:, None, None, None] * G * G + i * G + j)[ok]
            o = torch.zeros(B * G * G, C, device=P.device).index_add_(0, k, v)
            return self.bev(o.view(B, G, G, C).permute(0, 3, 1, 2)), x
        if self.m == "bevformer":
            t, vis = uv(centres(P.device, [-1.8, -1.3, -0.8, 0.0]).expand(B, -1, -1), P)
            t, vis, q = t.view(B, G * G, 4, 1, 2), vis.view(B, G * G, 4, 1), self.q.expand(B, -1, -1)
            for n in range(3):
                q = q + self.sa[n](q.transpose(1, 2).reshape(B, C, G, G)).flatten(2).transpose(1, 2)
                h = self.n[n](q)
                r = (t + self.off[n](h).float().view(B, -1, 4, 4, 2)).view(B, -1, 2)
                s = pick(f if n else F.interpolate(z, size=f.shape[-2:]), r, vis.expand(-1, -1, -1, 4).reshape(B, -1)).view(B, G * G, 16, C)
                q = q + (self.w[n](h).softmax(-1)[..., None] * s).sum(2)
                q = q + self.ff[n](q)
            return self.bev(q.transpose(1, 2).reshape(B, C, G, G)), x
        c = centres(P.device).expand(B, -1, -1)
        t, vis = uv(c, P)
        if self.m == "monoscene":
            v = pick(f, t, vis) + pick(z, t, vis) + pick(F.avg_pool2d(z, 2), t, vis)
            return self.net(v.transpose(1, 2).reshape(B, C, G, G, Z)), x
        pr = de.softmax(1)                                                                             # voxformer: proposals from depth
        w = torch.cat([c, torch.ones_like(c[..., :1])], -1) @ P[:, 2:].transpose(1, 2)
        k = (w[..., 0] - 2).round().long()
        pd = pick(pr, t, vis)
        cd = pd.gather(2, k.clamp(0, 47)[..., None])[..., 0] * ((k >= 0) & (k < 48))
        sel = cd >= cd.topk(4096, dim=1).values[:, -1:]
        q = self.q.flatten(2).transpose(1, 2) + self.ca(pick(f, t, vis))
        q = torch.where(sel[..., None], q, self.mask.to(q.dtype).expand_as(q))
        return self.net(q.transpose(1, 2).reshape(B, C, G, G, Z)), x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-min", type=float, default=240)
    ap.add_argument("--no-pre", action="store_true")
    a = ap.parse_args()
    run, m = make_run(f"cam4_{a.model}", "P4_CAMBEV", "S-train", a.max_min), a.model

    def go():
        s = seed()
        rng, dev = np.random.default_rng(s), torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp, d, occ = dev.type == "cuda", load(dev), m not in ("lss", "bevformer")

        def tgt(sp, i):
            """target and valid cells (camera view)"""
            P = d[f"P_{sp}"][i]
            if not occ:
                y = bev_target(d[f"b_{sp}"][i])
                return y, uv(centres(dev, [-1.0]).expand(len(P), -1, -1), P)[1].view(-1, G, G)
            y = occ_target(d[f"x_{sp}"][i].float() / 100)
            return y, uv(centres(dev).expand(len(P), -1, -1), P)[1].view(-1, G, G, Z)
        T, V = d["x_train"], d["x_val"]
        fr = torch.zeros((G, G, Z) if occ else (G, G), device=dev)
        for i in range(0, len(T), 32):
            y, v = tgt("train", slice(i, i + 32))
            fr += (y * v).sum(0) / len(T)
        thr = torch.linspace(0, 1, 41, device=dev)[1:-1]

        def iou(fn):
            """best IoU over the threshold, chosen on the first half of the val list, reported on the second half"""
            I, U = torch.zeros(2, 39, device=dev), torch.zeros(2, 39, device=dev)
            with torch.no_grad():
                for i in range(0, len(V), 16):
                    ix = torch.arange(i, min(i + 16, len(V)), device=dev)
                    y, v = tgt("val", ix)
                    q = fn(ix)
                    h = (ix >= len(V) // 2).long()
                    for n, t in enumerate(thr):
                        k = (q > t) & v
                        yy = (y > 0) & v
                        I[:, n].index_add_(0, h, (k & yy).flatten(1).sum(1).float())
                        U[:, n].index_add_(0, h, (k | yy).flatten(1).sum(1).float())
            r = I / U.clamp_min(1)
            return r[1, r[0].argmax()].item()
        ref = iou(lambda ix: (fr / fr.max().clamp_min(1e-6)).expand(len(ix), *fr.shape))
        torch.manual_seed(s)
        net = Net(m, not a.no_pre).to(dev)
        opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=0.01)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=a.steps + 1, pct_start=0.1)
        pw = torch.tensor(4.0, device=dev)
        for step in range(a.steps):
            i = torch.from_numpy(rng.integers(len(T), size=a.bs)).to(dev)
            y, v = tgt("train", i)
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                im = d["img_train"][i].float()
                im = (im * (0.8 + 0.4 * torch.rand(len(im), 1, 1, 1, device=dev))).clamp(0, 255)
                o, x = net(im, d["P_train"][i])
                o, y_ = o[v], y[v]
                pr = torch.sigmoid(o)
                loss = F.binary_cross_entropy_with_logits(o, y_, pos_weight=pw) + 1 - 2 * ((pr * y_).sum() + 1) / (pr.sum() + y_.sum() + 1)
                if m == "monoscene":                                                          # scene-class affinity: precision, recall, specificity
                    e = 1e-3
                    P_, R_, S_ = (pr * y_).sum() / (pr.sum() + e), (pr * y_).sum() / (y_.sum() + e), ((1 - pr) * (1 - y_)).sum() / ((1 - y_).sum() + e)
                    loss = loss - 0.3 * (P_.clamp_min(e).log() + R_.clamp_min(e).log() + S_.clamp_min(e).log())
                if m == "voxformer":                                                          # depth from the projected scan (training only)
                    p = d["x_train"][i][:, :4096].float() / 100
                    t, vis = uv(p, d["P_train"][i])
                    z = (torch.cat([p, torch.ones_like(p[..., :1])], -1) @ d["P_train"][i][:, 2:].transpose(1, 2))[..., 0]
                    k = vis & (z > 2) & (z < 49)
                    loss = loss + 0.2 * F.cross_entropy(pick(x["depth"], t, vis)[k], (z[k] - 2).round().long().clamp(0, 47))
                for h in x.get("aux", []):                                                       # camocc4.py: coarser scales
                    k = G // h.shape[1]
                    t = F.max_pool3d(y[:, None], k)[:, 0]
                    n = F.max_pool3d(v[:, None].float(), k)[:, 0] > 0
                    loss = loss + 0.25 * F.binary_cross_entropy_with_logits(h[n], t[n])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 10)
            opt.step()
            sch.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                break
        net.eval()

        def pred(ix):
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                return torch.sigmoid(net(d["img_val"][ix], d["P_val"][ix])[0])
        val = iou(pred)
        swap = iou(lambda ix: pred((ix + len(V) // 2) % len(V)))
        conv = loss_decreased(run)
        ok = conv and val > ref
        return finish(run, "pass" if ok else "fail", "converged, above the constant map" if ok else
                      ("no loss decrease" if not conv else "not above the constant map"),
                      "val IoU, " + ("occupied cells (0.8 x 0.8 x 0.5 m)" if occ else "vehicle area (0.8 m cells)"), round(val, 4), round(ref, 4),
                      f"{NOTES[m]}; with the image of another frame {swap:.4f}; {step + 1} steps, batch {a.bs}{gpu_note()}")
    guarded(run, NOTES[m], go)


if __name__ == "__main__":
    main()
