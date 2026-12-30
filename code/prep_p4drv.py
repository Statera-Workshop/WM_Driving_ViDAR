"""prep_p4drv.py - KITTI tracking as driving sequences -> data/p4_drv.npz (camera forecasting and planning jobs). CPU.

    python p4/prep_p4drv.py
Every frame (10 Hz) of the 21 training sequences: left colour image 128 x 416 (the KITTI-MOTS copy of the frames), projection matrix velodyne -> image as in
prep_p4fus.py, labelled 3D boxes in the velodyne frame (class 0 vehicle, 1 pedestrian, 2 cyclist, -1 padding; x y z l w h yaw track), cells occupied by the
scan (64 x 64 x 8, bit-packed), and the pose x y yaw of the car integrated from the OXTS speed and yaw rate. Sequences 0-15 train, 16-20 val.
"""
import os
import sys
from pathlib import Path

import numpy as np

from p4common import DATA, DS, make_run

H, W = 128, 416
IMG = Path(os.environ.get("P4_KMIMG", "<data_root>/OD_MOT/home/Physical_AI/datasets/KITTI_MOTS/training/image_02"))
CLS = {"Car": 0, "Van": 0, "Truck": 0, "Pedestrian": 1, "Person": 1, "Cyclist": 2}


def calib(path):
    """P2 (3 x 4) and velodyne -> rectified camera (4 x 4); the tracking files have keys with and without a colon"""
    d = {}
    for ln in path.read_text().splitlines():
        q = ln.replace(":", " ").split()
        if q:
            d[q[0]] = np.array([float(v) for v in q[1:]])
    R, T = np.eye(4), np.eye(4)
    R[:3, :3] = d.get("R_rect", d.get("R0_rect")).reshape(3, 3)
    T[:3] = d.get("Tr_velo_cam", d.get("Tr_velo_to_cam")).reshape(3, 4)
    return d["P2"].reshape(3, 4), R @ T


def main():
    from PIL import Image
    run = make_run("prep_p4drv", "PREP", "prep", 240)
    root = DS / "KITTI_tracking" / "training"
    seqs = sorted(p.name for p in (root / "velodyne").iterdir() if p.is_dir())
    I, P, B, O, X, S, F = [], [], [], [], [], [], []
    hit = [0, 0]
    for s in seqs:
        if not (IMG / s).is_dir():
            sys.exit(f"STOP: no image folder for sequence {s}")
        p2, T = calib(root / "calib" / f"{s}.txt")
        inv, lab = np.linalg.inv(T), {}
        for ln in (root / "label_02" / f"{s}.txt").read_text().splitlines():
            q = ln.split()
            if q[2] in CLS:
                lab.setdefault(int(q[0]), []).append(q)
        ox = np.loadtxt(root / "oxts" / f"{s}.txt", ndmin=2)
        yaw = np.r_[0, np.cumsum(ox[:-1, 22] * 0.1)]
        mid = yaw + ox[:, 22] * 0.05
        x, y = (np.r_[0, np.cumsum((ox[:, 8] * 0.1 * f(mid))[:-1])] for f in (np.cos, np.sin))
        for f in sorted((IMG / s).glob("*.png")):
            t = int(f.stem)
            v = root / "velodyne" / s / f"{f.stem}.bin"
            if not v.exists() or t >= len(ox):                                                                 # a few scans are missing in KITTI
                continue
            im = Image.open(f).convert("RGB")
            w0, h0 = im.size
            n = np.array([[2 / w0, 0, -1], [0, 2 / h0, -1], [0, 0, 1.0]])
            p = np.fromfile(v, np.float32).reshape(-1, 4)[:, :3]
            k = np.floor((p - [0, -25.6, -3]) / [0.8, 0.8, 0.5]).astype(int)
            k = k[((k >= 0) & (k < [64, 64, 8])).all(1)]
            o = np.zeros((64, 64, 8), bool)
            o[tuple(k.T)] = True
            b, m = np.full((40, 9), -1, np.float32), 0
            for q in lab.get(t, []):
                h, w, l_, cx, cy, cz, ry = (float(u) for u in q[10:17])
                c = (inv @ np.array([cx, cy - h / 2, cz, 1]))[:3]
                if m == 40 or not (0 < c[0] < 51.2 and abs(c[1]) < 25.6):
                    continue
                b[m] = [CLS[q[2]], *c, l_, w, h, -ry - np.pi / 2, int(q[1])]
                m += 1
                u = n @ p2 @ T @ np.r_[c, 1]
                u = (u[:2] / u[2] + 1) / 2 * [w0, h0]
                e = [float(z) for z in q[6:10]]
                hit[0] += e[0] - 15 < u[0] < e[2] + 15 and e[1] - 15 < u[1] < e[3] + 15
                hit[1] += 1
            I.append(np.asarray(im.resize((W, H), Image.BILINEAR)).transpose(2, 0, 1))
            P.append((n @ p2 @ T).astype(np.float32))
            B.append(b)
            O.append(np.packbits(o))
            X.append([x[t], y[t], yaw[t]])
            S.append(int(s))
            F.append(t)
    r = hit[0] / max(1, hit[1])
    if r < 0.85:
        sys.exit(f"STOP: only {r:.2f} of the box centres project into their 2D box")
    np.savez(DATA / "p4_drv.npz", img=np.stack(I), P=np.stack(P), b=np.stack(B), occ=np.stack(O), pose=np.array(X, np.float64), seq=np.array(S), frame=np.array(F))
    run.finish("pass", "written", "frames", len(S), notes=f"{len(seqs)} sequences, {hit[1]} boxes; centre in 2D box {r:.3f}")
    print("PREP_P4DRV: OK", len(S), "frames, centre in 2D box", round(r, 3))


if __name__ == "__main__":
    main()
