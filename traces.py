import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from rppg.common import (BLOCK, CLIPS, WORK, crop_slices, face_box, imresize_weights, light_of, load, motion_of,
                         read_csv, read_frame, skin_mask, video)


def sources(clip):
    out = ["none"]
    if motion_of(clip) != "M0":
        out.append("ecc")
        if light_of(clip) == "L0":
            out.append("sift")
    return out


def warps(clip, src):
    rows = read_csv(WORK / "registration" / src / f"{clip}.csv")
    return np.array([[float(r[f"m{a}{b}"]) for a in range(2) for b in range(3)] for r in rows]).reshape(-1, 2, 3)


def block_setup(mask, crop_box, shape):
    H, W = shape[:2]
    ny, nx = -(-H // BLOCK), -(-W // BLOCK)
    M = np.zeros((H, W))
    M[crop_slices(crop_box, shape)] = mask
    ys, xs = np.nonzero(M.any(1))[0], np.nonzero(M.any(0))[0]
    y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
    wy, wx = imresize_weights(H, ny)[y0:y1], imresize_weights(W, nx)[x0:x1]
    by, bx = np.nonzero(wy.sum(0) > 0)[0], np.nonzero(wx.sum(0) > 0)[0]
    wy, wx = wy[:, by], wx[:, bx]
    Y0, Y1, X0, X1 = by[0] * BLOCK, min(H, (by[-1] + 1) * BLOCK), bx[0] * BLOCK, min(W, (bx[-1] + 1) * BLOCK)
    pad = ((0, len(by) * BLOCK - (Y1 - Y0)), (0, len(bx) * BLOCK - (X1 - X0)))
    cnt = np.pad(np.ones((Y1 - Y0, X1 - X0)), pad).reshape(len(by), BLOCK, len(bx), BLOCK).sum((1, 3))
    return {"win": (y0, y1, x0, x1), "blk": (Y0, Y1, X0, X1), "pad": pad, "shape": (len(by), len(bx)),
            "wy": wy, "wx": wx, "m": M[y0:y1, x0:x1], "n": float(M.sum()), "cnt": cnt}


def block_stats(f, b):
    F = f[..., 1].astype(np.float64) / 255
    Y0, Y1, X0, X1 = b["blk"]
    ny, nx = b["shape"]
    mu = np.pad(F[Y0:Y1, X0:X1], b["pad"]).reshape(ny, BLOCK, nx, BLOCK).sum((1, 3)) / b["cnt"]
    y0, y1, x0, x1 = b["win"]
    return mu, b["wy"].T @ (F[y0:y1, x0:x1] * b["m"]) @ b["wx"] / b["n"]


def extract(clip):
    c, box = load(clip), face_box(clip)
    ref = read_frame(video(clip), box["frame"])
    mask = skin_mask(ref, box["haar_box"], box["crop_box"])
    m8 = mask.astype(np.uint8)
    sl = crop_slices(box["crop_box"], ref.shape)
    srcs = sources(clip)
    W = {s: warps(clip, s) for s in srcs if s != "none"}
    lrgb = [s for s in srcs if s in ("none", "ecc")] if light_of(clip) != "L0" else []
    b = block_setup(mask, box["crop_box"], ref.shape) if lrgb else None
    want = set(c["frames"].tolist())
    g = {s: [] for s in srcs}
    mu = {s: [] for s in lrgb}
    S = {s: [] for s in lrgb}
    cap = cv2.VideoCapture(str(video(clip)))
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        for s in srcs:
            if n not in want and s not in lrgb:
                continue
            fs = f if s == "none" else cv2.warpAffine(f, W[s][n], (w, h), flags=cv2.INTER_LINEAR,
                                                      borderMode=cv2.BORDER_REPLICATE)
            if n in want:
                g[s].append(round(float(cv2.mean(np.ascontiguousarray(fs[sl]), mask=m8)[1]), 4))
            if s in lrgb:
                a, z = block_stats(fs, b)
                mu[s].append(a)
                S[s].append(z)
        n += 1
    out = {f"g_{s}": np.array(v) for s, v in g.items()}
    out.update({f"mu_{s}": np.array(v, np.float32) for s, v in mu.items()})
    out.update({f"S_{s}": np.array(v) for s, v in S.items()})
    (WORK / "traces").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(WORK / "traces" / f"{clip}.npz", **out)
    print(clip, ", ".join(srcs), flush=True)


def main():
    todo = [c for c in CLIPS if not (WORK / "traces" / f"{c}.npz").exists()]
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(extract, todo))


if __name__ == "__main__":
    main()
