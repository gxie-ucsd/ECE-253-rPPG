import cv2
import numpy as np
from scipy.signal import butter, filtfilt

from rppg.common import (BLOCK, RESULTS, ROOT, SUBJECTS, WORK, block_gain, imresize_weights, load, read_csv, video,
                         write_csv)

CLIPS = [f"{s}_M0-{lv}" for lv in ("L1", "L2") for s in SUBJECTS]
METHODS = ["Unprocessed", "Global RGB", "Local RGB"]


def roi(clip):
    r = {x["clip"]: x for x in read_csv(ROOT / "face_rois" / f"face_rois_{SUBJECTS[clip[:3]]}.csv")}[clip]
    x, y, w, h = (int(r[k]) for k in ("x", "y", "width", "height"))
    return x - 1, x - 1 + w, y - 1, y - 1 + h


def extract(clip):
    x0, x1, y0, y1 = roi(clip)
    cap = cv2.VideoCapture(str(video(clip)))
    ok, f = cap.read()
    H, W = f.shape[:2]
    ny, nx = -(-H // BLOCK), -(-W // BLOCK)
    wy, wx = imresize_weights(H, ny)[y0:y1], imresize_weights(W, nx)[x0:x1]
    by, bx = np.nonzero(wy.sum(0) > 0)[0], np.nonzero(wx.sum(0) > 0)[0]
    wy, wx = wy[:, by], wx[:, bx]
    cnt = np.pad(np.ones((H, W)), ((0, ny * BLOCK - H), (0, nx * BLOCK - W))).reshape(ny, BLOCK, nx, BLOCK).sum((1, 3))
    pad = ((0, ny * BLOCK - H), (0, nx * BLOCK - W), (0, 0))
    mus, Ss, full, rm = [], [], [], []
    while ok:
        F = f[..., ::-1].astype(np.float64) / 255
        full.append(F.mean((0, 1)))
        mus.append((np.pad(F, pad).reshape(ny, BLOCK, nx, BLOCK, 3).sum((1, 3)) / cnt[..., None])[np.ix_(by, bx)])
        crop = F[y0:y1, x0:x1]
        Ss.append(np.stack([wy.T @ crop[..., c] @ wx for c in range(3)], -1) / (crop.shape[0] * crop.shape[1]))
        rm.append(crop.mean((0, 1)))
        ok, f = cap.read()
    z = {"mu": np.array(mus, np.float32), "S": np.array(Ss), "full": np.array(full), "roi": np.array(rm)}
    (WORK / "still_face").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(WORK / "still_face" / f"{clip}.npz", **z)
    print(clip, flush=True)


def green(x, hr, fs=30.0):
    b, a = butter(4, np.array([0.7, 3.0]) / (fs / 2), "bandpass")
    y = filtfilt(b, a, x - x.mean())
    n, step = int(round(20 * fs)), int(round(5 * fs))
    err = []
    for s in range(0, len(y) - n + 1, step):
        w = y[s:s + n] - y[s:s + n].mean()
        nfft = 2 ** int(np.ceil(np.log2(8 * n)))
        P = np.abs(np.fft.rfft(w, nfft)) ** 2
        f = np.fft.rfftfreq(nfft, 1 / fs)
        m = (f >= 0.7) & (f <= 3.0)
        err.append(f[m][np.argmax(P[m])] * 60 - hr[s:s + n].mean())
    e = np.abs(np.array(err))
    return float(e.mean()), float(100 * np.mean(e <= 5))


def main():
    rows = []
    for clip in CLIPS:
        if not (WORK / "still_face" / f"{clip}.npz").exists():
            extract(clip)
        c = load(clip)
        z = np.load(WORK / "still_face" / f"{clip}.npz")
        st, k = c["frames"], int(round(c["fps"] / c["flicker_hz"]))
        tr = {"Unprocessed": z["roi"][st, 1],
              "Global RGB": (z["roi"] * block_gain(z["full"], k))[st, 1],
              "Local RGB": (block_gain(z["mu"].astype(np.float64), k) * z["S"]).sum((1, 2))[st, 1]}
        for m, g in tr.items():
            mae, w5 = green(g, c["hr"])
            rows.append({"clip": clip, "level": clip[-2:], "method": m, "mae": round(mae, 2), "within5": round(w5, 1)})
    write_csv(RESULTS / "still_face_per_clip.csv", rows)
    out = []
    for lv, levels in (("L1", ("L1",)), ("L2", ("L2",)), ("All", ("L1", "L2"))):
        for m in METHODS:
            sel = [r for r in rows if r["method"] == m and r["level"] in levels]
            out.append({"group": lv, "method": m, "n_clips": len(sel),
                        "mae": round(float(np.mean([r["mae"] for r in sel])), 1),
                        "within5": round(float(np.mean([r["within5"] for r in sel])), 1)})
    write_csv(RESULTS / "still_face.csv", out)
    print("wrote", RESULTS)


if __name__ == "__main__":
    main()
