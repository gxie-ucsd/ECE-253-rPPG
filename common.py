import csv
import json
from pathlib import Path

import cv2
import numpy as np
import scipy.signal
from scipy.sparse import diags, identity
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WORK = ROOT / "work"
RESULTS = ROOT / "results"
SUBJECTS = {"S01": "Gerry", "S02": "Oscar", "S03": "Camille"}
CLIPS = [f"{s}_{m}-{l}" for s in SUBJECTS for m in ("M0", "M1", "M2", "M3") for l in ("L0", "L1", "L2")]

FS = 30.0
LOW_HZ, HIGH_HZ = 0.6, 3.3
WIN = 300
SLIDE_STEP = 30
LAMBDA = 100
LOCK_BPM, MIN_MOTION_PX, MIN_FLICKER = 5.0, 0.5, 0.01
BLOCK, GAIN_LIMITS, FLOOR = 8, (0.25, 4.0), 3 / 255
MASK = {"seed_rows": (0.60, 0.75), "seed_cols": (0.30, 0.70), "k": 2.5, "min_sigma": 3.0, "y_rel": 0.5,
        "ellipse_scale": (0.45, 0.50), "open_px": 5, "erode_frac": 0.03, "min_region_frac": 0.10,
        "glasses_band": (0.25, 0.58)}


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def motion_of(clip):
    return clip[4:6]


def light_of(clip):
    return clip[7:9]


def video(clip):
    return DATA / f"rppg_dataset_v3_{SUBJECTS[clip[:3]]}" / "clips" / f"{clip}.mp4"


def load(clip):
    rows = read_csv(video(clip).with_suffix(".csv"))
    frames = np.array([i for i, r in enumerate(rows) if r["segment"] == "stim"])
    col = lambda c: np.array([float(rows[i][c]) for i in frames])
    meta = {r["clip"]: r for r in read_csv(video(clip).parents[1] / "clips.csv")}[clip]
    return {"frames": frames, "hr": col("hr_bpm"), "tv": (col("tv_left") + col("tv_right")) / 2,
            "fps": float(meta["fps"] or FS), "flicker_hz": float(meta["flicker_hz"] or "nan")}


def face_box(clip):
    return json.loads((WORK / "face_boxes.json").read_text())[clip]


def read_frame(path, index):
    cap = cv2.VideoCapture(str(path))
    for _ in range(index + 1):
        ok, frame = cap.read()
    return frame


def next_pow2(n):
    return 1 if n == 0 else 2 ** (n - 1).bit_length()


def detrend(x, lam=LAMBDA):
    n = len(x)
    D = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    return x - spsolve((identity(n) + lam ** 2 * (D.T @ D)).tocsc(), x)


def bandpass(x, fs=FS):
    b, a = scipy.signal.butter(1, [LOW_HZ / fs * 2, HIGH_HZ / fs * 2], btype="bandpass")
    return scipy.signal.filtfilt(b, a, np.double(x))


def periodogram(x, fs=FS):
    return scipy.signal.periodogram(x, fs=fs, nfft=next_pow2(len(x)), detrend=False)


def fft_hr(x, fs=FS):
    f, p = periodogram(x, fs)
    m = (f >= LOW_HZ) & (f <= HIGH_HZ)
    return float(f[m][np.argmax(p[m])] * 60)


def window_errors(trace, hr):
    out = []
    for i in range(0, len(trace), WIN):
        w = trace[i:i + WIN]
        if len(w) < 9:
            continue
        out.append(round(fft_hr(bandpass(detrend(w))) - float(np.mean(hr[i:i + WIN])), 2))
    return np.array(out)


def crop_slices(box, shape):
    x, y, w, h = box
    return slice(max(y, 0), min(y + h, shape[0])), slice(max(x, 0), min(x + w, shape[1]))


def skin_mask(frame, haar_box, crop_box, p=MASK):
    hx, hy, hw, hh = haar_box
    seed = frame[hy + int(p["seed_rows"][0] * hh):hy + int(p["seed_rows"][1] * hh),
                 hx + int(p["seed_cols"][0] * hw):hx + int(p["seed_cols"][1] * hw)]
    s = cv2.cvtColor(seed, cv2.COLOR_BGR2YCrCb).reshape(-1, 3).astype(np.float64)
    med = np.median(s, axis=0)
    sd = np.maximum(1.4826 * np.median(np.abs(s - med), axis=0), p["min_sigma"])
    cr = (float(med[1] - p["k"] * sd[1]), float(med[1] + p["k"] * sd[1]))
    cb = (float(med[2] - p["k"] * sd[2]), float(med[2] + p["k"] * sd[2]))
    y_min = float(p["y_rel"] * med[0])
    sl = crop_slices(crop_box, frame.shape)
    ycc = cv2.cvtColor(frame[sl], cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    m = ((Cr >= cr[0]) & (Cr <= cr[1]) & (Cb >= cb[0]) & (Cb <= cb[1]) & (Y >= y_min)).astype(np.uint8)
    oval = np.zeros_like(m)
    cx, cy = hx + hw / 2 - sl[1].start, hy + hh / 2 - sl[0].start
    cv2.ellipse(oval, (int(cx), int(cy)), (int(p["ellipse_scale"][0] * hw), int(p["ellipse_scale"][1] * hh)),
                0, 0, 360, 1, -1)
    m &= oval
    b0, b1 = p["glasses_band"]
    m[max(int(hy + b0 * hh) - sl[0].start, 0):max(int(hy + b1 * hh) - sl[0].start, 0), :] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["open_px"],) * 2))
    e = max(1, int(round(p["erode_frac"] * hw)))
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        area = stats[1:, cv2.CC_STAT_AREA]
        m = np.isin(lab, 1 + np.flatnonzero(area >= p["min_region_frac"] * area.max())).astype(np.uint8)
    return m.astype(bool)


def imresize_weights(n_out, n_in):
    scale = n_out / n_in
    u = np.arange(1, n_out + 1) / scale + 0.5 * (1 - 1 / scale)
    left = np.floor(u).astype(int)
    frac = u - left
    w = np.zeros((n_out, n_in))
    for i0, wt in ((left, 1 - frac), (left + 1, frac)):
        np.add.at(w, (np.arange(n_out), np.clip(i0, 1, n_in) - 1), wt)
    return w


def movmean_shrink(x, k):
    nb, na = (k // 2, k // 2 - 1) if k % 2 == 0 else ((k - 1) // 2, (k - 1) // 2)
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, 0, dtype=np.float64)])
    i = np.arange(len(x))
    lo, hi = np.clip(i - nb, 0, len(x)), np.clip(i + na + 1, 0, len(x))
    return (c[hi] - c[lo]) / (hi - lo).reshape((-1,) + (1,) * (x.ndim - 1))


def block_gain(x, k):
    return np.clip(np.maximum(movmean_shrink(x, k), FLOOR) / np.maximum(x, FLOOR), *GAIN_LIMITS)
