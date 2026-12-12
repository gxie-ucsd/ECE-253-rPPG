import numpy as np

from rppg.common import (CLIPS, LOCK_BPM, LOW_HZ, HIGH_HZ, MIN_FLICKER, MIN_MOTION_PX, RESULTS, SLIDE_STEP, WIN,
                         WORK, bandpass, block_gain, detrend, fft_hr, light_of, load, motion_of, periodogram,
                         read_csv, window_errors, write_csv)

LABELS = {"original": "Unprocessed", "sift": "SIFT", "sift+lightreg_pos": "SIFT + MR (position only)",
          "sift+lightreg": "SIFT + MR", "ecc": "ECC", "ecc+lightreg_pos": "ECC + MR (position only)",
          "ecc+lightreg": "ECC + MR", "original+localrgb": "LRGB", "ecc+localrgb": "ECC + LRGB",
          "ecc+localrgb+lightreg": "ECC + LRGB + MR"}
OUTCOMES = ("ok", "motion", "flicker", "other")


def runs(clip):
    if motion_of(clip) == "M0":
        return ["original"] if light_of(clip) == "L0" else ["original", "original+localrgb"]
    if light_of(clip) == "L0":
        return ["original", "sift", "sift+lightreg_pos", "sift+lightreg", "ecc", "ecc+lightreg_pos", "ecc+lightreg"]
    return ["original", "ecc", "ecc+lightreg", "original+localrgb", "ecc+localrgb", "ecc+localrgb+lightreg"]


def registration(clip, src, frames):
    path = WORK / "registration" / src / f"{clip}.csv"
    if not path.exists():
        return None
    rows = read_csv(path)
    return np.array([[float(rows[f][c]) for c in ("dx", "dy", "rot_deg", "scale")] for f in frames])


def lightreg(g, X, velocity):
    if velocity:
        X = np.column_stack([X, np.gradient(X, axis=0)])
    Xc = X - X.mean(0)
    Xf = np.column_stack([bandpass(detrend(Xc[:, j])) for j in range(Xc.shape[1])])
    beta = np.linalg.lstsq(Xf, bandpass(detrend(g)), rcond=None)[0]
    return g - Xc @ beta


def local_rgb(z, src, c):
    mu = z[f"mu_{src}"].astype(np.float64)
    k = max(3, round(c["fps"] / c["flicker_hz"]))
    return 255 * (block_gain(mu, int(k)) * z[f"S_{src}"]).sum((1, 2))[c["frames"]]


def trace(run, z, c, regs):
    src = run.split("+")[0]
    src = "none" if src == "original" else src
    g = local_rgb(z, src, c) if "localrgb" in run else z[f"g_{src}"]
    if run.endswith("lightreg"):
        g = lightreg(g, regs[src], True)
    elif run.endswith("lightreg_pos"):
        g = lightreg(g, regs[src], False)
    return g


def band_peak(x):
    xb = bandpass(detrend(x))
    return fft_hr(xb), float(np.sqrt(np.mean(xb ** 2)))


def motion_peak(m):
    xs = [bandpass(detrend(m[:, j])) for j in (0, 1)]
    f, p = periodogram(xs[0])
    p = p + periodogram(xs[1])[1]
    b = (f >= LOW_HZ) & (f <= HIGH_HZ)
    return float(f[b][np.argmax(p[b])] * 60), float(np.sqrt(np.mean(xs[0] ** 2 + xs[1] ** 2)))


def context(c, motion_ref, s):
    mb = np.nan
    if motion_ref is not None:
        mb, px = motion_peak(motion_ref[s:s + WIN])
        mb = mb if px >= MIN_MOTION_PX else np.nan
    tv = c["tv"][s:s + WIN]
    fb, amp = band_peak(tv) if np.ptp(tv) > 0 else (np.nan, 0.0)
    return mb, fb if amp >= MIN_FLICKER else np.nan


def classify(pred, truth, mb, fb):
    if abs(pred - truth) <= 5:
        return "ok"
    near = lambda f: not np.isnan(f) and min(abs(pred - f), abs(pred - 2 * f)) <= LOCK_BPM
    return "motion" if near(mb) else "flicker" if near(fb) else "other"


def outcomes(g, c, ctx):
    out = []
    for s, (mb, fb) in ctx.items():
        f, p = periodogram(bandpass(detrend(g[s:s + WIN])))
        b = (f >= LOW_HZ) & (f <= HIGH_HZ)
        out.append(classify(float(f[b][np.argmax(p[b])] * 60), float(c["hr"][s:s + WIN].mean()), mb, fb))
    return out


def score_clip(clip):
    c = load(clip)
    z = np.load(WORK / "traces" / f"{clip}.npz")
    regs = {s: registration(clip, s, c["frames"]) for s in ("ecc", "sift")}
    n = len(c["frames"])
    ctx = {s: context(c, regs["ecc"], s) for s in range(0, n - WIN + 1, SLIDE_STEP)}
    rows = []
    for run in runs(clip):
        g = trace(run, z, c, regs)
        e = window_errors(g, c["hr"])
        o = outcomes(g, c, ctx)
        rows.append({"clip": clip, "run": run, "method": LABELS[run], "n_windows": len(e),
                     "mae": round(float(np.abs(e).mean()), 2), "rmse": round(float(np.sqrt((e ** 2).mean())), 2),
                     **{f"pct_{k}": round(100 * o.count(k) / len(o), 1) for k in OUTCOMES}})
    return rows


def table(rows, groups, methods):
    out = []
    for gname, clips in groups:
        for run in methods:
            sel = [r for r in rows if r["clip"] in clips and r["run"] == run]
            if sel:
                out.append({"group": gname, "method": LABELS[run], "run": run, "n_clips": len(sel),
                            **{k: round(float(np.mean([float(r[k]) for r in sel])), 1)
                               for k in ("mae", "rmse", *(f"pct_{o}" for o in OUTCOMES))}})
    return out


def pick(motions, lights):
    return [c for c in CLIPS if motion_of(c) in motions and light_of(c) in lights]


def main():
    rows = [r for clip in CLIPS for r in score_clip(clip)]
    write_csv(RESULTS / "per_clip.csv", rows)
    by_motion = lambda lights: [(m, pick((m,), lights)) for m in ("M1", "M2", "M3")]
    write_csv(RESULTS / "motion_only.csv", table(
        rows, by_motion(("L0",)) + [("All", pick(("M1", "M2", "M3"), ("L0",)))], runs("S01_M1-L0")))
    write_csv(RESULTS / "motion_illum.csv", table(
        rows, by_motion(("L1", "L2")) + [(lv, pick(("M1", "M2", "M3"), (lv,))) for lv in ("L1", "L2")]
        + [("All", pick(("M1", "M2", "M3"), ("L1", "L2")))], runs("S01_M1-L1")))
    write_csv(RESULTS / "still_skin.csv", table(
        rows, [(lv, pick(("M0",), (lv,))) for lv in ("L0", "L1", "L2")] + [("L1+L2", pick(("M0",), ("L1", "L2")))],
        runs("S01_M0-L1")))
    print("wrote", RESULTS)


if __name__ == "__main__":
    main()
