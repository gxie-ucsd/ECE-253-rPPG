import math
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from rppg.common import CLIPS, WORK, face_box, light_of, motion_of, video, write_csv

KF = {"q_trans": 32.0, "r_trans": 3.0, "q_lin": 0.01, "r_lin": 0.01}
POS_MASK = np.array([True, True, False, False, False, False])
ACCEPTED = ("measured", "destretched")
MIN_ALIGN = 0.6
MAX_EXTRAPOLATE = 3
LONG_GAP = 15
TEMPLATE_MIN_SCORE = 0.5
TEMPLATE_SD = 0.02
PYRAMID = (0.25, 0.5, 1.0)
MAX_STRETCH = 1.5
JUMP_ROT = (8.0, 2.0)
JUMP_LOG_SCALE = (0.1, 0.02)
ECC_ROI_SCALE = 0.7
F = np.array([[1.0, 1.0], [0.0, 1.0]])
Q_UNIT = np.array([[0.25, 0.5], [0.5, 1.0]])


def as3(m):
    return np.vstack([m, [0, 0, 1]])


def invert(m):
    return np.linalg.inv(as3(m))[:2]


def pose_to_warp(p, center):
    A = np.array([[p[2], p[3]], [p[4], p[5]]])
    return np.hstack([A, (p[:2] - A @ np.asarray(center, float))[:, None]])


def warp_to_pose(m, center):
    A = m[:, :2]
    u = A @ np.asarray(center, float) + m[:, 2]
    return np.array([u[0], u[1], A[0, 0], A[0, 1], A[1, 0], A[1, 1]])


def describe(cur_to_ref, center):
    m = invert(cur_to_ref)
    a, b, c, d = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
    moved = m[:, :2] @ np.asarray(center, float) + m[:, 2] - center
    return {"dx": float(moved[0]), "dy": float(moved[1]), "rot_deg": math.degrees(math.atan2(c, a)),
            "scale": math.sqrt(abs(a * d - b * c))}


def rot_scale(A):
    return math.degrees(math.atan2(A[1, 0], A[0, 0])), math.sqrt(abs(np.linalg.det(A)))


def stretch(A):
    sv = np.linalg.svd(A, compute_uv=False)
    return sv[0] / max(sv[1], 1e-9)


def destretch(ref_to_cur, center):
    A = ref_to_cur[:, :2]
    U, _, Vt = np.linalg.svd(A)
    As = (U @ Vt) * math.sqrt(abs(np.linalg.det(A)))
    return np.hstack([As, (ref_to_cur[:, 2] + (A - As) @ np.asarray(center, float))[:, None]])


def plausible(ref_to_cur):
    if not np.all(np.isfinite(ref_to_cur)):
        return False
    rot, scale = rot_scale(ref_to_cur[:, :2])
    return 0.5 < scale < 2.0 and abs(rot) < 45


class Sift:
    def __init__(self, ref, roi, ratio=0.8, ransac_px=5.0, margin=80, min_inliers=10):
        self.sift = cv2.SIFT_create()
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.roi, self.ratio, self.ransac_px, self.margin, self.min_inliers = roi, ratio, ransac_px, margin, min_inliers
        mask = np.zeros_like(ref)
        x, y, w, h = roi
        mask[y:y + h, x:x + w] = 255
        self.kp_ref, self.des_ref = self.sift.detectAndCompute(ref, mask)
        self.pts_ref = np.float32([k.pt for k in self.kp_ref])

    def measure(self, gray, init, sd_px):
        x, y, w, h = self.roi
        corners = np.float32([[x, y], [x + w, y], [x, y + h], [x + w, y + h]])
        c = corners @ init[:, :2].T + init[:, 2]
        m = self.margin + 3 * sd_px
        x0, y0 = np.floor(c.min(0) - m).astype(int)
        x1, y1 = np.ceil(c.max(0) + m).astype(int)
        mask = np.zeros(gray.shape, np.uint8)
        mask[max(y0, 0):min(y1, gray.shape[0]), max(x0, 0):min(x1, gray.shape[1])] = 255
        kp, des = self.sift.detectAndCompute(gray, mask)
        if des is None or len(kp) < self.min_inliers:
            return None, "too_few_keypoints"
        good = [a for a, b in (p for p in self.matcher.knnMatch(des, self.des_ref, k=2) if len(p) == 2)
                if a.distance < self.ratio * b.distance]
        if len(good) < self.min_inliers:
            return None, "too_few_matches"
        src = np.float32([kp[a.queryIdx].pt for a in good])
        dst = np.float32([self.pts_ref[a.trainIdx] for a in good])
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_px,
                                             maxIters=2000, confidence=0.995)
        if M is None or inl is None:
            return None, "fit_failed"
        if int(inl.sum()) < self.min_inliers or abs(np.linalg.det(M[:, :2])) < 1e-3:
            return None, "too_few_inliers"
        return invert(M.astype(np.float64)), ""


class Ecc:
    def __init__(self, ref, roi, iters=100, eps=1e-6, blur=5):
        x, y, w, h = roi
        g = ECC_ROI_SCALE
        x, y, w, h = (int(round(v)) for v in (x + w / 2 - g * w / 2, y + h / 2 - g * h / 2, g * w, g * h))
        t = ref[y:y + h, x:x + w].astype(np.float32)
        self.templates = {sc: cv2.resize(t, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) for sc in PYRAMID}
        self.off = np.array([x, y], float)
        self.crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, iters, eps)
        self.blur = blur

    def measure(self, gray, init, sd_px):
        A, b = init[:, :2], init[:, 2]
        W = np.hstack([A, (A @ self.off + b)[:, None]]).astype(np.float32)
        g = gray.astype(np.float32)
        for sc in PYRAMID:
            img = g if sc == 1.0 else cv2.resize(g, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            Ws = W.copy()
            Ws[:, 2] *= sc
            try:
                _, Ws = cv2.findTransformECC(self.templates[sc], img, Ws, cv2.MOTION_AFFINE, self.crit, None,
                                             self.blur if sc == 1.0 else 3)
                W = Ws.copy()
                W[:, 2] /= sc
            except cv2.error:
                if sc == PYRAMID[-1]:
                    return None, "not_converged"
        A, bt = W[:, :2].astype(np.float64), W[:, 2].astype(np.float64)
        return np.hstack([A, (bt - A @ self.off)[:, None]]), ""


class Verifier:
    def __init__(self, ref, roi):
        x, y, w, h = roi
        t = ref[y:y + h, x:x + w].astype(np.float32)
        t -= t.mean()
        self.t, self.size, self.off = t / np.linalg.norm(t), (w, h), np.array([x, y], float)

    def corr(self, gray, ref_to_cur):
        A, b = ref_to_cur[:, :2], ref_to_cur[:, 2]
        p = cv2.warpAffine(gray, np.hstack([A, (A @ self.off + b)[:, None]]), self.size,
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        p = p.astype(np.float32)
        p -= p.mean()
        return float(np.sum(p * self.t) / max(np.linalg.norm(p), 1e-9))


class Reacquirer:
    def __init__(self, ref, roi, scale=0.25):
        x, y, w, h = roi
        self.scale = scale
        self.tmpl = cv2.resize(ref[y:y + h, x:x + w], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        self.half = np.array([w, h], float) / 2
        self.sd_px = TEMPLATE_SD * w

    def find(self, gray):
        img = cv2.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(img, self.tmpl, cv2.TM_CCOEFF_NORMED))
        return np.array(loc, float) / self.scale + self.half, float(score)


def noise():
    return (np.array([KF["q_trans"]] * 2 + [KF["q_lin"]] * 4), np.array([KF["r_trans"]] * 2 + [KF["r_lin"]] * 4))


class Kalman:
    def __init__(self, x0, p0_pos, p0_vel):
        self.q, self.r = noise()
        self.x = np.stack([x0, np.zeros_like(x0)], 1)
        self.P = np.zeros((len(x0), 2, 2))
        self.P[:, 0, 0], self.P[:, 1, 1] = p0_pos ** 2, p0_vel ** 2

    def predict(self):
        self.x = self.x @ F.T
        self.P = F @ self.P @ F.T + (self.q ** 2)[:, None, None] * Q_UNIT

    def update(self, z, mask=None, r=None):
        m = np.ones(len(z), bool) if mask is None else np.asarray(mask, bool)
        r = self.r if r is None else np.asarray(r, float)
        S = self.P[m, 0, 0] + r[m] ** 2
        K = self.P[m, :, 0] / S[:, None]
        self.x[m] = self.x[m] + K * (z[m] - self.x[m, 0])[:, None]
        self.P[m] = self.P[m] - K[:, :, None] * self.P[m][:, None, 0, :]

    @property
    def sd_px(self):
        return float(np.sqrt(self.P[:2, 0, 0].max()))


def rts_smooth(z, valid, r_frame):
    n, k = z.shape
    first = int(np.flatnonzero(valid.all(1))[0])
    q, r = noise()
    f = Kalman(z[first], p0_pos=r, p0_vel=10 * q)
    xp, Pp = np.zeros((n, k, 2)), np.zeros((n, k, 2, 2))
    xf, Pf = np.zeros((n, k, 2)), np.zeros((n, k, 2, 2))
    for t in range(n):
        if t > 0:
            f.predict()
        xp[t], Pp[t] = f.x, f.P
        if valid[t].any():
            f.update(np.nan_to_num(z[t]), valid[t], r_frame[t])
        xf[t], Pf[t] = f.x, f.P
    xs, Ps = xf.copy(), Pf.copy()
    for t in range(n - 2, -1, -1):
        C = Pf[t] @ F.T @ np.linalg.inv(Pp[t + 1])
        xs[t] = xf[t] + (C @ (xs[t + 1] - xp[t + 1])[..., None])[..., 0]
        Ps[t] = Pf[t] + C @ (Ps[t + 1] - Pp[t + 1]) @ np.transpose(C, (0, 2, 1))
    return xs[:, :, 0]


def fill_long_gaps(pose, valid):
    out = pose.copy()
    n, k = pose.shape
    for j in range(k):
        v = valid[:, j]
        t = 0
        while t < n:
            if v[t]:
                t += 1
                continue
            e = t
            while e < n and not v[e]:
                e += 1
            if e - t > LONG_GAP:
                a, b = t - 1, e
                if a < 0 and b < n:
                    out[t:e, j] = pose[b, j]
                elif b >= n and a >= 0:
                    out[t:e, j] = pose[a, j]
                elif a >= 0 and b < n:
                    w = (np.arange(t, e) - a) / (b - a)
                    out[t:e, j] = pose[a, j] + w * (pose[b, j] - pose[a, j])
            t = e
    return out


def gray_frames(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)


def track(frames, reg, reacq, verify, center, rows):
    f = Kalman(warp_to_pose(np.hstack([np.eye(2), np.zeros((2, 1))]), center),
               p0_pos=np.zeros(6), p0_vel=np.array([20.0, 20.0] + [0.02] * 4))
    last_pose, gap = f.x[:, 0].copy(), 0
    for n, gray in frames:
        f.predict()
        if gap <= MAX_EXTRAPOLATE:
            start, sd = f.x[:, 0], f.sd_px
        else:
            u, _ = reacq.find(gray)
            start, sd = np.concatenate([u, last_pose[2:]]), 0.0
        m, why = reg.measure(gray, pose_to_warp(start, center), sd)
        z, status = np.full(6, np.nan), why or "measured"
        if m is not None:
            if np.all(np.isfinite(m)) and stretch(m[:, :2]) > MAX_STRETCH:
                m, status = destretch(m, center), "destretched"
            z = warp_to_pose(m, center)
            align = verify.corr(gray, m)
            r0, s0 = rot_scale(np.array(last_pose[2:]).reshape(2, 2))
            r1, s1 = rot_scale(m[:, :2]) if np.all(np.isfinite(m)) else (np.nan, np.nan)
            if not plausible(m):
                status = "implausible"
            elif (abs(r1 - r0) > JUMP_ROT[0] + JUMP_ROT[1] * gap
                  or abs(math.log(s1 / s0)) > JUMP_LOG_SCALE[0] + JUMP_LOG_SCALE[1] * gap):
                status = "jump"
            elif align < MIN_ALIGN:
                status = "poor_alignment"
        z_tm = np.full(6, np.nan)
        if status in ACCEPTED:
            f.update(z)
            last_pose, gap = z, 0
        else:
            gap += 1
            u, score = reacq.find(gray)
            if score >= TEMPLATE_MIN_SCORE:
                z_tm[:2] = u
                f.update(z_tm, POS_MASK, f.r * 0 + reacq.sd_px)
        rows[n] = {"status": status, "z": z, "z_tm": z_tm}


def register(clip, method):
    cv2.setRNGSeed(0)
    box = face_box(clip)
    roi, ref_frame = tuple(box["haar_box"]), box["frame"]
    center = (roi[0] + roi[2] / 2, roi[1] + roi[3] / 2)
    it = gray_frames(video(clip))
    head = {n: next(it) for n in range(ref_frame + 1)}
    ref = head[ref_frame]
    reg = Sift(ref, roi) if method == "sift" else Ecc(ref, roi)
    identity = warp_to_pose(np.hstack([np.eye(2), np.zeros((2, 1))]), center)
    rows = {ref_frame: {"status": "reference", "z": identity, "z_tm": np.full(6, np.nan)}}
    reacq, verify = Reacquirer(ref, roi), Verifier(ref, roi)
    track(((n, head[n]) for n in range(ref_frame - 1, -1, -1)), reg, reacq, verify, center, rows)
    del head
    track(enumerate(it, start=ref_frame + 1), reg, reacq, verify, center, rows)
    rows = [rows[i] for i in range(len(rows))]
    valid = np.array([r["status"] in ACCEPTED + ("reference",) for r in rows])
    z = np.where(valid[:, None], np.array([r["z"] for r in rows]), np.array([r["z_tm"] for r in rows]))
    measured = np.isfinite(z)
    _, r = noise()
    xs = rts_smooth(z, measured, np.where(valid[:, None], r, TEMPLATE_SD * roi[2]))
    final = fill_long_gaps(np.where(valid[:, None], z, xs), measured)
    out = []
    for i in range(len(rows)):
        M = invert(pose_to_warp(final[i], center))
        out.append({"frame": i, "ok": int(valid[i]), **{k: round(v, 4) for k, v in describe(M, center).items()},
                    **{f"m{a}{b}": float(M[a, b]) for a in range(2) for b in range(3)}})
    write_csv(WORK / "registration" / method / f"{clip}.csv", out)
    print(f"{clip} {method}: {len(rows)} frames, {int((~valid).sum())} interpolated", flush=True)


def jobs():
    for clip in CLIPS:
        if motion_of(clip) != "M0":
            yield clip, "ecc"
            if light_of(clip) == "L0":
                yield clip, "sift"


def main():
    todo = [j for j in jobs() if not (WORK / "registration" / j[1] / f"{j[0]}.csv").exists()]
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as ex:
        for f in [ex.submit(register, *j) for j in todo]:
            f.result()


if __name__ == "__main__":
    main()
