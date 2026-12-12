import json
from pathlib import Path

import cv2
import numpy as np

from rppg.common import CLIPS, WORK, load, video

DETECTOR = cv2.CascadeClassifier(str(Path(__file__).with_name("haarcascade_frontalface_default.xml")))


def detect_all(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return [tuple(int(v) for v in b) for b in DETECTOR.detectMultiScale(rgb.astype(np.uint8))]


def centre_dist(a, b):
    return np.hypot(a[0] + a[2] / 2 - b[0] - b[2] / 2, a[1] + a[3] / 2 - b[1] - b[3] / 2)


def stitch(tracks):
    out = []
    for t in sorted(tracks, key=lambda t: t[0][0]):
        k0, b0 = t[0]
        prev = [o for o in out if 0 < k0 - o[-1][0] <= 10 and 0.67 < b0[2] / o[-1][1][2] < 1.5
                and centre_dist(b0, o[-1][1]) < o[-1][1][2]]
        if prev:
            max(prev, key=len).extend(t)
        else:
            out.append(list(t))
    return out


def sharpness(frame, box):
    x, y, w, h = box
    g = cv2.cvtColor(frame[max(y, 0):y + h, max(x, 0):x + w], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(cv2.resize(g, (200, 200), interpolation=cv2.INTER_AREA), cv2.CV_64F).var())


def reference(path, start, n):
    cap = cv2.VideoCapture(str(path))
    for _ in range(start):
        cap.read()
    frames, tracks = {}, []
    for k in range(start, start + n):
        ok, f = cap.read()
        if not ok:
            break
        frames[k] = f
        for b in detect_all(f):
            cands = [t for t in tracks if k - t[-1][0] <= 5 and t[-1][0] < k
                     and centre_dist(b, t[-1][1]) < 0.5 * t[-1][1][2] and 0.67 < b[2] / t[-1][1][2] < 1.5]
            if cands:
                max(cands, key=len).append((k, b))
            else:
                tracks.append([(k, b)])
    on = dict(max(stitch(tracks), key=lambda t: (len(t), np.mean([b[2] for _, b in t]))))
    best = max((k for k in frames if k in on), key=lambda k: sharpness(frames[k], on[k]))
    x, y, w, h = on[best]
    ex, ey = max(0.0, x - 0.25 * w), max(0.0, y - 0.25 * h)
    return {"frame": int(best), "haar_box": [x, y, w, h], "crop_box": [int(ex), int(ey), int(1.5 * w), int(1.5 * h)]}


def main():
    boxes = {}
    for clip in CLIPS:
        boxes[clip] = reference(video(clip), int(load(clip)["frames"][0]), 150)
        print(clip, boxes[clip], flush=True)
    WORK.mkdir(exist_ok=True)
    (WORK / "face_boxes.json").write_text(json.dumps(boxes, indent=2))


if __name__ == "__main__":
    main()
