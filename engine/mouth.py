"""Does the mouth a lip-sync service drew stand straight in the face? Used by lips.py on the way back.

Why (2026-12-31, one of the caller's videos): at a quick turn of the head the service drew the mouth askew for 0.6 s, 6-9 degrees off the line of the eyes, and drew it so again when asked
again. A person sees that at once.

How: the faces of a frame are found, 478 points are read in each, and the angle between the line through the corners of the mouth and the line of the eyes is compared with the same angle in
the source. A crooked smile is crooked in both. Every face is read on a square of its own: on the whole tall frame the net draws a crooked mouth half as crooked.
Faces with the eyes closer than EYES are not measured, nobody sees it there.
Where it is askew the source's own frames go in, faded over at the moment the two mouths are most alike: for that half second the lips are the original's, which nobody notices in a turn.
Limits set on 12 finished videos (6,300 faces): one was sent back for it (17 frames, up to 9.2), two others have it for 5-8 frames and were accepted, the rest stay under."""
import hashlib, io, os, urllib.request, zipfile

import cv2
import numpy as np

# both Apache 2.0 / MIT: the points are MediaPipe's face_landmarker (version 1 of the file), the finder is YuNet from OpenCV's zoo
POINTS = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task', '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff')
FINDER = ('https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx', '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4')
TILT, OFF = 5.5, 4.5        # degrees to the line of the eyes; degrees off the source
EVERY, LEAST = 2, 2         # every second frame is read; so many readings in a row (a gap of one is let pass) make a stretch
EYES = 60                   # pixels at 1080 between the outer corners of the eyes
SURE = 5.0                  # the net's own score that there is a face in the square
FADE, REACH = 4, 6          # frames the change takes, and how far from the stretch its best moment is looked for (12 took the good lips of 0.4 s with them)


def _get(url, sha):
    with urllib.request.urlopen(url, timeout=60) as r:
        data = r.read(20_000_000)
    if hashlib.sha256(data).hexdigest() != sha:
        raise RuntimeError('a face model did not come')
    return data


class Eye:
    """The two nets. look(picture BGR) -> [478 points of each face]"""
    def __init__(self, folder, w, h):
        self.w, self.h = w, h
        a, b = os.path.join(folder, 'points.tflite'), os.path.join(folder, 'yunet.onnx')
        if not os.path.isfile(a):
            data = zipfile.ZipFile(io.BytesIO(_get(*POINTS))).read('face_landmarks_detector.tflite')
            with open(a, 'wb') as f:
                f.write(data)
        if not os.path.isfile(b):
            data = _get(*FINDER)
            with open(b, 'wb') as f:
                f.write(data)
        self.net = cv2.dnn.readNetFromTFLite(a, 1)          # 1 = the classic engine: the new one of OpenCV 5.0 gives only the last of the three answers
        self.size = (270, max(32, round(270 * h / w)))
        self.finder = cv2.FaceDetectorYN.create(b, '', self.size, 0.6, 0.3, 50)

    def _read(self, im, c, size, turn):
        k, a = size / 256, np.radians(turn)
        u, v = np.array([np.cos(a), np.sin(a)]) * k, np.array([-np.sin(a), np.cos(a)]) * k
        M = np.array([[u[0], v[0], c[0] - 128 * (u[0] + v[0])], [u[1], v[1], c[1] - 128 * (u[1] + v[1])]])
        x = cv2.warpAffine(im, M, (256, 256), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)[..., ::-1].astype(np.float32) / 255
        self.net.setInput(x.transpose(2, 0, 1)[None])
        p, s = self.net.forward(['Identity', 'Identity_1'])
        return p.reshape(478, 3)[:, :2] @ M[:, :2].T + M[:, 2], float(s.reshape(-1)[0])

    def look(self, im):
        _, found = self.finder.detect(cv2.resize(im, self.size, interpolation=cv2.INTER_AREA))
        out = []
        for f in [] if found is None else found:
            p = f[4:14].reshape(5, 2) * self.w / self.size[0]
            eyes, mouth = p[1] - p[0], p[3:].mean(0)
            mid = p[:2].mean(0)
            c, size, turn = (mid + mouth) / 2, 3.2 * max(np.hypot(*eyes), np.hypot(*(mouth - mid))), np.degrees(np.arctan2(eyes[1], eyes[0]))
            if np.hypot(*eyes) < EYES * self.w / 1080 * 0.4:         # the finder's eyes are the pupils, nearer to each other than the outer corners
                continue
            for _ in range(2):          # the second time on the square the first one asks for
                q, sure = self._read(im, c, size, turn)
                lo, hi = q[:468].min(0), q[:468].max(0)
                c, size, turn = (lo + hi) / 2, 1.5 * float(max(hi - lo)), np.degrees(np.arctan2(*(q[263] - q[33])[::-1]))
            if sure > SURE and np.hypot(*(q[263] - q[33])) >= EYES * self.w / 1080:
                out.append(q)
        return out


def tilt(q):
    """degrees between the line through the corners of the mouth and the line of the eyes"""
    e, m = q[263] - q[33], q[291] - q[61]
    return float(np.degrees(np.arctan2(e[0] * m[1] - e[1] * m[0], e @ m)))


def askew(eye, made, source):
    """(degrees, box of the face) of the worst mouth that is askew in `made` and not in `source`; None = all are straight. source: a function that gives the picture, asked only when needed."""
    bad = [q for q in eye.look(made) if abs(tilt(q)) >= TILT]
    if not bad:
        return None
    was, out = eye.look(source()), None
    for q in bad:
        near = [o for o in was if np.hypot(*(o[1] - q[1])) < 40 * eye.w / 1080]
        if near and abs(tilt(q) - tilt(near[0])) >= OFF and (out is None or abs(tilt(q)) > out[0]):
            out = (abs(tilt(q)), [*q[:468].min(0), *q[:468].max(0)])
    return out


def stretches(rows, every=EVERY):
    """rows [(frame, degrees, box)] of the frames found askew -> [[first, last, worst, box]]"""
    out = []
    for f, t, box in rows:
        if out and f - out[-1][1] <= 2 * every:
            z = out[-1]
            z[1], z[2], z[3], z[4] = f, max(z[2], t), [min(z[3][0], box[0]), min(z[3][1], box[1]), max(z[3][2], box[2]), max(z[3][3], box[3])], z[4] + 1
        else:
            out.append([f, f, t, box, 1])
    return [z[:4] for z in out if z[4] >= LEAST]


def fades(z, shot, off, every=EVERY):
    """{frame: share of the source's picture} for a stretch. off(frame) = how far the two mouths are from each other there. At a cut there is nothing to fade."""
    a, b = max(shot[0], z[0] - every + 1), min(shot[1], z[1] + every)          # frame after the last
    n = FADE + 1

    def best(starts):
        return min(starts, key=lambda s: (sum(off(f) for f in range(s, s + FADE)), abs(s - z[0])))
    share = {f: 1.0 for f in range(a, b)}
    into = [s for s in range(a - REACH - FADE, a - FADE + 1) if s >= shot[0]]
    if into:
        s = best(into)
        share |= {f: 1.0 for f in range(s + FADE, a)} | {s + i: (i + 1) / n for i in range(FADE)}
    else:
        share |= {f: 1.0 for f in range(shot[0], a)}
    out = [s for s in range(b, b + REACH + 1) if s + FADE <= shot[1]]
    if out:
        s = best(out)
        share |= {f: 1.0 for f in range(b, s)} | {s + i: 1 - (i + 1) / n for i in range(FADE)}
    else:
        share |= {f: 1.0 for f in range(b, shot[1])}
    return share
