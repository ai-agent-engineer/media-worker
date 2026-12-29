"""Draw again what stands behind a title that does not move, when nobody has ever seen it: the part of engine/title.py for a ground that is not calm (houses, leaves, a street).

Why (2026-12-29, the caller's cleaner): on the opening shots of six ads of one pack five titles stood over old houses. title.py leaves such a ground alone, and the model that erases text
from videos left the last letter of one title, wrote a line of letters of its own into the sky of another and drew other houses in both.

How: a small model for pictures (LaMa, Apache 2.0, as OpenCV gives it out) draws the words' place on ONE frame, from what stands round it. That drawing is laid into every other frame of
the title: moved the way the picture round the words has moved since, and in its light. So nothing flickers. When the picture round the words has changed too much for that, the next frame
is drawn itself; when that happens too often the thing behind the words moves by itself (a person, a hand, a new picture) and the title is left alone.
Only the words' place changes. The answer says how many frames were drawn (`drawn`)."""
import hashlib, os, time, urllib.request

import cv2
import numpy as np

# OpenCV's own copy (opencv_zoo, inpainting_lama_2025jan.onnx, Apache 2.0): 512 x 512, colours 0-1 in and 0-255 out
MODEL = ('https://huggingface.co/opencv/inpainting_lama/resolve/main/inpainting_lama_2025jan.onnx',
         'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/inpainting_lama/inpainting_lama_2025jan.onnx')
SHA = '7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2'
SIZE = 512              # pixels of the model's square. The square is as wide as the picture: on squares of the picture's own pixels three lines of a title took half of what the model
#                         saw, and it drew a dark cloud into the sky; seen whole, the roofs and the sky went on as they should
TALL = 0.4              # of the square that may be words, else too little is left to go by
GROW = 0.22             # of a line's height round the reader's box: outline, shadow, plate
LEAST = 9               # pixels at 1080, the least of that
PLATE = (14, 2.0, 0.2)  # a plate under the words: grey levels of its one colour, heights of a line it may reach past them (what goes on further is a wall or the sky), and the share
#                         of the words' boxes that has that colour
RING = 48               # pixels at 1080 round the words that tell how the picture moved
SAME = 9.0              # grey levels: seven tenths of the ring are nearer than this to the drawing's own surroundings, else another frame is drawn
DRAWN = 4               # frames drawn for one shot at most
LONG = 420              # frames of all such titles together at most: their rows stay in memory (0.7 MB a frame for two lines of a 1080 video)


def model(folder):
    """The model's file, brought once and checked -> its path"""
    path = os.path.join(folder, 'lama.onnx')
    if not os.path.isfile(path):
        for url in MODEL:
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = r.read(200_000_000)
            except OSError:
                continue
            if hashlib.sha256(data).hexdigest() == SHA:
                with open(path + '.part', 'wb') as f:
                    f.write(data)
                os.replace(path + '.part', path)
                break
        else:
            raise RuntimeError('the drawing model did not come')
    return path


def painter(folder):
    """-> paint(picture 512 x 512 x 3 uint8 BGR, mask) -> the picture with the mask's place drawn"""
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.log_severity_level = 3
    s = ort.InferenceSession(model(folder), o, providers=['CPUExecutionProvider'])
    names = [i.name for i in s.get_inputs()]

    def paint(img, m):
        bare = img.astype(np.float32) * (1 - m[..., None].astype(np.float32))        # with the words left in, their colour comes through as a tint
        got = s.run(None, {names[0]: bare.transpose(2, 0, 1)[None] / 255, names[1]: m.astype(np.float32)[None, None]})[0][0]
        return np.clip(got.transpose(1, 2, 0), 0, 255).astype(np.float32)
    return paint


def _oval(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r) + 1,) * 2)


def smooth(z, free, by=8):
    """The slow course of z through its pixels `free`, laid over all of it"""
    f = free.astype(np.float32)
    half = (max(2, z.shape[1] // by), max(2, z.shape[0] // by))
    n, s = (cv2.resize(v, half, interpolation=cv2.INTER_AREA) for v in (f, z * f))
    out, w = np.zeros_like(s), np.zeros_like(n)
    for wide in (2, 4, 8, 16, 32):          # near what is known by that, further away by what is known round it
        a, b = (cv2.GaussianBlur(v, (0, 0), wide, borderType=cv2.BORDER_REPLICATE) for v in (s, n))
        k = np.minimum(1 - w, b * 4)
        out, w = out + k * a / np.maximum(b, 1e-4), w + k
    return cv2.resize(out / np.maximum(w, 1e-4), (z.shape[1], z.shape[0]), interpolation=cv2.INTER_LINEAR)


class Shot:
    """The titles of one shot. boxes = the lines' (x0, x1, y0, y1) in pixels, hide = other words' boxes the model must not see, looks = a few frames' planes"""

    def __init__(self, boxes, hide, V, looks=()):
        self.k, self.w, h = V['w'] / 1080, V['w'], V['h']
        self.boxes, self.hide = boxes, hide
        reach = [self.reach(b) for b in boxes]
        a, b = min(q[2] for q in reach), max(q[3] for q in reach)
        self.side, self.tall = min(self.w, h), b - a
        self.y0 = max(0, min(h - self.side, (a + b - self.side) // 2)) // 2 * 2
        self.y1 = self.y0 + self.side
        self.place = self.mask(boxes)
        for P in looks:
            self.place |= self.plate(self.cut(self.own(P)))
        self.all = self.place | self.mask(hide)
        ys = np.where(self.place.any(1))[0]
        even = lambda v: max(0, min(self.side, int(v) // 2 * 2))
        self.near = even(ys[0] - (RING + 4) * self.k), even(ys[-1] + (RING + 6) * self.k)      # the rows that tell how it moved, of the square's
        self.part = even(ys[0]), even(ys[-1] + 8)                                               # and those that are kept of a drawing
        # the ring that tells the movement, and the light
        ring = (cv2.dilate(self.all, _oval(RING * self.k)) > 0) & (cv2.dilate(self.all, _oval(3 * self.k)) == 0)
        self.ring = ring[slice(*self.near)]

    def reach(self, b):
        r = max(LEAST * self.k, GROW * (b[3] - b[2]))
        return max(0, int(b[0] - r)), min(self.w, int(b[1] + r) + 1), max(0, int(b[2] - r)), int(b[3] + r) + 1

    def mask(self, boxes):
        m = np.zeros((self.side, self.w), np.uint8)
        for a, b, c, d in map(self.reach, boxes):
            m[max(0, c - self.y0):max(0, d - self.y0), a:b] = 1
        return m

    def plate(self, Z):
        """What is of one colour behind the words and ends near them: their plate, which goes with them. It may be wider than the words by any amount up to PLATE"""
        none, words = np.zeros(self.place.shape, np.uint8), np.zeros(self.place.shape, bool)
        for a, b, c, d in self.boxes:
            words[max(0, int(c) - self.y0):max(0, int(d) - self.y0), max(0, int(a)):int(b)] = True
        if not words.any():
            return none
        light, far = Z[..., 0].astype(np.int16), PLATE[1] * max(d - c for _, _, c, d in self.boxes)
        often = np.bincount(light[words] // 4, minlength=64)
        for _ in range(2):              # the letters may have more of the words' place than their plate
            top = int(often.argmax())
            often[max(0, top - 4):top + 5] = 0
            same = words & (np.abs(light - top * 4 - 2) <= 6)
            tone = np.array([top * 4 + 2, *(np.median(Z[..., i][same]) for i in (1, 2))], np.float32)
            flat = np.abs(Z.astype(np.float32) - tone).max(2) <= PLATE[0]
            if flat[words].mean() < PLATE[2]:
                continue
            _, isle = cv2.connectedComponents(cv2.morphologyEx((flat | words).astype(np.uint8), cv2.MORPH_OPEN, _oval(3 * self.k)))
            ours = np.unique(isle[words])
            got = np.isin(isle, ours[ours > 0])
            (y, x), (j, i) = np.nonzero(got), np.nonzero(words)
            if (got & ~words).sum() < 0.05 * words.sum() or i.min() - x.min() > far or x.max() - i.max() > far or j.min() - y.min() > far or y.max() - j.max() > far:
                continue                # the letters themselves; a wall, the sky
            return cv2.dilate(got.astype(np.uint8), _oval(LEAST * self.k))
        return none

    def own(self, P):
        """Its rows of a frame's planes, to keep"""
        a, b = self.y0, self.y1
        return [P[0][a:b].copy(), P[1][a // 2:b // 2].copy(), P[2][a // 2:b // 2].copy()]

    def cut(self, P, rows=None):
        """Those, or some of them, as one picture: light and colours of one size"""
        a, b = rows or (0, self.side)
        up = lambda z: cv2.resize(z[a // 2:b // 2], (self.w, b - a), interpolation=cv2.INTER_LINEAR)
        return np.dstack([P[0][a:b], up(P[1]), up(P[2])])

    def draw(self, Z, paint):
        """The words' place of one frame, drawn"""
        # YCrCb is OpenCV's order. Which matrix it takes does not matter: the way there is the way back
        img, m = cv2.cvtColor(Z[..., [0, 2, 1]], cv2.COLOR_YCrCb2BGR), self.all
        a, b = (SIZE, SIZE), (self.w, self.side)
        got = paint(cv2.resize(img, a, interpolation=cv2.INTER_AREA), cv2.resize(m.astype(np.float32), a, interpolation=cv2.INTER_AREA) > 0)
        full = np.where((m > 0)[..., None], cv2.resize(got, b, interpolation=cv2.INTER_CUBIC), img)
        return cv2.cvtColor(np.clip(full + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_BGR2YCrCb)[..., [0, 2, 1]].astype(np.float32)

    def moved(self, a, b):
        """How the ring went from picture a to picture b: a 2 x 3 matrix"""
        still = np.float32([[1, 0, 0], [0, 1, 0]])
        p = cv2.goodFeaturesToTrack(a, 200, 0.01, 6 * self.k, mask=self.ring.astype(np.uint8))
        if p is None or len(p) < 12:
            return still
        q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=3)
        ok = ok.ravel() > 0
        if ok.sum() < 12:
            return still
        M, good = cv2.estimateAffinePartial2D(p[ok], q[ok], ransacReprojThreshold=1.0)
        return still if M is None or good.sum() < 10 or abs(np.hypot(M[0, 0], M[1, 0]) - 1) > 0.2 else M.astype(np.float32)

    def lay(self, key, Z):
        """The drawing of another frame in this one's place and light -> (the picture to take the words' place from, how far off it is round them)"""
        first, drawn = key
        best = None
        for M in (self.moved(first[..., 0].astype(np.uint8), Z[..., 0]), np.float32([[1, 0, 0], [0, 1, 0]])):
            g = cv2.warpAffine(drawn, M, drawn.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            d = Z.astype(np.float32) - g
            light = np.dstack([smooth(d[..., i], self.ring) for i in range(3)])
            off = float(np.percentile(np.abs(d - light).max(2)[self.ring], 70))
            if best is None or off < best[1] - 0.2:
                best = g + light, off
        return best

    def run(self, frames, middle, paint, until):
        """frames = {number: its rows (own)} without a hole. -> ({number: the rows drawn over}, frames drawn, the worst fit), or a reason (text)"""
        if self.tall > TALL * self.side:
            return 'too tall to draw what is behind it'
        ns, got, off, keys = sorted(frames), {}, [], 0
        middle = min(ns, key=lambda n: abs(n - middle))
        start = None
        for way in ([n for n in ns if n >= middle], [n for n in reversed(ns) if n < middle]):
            key = start
            for n in way:
                Z, fit = self.cut(frames[n], self.near), None
                if key:
                    fit = self.lay(key, Z)
                if not fit or fit[1] > SAME:
                    if keys >= DRAWN:
                        return 'the picture behind it moves'
                    if time.time() > until:
                        return 'no time left to draw it'
                    key, keys = (Z, self.draw(self.cut(frames[n]), paint)[slice(*self.near)]), keys + 1
                    start, fit = start or key, (key[1], 0.0)
                got[n] = np.clip(fit[0][self.part[0] - self.near[0]:self.part[1] - self.near[0]] + 0.5, 0, 255).astype(np.uint8)
                off.append(fit[1])
        return got, keys, round(max(off), 1)


class Drawn:
    """A title that goes off by a drawing: title.py's `off` for it"""

    def __init__(self, shot, of, rows):
        self.first, self.last, self.of, self.shot, self.rows = min(rows), max(rows), of, shot, rows
        self.soft = cv2.GaussianBlur(shot.place.astype(np.float32), (0, 0), 1.5 * shot.k)[slice(*shot.part)]        # the edge is laid softly over a pixel or three: no line round the place

    def off(self, n, P, V=None):
        if n not in self.rows:
            return
        g, a, (y0, y1) = self.rows[n], self.soft, (self.shot.y0 + v for v in self.shot.part)
        half = (self.shot.w // 2, (y1 - y0) // 2)
        for i, z in enumerate((P[0][y0:y1], P[1][y0 // 2:y1 // 2], P[2][y0 // 2:y1 // 2])):
            v, b = (g[..., i], a) if not i else (cv2.resize(g[..., i], half, interpolation=cv2.INTER_AREA), cv2.resize(a, half, interpolation=cv2.INTER_AREA))
            z[:] = np.clip(z * (1 - b) + v.astype(np.float32) * b + 0.5, 0, 255).astype(np.uint8)
