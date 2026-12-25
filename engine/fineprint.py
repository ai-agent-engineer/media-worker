"""Take the fine print (the legal line) off a whole video, letter by letter: the part of engine/lift.py that is not about captions.

heal.py has the math and why it holds: the line is a constant overlay, so what is under it can be computed back. It gives a caller a strip for a few
shots. Here the same line goes off every frame it stands on, in the one file lift.py writes, so nothing is encoded twice and a caption's plate that
reached the line is already gone. Only pixels of the letters, of their edge and of their shadow change.

    asks = [{"rows": [y0, y1] thousandths where such a line was seen, "times": [[from, to], ...] seconds when, "text": what it says}, ...]
    -> {"lines": [{rows, cols (thousandths, what is touched), text: what was read, shown: [[from, to], ...] the seconds it is gone from, to the frame,
                   frames, left, trace, samples}, ...],
        "asked": [{ok, lines: [which of them], cover: how much of the asked text they have, rest: [[from, to], ...] what is left of its time, why}, ...]}

Which light pixels are the line and not a logo, a floor or a white coat beside it is read: what stays light on nearly every frame of its time is one picture
with the line in white on dark, whatever the scenes were, and the reader has every word of it. Lines whose words are the asked ones are taken, and the lines
between and right beside them in the same print.

A video can have several such lines (other words, or the same a little higher, over its first picture), and the asked times and places are a reader's guess.
So the asks of one part of the picture are one question: a line is learned from all of their frames, or, when those have no line in common, from the longest
of them; every frame then says whether it stands there; what is left of the asked time is the next question."""
import collections, concurrent.futures, difflib, math, re, unicodedata

import cv2
import numpy as np

import heal
from lift import frames, planes

ROOM = 110          # thousandths: the asked rows may be off by so much
AWAY = 0.15         # s at both ends of an asked time where the line may not be whole yet
LINES, ROUNDS = 4, 8        # lines of one place, and questions asked to find them
ALONE = 60          # frames of one asked time when all of them together have no line in common
MORE = 0.7          # s of an asked time without the line: another one may stand there
LEAD = 1.0          # s round the asked times in which a line is believed more easily
WHOLE = 0.9         # a line this strong on a frame stands there whole
NEAR, FAINT, FAR = (heal.SHOWN, 0.3), (0.1, 0.5), (0.6, 0.6)     # the line stands on a frame: its strength and how alike what stands there is, at least. Round its time,
#                     while it comes or goes, on any other frame (the reader missed it there)
BLINK, SPELL = 2, 5         # frames in the middle of its time that do not show it (a flash of the cut) are its time all the same; and a stretch shorter than this, far from every asked time, is not
RISING, AHEAD = 0.05, 0.5   # a line that comes or goes gains this much strength in AHEAD s: only there is a frame's own strength believed, on a light ground it reads low
BRIGHT = 0.85       # so much of its letters is light on a frame it stands on: only then the rest is asked
MATCH = 40          # frames the model is tried on before the video is written
WORDS, COVER = 0.7, 0.5     # a line is the print's when this share of its letters is found in the asked text in order; with less of that text than COVER found nothing is touched
LIKE, NEXT = (0.7, 1.45), 1.7       # a line beside them of like height, its middle at most so many line pitches further, belongs to the print
FILL = 0.03, 0.5    # letters fill this much of their box: a dark word has no light in it, a white plate with dark words is all light
LUMA = np.array([0.299, 0.587, 0.114], np.float32)
EVEN, CALM, LOUD = 2.5, 12.0, 3.0       # what is computed back under a letter is picture, not noise, where the ground round it is rough (its light varies by more than CALM grey levels)
#                     and where it is off that ground by more than LOUD times the print's own noise: believed half at just so much, elsewhere the ground is laid over it. On a
#                     ground that varies by less than EVEN the ground is what stands beside the letters, not what came back under them
PAPER, STEP = (225, 245), 8.0       # a white screen, all of it from the second grey level on: dirt is seen there first, and one dark button far off makes it no rough ground, so what
#                     counts is how far each pixel is off the mean within some px round it, not the spread
WORD = 50.0         # grey levels off that ground, over a pixel or two: no noise of a print is so loud, so this is picture however even the ground beside it is. (An app's own word can
#                     stand under the letters so that little of it shows beside them; taken for dirt it was painted white.)
THICK = 0.35, 0.45    # … where this share of the letters' pixels within a few px is so loud: a word is thicker than a print's letter, a rim the model has not quite right is a thin line all along
RISE = 9.0          # grey levels a letter stands over what is round it on at least half of the frames. (On nearly every frame was too much to ask: a pale pavement behind the first word for a
#                     fifth of the video hid it.)
HOLES = 0.05        # of a line, in pieces a little wider than it is high, without one letter pixel: more and its letters are not all known
STILL, TOP, SHADE = 8.0, 40, 0.012      # grey levels the ground under the letters changes over the frames: a picture that stands still says nothing of what is under them; there only what is as light as the
#                     letters (within TOP levels) is painted, and round it what a shadow or an outline takes at least this share of the light from
LEFT = 0.1          # of a line's own light still there on the middle frame: seen, so not taken. (A print over moving pictures leaves 0.00 to 0.01 of itself, one over a still picture 0.03 where it is gone
#                     and 0.23 where every word can still be read.)
TRACE = (3.0, 1.5)  # grey levels of the letters' shape left on the video's mean, and so many times what stands beside them: seen, so not taken


def rgb(P, V, small=True):
    """The planes of some rows (4:2:0) -> (h, w, 3) float RGB; every pixel has its block's colour, so what is written back is what was read. small = the colours come at half the size"""
    y, u, v = (p.astype(np.float32) for p in P)
    if V['lo']:
        y = (y - 16) * (255 / 219)
    c = 255 / 224 if V['lo'] else 1.0
    u, v = (np.repeat(np.repeat((p - 128) * c, 2, 0), 2, 1) if small else (p - 128) * c for p in (u, v))
    return np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1)


def put(P, f, at, V):
    """The colours f at the pixels `at` (flat) into some rows' planes P; the rest of each colour block has what it had"""
    h, w = P[0].shape
    y = f @ np.array([0.299, 0.587, 0.114], np.float32)
    k, c = (219 / 255, 224 / 255) if V['lo'] else (1.0, 1.0)
    P[0].reshape(-1)[at] = np.clip(y.reshape(-1)[at] * k + V['lo'] + 0.5, 0, 255).astype(np.uint8)
    cell = np.unique(at // w // 2 * (w // 2) + at % w // 2)
    r, q = cell // (w // 2) * 2, cell % (w // 2) * 2
    for p, i, m in ((P[1], 2, 1.772), (P[2], 0, 1.402)):
        d = f[..., i] - y
        p.reshape(-1)[cell] = np.clip((d[r, q] + d[r + 1, q] + d[r, q + 1] + d[r + 1, q + 1]) * (c / m / 4) + 128.5, 0, 255).astype(np.uint8)


def fill(f, trust, at):
    """heal._fill at the pixels `at` only: the weighted mean of what is round them, as near as there is enough of it"""
    h, w = trust.shape
    c = np.dstack([f * trust[..., None], trust])
    out, left = np.zeros((len(at), c.shape[2] - 1), np.float32), np.ones(len(at), np.float32)
    for s in heal.SIGMAS:
        q = 1 if s < 4 else 2 if s < 8 else 4
        d = c if q == 1 else cv2.resize(c, (-(-w // q), -(-h // q)), interpolation=cv2.INTER_AREA)
        d = cv2.GaussianBlur(d, (2 * max(1, int(3 * s / q + 0.5)) + 1,) * 2, s / q, borderType=cv2.BORDER_REPLICATE)
        b = (d if q == 1 else cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)).reshape(-1, c.shape[2])[at]
        a = left if s == heal.SIGMAS[-1] else np.where(b[:, -1] < 1e-4, 0, np.clip(b[:, -1] / 0.35, 0, 1) * left)      # (weights that add up to 1: clean() asks for the mean of squares)
        out += b[:, :-1] * (a / np.maximum(b[:, -1], 1e-4))[:, None]
        left = left - a
    return out


class Line:
    """One line of fine print: heal's model, ready to go off the rows top .. top + h of every frame. dark = its letters are dark: everything is done on the negative"""

    def __init__(self, m, top, dark=False):
        M, wide = m['M'], m['wide']
        self.top, self.h, self.w, self.m, self.dark = top + m['a'], *M.shape, m, dark
        self.shade = wide if (wide < heal.WIDE['edge']).any() else None
        self.at = np.flatnonzero(M)
        self.also = np.flatnonzero(~M & (wide < heal.WIDE['edge'])) if self.shade is not None else np.zeros(0, int)      # shadow alone
        pick = lambda v: v.reshape(-1)[self.at]
        self.S, self.add, self.T = pick(m['S']), pick(m['add']), pick(m['T'])
        self.miss = m['off'].reshape(len(m['off']), -1, 3)[:, self.at]
        self.free = (~M).astype(np.float32)
        self.trust = np.maximum(m['T'] * np.where(M, 0.6, 1), 1e-3).astype(np.float32)
        self.a = np.clip(self.T * 1.6 - (0.35 if m['glass'] else 0), 0, 1)[:, None]
        self.about = np.maximum(cv2.GaussianBlur(M.astype(np.float32), (0, 0), 3.0).reshape(-1)[self.at], 1e-3)
        self.close, self.noise = np.maximum(self._round(np.ones(len(self.at), np.float32)), 1e-3), m.get('noise', 3.0)
        self.sure, self.many = np.maximum(self._round(self.S ** 2), 1e-4), np.maximum(self._round(np.ones(len(self.at), np.float32), 5.0), 1e-3)
        self.beside = np.maximum(cv2.GaussianBlur(self.free, (0, 0), STEP), 1e-3)
        core = np.flatnonzero(m['L'])
        self.core = core[::max(1, len(core) // 2000)]
        self.paint, self.touch = None, np.concatenate([self.at, self.also])
        self.near, self.runs, self.part = set(), [], {}

    def still(self, F, k):
        """On a picture that stands still nothing can be computed back, and a fill as wide as the line would blur it: only the letters and their shadow are painted, as narrow as they are"""
        some = [self._bare(f) for f in F[::max(1, len(F) // 12)].astype(np.float32)]
        if np.median(np.std([fill(f, self.free, self.at).mean(1) for f in some], axis=0)) >= STILL:
            return
        y, L = np.mean(some, axis=0).mean(-1), self.m['L']
        L = L & (y > np.percentile(y[L], 90) - TOP)
        # the shadow: what the light round a letter loses at each place beside it, over all letters of the line (the picture's own detail goes under in so many)
        r = round(6 * k)
        places = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
        near = heal._grow(L, r, r, r, r) & ~heal._grow(L, 1, 1, 1, 1)
        near[:r], near[-r:], near[:, :r], near[:, -r:] = False, False, False, False
        ground = heal._fill(np.repeat(y[..., None], 3, -1), (~heal._grow(L, r, r, r, r)).astype(np.float32))[..., 0]
        by = np.stack([np.roll(L, at, (0, 1))[near] for at in places], -1).astype(np.float32)
        lost = np.linalg.solve(by.T @ by + 30 * np.eye(len(places)), by.T @ (y / np.maximum(ground, 1) - 1)[near]).reshape(2 * r + 1, -1)
        hides = (cv2.GaussianBlur(lost.astype(np.float32), (3, 3), 0) < -SHADE).astype(np.uint8)
        hides[r - 1:r + 2, r - 1:r + 2] = 1                                     # its soft edge
        parts = cv2.connectedComponents(hides, connectivity=4)[1]
        self.paint = np.any([np.roll(L, (y - r, x - r), (0, 1)) for y, x in np.argwhere(parts == parts[r, r])], 0).astype(np.uint8)
        self.touch = np.flatnonzero(self.paint)

    def _bare(self, f, p=1.0):
        """A frame's rows (float RGB) as the model has them: without the wide shadow, the negative of them when the letters are dark"""
        if self.dark:
            f = 255 - f
        return f if self.shade is None else f / (1 + p * (self.shade[..., None] - 1))

    def _round(self, v, s=1.0):
        """Values at the letters, each with those a pixel or two (s) beside it (their sum: weighted by how near they are)"""
        z = np.zeros(self.w * self.h, np.float32)
        z[self.at] = v
        return cv2.GaussianBlur(z.reshape(self.h, self.w), (0, 0), s).reshape(-1)[self.at]

    def _fine(self, v):
        """The detail of values at the letters: what is as wide as a word is the ground's, not the line's"""
        z = np.zeros(self.w * self.h, np.float32)
        z[self.at] = v
        return v - cv2.GaussianBlur(z.reshape(self.h, self.w), (0, 0), 3.0).reshape(-1)[self.at] / self.about

    def _strength(self, fm, B):
        want, d = self._fine((self.S - 1) * B.mean(1) + self.add), self._fine((fm - B).mean(1))
        q, r = float((want * want).sum()), float((want * d).sum())
        return (r / q, r / math.sqrt(q * max(1.0, float((d * d).sum())))) if q / want.size > heal.LIMITS['contrast'] else (None, 0.0)

    def strength(self, f):
        """How strongly the line shows on a frame: 1 = as learned, 0 = not there, None = there it could hardly be seen; and how alike what stands there is"""
        f = self._bare(f)
        return self._strength(f.reshape(-1, 3)[self.at], fill(f, self.free, self.at))

    def stands(self, g, like, near=True):
        """Does the line stand on a frame of that strength and likeness; None = it could hardly be seen there"""
        if g is None:
            return None
        return (g >= NEAR[0] and like >= NEAR[1] or g >= FAINT[0] and like >= FAINT[1]) if near else g >= FAR[0] and like >= FAR[1]

    def _uneven(self, f, B):
        """How rough the ground round the letters is on a frame: the variance of its light there (B = that ground)"""
        y = f.mean(-1)
        q = fill(np.dstack([y, y * y]), self.free, self.at)
        rough, white = np.maximum(q[:, 1] - q[:, 0] ** 2, 0), np.clip((B.mean(-1) - PAPER[0]) / (PAPER[1] - PAPER[0]), 0, 1)
        if white.any():
            off = np.abs(y - cv2.GaussianBlur(y * self.free, (0, 0), STEP) / self.beside)
            rough += white * np.minimum((1.25 * fill(off[..., None], self.free, self.at)[:, 0]) ** 2 - rough, 0)      # (1.25: the spread of even noise in mean steps)
        return rough

    def clean(self, f, p=1.0, tell=False):
        """A frame's rows without the line (p = how much of it is there: it may be fading) -> float RGB; tell: with the share of the line that is left"""
        if self.paint is not None:
            out = cv2.inpaint((np.clip(f, 0, 255) + 0.5).astype(np.uint8), self.paint, 3, cv2.INPAINT_TELEA).astype(np.float32)
            return (out, self.strength(out)[0]) if tell else out
        f = self._bare(f, p)
        fm = f.reshape(-1, 3)[self.at]
        B = fill(f, self.free, self.at)
        S, add = 1 + p * (self.S - 1), p * self.add
        back = np.clip((fm - add[:, None]) / np.maximum(S, 0.05)[:, None], -heal.FREE, 255 + heal.FREE)
        back = back + p * (heal._knots(S * back.mean(-1) + (1 - S) * B.mean(-1))[..., None] * self.miss).sum(0)
        rough, f = self._uneven(f, B), f.copy() if self.shade is None and not self.dark else f
        loud = np.maximum(self._round((self.S * ((back - B) @ LUMA)) ** 2) / self.sure - WORD ** 2, 0)         # (what came back where the letter hides most is the least sure)
        if loud.any():
            rough += loud * np.clip((self._round((loud > 0).astype(np.float32), 5.0) / self.many - THICK[0]) / (THICK[1] - THICK[0]), 0, 1)
        f.reshape(-1, 3)[self.at] = back
        F = B + (fill(f, self.trust, self.at) - B) * (rough / (rough + EVEN ** 2))[:, None]
        # what came back has the print's own noise, so it is kept only as far as it tells more than the ground (CALM, LOUD), and only its light: a colour is stored for four
        # pixels at once, beside a letter it is half the letter's
        d = (back - F) @ LUMA
        near = self._round(d * d) / self.close * (self.S / self.noise) ** 2
        out = F + (self.a[:, 0] * rough / (rough + CALM ** 2) * near / (near + LOUD ** 2) * d)[:, None]
        f.reshape(-1, 3)[self.at] = out
        left = self._strength(out, B)[0] if tell else None
        f = np.clip(255 - f if self.dark else f, 0, 255)
        return (f, left) if tell else f

    def rough(self, f, near):
        """A frame's rows without the line as far as this frame alone can tell; for learning only"""
        g, like = self.strength(f)
        return self.clean(f, 1.0 if g is None or g >= 0.75 else g) if (near and g is None) or self.stands(g, like, near) else f

    def rows(self, P, lo=0):
        return [p[(self.top - lo) // z:(self.top - lo + self.h) // z] for p, z in zip(P, (1, 2, 2))]

    def gauge(self, n, P, lo, V):
        """strength() on frame n, whose planes P begin at row lo; far from the asked times most frames are told from the line by a look at its letters' brightness"""
        rows = self.rows(P, lo)
        if n not in self.near:
            y, x = self.core // self.w, self.core % self.w
            light = rgb([rows[0][y, x][None], rows[1][y // 2, x // 2][None], rows[2][y // 2, x // 2][None]], V, False)
            if ((light.max(-1) < 255 - heal.LIGHT if self.dark else light.min(-1) > heal.LIGHT)).mean() < BRIGHT:
                return 0.0, 0.0
        return self.strength(rgb(rows, V))

    def decide(self, seen, fps):
        """seen = strength() on every frame -> runs, the frames it stands on, and part, how much of it goes off each of them"""
        n = len(seen)
        on = [self.stands(g, like, i in self.near) for i, (g, like) in enumerate(seen)]
        at, runs = [i for i in range(n) if on[i]], []
        for i in at:
            if runs and (i - runs[-1][1] <= BLINK or None in on[runs[-1][1]:i] and sum(v is False for v in on[runs[-1][1]:i]) <= BLINK):
                runs[-1][1] = i + 1
            else:
                runs.append([i, i + 1])
        self.runs = [r for r in runs if r[1] - r[0] >= SPELL or any(i in self.near for i in range(*r))]
        self.part, look = {}, max(3, round(AHEAD * fps))
        for a, b in self.runs:
            g = np.array([np.nan if v[0] is None else v[0] for v in seen[a:b]])
            p = np.ones(b - a)
            for g_, p_ in ((g, p), (g[::-1], p[::-1])):             # from its first frame on, from its last one back
                if not g_[0] < heal.SHOWN:
                    continue                                        # it comes at once
                j = 0
                while j < len(g_) and g_[j] < WHOLE:
                    then = g_[j + look - 2:j + look + 3]
                    if not then.size or not np.nanmedian(then) - g_[j] > RISING:
                        break
                    j += 1
                whole = g_[j:j + look]
                if j and whole.size:
                    p_[:j] = np.minimum(p_[:j], np.clip(g_[:j] / np.clip(np.nanmedian(whole), 0.6, 1), 0, 1))
            self.part.update({a + i: float(v) for i, v in enumerate(p)})
            for way, i in ((-1, a - 1), (1, b)):                    # where it could hardly be seen it may stand all the same, and taking it off cannot be seen either
                while 0 <= i < n and on[i] is None and i in self.near:
                    self.part[i], i = 1.0, i + way

    def off(self, n, P, V):
        """The line off frame n (its planes, changed in place), when it stands there"""
        p = self.part.get(n)
        if p:
            rows = self.rows(P)
            put(rows, self.clean(rgb(rows, V), p), self.touch, V)

    def answer(self, V):
        y, x = self.touch // self.w + self.top, self.touch % self.w
        part = lambda v, of: [round(int(v.min()) / of * 1000, 1), round((int(v.max()) + 1) / of * 1000, 1)]
        return {'rows': part(y, V['h']), 'cols': part(x, V['w']), 'text': self.text, 'shown': [[round(a / V['fps'], 3), round(b / V['fps'], 3)] for a, b in self.runs],
                'frames': len(self.part), 'left': self.left, 'trace': self.trace, 'samples': self.m['n']}


# ── which pixels are the line ──────────────────────────────────────────────────────────────────────────────────────────────
def key(t):
    """Letters and digits only, and those a reader takes for one another as one"""
    t = unicodedata.normalize('NFKD', t.lower())
    return re.sub(r'[^\w]|_', '', ''.join(c for c in t if not unicodedata.combining(c))).translate(str.maketrans('l1|0', 'iiio'))


def found(t, asked):
    """How many letters of a line stand in the asked text in the same order, in pieces of three and more"""
    return sum(b.size for b in difflib.SequenceMatcher(None, t, asked, autojunk=False).get_matching_blocks() if b.size >= 3)


def pick(lines, asked, light):
    """The reader's lines [[x0, y0, x1, y1, text], ...] of the light that stays -> those of the asked print (asked = the texts it may be), from top to bottom, and
    how much they have of the text they have most of"""
    asked = [key(t) for t in asked]
    fits = [l for l in lines if key(l[4]) and FILL[0] < light[l[1]:l[3], l[0]:l[2]].mean() < FILL[1]]
    own = [l for l in fits if len(key(l[4])) >= 6 and any(found(key(l[4]), t) >= WORDS * len(key(l[4])) for t in asked)]
    if not own:
        return [], 0.0
    mid, much = lambda l: (l[1] + l[3]) / 2, lambda ls: max(has(' '.join(l[4] for l in ls), t) for t in asked)
    own.sort(key=mid)
    prints = [own[:1]]                      # one word of it can stand elsewhere (the app's «Outfits» under «Sample outfit shown»)
    for l in own[1:]:
        if mid(l) - mid(prints[-1][-1]) <= heal.PARA * max(l[3] - l[1], prints[-1][-1][3] - prints[-1][-1][1]):
            prints[-1].append(l)
        else:
            prints.append([l])
    own = max(prints, key=much)
    tall = float(np.median([l[3] - l[1] for l in own]))
    own = [l for l in own if LIKE[0] * tall <= l[3] - l[1] <= LIKE[1] * tall]
    ys = [mid(l) for l in own]
    pitch = float(np.median([b - a for a, b in zip(ys, ys[1:]) if b - a > 0.5 * tall] or [tall]))
    pitch = min(pitch, 1.6 * tall)
    while True:             # a line the caller's text left out stands in the same print
        more = next((l for l in fits if l not in own and LIKE[0] * tall <= l[3] - l[1] <= LIKE[1] * tall and any(
            abs(mid(l) - mid(o)) <= NEXT * pitch and min(l[2], o[2]) - max(l[0], o[0]) >= 0.5 * min(l[2] - l[0], o[2] - o[0]) for o in own)), None)
        if more is None:
            break
        own.append(more)
    own.sort(key=lambda l: (l[1], l[0]))
    return own, round(much(own), 2)


def has(text, asked):
    """How much of an asked text a line's own text has"""
    return min(1.0, found(key(text), key(asked)) / max(1, len(key(asked))))


def reader():
    """-> read(grey picture) -> [[x0, y0, x1, y1, text], ...]"""
    from rapidocr import RapidOCR
    engine = RapidOCR(params={'Global.log_level': 'error', 'Global.use_cls': False, 'Det.limit_side_len': 1088, 'Det.limit_type': 'max'})

    def read(img):
        r = engine(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        h, w = img.shape
        out = []
        for b, t, s in zip(r.boxes if r.boxes is not None else [], r.txts or [], r.scores or []):
            xs, ys = [float(p[0]) for p in b], [float(p[1]) for p in b]
            if s >= 0.6:
                out.append([max(0, int(min(xs))), max(0, int(min(ys))), min(w, math.ceil(max(xs))), min(h, math.ceil(max(ys))), t.strip()])
        return out
    return read


def lay(P, n, rows, lifted, top):
    """The rows of frame n that lift.py took captions off (lifted = theirs of every frame, from row `top` on) into the planes P of the rows (from, to): the line goes off that video"""
    if lifted:
        lo, hi = rows
        a, z = max(lo, top), min(hi, top + lifted[n][0].shape[0])
        for p, q, s in zip(P, lifted[n], (1, 2, 2)):
            if a < z:
                p[(a - lo) // s:(z - lo) // s] = q[(a - top) // s:(z - top) // s]


def look(path, fmt, V, need, rows, lifted=(), top=0):
    """The rows (from, to) of the frames `need` -> {frame: RGB}"""
    lo, hi = rows
    got, last = {}, max(need, default=-1)
    for n, b in enumerate(frames(path, fmt, V, rows)):
        if n > last:
            break
        if n not in need:
            continue
        P = planes(b, V['w'], hi - lo)
        lay(P, n, rows, lifted, top)
        got[n] = np.clip(rgb(P, V) + 0.5, 0, 255).astype(np.uint8)
    return got


def letters(F, box, k, narrow):
    """Which pixels of the frames F are letters, inside the boxes of their lines"""
    up = np.stack(heal._each(lambda f: heal.above(f, (heal.OUT[1] if narrow else heal.OUT[0]) * k), F))
    return box & (np.median(up, axis=0) > RISE)


def holes(L, lines):
    """The most of one line in which no letter was found, in pieces a little wider than it is high"""
    out = 0.0
    for x0, y0, x1, y1, _ in lines:
        w, cols = max(4, int(1.2 * (y1 - y0))), L[y0:y1, x0:x1].sum(0)
        if len(cols) > w:
            out = max(out, float((np.convolve(cols, np.ones(w), 'valid') < 0.03 * w * (y1 - y0)).mean()))
    return out


def model(F, asked, k, read):
    """The line that the frames F (n, h, w, 3) have in common, when its words are asked ones -> (heal's model, its first row in F, the lines read) or why not"""
    if len(F) < heal.LIMITS['frames']:
        return f'only {len(F)} frames show the line'
    stays = np.percentile(F.min(-1), heal.SHARE, axis=0)
    light = stays > heal.LIGHT
    lines, cover = pick(read(stays.astype(np.uint8)), asked, light)
    if cover < COVER:
        return f'{round(cover * 100)} % of its words stand in the light that stays'
    grow, box = round(4 * k) + 1, np.zeros(light.shape, bool)
    for x0, y0, x1, y1, _ in lines:
        box[max(0, y0 - grow):y1 + grow, max(0, x0 - grow):x1 + grow] = True
    room = round((heal.PAD + heal.WIDE['reach']) * k) + 8
    a, b = max(0, min(l[1] for l in lines) - room) & ~1, min(len(light), max(l[3] for l in lines) + room) & ~1
    F, own, why = F[:, a:b], [[x0, y0 - a, x1, y1 - a, t] for x0, y0, x1, y1, t in lines], ''
    for narrow in (False, True):                    # the second look is for a line whose ground is light in every scene
        L = letters(F, (light & box)[a:b], k, narrow)
        rows, gone = np.flatnonzero(L.any(1)), holes(L, own)
        if not len(rows) or gone > HOLES:
            why = f'its letters cannot be told from the ground on {round(gone * 100)} % of a line'
            continue
        m = heal._model(F, L, k, (False, False), (int(rows[0]), int(rows[-1]) + 1, int(L.sum())))
        if not m.get('why'):
            return m, a, lines
        why = m['why']
    return why


def sample(parts, most):
    """At most so many frames over all parts, evenly, some of each"""
    total, out = sum(p['b'] - p['a'] for p in parts), set()
    for p in parts:
        size = p['b'] - p['a']
        n = min(size, max(3, round(most * size / total)))
        out |= {p['a'] + int((i + 0.5) * size / n) for i in range(n)}
    return sorted(out)


def gaps(p, ns, on, fps):
    """The stretches of a part on whose sampled frames ns the line does not stand, long enough for another one"""
    out, run = [], []
    for i, n in enumerate([*ns, None]):
        if n is not None and on[n] is False:
            run.append(i)
            continue
        if run:
            a = p['a'] if not run[0] else (ns[run[0] - 1] + ns[run[0]]) // 2 + 1
            b = p['b'] if n is None else (ns[run[-1]] + n) // 2 + 1
            if b - a >= MORE * fps * (1 if len(run) > 1 else 2):
                out.append({**p, 'a': a, 'b': b})
        run = []
    return out


def line(F, texts, k, read):
    """-> (the Line all frames F have in common, its text), or why there is none: light letters first, then dark ones, which are light on the negative"""
    why = model(F, texts, k, read)
    for dark in (False, True):
        m = why if not dark else model(255 - F, texts, k, read)
        if not isinstance(m, str):
            L = Line(*m[:2], dark)
            L.text = ' '.join(l[4] for l in m[2])
            L.still(F[:, L.top:L.top + L.h], k)
            return L
    return why


def search(see, parts, fps, k, read):
    """The lines of one place of the picture. see(frames) -> its rows of them, parts = [{ask, a, b: frames, text}, ...] -> [(Line in those rows, the parts it stands in)], [(part, why there is none)]"""
    lines, left = [], []
    rows = lambda L, F, i: F[i, L.top:L.top + L.h].astype(np.float32)

    def bare(ns):
        """Those rows without the lines that are known by now"""
        F = see(ns)

        def one(i):
            for L, _ in lines:
                F[i, L.top:L.top + L.h] = L.rough(rows(L, F, i), ns[i] in L.near) + 0.5
        if lines:
            heal._each(one, range(len(ns)))
        return F

    for _ in range(ROUNDS):
        if not parts or len(lines) == LINES:
            break
        pool, used = sample(parts, heal.SAMPLES), parts
        every = F = bare(pool)
        L = line(F, [p['text'] for p in used], k, read)
        if isinstance(L, str) and len(parts) > 1:       # nothing they all have: the longest alone
            used = [max(parts, key=lambda p: p['b'] - p['a'])]
            F = bare(sample(used, ALONE))
            L = line(F, [used[0]['text']], k, read)
        rest = [p for p in parts if p not in used]
        if isinstance(L, str):
            left, parts = left + [(p, L) for p in used], rest
            continue
        on = dict(zip(pool, heal._each(lambda i: L.stands(*L.strength(rows(L, every, i))), range(len(pool)))))
        own, others = [], []
        for p in parts:
            ns = [n for n in pool if p['a'] <= n < p['b']]
            if has(L.text, p['text']) < COVER or not any(on[n] is not False for n in ns):
                others.append(p)
                continue
            own.append(p)
            others += gaps(p, ns, on, fps)
        if not own:
            left, parts = left + [(p, 'no frame shows the line that was read') for p in used], rest
            continue
        here = [i for i, n in enumerate(pool) if on[n] is not False and any(p['a'] <= n < p['b'] for p in own)]
        if used is not parts or len(here) < len(pool):          # once more, from every frame that shows it and from no other
            again = line(every[here], [L.text], k, read)
            if not isinstance(again, str):
                L, F = again, every[here]
        why = tried(L, F[:, L.top:L.top + L.h], k)
        if why:
            left, parts = left + [(p, why) for p in own], others
            continue
        off = round((AWAY + LEAD) * fps)
        L.near = {n for p in own for n in range(p['a'] - off, p['b'] + off)}
        lines.append((L, own))
        parts = others
    return lines, left + [(p, 'more lines than are looked for') for p in parts]


def learn(path, fmt, V, asks, count, lifted=(), top=0, read=None):
    """The lines that stand where they were asked for, from frames of the file -> [Line, ...], for each ask {'lines', 'cover', 'left': [(first frame, the one after the last, why), ...]}"""
    H, fps, k, read = V['h'], V['fps'], V['w'] / 1080, read or reader()
    places, lines, asked = [], [], [{'lines': [], 'cover': 0.0, 'left': []} for _ in asks]
    for i in sorted(range(len(asks)), key=lambda i: asks[i]['rows'][0]):
        y0, y1 = asks[i]['rows']
        lo, hi = int(max(0, y0 - ROOM) / 1000 * H) & ~1, min(H, math.ceil(min(1000, y1 + ROOM) / 1000 * H) + 1 & ~1)
        if places and lo < places[-1][1]:
            places[-1] = [places[-1][0], max(hi, places[-1][1]), places[-1][2] + [i]]
        else:
            places.append([lo, hi, [i]])
    for lo, hi, which in places:
        parts, got = [], {}
        for i in which:
            for a, b in asks[i]['times']:
                off = AWAY if b - a > 6 * AWAY else 0
                a, b = max(0, math.ceil((a + off) * fps)), min(count, int((b - off) * fps) + 1)
                if a < b:
                    parts.append({'ask': i, 'a': a, 'b': b, 'text': asks[i]['text']})

        def see(ns):
            more = {n for n in ns if n not in got}
            if more:
                got.update(look(path, fmt, V, more, (lo, hi), lifted, top))
            return np.stack([got[min(got, key=lambda m: abs(m - n)) if n not in got else n] for n in ns])       # (a frame past the last one that can be read: the last one)

        found_, left = search(see, parts, fps, k, read)
        for L, own in found_:
            L.top += lo
            for i in sorted({p['ask'] for p in own}):
                asked[i]['lines'].append(len(lines))
            lines.append(L)
        for p, why in left:
            asked[p['ask']]['left'].append((p['a'], p['b'], why if words(see([p['a'] + (p['b'] - p['a']) // 3, p['a'] + (p['b'] - p['a']) * 2 // 3]), p['text'], read) else ''))
    for i, q in enumerate(asked):
        q['cover'] = round(has(' '.join(lines[j].text for j in q['lines']), asks[i]['text']), 2) if q['lines'] else 0.0
    return lines, asked


def words(F, asked, read):
    """Does any of these frames have the asked words at all"""
    return any(has(' '.join(l[4] for l in read(f.mean(-1).astype(np.uint8))), asked) >= 0.3 for f in F)


def report(lines, asked, V):
    """What became of every ask, once the video is written: the seconds of its time from which no line went"""
    t, out = lambda n: round(n / V['fps'], 3), []
    for q in asked:
        rest = [(a, b, why) for a, b, why in q['left'] if why]
        got = {'ok': bool(q['lines']) and not rest, 'lines': q['lines'], 'cover': q['cover']}
        if rest:
            got.update(rest=[[t(a), t(b)] for a, b, _ in rest], why=rest[0][2])
        elif not q['lines']:
            got['why'] = 'nobody reads it there'
        out.append(got)
    return {'lines': [L.answer(V) for L in lines], 'asked': out}


def tried(L, F, k):
    """The model on some of its frames: how much of the line it leaves there -> why it is not good enough, or nothing"""
    left, mean, n = [], 0.0, 0
    for f in F[::max(1, -(-len(F) // MATCH))].astype(np.float32):
        g, like = L.strength(f)
        if L.stands(g, like) is False or g is not None and g < heal.SHOWN:
            continue
        f, after = L.clean(f, tell=True)
        if g is not None:
            left.append(abs(after) / g)
        y = f.mean(-1)
        mean, n = mean + y - heal._blur(y[None], 6 * k)[0], n + 1          # the scenes go under in the mean, what is the same on all of them stays
    if not n:
        return 'it shows on none of its frames'
    mean, M = mean / n, L.m['M']
    beside = heal._grow(M, *[round(12 * k)] * 4) & ~heal._grow(M, *[round(3 * k)] * 4)
    size = lambda q: float(np.sqrt((mean[q] ** 2).mean())) if q.any() else 0.0
    L.left, L.trace = round(float(np.median(left)), 3) if left else 0.0, [round(size(M), 1), round(size(beside), 1)]
    if L.left > LEFT:
        return f'{round(L.left * 100)} % of the line would still show'
    if L.trace[0] > TRACE[0] and L.trace[0] > TRACE[1] * L.trace[1]:
        return f'its letters would leave a trace of {L.trace[0]} grey levels'


def measure(path, fmt, V, lines, lifted=(), top=0, threads=4):
    """How strongly each line shows on every frame of the video, and from that what goes off which of them (Line.decide): one more look at their rows, so that a frame is judged with those round it"""
    if not lines:
        return
    lo, hi = min(L.top for L in lines) & ~1, max(L.top + L.h for L in lines) + 1 & ~1

    def one(n, b):
        P = planes(b, V['w'], hi - lo)
        lay(P, n, (lo, hi), lifted, top)
        return [L.gauge(n, P, lo, V) for L in lines]

    seen = []
    with concurrent.futures.ThreadPoolExecutor(threads) as ex:
        wait = collections.deque()
        for n, b in enumerate(frames(path, fmt, V, (lo, hi))):
            wait.append(ex.submit(one, n, b))
            if len(wait) > 8 * threads:
                seen.append(wait.popleft().result())
        seen += [w.result() for w in wait]
    for L, row in zip(lines, zip(*seen)):
        L.decide(row, V['fps'])
