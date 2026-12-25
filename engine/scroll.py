#!/usr/bin/env python3
"""A page that is scrolled: how far each frame has moved, so that what a caption hides is taken from the frame where the page has moved on (lift.py).

Why (2026-12-25): over the screen of an app the letters of a caption hid words and things that no nearby frame shows. The lift looks where other captions
stand at the same place, or a hand's breadth on; on a page that is scrolled what was under the letters stands a line higher a second later, whole, and it
painted over it instead ("Navy Cardigan" kept half its letters, a shirt its smears). A quick scroll changes the small picture as much as a cut does, so
every frame of it was a shot of its own, and nothing was looked up at all.
A page moves as one piece: one number a frame. So the way between two frames far apart is known to a part of a pixel, and nothing has to be bent.

step() finds that number. What stands still over a page (the fine print, a header, a bar at the foot) is half of all the edges there: they are left out
first, the others must agree on one way, and no other way may come near it. A film (a hand, a face, a street) has none, and gets no page.
"""
import numpy as np

POINTS = 4000               # places with an edge that are compared, at most
EDGE, SAME = 12, 7          # grey levels: an edge, and how close the two frames must be there (at half the size)
FAR = 0.45                  # a page moves by at most this share of the rows between two frames
STILL = 0.93                # so many of the edges where they were: the page stands
MOST, CLEAR = 0.3, 1.9     # the share of the other edges that moves together, and how far ahead of every other way
KEY = 60                    # rows after which the next frame is what the others are measured against
APART, OFTEN = 16, 0.7      # rows the page must have moved between two looks at what stands still over it, and in how many of the looks its edges are there
PAGE = 150                  # it is a page when it moves by so many rows (1080 wide) in one piece: a camera makes 130 at most (20 videos), a scrolled app 170 to 3000
FEW = 200                   # fewer places with an edge say nothing


def places(y, known):
    """Rows and columns where the picture has an edge along a column and is known (at half the size)"""
    a, d = y.astype(np.int16), np.zeros(y.shape, bool)
    d[1:-1] = (np.abs(a[2:] - a[:-2]) > EDGE) & known[1:-1] & known[2:] & known[:-2]
    return np.nonzero(d)


def some(r, c, most=POINTS):
    if len(r) <= most:
        return r, c
    at = np.linspace(0, len(r) - 1, most).astype(int)
    return r[at], c[at]


def step(a, ka, b, kb, guess=None, span=4):
    """How many rows the page has moved from frame a to frame b (brightness and where it is known, all at half the size; a guess: only as far as span round it)
    -> the rows (or the half of one), 0 when it stands, or None when nothing moves as one piece"""
    r, c = places(a, ka)
    if len(r) < FEW:
        return None
    v, seen = a[r, c].astype(np.int16), kb[r, c]
    still = seen & (np.abs(b[r, c].astype(np.int16) - v) <= SAME)
    if (guess is None or abs(guess) <= span) and still.sum() > STILL * max(1, seen.sum()):
        return 0
    r, c = some(r[~still], c[~still])
    v, rows = a[r, c].astype(np.int16), a.shape[0]
    if len(r) < FEW:
        return None
    def agree(ds, of=1, half=0):
        """The share of the places (every of-th) that stand each of ds rows further down on the other frame (half: between that row and the next one)"""
        ds = np.asarray(ds)
        to = r[None, ::of] + ds[:, None]
        ok = (to >= 0) & (to < rows - half)
        at = np.where(ok, to, 0) * a.shape[1] + c[None, ::of]
        ok &= clear[at]
        there = far_[at]
        if half:
            ok &= clear[at + a.shape[1] * ok]
            there = (there + far_[at + a.shape[1] * ok] + 1) >> 1
        n = ok.sum(1)
        good = ((np.abs(there - v[None, ::of]) <= SAME) & ok).sum(1) / np.maximum(n, 1)
        return np.where(n < max(FEW / 2 / of, 0.2 * to.shape[1]), 0.0, good)

    clear, far_ = kb.ravel(), b.ravel().astype(np.int16)
    ds = np.arange(-int(rows * FAR), int(rows * FAR) + 1) if guess is None else np.arange(guess - span, guess + span + 1)
    ds = ds[ds != 0]
    first = agree(ds, 5 if guess is None else 1)            # a fifth of the places first, then the best few ways with all of them
    tries = np.unique(ds[np.argsort(-first)[:4]][:, None] + np.array([-1, 0, 1]))
    tries = tries[tries != 0]
    all_ = agree(tries)
    best, most = int(tries[all_.argmax()]), float(all_.max())
    rest = np.where(np.abs(ds - best) > 4, first, 0)
    other = float(agree([ds[rest.argmax()]])[0]) if rest.any() else 0.0
    half = agree([best - 1, best], 1, 1)                    # a page that has moved by half a row looks like neither
    share = max(most, float(half.max()))
    if share < MOST or share < CLEAR * other or most <= 1.2 * other:
        return None
    return best if most >= share - 0.02 else best - 0.5 + int(half.argmax())


class Page:
    """at[n] = how far down the page stands on frame n (rows, against the first frame of its piece), piece[n] = frames whose places can be compared"""

    def __init__(self, half, known, used, run=map):
        N = len(half)
        pairs = [n for n in range(N - 1) if used[n] and used[n + 1]]
        self.half, self.known, far = half, known, PAGE * next((h.shape[1] for h in half if h is not None), 0) / 540
        moved = dict(zip(pairs, run(lambda n: step(half[n], known(n), half[n + 1], known(n + 1)), pairs)))
        self.at, self.piece, self.moved, self.live = np.zeros(N, int), np.zeros(N, int), np.zeros(N, bool), np.zeros(N, bool)
        for n in range(1, N):
            d = moved.get(n - 1)
            self.piece[n] = self.piece[n - 1] + (d is None)
            self.at[n] = 0 if d is None else self.at[n - 1] + int(2 * d)
        for p in np.unique(self.piece):
            here = np.nonzero(self.piece == p)[0]
            self.live[here] = np.ptp(self.at[here]) >= far
            self.at[here] = self.exact(here) if self.live[here[0]] else 0
        self.moved[1:] = np.diff(self.at) * (np.diff(self.piece) == 0) != 0         # the frame before it was the same page, a little higher or lower: no cut between them
        self.over = {}

    def exact(self, frames):
        """Where the page stands on the frames of one piece, each measured against one that is further off: a page that creeps looks as if it stood from
        frame to frame, and parts of a row add up"""
        at, g = {frames[0]: 0}, frames[0]
        for n in frames[1:]:
            at[n] = at[n - 1] + int(self.at[n] - self.at[n - 1])
            d = step(self.half[g], self.known(g), self.half[n], self.known(n), (at[n] - at[g]) // 2, 3)
            if d is not None:
                at[n] = at[g] + int(2 * d)
            if d is None or abs(at[n] - at[g]) > KEY:
                g = n
        return [at[n] for n in frames]

    def apart(self, n, g):
        """Are frames n and g the same page at two places?"""
        return self.piece[n] == self.piece[g] and self.at[n] != self.at[g]

    def turns(self, n):
        """Is frame n a page that moves at all?"""
        return bool(self.live[n])

    def stuck(self, n, cv2):
        """What stands still over the page of frame n: small print, a bar (at half the size). Its edges are where they were wherever the page has moved to"""
        p = int(self.piece[n])
        if p not in self.over:
            seen, last = [], None
            for g in np.nonzero(self.piece == p)[0]:
                if last is None or abs(self.at[g] - last) >= APART:
                    seen.append(g)
                    last = self.at[g]
            many = np.zeros(self.half[n].shape, np.uint8)
            seen = seen[::max(1, len(seen) // 24)][:32]
            for g in seen:
                a = self.half[g].astype(np.int16)
                many[1:-1] += np.abs(a[2:] - a[:-2]) > EDGE
            here = (many >= max(4, OFTEN * len(seen))).astype(np.uint8)
            self.over[p] = cv2.dilate(here, np.ones((7, 7), np.uint8)) > 0
        return self.over[p]

    def between(self, n, g, F):
        """How far the page has moved from frame n to frame g, looked at once more between the two themselves (F = the whole frames) -> rows with a part of a row, or None"""
        a, b, ka, kb = self.half[n], self.half[g], self.known(n), self.known(g)
        d = step(a, ka, b, kb, int(round((self.at[g] - self.at[n]) / 2)), 3 + abs(g - n) // 10)
        if d is None:
            return None
        d2 = int(2 * d)
        r, c = places(a, ka)
        r, c = some(*(z[np.abs(b[r, c].astype(np.int16) - a[r, c]) > SAME] for z in (r, c)))
        r, c, A, B, off = r * 2, c * 2, F[n], F[g], {}
        for e in range(-3, 4):
            to = r + d2 + e
            ok = (to >= 0) & (to < A.shape[0])
            ok[ok] = kb[to[ok] // 2, c[ok] // 2]
            off[e] = float(np.minimum(np.abs(B[to[ok], c[ok]].astype(np.int16) - A[r[ok], c[ok]]), 40).mean()) if ok.sum() > FEW / 2 else 99.0
        e = min(range(-2, 3), key=off.get)
        bend = off[e - 1] - 2 * off[e] + off[e + 1]
        return d2 + e + (float(np.clip((off[e - 1] - off[e + 1]) / (2 * bend), -0.5, 0.5)) if bend > 1e-3 else 0.0)
