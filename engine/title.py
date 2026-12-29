"""Take a title (a headline, a sticker's or a price plate's words) that stands on a calm ground off a video, stroke by stroke: the part of engine/lift.py for big letters.

Why (2026-12-25, the caller's cleaner): on the opening picture of a product ad, a few things laid out over a blurred photo with a title above them, the model that
erases text left the title and erased a lipstick, or took the title and half of a pair of sunglasses with it. Behind such a title nothing has to be found again:
the ground is a blur, a colour or a slow light, and what stands between the letters says what is under them. Only the letters' own pixels change here, so a
thing beside them stays as it is.

    asks = [{"rows": [y0, y1] thousandths where it was seen, "times": [[from, to], ...] seconds when, "shot": [from, to] the shot it is in, "text": what it says}, ...]
    -> {"asked": [{ok, why, text, rows, cols (thousandths: the words), shown: [from, to] seconds it is gone from, calm: [round, between, share], left}, ...]}
in the order of the asks. A title is taken off whole or not at all.

How: the reader (lines.py) says where the words stand and when. In every frame of that time the ground is laid from what stands round the words, everything that is off
it by more than a few grey levels is a letter, its outline, its shadow or its plate, and with what is now seen between the letters the ground is laid again, finer. What is
off the ground but stands mostly outside the words is another thing: it stays, and the ground is not taken from it, nor from other words nearby. Last the letters are painted
with the ground. A title that fades in or out goes there too, from the first frame on which what stands in its place is shaped like it
to the last one, and on every frame between them: a flash of light hides it for a frame or two. A title that stands still goes from the same pixels on every frame:
one of its words that a flower or a coat comes to touch is that thing's by its colours, and stayed on the picture (one title in seven, for the last few frames).
A ground that is not calm (houses, leaves, a pattern, the edge of a coat) cannot be guessed so: there, and where a title can still be read afterwards, what is behind the words is
drawn by a model once and laid into every frame (redraw.py, `drawn` = how many frames were drawn). When that does not fit either, the title is left alone."""
import difflib, math, re, unicodedata

import cv2
import numpy as np

SIDE = 60               # pixels at 1080 round the words that are looked at
ROOM = 0.45             # of a line's height: how far its outline, its shadow or its plate may reach outside the reader's box
STEPS = (48, 24, 12, 7) # grey levels off the ground (colours count half as much again), from the first guess of it to the last
GROW = 5                # pixels at 1080 round a letter that go with it: its soft edge and the encoder's ringing
SELF = 12               # half pixels at 1080: a piece no further than this from its letters, and not at the edge of their place, is their own edge. The words of an end card grow, and a frame is up to a tenth of the title's time
#                         from the last look at it: the tips of the T and the Z, 8 to 9.6 off, stayed as two sparks on the last frames. A leaf reaches 12 to 22
MINE = 0.8              # what stands out is the title's when at least this share of it lies where the words are: a leaf that only reaches in is another thing
ROUND, BETWEEN = 9.5, 7.05     # the most a ground may be off its own slow course, in grey levels, right round the words (three fifths of the pixels: a thing may stand on one
#                         side) and close to the letters (four fifths)
BESIDE, SLOW = 40, 40   # pixels at 1080: how far round the words is right round them, and how slow the course is there
CLOSE, FINE = 24, 12    # and close to the letters
LOOKS = 5               # frames a title is tried on
WRONG = 0.25            # share of a line's letters the reader may get wrong
AWAY = 130              # thousandths the asked rows may be off
EARLY, CUT, PAST = 0.5, 0.1, 0.25    # seconds before and after the reader saw it in which it may fade; how far outside its shot: the caller's cuts are that exact, and a whip
#                         carries a title a few frames further (7 at most in 55), unless it goes on standing there: then it is the next shot's
LIKE = 0.6              # and how alike what stands there then is to the title (1 = the same shape)
CRISP = 5               # pixels at 1080: how fine its edges are compared. In a flash the letters are 0.2 like by their light and 0.98 by their edges; another picture is 0.06 at most
GONE, FAR = 0.3, 14     # the reader is told of a line up to a frame past the cut: what is not even so much like it there, on a picture this many grey levels from its own, is the next shot
CRUMBS = 0.25           # of what stands there then, on the pixels of the letters: 0.4 in three titles that fade, 0.11 for a logo on the next shot
STILL = 0.6             # it stands still between two looks at it when their letters share this much of their pixels
LOST = 0.3              # seconds it may be lost to sight before the reader found it, or after: in a flash of light its letters are as light as the ground, and it still stands there
SEEN, NEXT = 0.12, 0.17 # seconds inside its shot a line must be seen to count; and how long before and after it was read its place is still its place (the reader looks six times a second)
ASKS = 40


def glue(t):
    return re.sub(r'[^0-9a-z$€£%]+', '', unicodedata.normalize('NFKD', str(t).lower()).encode('ascii', 'ignore').decode())


def says(line, text):
    """Is the line one of the text's? Letters the reader got wrong are forgiven up to WRONG of them"""
    a, b = glue(line), glue(text)
    if len(a) < 3 or not b:
        return bool(a) and a == b
    if a in b:
        return True
    return len(a) >= 4 and any(difflib.SequenceMatcher(None, a, b[i:i + len(a)], autojunk=False).ratio() >= 1 - WRONG for i in range(max(1, len(b) - len(a) + 1)))


def again(line, lines, text):
    """Are the line's words said by another line of the title at the same time, in another place, and once only in the text? Then they are a price tag's or a sticker's"""
    a = glue(line[10])
    return glue(text).count(a) < 2 and any(
        len(glue(l[10])) > len(a) and a in glue(l[10]) and min(l[1], line[1]) - max(l[0], line[0]) > SEEN
        and (min(l[3], line[3]) <= max(l[2], line[2]) or min(l[5], line[5]) <= max(l[4], line[4])) for l in lines)


def ground(z, free, rounds=6):
    """The smooth picture through the pixels `free` of a plane: where nothing is known the mean of what is round it, from coarse to fine"""
    h, w = z.shape
    if min(h, w) <= 4 or free.all() or not free.any():
        return np.where(free, z, z[free].mean() if free.any() else z.mean()).astype(np.float32)
    f, half = free.astype(np.float32), ((w + 1) // 2, (h + 1) // 2)
    n, s = (cv2.resize(v, half, interpolation=cv2.INTER_AREA) for v in (f, (z * f).astype(np.float32)))
    out = cv2.resize(ground(s / np.maximum(n, 1e-6), n > 0.02, rounds), (w, h), interpolation=cv2.INTER_LINEAR)
    for _ in range(rounds):
        out = cv2.blur(np.where(free, z, out).astype(np.float32), (3, 3), borderType=cv2.BORDER_REPLICATE)
    return np.where(free, z, out).astype(np.float32)


def _grown(m, r):
    r = int(round(r))
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0 if r >= 1 else m


def _same(a, b, where):
    a, b = a[where], b[where]
    return float((a * b).sum() / max(1e-3, math.sqrt(float((a * a).sum()) * float((b * b).sum()))))


def _to(m, shape):
    return cv2.resize(m.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST) > 0


class Title:
    """The words of one ask. boxes = [(from, to, x0, x1, y0, y1)] of its lines, in frames and pixels, beside = other words' boxes; first, last = the frames it may stand on"""

    def __init__(self, boxes, beside, first, last, V):
        self.k, self.first, self.last, self.boxes, self.others, self.known, self.looks, self.held = V['w'] / 1080, first, last, boxes, beside, {}, [], {}
        self.sure, self.near = (min(b[0] for b in boxes), max(b[1] for b in boxes) - 1), int(math.ceil(NEXT * V['fps']))
        # as far as the place of the largest letters reaches (ROOM) and the ground right round it: no ground was left round words 155 pixels tall, and a grey box
        # stood in their place on the last frames of an end card
        side, (w, h) = max(SIDE * self.k, ROOM * max(b[5] - b[4] for b in boxes) + BESIDE * self.k), (V['w'], V['h'])
        even = lambda v, m: max(0, min(m, int(v) // 2 * 2))
        self.x0, self.x1 = even(min(b[2] for b in boxes) - side, w), even(max(b[3] for b in boxes) + side + 1, w)
        self.y0, self.y1 = even(min(b[4] for b in boxes) - side, h), even(max(b[5] for b in boxes) + side + 1, h)
        self.size = ((self.y1 - self.y0) // 2, (self.x1 - self.x0) // 2)

    def place(self, n):
        """Where the words may stand on frame n, a moment before and after too (they may be moving), with room round them; where they were read; and where
        other words stand -> three masks at half the size"""
        n = max(self.sure[0], min(self.sure[1], n))
        at = tuple(tuple(i for i, b in enumerate(v) if b[0] - near <= n < b[1] + near) for v, near in ((self.boxes, self.near), (self.boxes, 0), (self.others, self.near)))
        if at not in self.known:
            words = self.mask([self.boxes[i] for i in at[0]], ROOM)
            self.known[at] = words, self.mask([self.boxes[i] for i in at[1]]), self.mask([self.others[i] for i in at[2]], ROOM) & ~words
        return self.known[at]

    def mask(self, boxes, room=0):
        m = np.zeros(self.size, bool)
        for _, _, a, b, c, d in boxes:
            r = room * (d - c)
            y0, y1, x0, x1 = (max(0, int(round(v / 2))) for v in (c - r - self.y0, d + r - self.y0, a - r - self.x0, b + r - self.x0))
            m[y0:y1, x0:x1] = True
        return m

    def cut(self, P):
        """Its part of a frame's planes, to write into"""
        a, b, c, d = self.x0, self.x1, self.y0, self.y1
        return [P[0][c:d, a:b], P[1][c // 2:d // 2, a // 2:b // 2], P[2][c // 2:d // 2, a // 2:b // 2]]

    def half(self, Z):
        """That part with the light at half the size, as the colours are"""
        return [cv2.resize(Z[0].astype(np.float32), Z[1].shape[::-1], interpolation=cv2.INTER_AREA), Z[1].astype(np.float32), Z[2].astype(np.float32)]

    def letters(self, S, n):
        """-> (what has to be painted on frame n, what is another thing, how far the light is off the ground)"""
        words, core, beside = self.place(n)
        free = ~words & ~beside
        for step in STEPS:
            G = [ground(s, free) for s in S]
            thing = np.maximum(np.abs(S[0] - G[0]), 1.5 * np.maximum(np.abs(S[1] - G[1]), np.abs(S[2] - G[2]))) > step
            # what an outline closes in is the letter, be it as light as the ground: only what is joined to the picture round the words is ground
            count, isle = cv2.connectedComponents((~thing).astype(np.uint8), connectivity=4)
            out = np.bincount(isle[~words & ~thing], minlength=count) > 0
            out[0] = False
            thing = ~out[isle]
            free = ~_grown(thing, 2 * self.k) & ~beside
        count, isle, st, _ = cv2.connectedComponentsWithStats(_grown(thing, 1).astype(np.uint8))
        some = lambda m: np.bincount(isle[m], minlength=count)
        inside = some(words)
        mine = (inside >= MINE * st[:, 4]) & ((some(core) > 0) | (inside == st[:, 4]))        # a head that looks into the words' place from below is no letter
        mine[0] = False
        paint = _grown(mine[isle] & words, GROW * self.k / 2)
        return paint, (_grown(thing & ~mine[isle], 2) | beside) & ~paint, S[0] - G[0]

    def calm(self, S, n, paint, other):
        """How far the picture is off its own slow course right round the words and close to the letters, in grey levels; and the share of the words' place to be painted"""
        words = self.place(n)[0]

        def rough(seen, where, wide, q):
            if where.sum() < 100 * self.k ** 2:
                return 99.0
            blur = lambda v: cv2.GaussianBlur(v, (0, 0), wide * self.k / 2)
            by = np.maximum(blur(seen.astype(np.float32)), 1e-3)
            return float(np.percentile(np.max([np.abs(s - blur(s * seen) / by) for s in S], 0)[where], q))
        out, near = ~words & ~other, ~paint & ~other
        return (rough(out, out & _grown(words, BESIDE * self.k / 2), SLOW, 60), rough(near, near & _grown(paint, CLOSE * self.k / 2), FINE, 80), float(paint.sum() / max(1, words.sum())))

    def look(self, S, n, paint, light):
        """Remember how it looks on frame n"""
        if paint.any():
            self.looks.append((n, paint, light, self.crisp(S), self.flat(S)))

    def flat(self, S):
        return [cv2.blur(s, (9, 9)) for s in S]

    def crisp(self, S):
        return S[0] - cv2.GaussianBlur(S[0], (0, 0), CRISP * self.k / 2)

    def like(self, S, n):
        """How much what stands in the words' place on frame n, before or after its sure ones, is like the title: by its light, or by its edges when a flash has taken the light"""
        return max(self.light(self.letters(S, n)[2], n), self.edges(S, n)) if self.looks else 0.0

    def light(self, light, n):
        return _same(light, self.looks[0 if 2 * n < sum(self.sure) else -1][2], self.place(n)[0])

    def edges(self, S, n):
        look = min(self.looks, key=lambda v: abs(v[0] - n))
        return _same(self.crisp(S), look[3], _grown(look[1], CRISP * self.k / 2))

    def far(self, S, n):
        """How far the picture on frame n is from the one the title was looked at on, in grey levels: what seven tenths of it are off by at least"""
        flat = self.looks[0 if 2 * n < sum(self.sure) else -1][4]
        return float(np.percentile(np.max([np.abs(a - b) * c for a, b, c in zip(self.flat(S), flat, (1, 1.5, 1.5))], 0), 30))

    def over(self, S, n):
        """Is frame n the next shot's already? Not when the ground is as calm as before and crumbs of letters stand about where they stood: the title fades into white there"""
        paint, other, light = self.letters(S, n)
        if max(self.light(light, n), self.edges(S, n)) >= GONE or self.far(S, n) < FAR:
            return False
        ink = self.ink(n)
        return not (ink and self.quiet(self.calm(S, n, paint, other)) and (paint & _grown(ink[0], 2)).sum() >= CRUMBS * paint.sum())

    def quiet(self, calm):
        return calm[0] <= ROUND and calm[1] <= BETWEEN

    def ink(self, n):
        """The pixels its letters stand on at frame n as far as the looks at it tell -> (them, whether it stands still there), or None: it moves"""
        i = sum(v[0] <= n for v in self.looks)
        if i not in self.held:
            sure = 0 < i < len(self.looks)
            near = self.looks[i - 1:i + 1] if sure else self.looks[:2] if not i else self.looks[-2:]
            share = lambda a, b: (a & b).sum() / max(1, (a | b).sum())
            if len(near) == 2 and share(near[0][1], near[1][1]) >= STILL:       # what only one look took for a letter may have been a leaf that blew by
                alike = [v[1] for v in self.looks if min(share(v[1], w[1]) for w in near) >= STILL]
                self.held[i] = (np.sum(alike, 0) >= 2) & _grown(self.mask(self.boxes), GROW * self.k), True
            else:
                self.held[i] = None if sure or not near else (near[0 if not i else -1][1], False)
        return self.held[i]

    def stands(self, edge, fps):
        """first and last = the outermost frames before and after the sure ones on which what stands there is shaped like it; or fewer than the sure ones, when the picture
        has changed by then. edge = {frame: its part of it at half the size}"""
        at = lambda n: [z.astype(np.float32) for z in edge[n]]
        for way, end in (-1, 0), (1, 1):
            last = self.last if end else self.first
            seen = n = self.sure[end]
            while n != last and (n - seen) * way <= LOST * fps:
                n += way
                if n in edge and self.like(at(n), n) >= LIKE:
                    seen = n
            while seen in edge and abs(seen - self.sure[end]) < self.near and self.looks and self.over(at(seen), seen):
                seen -= way
            if seen == last and (last - self.cuts[end]) * way > 0:       # it goes on standing there: the next shot's
                seen = self.cuts[end]
            self.first, self.last = (self.first, seen) if end else (seen, self.last)

    def off(self, n, P, V=None):
        """The title off frame n, in its planes P"""
        if self.first <= n <= self.last:
            self.clean(self.cut(P), n)

    def apart(self, paint, ink, words):
        """A title that stands still: its letters where they always are. What has run together with them on this frame is a thing under them, and it stays, unless it is a part
        of the title: a plate, which every look at it found, a word that came later, where the reader read one and a look found it too, or the edge of a letter that grew (SELF)"""
        near = _grown(ink, GROW * self.k)
        rest = cv2.morphologyEx((paint & ~near).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, isle = cv2.connectedComponents(rest)
        size = np.maximum(1, np.bincount(isle.ravel(), minlength=count))
        share = lambda m: np.bincount(isle[m], minlength=count) / size
        seen, late = np.mean([v[1] for v in self.looks], 0), [b for b in self.boxes if b[0] > self.looks[-1][0]]
        part = (share(seen >= 0.8) > 0.5) | (share(seen > 0) > 0.5) & (share(self.mask(self.boxes)) > 0.5) | (share(self.mask(late)) > 0.5)
        inside = cv2.erode(words.astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=1) > 0
        part |= share(_grown(ink, SELF * self.k) & inside) >= 1
        thing = (share(_grown(near, 2)) > 0) & ~part
        thing[0] = False
        return ink | (paint & (near | ~_grown(thing[isle], 2)))

    def clean(self, Z, n):
        S = self.half(Z)
        paint, other, light = self.letters(S, n)
        ink, still = self.ink(n) or (None, False)
        if still and self.edges(S, n) >= LIKE:
            paint = self.apart(paint, ink, self.place(n)[0])
        elif still and self.light(light, n) >= LIKE:                          # there, but blurred: a zoom begins
            paint = paint | ink
        elif ink is not None and not self.sure[0] <= n <= self.sure[1]:       # faint there, it may show in part only: its whole place goes
            paint = paint | ink & ~other
        if not paint.any():
            return
        over = paint & other        # the letters on another thing: that thing goes on under them, not the ground
        for z in Z:
            m, o, v = (_to(q, z.shape) if z is Z[0] else q for q in (paint, other & ~paint, over))
            s = z.astype(np.float32)
            a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0) * ~o
            g = ground(s, ~(m | o))
            if over.any():
                g = np.where(_grown(v, 2), ground(s, ~m), g)
            z[:] = np.clip(s * (1 - a) + g * a + 0.5, 0, 255).astype(np.uint8)


def bands(asks, lead=EARLY):
    """Where and when the reader has to look for the asked titles: lines.py's bands"""
    spans = [(max(q['shot'][0], a - lead), min(q['shot'][1], b + lead), max(0, q['rows'][0] - AWAY), min(1000, q['rows'][1] + AWAY)) for q in asks for a, b in q['times']]
    at, out = sorted({round(t, 2) for s in spans for t in s[:2]}), []
    for a, b in zip(at, at[1:]):
        on = [s for s in spans if s[0] <= (a + b) / 2 <= s[1]]
        if on and b - a > 0.05:
            rows = [min(s[2] for s in on), max(s[3] for s in on)]
            if out and out[-1][2:] == rows and a - out[-1][1] < 0.02:
                out[-1][1] = b
            else:
                out.append([a, b, *rows])
    return out


def learn(asks, lines, V, count, some, read=None, painter=None, until=math.inf):
    """asks + the reader's lines -> (the titles that can go, what became of each ask). some(numbers, see) -> {number: a frame's planes}, and see(number, planes) of every
    frame up to the last of them; read(light) -> the words the reader finds in a picture; painter() -> redraw.py's paint, and until = when its drawing must be done"""
    X, Y, fps, told, T = V['w'] / 1000, V['h'] / 1000, V['fps'], [], []
    frame = lambda t: max(0, min(count, int(round(t * fps))))
    box = lambda l, s, e: (frame(max(s, l[0])), frame(min(e, l[1])), l[2] * X, l[3] * X, l[4] * Y, l[5] * Y)
    for q in asks:
        s, e = q['shot']
        here = [l for l in lines if min(l[1], e) - max(l[0], s) > SEEN]       # (a line of the shot before is told a moment past the cut)
        mine = [l for l in here if says(l[10], q['text']) and q['rows'][0] - AWAY <= (l[4] + l[5]) / 2 <= q['rows'][1] + AWAY]
        mine = [l for l in mine if not again(l, mine, q['text'])]
        told.append({'ok': False, 'text': q['text'][:60]})
        if not mine:
            told[-1]['why'] = 'nobody read it'
            continue
        a, b = max(s, min(l[0] for l in mine)), min(e, max(l[1] for l in mine))
        t = Title([box(l, s, e) for l in mine], [box(l, s, e) for l in here if l not in mine], frame(max(s - PAST, a - EARLY)), frame(min(e + PAST, b + EARLY)) - 1, V)
        t.cuts = frame(s - CUT), frame(e + CUT) - 1
        t.at = sorted({min(count - 1, frame(a + (b - a) * r)) for r in np.linspace(0.1, 0.9, LOOKS)})
        told[-1].update(rows=[min(l[4] for l in mine), max(l[5] for l in mine)], cols=[min(l[2] for l in mine), max(l[3] for l in mine)])
        T.append((t, told[-1], q))
    edge = {}

    def see(n, P):              # the frames on which it may come and go: only its own part of them, there are many
        for i, (t, _, _) in enumerate(T):
            if t.first <= n < t.sure[0] + t.near or t.sure[1] - t.near < n <= t.last:
                edge.setdefault(i, {})[n] = [np.rint(z).astype(np.uint8) for z in t.half(t.cut(P))]
    F = some(sorted({n for t, _, _ in T for n in (*t.at, t.last)}), see) if T else {}
    good, hard = [], []
    for i, (t, tell, q) in enumerate(T):
        looks, left = [], 0
        for n in t.at:
            S = t.half(t.cut(F[n]))
            paint, other, light = t.letters(S, n)
            looks.append(t.calm(S, n, paint, other))
            t.look(S, n, paint, light)
        t.stands(edge.get(i, {}), fps)
        tell['shown'] = [round(t.first / fps, 3), round((t.last + 1) / fps, 3)]
        tell['calm'] = [round(float(v), 2) for v in np.median(looks, 0)]
        if not t.quiet(tell['calm']):
            tell['why'] = 'no calm ground'
            hard.append((t, tell, q))
            continue
        if read:
            for n in t.at[::2]:
                Z = [z.copy() for z in t.cut(F[n])]
                t.clean(Z, n)
                left = max(left, sum(len(glue(w)) for w in read(cv2.resize(Z[0], None, fx=0.5 / t.k, fy=0.5 / t.k, interpolation=cv2.INTER_AREA)) if says(w, q['text'])))
            tell['left'] = left
            if left > 2:
                tell['why'] = 'it can still be read'
                hard.append((t, tell, q))
                continue
        tell['ok'] = True
        good.append(t)
    if hard and painter:
        try:
            good += drawn(hard, F, V, some, read, painter(), until)
        except Exception as e:              # those that are gone already stay so
            for _, tell, _ in hard:
                if not tell['ok']:
                    tell['why'] += ', and drawing it failed: ' + type(e).__name__
    # in the order of the asks: the caller tells by it which is which
    return sorted(good, key=lambda g: next(i for i, (t, _, _) in enumerate(T) if g is t or getattr(g, 'of', None) is t)), told


def drawn(hard, F, V, some, read, paint, until):
    """Those titles again, with what is behind them drawn (redraw.py) -> the ones that can go"""
    import redraw
    out, room = [], redraw.LONG
    for t, tell, q in hard:                 # one after another: their frames are held in memory
        long = t.last - t.first + 1
        if long > room:
            tell['why'] += ', and too long to draw it'
            continue
        shot = redraw.Shot([b[2:] for b in t.boxes], [b[2:] for b in t.others], V, [F[n] for n in t.at])
        own = {}

        def see(n, P):
            if t.first <= n <= t.last:
                own[n] = shot.own(P)
        some([t.last], see)
        got = shot.run(own, sum(t.sure) // 2, paint, until)
        if isinstance(got, str):
            tell['why'] += ', and ' + got
            continue
        g = redraw.Drawn(shot, t, got[0])
        tell['drawn'], tell['fit'] = got[1], got[2]
        said = []
        for n in t.at[::2] if read else ():
            Z = [z.copy() for z in F[n]]
            g.off(n, Z)
            said += read(cv2.resize(t.cut(Z)[0], None, fx=0.5 / t.k, fy=0.5 / t.k, interpolation=cv2.INTER_AREA))
        tell['left'] = sum(len(glue(w)) for w in said if says(w, q['text']))
        if tell['left'] > 2:
            tell['why'] = 'it can still be read, drawn too'
            continue
        room -= long
        tell['ok'], _ = True, tell.pop('why')
        out.append(g)
    return out
