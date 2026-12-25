"""Captions without a plate: white letters with a black line round them, over the picture itself. lift.py takes them off the way it takes off the ones on a
see-through plate, with this file's pages in the place of its plates.

Why (2026-12-25, the caller's cleaner): 47 of 117 originals of a month have such captions. They went to the model that redraws the picture where it finds
letters: ten minutes for a video of a minute, a grid of outfits in an app came back as a smear, and a hand was painted that is not in the source.

How: such a letter needs no reader to be found. It is a white piece with black all round it (`pieces`), and nothing else in a picture is: over 1800 frames of
six videos a letter's ring was 0.97 to 1 black, the next best thing's under 0.1. So every frame tells by itself which letters stand on it, to the pixel, and
frames with the same letters are a page: it comes and goes on its very frame, also when its words come one by one or slide in. What the reader (lines.py) read
says on which rows captions stand and in which times. A piece as white and as ringed that is something else, a word on a black button of the app, stands on
other rows or beside the middle, and its black goes on beyond a letter's line (`sure`).
How wide the black line is, by direction (a shadow makes it wider below), is measured over the whole video on bright ground (`line_of`). Beyond it such captions
can have a soft shadow: a share of black, the letters' shape blurred. Where a page comes or goes over a picture that stands still, the same pixels with and
without it tell how much (`shade_of`), and it is taken off by that sum. What the sum does not explain there, a coloured box behind the word that is spoken, is
no caption for this file: the video is told so and nothing is touched (`off_by`).
The pixels of the letters and their line come from the frames beside, lift.Fill, as with every caption.

Letters with a shadow and no line (2026-12-25: one original in nine): where the first search explains less than most of the lines in the captions' size (`few`: a
screen full of round buttons gave it seven "captions"), a second one takes a white piece for a letter when the ring round it is only darker than white, on the rows of the captions' own size (`SOFT`). That says less about a piece, so the rows, the type's height
and the middle must hold as before, and what tells in the end is the same sum: the shadow's shape is fitted on the pairs of frames with and without a page
(`cast_of`), and when the picture without its page is not the one beside, nothing is touched. The look that explains clearly more of the lines wins; one that explains few is refused.

Words in another colour (2026-12-25: one original in eleven has a yellow, gold or pink word beside the white ones): the colours are read off the captions' own rows (`inks_of`) and
the same search runs once more with them (`coloured`). Such a look must explain nearly every line and leave next to nothing beside: gold letters that are thin and come out of
a blur left pieces of themselves on every page, and there the white words stay as well."""
import collections, functools, math

import numpy as np

WHITE, BLACK, TINT = 35, 20, 14     # grey levels: a letter is this near to white, its line this near to black, and its colour this near to none
NEAR, UPTO = 2.2, 4.2               # pixels at 1080: the ring round a white piece that is looked at
RINGED, DOTTED, SMALL = 0.6, 0.45, 6              # the share of it that is black round a letter, and round a dot or a comma beside one; and pixels at 1080: a piece less tall is no letter and no dot
TALL = 0.55, 1.6                    # a letter's height, in heights of the type (a capital's; of a caption in small letters an "n"'s, and its "g" is half as tall again); the dots, commas and quotes beside them are less
DOT = 0.5                           # heights: a dot, a comma or a quote beside letters with only a shadow is no larger
GAP, BY = 0.9, 0.5                  # between two letters of a line there is less than so many heights; and a dot or a comma stands so near to one
MIDDLE = 0.6                        # heights the middle of a line may be off the middle of all
FAR, ROOM = 20, 0.35                # pixels at 1080 from the letters: up to where their line is looked for; seconds round a line's time in which it is looked for
SAME, HOLDS = 0.9, 0.8              # two frames show one page when their letters share so much; and it stands on a frame beside its own while so much of them is white there and so much of the ring round them black
SOON = 0.2                          # seconds: a line that grows word by word may be lost from sight for so long before it goes on
SHOWN = 8                           # grey levels the picture right round letters is darker than they are, at the least
OFTEN = 0.3                         # a pixel that is white on this share of a page's frames is of its letters
ROWS = 3                            # rows (pixels at 1080) two lines' feet may be apart and stand on the same ones
REACH = 90                          # pixels at 1080: how far a shadow is looked for
CALM = 2.0                          # grey levels: a picture that stands still
EDGE, ISLE = 3.0, 500                # pixels at 1080: the soft edge and the encoder's ringing round the line; and a piece of the picture the letters close in is hidden too, up to this many pixels
DEEP = 0.42                         # a shadow that takes more than this leaves too little to bring back
SOFT = 45, 20                       # grey levels under white: the ring round a letter that has only a shadow is darker than that, the letter itself is lighter than this
OWN = 0.7                           # of the captions' height: a line that was read less tall is no caption (fine print has the same letters, small)
MANY, SURELY, MORE = 0.3, 0.7, 1.3    # the share of the lines in the captions' size that a look has to explain; with so much the other one is not tried; and that wins with so many times more
PURE, WHOLE = 0.005, 0.9             # the same share where letters have a colour, and the share of the lines such a look has to explain: thin gold ones that come out of a blur had 0.009 to 0.042 and 0.7 to 0.9, the ones that go cleanly 0.002 at most and all
TRIED = 6000                        # pixels of a pair of frames on which a shadow is tried, half of them right beside the letters
HARD, HARDEST = 0.93, 9             # the picture beside a letter has less than this of its light when a second, hard shadow stands there, so many pixels at 1080 far at most
OFF, MOST = 10, 0.06                # grey levels the picture without its page may be off, and on which share of the pixels round the letters


def pieces(F, V, y0, y1, k, cv2):
    """The white pieces on the rows y0..y1 (even) of a frame -> (their numbers on the pixels, [x, y, w, h, size], the share of the ring that is black, and
    for a dot: beside letters with only a shadow it has a weaker one)"""
    Y = F[0][y0:y1]
    w = Y >= V['hi'] - V.get('white', WHITE)
    for P in F[1:]:
        w &= np.repeat(np.repeat(np.abs(P[y0 // 2:y1 // 2].astype(np.int16) - 128) <= TINT, 2, 0), 2, 1)
    lab, st, black, weak = ringed(Y, w, V['hi'], V, k, cv2)
    for ink in V.get('inks', ()):
        lab_, *more = ringed(Y, in_ink([Y] + [P[y0 // 2:y1 // 2] for P in F[1:]], ink, V.get('white', WHITE)), ink[0], V, k, cv2)
        lab = np.where((lab == 0) & (lab_ > 0), lab_ + len(st) - 1, lab)
        st, black, weak = (np.concatenate([z, m[1:]]) for z, m in zip((st, black, weak), more))
    return lab, st, black, weak


def in_ink(F, ink, low):
    """Where the picture F = (Y, U, V) has this colour. Its edges have less of it, for the colour is stored at half size"""
    y, *c = ink
    d = [np.repeat(np.repeat(P.astype(np.float32) - 128, 2, 0), 2, 1) for P in F[1:]]
    u, v = c[0] - 128, c[1] - 128
    n = math.hypot(u, v)
    along, across = (d[0] * u + d[1] * v) / n, np.abs(d[0] * v - d[1] * u) / n
    return (F[0] >= y - low) & (F[0] <= y + WHITE) & (along >= 0.5 * n) & (along <= 1.5 * n) & (across <= TINT)


def ringed(Y, w, top, V, k, cv2):
    """What pieces() tells, of the pieces w of one colour; top = how light that is"""
    w = w.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(w, connectivity=8)
    if n < 2:
        return lab, st, np.zeros(n), np.zeros(n)
    far, near = cv2.distanceTransformWithLabels(1 - w, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP)
    name = np.zeros(int(near.max()) + 1, int)
    name[near[w > 0]] = lab[w > 0]
    ring = (far > NEAR * k) & (far <= UPTO * k)
    of = name[near[ring]]
    share = lambda level: np.bincount(of, Y[ring] <= level, n) / np.maximum(1, np.bincount(of, minlength=n))
    if 'white' not in V:
        black = share(V['lo'] + BLACK)
        return lab, st, black, black
    return lab, st, share(top - SOFT[0]), share(top - V['white'] - 8)


def inks_of(F, V, lines, top, k, cv2):
    """The colours the captions' letters have beside white -> [(Y, U, V), ...], two at most. On the rows that were read: a flat colour whose pieces are as tall as letters and
    have the ring a caption's letters have, and which comes again on other lines"""
    fps, X, Y = V['fps'], V['w'] / 1000, V['h'] / 1000
    read = [(l[0], l[1], l[2] * X, l[3] * X, l[4] * Y - top, l[5] * Y - top) for l in own(lines)]
    seen, asked = [], read[::len(read) // 60 + 1]
    for a, b, x0, x1, y0, y1 in asked:
        f, h = F[min(len(F) - 1, int((a + b) / 2 * fps))], y1 - y0
        t, u = max(0, int(y0 - 0.3 * h)) // 2 * 2, min(len(f[0]), int(y1 + 0.3 * h) + 2) // 2 * 2
        l, r = max(0, int(x0 - h)) // 2 * 2, min(V['w'], int(x1 + h) + 2) // 2 * 2
        if u - t < 8 or r - l < 8:
            continue
        z = [f[0][t:u, l:r]] + [P[t // 2:u // 2, l // 2:r // 2] for P in f[1:]]
        flat = np.stack([z[0]] + [np.repeat(np.repeat(P, 2, 0), 2, 1) for P in z[1:]], -1).reshape(-1, 3).astype(int)
        flat = flat[(flat[:, 0] > V['lo'] + 60) & (np.hypot(flat[:, 1] - 128, flat[:, 2] - 128) > 1.3 * TINT)]
        mine = []
        for _ in range(3):
            if len(flat) < 0.02 * z[0].size:
                break
            bins, n = np.unique(flat // (12, 8, 8), axis=0, return_counts=True)
            at = (bins[n.argmax()] + 0.5) * (12, 8, 8)
            ink = tuple(np.median(flat[(np.abs(flat - at) <= (18, 10, 10)).all(1)], 0).astype(int).tolist())
            flat = flat[(np.abs(flat - ink) > (WHITE, TINT, TINT)).any(1)]
            _, st, ring, _ = ringed(z[0], in_ink(z, ink, V.get('white', WHITE)), ink[0], V, k, cv2)
            ok = (ring >= RINGED) & (st[:, 3] >= 0.35 * h) & (st[:, 3] <= 1.3 * h) & (st[:, 2] <= 1.6 * h)
            ok[0] = False
            if ok.sum() > 1 and st[ok, 4].sum() >= 0.6 * st[1:, 4].sum():
                mine.append(ink)
        seen += mine
    out = []
    while seen and len(out) < 2:
        near = max(([i for i in seen if all(abs(p - q) <= d for p, q, d in zip(i, j, (20, 10, 10)))] for j in seen), key=len)
        if len(near) < max(2, 0.05 * len(asked)):
            break
        out.append(tuple(np.median(near, 0).astype(int).tolist()))
        seen = [i for i in seen if i not in near]
    return out


def lines_on(F, V, rows, tall, k, cv2):
    """The caption lines on these rows [(y0, y1), ...] of one frame, in a type `tall` pixels high -> [(x0, x1, head, foot, pixels: (ys, xs), is it sure to be one)]"""
    H, out, seen = F[0].shape[0], [], set()
    for y0, y1 in rows:
        t, b = max(0, int(y0 - tall)) // 2 * 2, min(H, int(y1 + tall) + 2) // 2 * 2
        if b - t < 8:
            continue
        lab, st, ring, weak = pieces(F, V, t, b, k, cv2)
        ok = ring >= DOTTED                     # (a letter beside sure ones may be less sure: white cloth behind a thin line)
        ok[0] = False
        x, y, w, h = (st[:, i] for i in range(4))
        dots = weak >= DOTTED
        dots[0] = False
        if 'white' in V:                        # (a strip of a white page between a shadow and the page's edge is no dot)
            dots &= (w <= DOT * tall) & (h <= DOT * tall)
        big = ok & (h >= TALL[0] * tall) & (h <= TALL[1] * tall) & (w <= 2.2 * tall) & (y + t + h / 2 >= y0) & (y + t + h / 2 <= y1)
        mid = y + t + h / 2
        dash = ok & (h <= 0.35 * tall) & (w >= 0.3 * tall) & (w <= 1.5 * tall) & (mid >= y0 + 0.25 * (y1 - y0)) & (mid <= y1 - 0.15 * (y1 - y0))
        ids = np.nonzero(big | dash)[0]         # (a dash holds two words together)
        groups = []
        for i in ids[np.argsort(x[ids])].tolist():
            if groups and x[i] - max(x[j] + w[j] for j in groups[-1]) <= GAP * tall:
                groups[-1].append(i)
            else:
                groups.append([i])
        for g in groups:
            g = [i for i in g if big[i]]
            if not g or np.mean(ring[g] >= RINGED) < 0.5:
                continue
            l, r, u, foot = min(x[g]), max(x[g] + w[g]), y[g].min(), int(np.median((y + h)[g]))
            if (l, r, u + t) in seen:                   # (rows that were read twice)
                continue
            seen.add((l, r, u + t))
            more = dots & ~big & (np.maximum(w, h) >= SMALL * k) & (h <= TALL[1] * tall) & (x + w > l - BY * tall) & (x < r + BY * tall) & (y >= u - 0.35 * tall) & (y + h <= foot + 0.45 * tall)
            m = np.isin(lab, np.concatenate([g, np.nonzero(more)[0]]))
            ys, xs = np.nonzero(m)
            # beyond a letter's black line stands the picture. Where that is black as well (a button, a coat) only the rows and the middle tell
            z = slice(max(0, ys.min() - FAR), ys.max() + FAR), slice(max(0, xs.min() - FAR), xs.max() + FAR)
            d = cv2.distanceTransform((~m[z]).astype(np.uint8), cv2.DIST_L2, 5)
            beyond = F[0][t:b][z][(d > 0.7 * FAR * k) & (d <= FAR * k)]
            out.append((int(xs.min()), int(xs.max()) + 1, int(u + t), foot + t, (ys + t, xs), beyond.size > 50 and (beyond > V['lo'] + 2 * BLACK).mean() > 0.3))
    return out


def type_of(F, V, read, k, cv2):
    """How tall the captions' type is, in pixels: the tallest size many of their letters have, whatever its small ones have. 0 = no such letters"""
    out = []
    for a, b, x0, x1, y0, y1 in read[::len(read) // 60 + 1]:
        f = F[min(len(F) - 1, int((a + b) / 2 * V['fps']))]
        t, u = max(0, int(y0)) // 2 * 2, min(len(f[0]), int(y1) + 2) // 2 * 2
        if u - t < 8:                               # (OpenCV crashes on a picture without rows)
            continue
        lab, st, ring, _ = pieces(f, V, t, u, k, cv2)
        ok = (ring >= RINGED) & (st[:, 3] > 0.35 * (y1 - y0)) & (st[:, 0] < x1) & (st[:, 0] + st[:, 2] > x0) & (st[:, 2] < 1.6 * (y1 - y0))
        ok[0] = False
        if ok.sum() > 1:
            out += st[ok, 3].tolist()
    if not out:
        return 0
    sizes = common(out, 0.08 * np.median(out))
    return max(v for n, v in sizes if n >= 0.1 * len(out) and v <= 1.6 * sizes[0][1])


class Page:
    """One page of captions: its letters and their line, on which frames it stands, and off with its shadow. The names are lift.Plate's, for lift.Fill"""

    def __init__(self, at, ink, n):
        self.at, self.ink, self.on, self.kind = at, ink, [n], 'bare'      # ink = its letters (bool) in the box at = [x0, x1, y0, y1]
        self.seen = [(at, ink)]                                           # the same on each of its frames
        self.read = []                                                    # the boxes the reader gave its lines, a little larger

    def agreed(self):
        """Its letters are what a good part of its frames show: on one of them a dot was not seen, on another a white scrap beside a letter was"""
        A = np.array([at for at, _ in self.seen])
        a, b, c, d = A[:, 0].min(), A[:, 1].max(), A[:, 2].min(), A[:, 3].max()
        votes = np.zeros((d - c, b - a), np.int32)
        for (x0, x1, y0, y1), ink in self.seen:
            votes[y0 - c:y1 - c, x0 - a:x1 - a] += ink
        ink = votes >= OFTEN * len(self.seen)
        ys, xs = np.nonzero(ink)
        self.at, self.seen = [int(v) for v in (a + xs.min(), a + xs.max() + 1, c + ys.min(), c + ys.max() + 1)], []
        self.ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        for i, (_, _, head, foot) in enumerate(self.lines):         # its lines reach as far as those letters
            xs = np.nonzero(ink[max(0, head - c):max(1, foot - c)].any(0))[0]
            if len(xs):
                self.lines[i] = int(a + xs[0]), int(a + xs[-1] + 1), head, foot

    def dress(self, wide, shade, V, H, k, cv2):
        """Its box with all it hides: the letters with their line and a soft edge; and its shadow's share"""
        x0, x1, y0, y1 = self.at
        out = int(math.ceil((shade['reach'] if shade else 0) + max(wide) + 4 * k))
        a, b, c, d = self.bx = [max(0, x0 - out) // 2 * 2, min(V['w'], x1 + out + 1) // 2 * 2, max(0, y0 - out) // 2 * 2, min(H, y1 + out + 1) // 2 * 2]
        m = np.zeros((d - c, b - a), np.uint8)
        m[y0 - c:y1 - c, x0 - a:x1 - a] = self.ink
        line = stamped(m, wide, cv2)
        far = max(wide)             # (what is told of it holds the lines as they were read)
        self.rc = [f(v) for f, v in zip((min, max, min, max), zip([x0 - far, x1 + far, y0 - far, y1 + far], *self.read))]
        self.cov = np.float32(line)                                 # (lift.py sorts the pages by the size of their box)
        self.line, self.rim = line > 0, np.zeros_like(m)
        self.dark = cast(m, line, shade, cv2) if shade else None
        return self

    def keep_off(self, stay):
        """Only the frames that may change -> has it any"""
        self.on = [n for n in self.on if not stay[n]]
        return bool(self.on)

    def closed(self, F, V, k, cv2):
        """What else is as black as the letters' line right beside it on nearly all its frames: the points of sharp corners reach further than its sides"""
        a, b, c, d = self.bx
        some = self.on[::max(1, len(self.on) // 7)]
        black = np.mean([F[n][0][c:d, a:b] <= V['lo'] + 1.5 * BLACK for n in some], 0) > 0.8 if 'ring' not in V else np.zeros(self.line.shape, bool)
        disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(r)) + 1,) * 2)
        line = self.line.astype(np.uint8)
        line |= (black & (cv2.dilate(line, disc(9 * k)) > 0)).astype(np.uint8)
        self.mask = cv2.dilate(line, disc(EDGE * k))
        if self.dark is not None:
            self.mask |= (self.dark > DEEP).astype(np.uint8)
        _, isle, st, _ = cv2.connectedComponentsWithStats((self.mask == 0).astype(np.uint8), connectivity=4)
        self.mask[np.isin(isle, np.nonzero(st[:, 4] < ISLE * k * k)[0])] = 1
        self.lost = self.mask
        self.lost_h = self.lost.reshape(self.lost.shape[0] // 2, 2, -1, 2).max((1, 3))
        return self

    def take(self, F, m, V, cv2):
        if self.dark is None:
            return
        a, b, c, d = self.bx
        for n, P in enumerate(F):
            z = P[c:d, a:b] if n == 0 else P[c // 2:d // 2, a // 2:b // 2]
            left = 1 - (self.dark if n == 0 else self.dark.reshape(z.shape[0], 2, -1, 2).mean((1, 3)))
            low = V['lo'] if n == 0 else 128
            z[:] = np.clip(np.rint((z.astype(np.float32) - low) / np.maximum(left, 0.2) + low), V['lo'], V['hi'] if n == 0 else 240).astype(np.uint8)


# ── the line and the shadow ─────────────────────────────────────────────────────────────────────────────────────────────────
WAYS = 16


def stamped(m, wide, cv2):
    """The letters m with their line: wide = how far it reaches from their edge, in each of WAYS directions"""
    r = int(math.ceil(max(wide))) + 1
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    turn = (np.arctan2(y, x) / (2 * math.pi) * WAYS) % WAYS
    reach = np.interp(turn, np.arange(WAYS + 1), np.append(wide, wide[0]))
    return cv2.dilate(m, (np.hypot(x, y) <= reach + 0.3).astype(np.uint8)[::-1, ::-1])


def nearest(m, cv2):
    """How far each pixel is from the letters m, and from which of their pixels -> (off, its number, their rows, their columns)"""
    off, near = cv2.distanceTransformWithLabels((~m).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(m)
    fy, fx = np.zeros(int(near.max()) + 1, int), np.zeros(int(near.max()) + 1, int)
    fy[near[ys, xs]], fx[near[ys, xs]] = ys, xs
    return off, near, fy, fx


def around(m, cv2):
    """How far each pixel is from the letters m, and in which of WAYS directions"""
    off, near, fy, fx = nearest(m, cv2)
    y, x = np.indices(m.shape)
    return off, np.rint(np.arctan2(y - fy[near], x - fx[near]) / (2 * math.pi) * WAYS).astype(int) % WAYS


def line_of(F, V, pages, k, cv2):
    """How far the black line reaches from the letters' edge in each of WAYS directions, over the pages on bright ground -> [pixels, ...]; None = it cannot be told"""
    far = int(FAR * k)
    dark, many = np.zeros((WAYS, far + 1)), np.zeros((WAYS, far + 1))
    for p in pages[::len(pages) // 40 + 1]:
        x0, x1, y0, y1 = p.at
        Y = F[p.on[len(p.on) // 2]][0]
        a, b, c, d = max(0, x0 - far - 4), min(Y.shape[1], x1 + far + 4), max(0, y0 - far - 4), min(Y.shape[0], y1 + far + 4)
        m = np.zeros((d - c, b - a), bool)
        m[y0 - c:y1 - c, x0 - a:x1 - a] = p.ink
        off, near, fy, fx = nearest(m, cv2)
        y, x = np.nonzero((off > 0.7) & (off <= far))
        # the pixel straight across from each, at the end of the search, must be bright: only there a black line shows where it ends
        foot = near[y, x]
        dy, dx, r = y - fy[foot], x - fx[foot], off[y, x]
        q = np.maximum(1e-3, np.hypot(dy, dx))
        ty, tx = [np.clip(np.rint(f[foot] + g / q * far).astype(int), 0, n - 1) for f, g, n in ((fy, dy, d - c), (fx, dx, b - a))]
        see = Y[c:d, a:b].astype(np.int16) - V['lo']
        ok = (off[ty, tx] > far - 2) & (see[ty, tx] > 60)
        way = np.rint(np.arctan2(dy, dx)[ok] / (2 * math.pi) * WAYS).astype(int) % WAYS
        at = way, np.minimum(np.ceil(r[ok]).astype(int), far)
        np.add.at(many, at, 1)
        np.add.at(dark, at, see[y, x][ok] < 0.5 * see[ty, tx][ok] - 0)
    out = []
    for w in range(WAYS):
        # (a direction few edges look to, the diagonals of a square type, learns from the ones beside it)
        n, v = many[w].copy(), dark[w].copy()
        for step in (1, 2, 3):
            if n[1:].sum() >= 40 * far:
                break
            n += many[(w - step) % WAYS] + many[(w + step) % WAYS]
            v += dark[(w - step) % WAYS] + dark[(w + step) % WAYS]
        if n[1:].sum() < 10 * far:
            return None
        share = v / np.maximum(1, n)
        end = next((r for r in range(2, far + 1) if n[r] and share[r] < 0.5), far + 1)
        if end > far - 3:
            return None
        out.append(float(end - 1))
    return out if max(out) >= 2 * k else None


def shadow(line, shade, cv2):
    """How much of the picture the soft shadow of these letters with their line takes away, per pixel"""
    s, dy, dx = shade['blur'], shade['down'], shade['right']
    n = 2 * int(math.ceil(3 * s)) + 1
    z = np.pad(line.astype(np.float32), n // 2)
    z = cv2.GaussianBlur(cv2.warpAffine(z, np.float32([[1, 0, dx], [0, 1, dy]]), z.shape[::-1]), (n, n), s)
    return shade['share'] * z[n // 2:-(n // 2), n // 2:-(n // 2)]


def cast(m, line, shade, cv2):
    """The shadow of the letters m: of what they are with their line, or (cast_of) of the letters alone"""
    return shadow(stamped(m, [shade['of']] * WAYS, cv2) if 'of' in shade else line, shade, cv2)


def turns(F, V, pages, k, cv2, most=40):
    """Pairs of frames beside each other, one with a page and one without any or with another, over a picture that stands still -> [(frame, its page, the other
    frame, its page or None)]"""
    whose = {n: p for p in pages for n in p.on}
    out = []
    for p in pages:
        for n, g in ((p.on[0], p.on[0] - 1), (p.on[-1], p.on[-1] + 1)):
            if not 0 <= g < len(F) or (g in whose and g == p.on[0] - 1):        # (a change from page to page is told once)
                continue
            x0, x1, y0, y1 = p.at
            r = int(REACH * k)
            z = slice(max(0, y0 - r), y1 + r, 2), slice(max(0, x0 - r), x1 + r, 2)
            a, b = (F[f][0][z].astype(np.int16) for f in (n, g))
            m = np.ones(a.shape, bool)
            for q in (p, whose.get(g)):
                if q:
                    t, l = q.at[2] - z[0].start - r, q.at[0] - z[1].start - r
                    m[max(0, t // 2):max(0, (q.at[3] - z[0].start + r) // 2), max(0, l // 2):max(0, (q.at[1] - z[1].start + r) // 2)] = False
            edge = np.abs(a - b)[m] if m.sum() > 200 else np.abs(F[n][0][::4, ::4].astype(np.int16) - F[g][0][::4, ::4])[np.r_[0:4, -4:0]]
            if edge.mean() <= CALM and np.quantile(edge, 0.9) <= 3 * CALM:
                out.append((n, p, g, whose.get(g)))
    return out[::len(out) // most + 1]


def both(F, V, turn, wide, k, cv2):
    """One pair of turns(): the picture with the page over the one beside -> (the one, the other, where they tell, the lines of the page and of the other, their letters)"""
    n, p, g, q = turn
    r = int((REACH + 12) * k)
    boxes = [o.at for o in (p, q) if o]
    H, W = F[n][0].shape
    a, b, c, d = max(0, min(o[0] for o in boxes) - r), min(W, max(o[1] for o in boxes) + r), max(0, min(o[2] for o in boxes) - r), min(H, max(o[3] for o in boxes) + r)
    lines, own = [], []
    for o in (p, q):
        m = np.zeros((d - c, b - a), np.uint8)
        if o:
            m[o.at[2] - c:o.at[3] - c, o.at[0] - a:o.at[1] - a] = o.ink
        own.append(m)
        lines.append(stamped(m, wide, cv2))
    now, then = (F[f][0][c:d, a:b].astype(np.float32) - V['lo'] for f in (n, g))
    n = 2 * int(round(2 * k)) + 1
    see = (cv2.dilate(np.maximum(*lines), np.ones((n, n), np.uint8)) == 0) & (np.minimum(now, then) > 25)
    return now, then, see, lines, own


def shade_of(F, V, pairs, wide, k, cv2):
    """The soft shadow of the captions: {share, blur, down, right, reach}, None = none, False = it cannot be told"""
    got = [both(F, V, t, wide, k, cv2) for t in pairs[::len(pairs) // 12 + 1]]
    got = [(now, then, see, lines) for now, then, see, lines, _ in got if see.sum() > 2000]
    if not got:
        return False
    ring = lambda line, r0, r1: (lambda d: (d > r0 * k) & (d <= r1 * k))(cv2.distanceTransform(1 - line, cv2.DIST_L2, 5))
    z = [see & ring(l[0], 3, 14) & (~ring(l[1], -1, 40) if l[1].any() else True) for _, _, see, l in got]
    near = np.concatenate([now[m] / then[m] for (now, then, *_), m in zip(got, z)])
    if len(near) < 500:
        return False
    if abs(float(np.median(near)) - 1) < 0.03:
        return None
    # the letters' shape blurred: how wide, how far down and to the right, and how dark, whatever leaves the least on all pairs together
    small = lambda z: cv2.resize(z, (z.shape[1] // 3, z.shape[0] // 3), interpolation=cv2.INTER_AREA)
    data = [(small(now), small(then), small(see.astype(np.float32)) > 0.99, [small(l.astype(np.float32)) for l in lines]) for now, then, see, lines in got]

    def left(s, dy, dx):
        A = [[shadow(l, {'share': 1, 'blur': s / 3, 'down': dy / 3, 'right': dx / 3}, cv2) if l.any() else np.zeros_like(l) for l in lines] for *_, lines in data]
        best = (math.inf, 0)
        for share in np.arange(0.05, 1.0, 0.05):
            e = np.concatenate([np.abs(now * (1 - share * q) - then * (1 - share * p))[see] for (now, then, see, _), (p, q) in zip(data, A)])
            best = min(best, (float(np.minimum(e, 30).mean()), float(share)))
        return best
    best = min((left(s * k, dy * k, 0), s, dy, 0) for s in (4, 8, 12, 17, 24, 32, 42) for dy in (0, 6))
    for step in (4, 2, 1):
        while True:
            _, s, dy, dx = best
            new = min((left(max(1.5, s + a) * k, (dy + b) * k, (dx + c) * k), max(1.5, s + a), dy + b, dx + c) for a, b, c in ((step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0), (0, 0, step), (0, 0, -step)))
            if new[0][0] >= best[0][0] - 1e-3:
                break
            best = new
    (_, share), s, dy, dx = best
    return {'share': share, 'blur': s * k, 'down': dy * k, 'right': dx * k, 'reach': min(REACH * k, 2.5 * s * k + max(abs(dy), abs(dx)) * k)}


def cast_of(F, V, pairs, k, cv2):
    """The shadow of letters that have no line, as shade_of() tells it. It may be hard and stand beside them as well as soft and all round: it is looked for on the
    pixels themselves, half of them right beside the letters, and what it hides wholly tells too"""
    data, pick = [], np.random.default_rng(1)
    for t in pairs[::len(pairs) // 12 + 1]:
        now, then, _, lines, _ = both(F, V, t, [k] * WAYS, k, cv2)
        far = cv2.distanceTransform(1 - np.maximum(*lines), cv2.DIST_L2, 5)
        see = (far > 1.5 * k) & (np.maximum(now, then) > 40)
        at = [pick.permutation(np.flatnonzero(see & z))[:TRIED // 2] for z in (far <= 12 * k, (far > 12 * k) & (far <= 60 * k))]
        if len(at[0]) > 500:
            at = np.concatenate(at)
            data.append((now.ravel()[at], then.ravel()[at], at, lines))
    if not data:
        return False
    now, then = (np.concatenate([d[i] for d in data]) for i in (0, 1))
    shares = np.arange(0.0, 1.01, 0.05)

    @functools.lru_cache(None)
    def left(s, dy, dx):
        A = [np.concatenate([shadow(d[3][i], {'share': 1, 'blur': s * k, 'down': dy * k, 'right': dx * k}, cv2).ravel()[d[2]] if d[3][i].any() else np.zeros(len(d[2]), np.float32) for d in data])
             for i in (0, 1)]
        e = [float(np.minimum(np.abs(now * (1 - v * A[1]) - then * (1 - v * A[0])), 30).mean()) for v in shares]
        return min(e), float(shares[int(np.argmin(e))])
    best = min((left(s, d, d), s, d, d) for s in (1.5, 3, 6, 12, 20, 32) for d in (0, 4))
    for step in (4, 2, 1, 0.5):
        while True:
            _, s, dy, dx = best
            new = min((left(max(1, s + a), dy + b, dx + c), max(1, s + a), dy + b, dx + c) for a, b, c in ((step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0), (0, 0, step), (0, 0, -step)))
            if new[0][0] >= best[0][0] - 1e-3:
                break
            best = new
    (e, share), s, dy, dx = best
    if not share:
        return None
    return {'share': share, 'blur': s * k, 'down': dy * k, 'right': dx * k, 'reach': min(REACH * k, 2.5 * s * k + max(abs(dy), abs(dx)) * k), 'of': k}


def hard_of(F, V, pairs, shade, k, cv2):
    """How far from the letters' edge, in each of WAYS directions, the picture stays darker than that shadow makes it: a second, hard one that stands close beside them
    goes with the letters, as a line does -> [pixels, ...]"""
    far = int(FAR * k)
    left = [[[] for _ in range(far + 1)] for _ in range(WAYS)]
    for t in pairs[::len(pairs) // 12 + 1]:
        now, then, _, _, (p, q) = both(F, V, t, [k] * WAYS, k, cv2)
        if shade:
            now, then = (z / (1 - np.minimum(0.8, cast(o, o, shade, cv2))) if o.any() else z for z, o in ((now, p), (then, q)))
        off, way = around(p > 0, cv2)
        ok = (off > 0.7) & (off <= far) & (then > 40)
        if q.any():
            ok &= cv2.distanceTransform(1 - q, cv2.DIST_L2, 5) > 2 * far
        w, r, v = way[ok], np.minimum(np.ceil(off[ok]).astype(int), far), now[ok] / then[ok]
        at = w * (far + 1) + r
        by = np.argsort(at, kind='stable')
        for i in np.split(by, np.nonzero(np.diff(at[by]))[0] + 1):
            if len(i):
                left[w[i[0]]][r[i[0]]].append(v[i])
    out = []
    for w in range(WAYS):
        # (the pixels right at the edge are half the letter's own. A direction few edges look to learns from the ones beside it)
        end = max(3, int(3 * k))
        while end < far:
            v = left[w][end]
            v = v if sum(map(len, v)) >= 100 else [*v, *left[w - 1][end], *left[(w + 1) % WAYS][end]]
            if not v or np.median(np.concatenate(v)) >= HARD:
                break
            end += 1
        out.append(float(end - 1) if end > max(3, int(3 * k)) else float(k))
    # (a shadow reaches nearly as far in the directions beside its own: one alone is the picture's own dark)
    return [min(r, 1.3 * float(np.median((out[w - 1], r, out[(w + 1) % WAYS]))) + k) for w, r in enumerate(out)]


def off_by(F, V, pairs, wide, shade, k, cv2):
    """On which share of the pixels round the letters the picture without its page is not the one beside: the middle over the pairs. None = no pair tells"""
    out = []
    for t in pairs:
        now, then, see, (p, q), own = both(F, V, t, wide, k, cv2)
        if shade:
            dark = [cast(m, line, shade, cv2) if m.any() else np.zeros_like(now) for m, line in zip(own, (p, q))]
            now, then = (z / (1 - np.minimum(0.8, d)) for z, d in zip((now, then), dark))
        z = see & (cv2.distanceTransform(1 - p, cv2.DIST_L2, 5) <= 30 * k)
        if shade and 'ring' in V:           # (what the shadow all but hides is painted, as the letters are)
            z &= np.maximum(*dark) <= DEEP
        if z.sum() > 1000:
            out.append(float((np.abs(cv2.blur(now, (3, 3)) - cv2.blur(then, (3, 3)))[z] > OFF).mean()))
    return float(np.median(out)) if out else None


# ── the pages ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
def common(values, room):
    """The values that come again -> [their middle, ...], the commonest first"""
    left, out = sorted(values), []
    while left:
        at = max(left, key=lambda v: sum(abs(v - w) <= room for w in left))
        mine = [w for w in left if abs(w - at) <= room]
        out.append((len(mine), float(np.median(mine))))
        left = [w for w in left if abs(w - at) > room]
    return out


def pages_of(F, V, lines, top, k, cv2, ex):
    """The pages of captions without a plate -> ([Page, ...], the lines that were read on their rows and are none: [(from, to, [x0, x1, y0, y1])])"""
    fps, X, Y = V['fps'], V['w'] / 1000, V['h'] / 1000
    read = [(l[0], l[1], l[2] * X, l[3] * X, l[4] * Y - top, l[5] * Y - top) for l in lines if l[1] - l[0] > 0.05]
    ask = [[] for _ in F]
    for a, b, _, _, y0, y1 in read:
        for n in range(max(0, int((a - ROOM) * fps)), min(len(F), int((b + ROOM) * fps) + 1)):
            if not any(abs(y0 - r[0]) + abs(y1 - r[1]) <= 12 * k for r in ask[n]):
                ask[n].append((y0, y1))
    tall = type_of(F, V, read, k, cv2)
    if not tall:
        return [], []
    got = list(ex.map(lambda n: lines_on(F[n], V, ask[n], tall, k, cv2), range(len(F))))
    sure = [l for on in got for l in on if l[5]]
    if not sure:
        return [], []
    # (letters with a line are found whole. Of the others a word may be missed, on white: then the middle is the one of what was read)
    mid = max(common([(l[0] + l[1]) / 2 for l in sure] if 'ring' not in V else [(l[2] + l[3]) / 2 for l in read], 12 * k))[1]
    central = lambda l: abs((l[0] + l[1]) / 2 - mid) <= MIDDLE * tall
    heads, feet = ([v for n, v in common([l[i] for l in sure if central(l)], ROWS * k) if n >= max(4, 0.01 * len(sure))] for i in (2, 3))
    here = lambda head, foot, room: any(abs(foot - f) <= room for f in feet) or any(abs(head - f) <= room for f in heads)
    got = [[l for l in on if here(l[2], l[3], ROWS * k)] for on in got]
    # (a line whose words come one by one stands where the whole one will: beside the middle, on letters the next frame has too)
    then, since = np.zeros(F[0][0].shape, bool), len(got)

    def grows(l, n):
        if since - n > SOON * fps or then[l[4]].mean() < HOLDS:
            return False
        out = int(UPTO * k) + 2
        z = slice(max(0, l[2] - out), l[3] + out)
        rest = then[z].copy()
        rest[:, l[0]:l[1]] = rest[:l[2] - z.start] = rest[l[3] - z.start:] = False
        if not rest.any():
            return True
        # its other words are not there yet. When it is as light there as they are, on nearly every pixel of theirs, and darker right round them, this is the whole line, of which some letters were lost from
        # sight over something white
        here, far = F[n][0][z], cv2.distanceTransform((~rest).astype(np.uint8), cv2.DIST_L2, 5)
        light = (here[rest] >= F[since][0][z][rest].astype(int) - WHITE).mean() >= 0.95
        return not light or here[rest].mean() - here[(far > NEAR * k) & (far <= UPTO * k)].mean() < SHOWN
    for n in range(len(got) - 1, -1, -1):
        got[n] = [l for l in got[n] if central(l) or grows(l, n)]
        if got[n]:
            then, since = np.zeros_like(then), n
            for l in got[n]:
                then[l[4]] = True
    pages, last = [], None
    for n, mine in enumerate(got):
        if not mine:
            last = None
            continue
        ys, xs = (np.concatenate([l[4][i] for l in mine]) for i in (0, 1))
        at = [int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1]
        ink = np.zeros((at[3] - at[2], at[1] - at[0]), bool)
        ink[ys - at[2], xs - at[0]] = True
        if last is not None and alike(last, at, ink) > SAME:
            last.on.append(n)
            last.seen.append((at, ink))
        else:
            last = Page(at, ink, n)
            pages.append(last)
        last.lines = [(l[0], l[1], l[2], l[3]) for l in mine]
    for p in pages:
        p.agreed()
    held(F, V, pages, k, cv2)
    # a line that was read there and is none of these (a word in another colour, on a button), or is wider than what was found of it
    odd = []
    for a, b, x0, x1, y0, y1 in read:
        if not central((x0, x1)):
            continue
        on = [p for p in pages if p.on[0] / fps < b - 0.1 and (p.on[-1] + 1) / fps > a + 0.1]
        # (the reader takes what stands beside a line for a part of it. A line without its last word is not in the middle, one without a word inside it falls apart)
        ok = [p for p in on if any(head < y1 and foot > y0 and max(l - x0, x1 - r) <= (2 if abs((l + r) / 2 - mid) <= 0.25 * tall else 0.6) * tall for l, r, head, foot in p.lines)]
        for p in ok:
            p.read.append([x0, x1, y0, y1])
        if (on and not ok or not on and b - a > 0.2) and here(y0, y1, 0.5 * tall):
            odd.append((a, b, [x0, x1, y0, y1]))
            for p in on:
                p.odd = True
    return pages, odd


def held(F, V, pages, k, cv2):
    """A page stands on the frames beside its own too, while its letters are white there and black round them: a flash or an edge that crosses a few of them
    hid them from the search"""
    whose = {n: p for p in pages for n in p.on}
    H, W = F[0][0].shape
    r = int(UPTO * k) + 1
    for p in pages:
        x0, x1, y0, y1 = p.at
        l, t = min(r, x0), min(r, y0)
        z = slice(y0 - t, min(H, y1 + r)), slice(x0 - l, min(W, x1 + r))
        ink = np.zeros((z[0].stop - z[0].start, z[1].stop - z[1].start), bool)
        ink[t:t + y1 - y0, l:l + x1 - x0] = p.ink
        far = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5)
        ring = (far > NEAR * k) & (far <= UPTO * k)

        own = F[p.on[len(p.on) // 2]][0][z][ink].astype(int)
        light = np.minimum(V['hi'] - 2 * WHITE, own - WHITE) if 'inks' in V else V['hi'] - 2 * WHITE

        def stands(n):
            Y = F[n][0][z]
            return (Y[ink] >= light).mean() >= HOLDS and (Y[ring] <= V.get('ring', V['lo'] + BLACK) + BLACK).mean() >= HOLDS
        for n, step in ((p.on[0], -1), (p.on[-1], 1)):
            while 0 <= n + step < len(F) and n + step not in whose and stands(n + step):
                n += step
                p.on.append(n)
                whose[n] = p
        p.on.sort()


def alike(p, at, ink):
    """The share of their letters a page and another one's box and letters have in common"""
    a, b, c, d = min(p.at[0], at[0]), max(p.at[1], at[1]), min(p.at[2], at[2]), max(p.at[3], at[3])
    z = [np.zeros((d - c, b - a), bool) for _ in range(2)]
    for m, (x0, x1, y0, y1), i in zip(z, (p.at, at), (p.ink, ink)):
        m[y0 - c:y1 - c, x0 - a:x1 - a] = i
    return (z[0] & z[1]).sum() / max(1, (z[0] | z[1]).sum())


def find(F, V, lines, top, k, cv2, ex):
    """The captions without a plate of a video -> ([Page, ...] ready for lift.Fill, what stays: [(from, to, box)], what is told of them); no pages: `why` says why not"""
    got = coloured(F, V, lines, top, k, cv2, ex)
    why, n = few(got, V, lines, top)
    if n >= SURELY:
        return got
    soft = coloured(F, {**V, 'ring': V['hi'] - SOFT[0], 'white': SOFT[1]}, own(lines), top, k, cv2, ex)
    but, m = few(soft, V, lines, top)
    if not but and (why or m >= MORE * n):
        return soft
    return got if not why else ([], got[1], {**{q: v for q, v in got[2].items() if q != 'pages'}, 'why': why, 'soft': {**soft[2], 'why': but}})


def few(got, V, lines, top):
    """-> (why a look is not the captions' one, or None; the share of the lines in the captions' size that it explains). The round buttons of an app that stood on the
    captions' rows for five seconds are white pieces with a dark ring too: seven of them were the "captions" of a whole video, and its 64 real ones, which have
    another look, stayed"""
    pages, _, told = got
    if not pages:
        return told['why'], 0
    fps, X, Y, all_ = V['fps'], V['w'] / 1000, V['h'] / 1000, own(lines)
    on = lambda l, p: (min(l[1], (p.on[-1] + 1) / fps) - max(l[0], p.on[0] / fps) > 0.3 * (l[1] - l[0])
                       and p.at[0] < (l[2] + l[3]) / 2 * X < p.at[1] and p.at[2] < (l[4] + l[5]) / 2 * Y - top < p.at[3])
    told['of'] = round(sum(any(on(l, p) for p in pages) for l in all_) / max(1, len(all_)), 2)
    return None if told['of'] >= MANY else 'only a few of the captions have this look', told['of']


def coloured(F, V, lines, top, k, cv2, ex):
    """The search for white letters, and once more with the colours other words of these captions have, when lines are left that it does not explain"""
    got = _find(F, V, lines, top, k, cv2, ex)
    inks = inks_of(F, V, lines, top, k, cv2) if not got[0] or got[1] else []
    if not inks:
        return got
    more = _find(F, {**V, 'inks': inks}, lines, top, k, cv2, ex)
    more[2]['inks'] = inks
    if more[0] and (more[2]['rest'] > PURE or few(more, V, lines, top)[1] < WHOLE):
        # (the white words of these captions have the look the coloured ones have: only where nearly all lines are white can they go alone)
        why = {**{q: v for q, v in more[2].items() if q != 'pages'}, 'why': 'something else stands round the letters in a colour'}
        return got if few(got, V, lines, top)[1] >= SURELY else ([], more[1], why)
    much = lambda z: sum(len(p.on) for p in z[0])
    return more if much(more) > much(got) or not got[0] else got


def own(lines):
    """The lines that are as tall as the captions: the tallest height that comes again and again, and not much less"""
    tall = [l[5] - l[4] for l in lines if l[1] - l[0] > 0.05]
    if not tall:
        return []
    most = max(v for n, v in common(tall, 0.15 * float(np.median(tall))) if n >= 0.15 * len(tall))
    return [l for l in lines if l[5] - l[4] >= OWN * most]


def _find(F, V, lines, top, k, cv2, ex):
    soft = 'ring' in V
    pages, odd = pages_of(F, V, lines, top, k, cv2, ex)
    if not pages:
        return [], [], {'why': 'no white letters with a shadow' if soft else 'no white letters with a black line round them'}
    wide = None if soft else line_of(F, V, pages, k, cv2)
    if not wide and not soft:
        return [], [], {'why': 'how wide the letters\' line is cannot be told'}
    pairs = turns(F, V, pages, k, cv2)
    shade = cast_of(F, V, pairs, k, cv2) if soft else shade_of(F, V, pairs, wide, k, cv2)
    if shade is False:
        return [], [], {'why': 'whether the letters have a shadow cannot be told'}
    wide = wide or hard_of(F, V, pairs, shade, k, cv2)
    rest = off_by(F, V, pairs, wide, shade, k, cv2)
    told = {'line': [round(min(wide) / k, 1), round(max(wide) / k, 1)], **({'soft': True} if soft else {}),
            'shade': shade and {q: round(v / (1 if q == 'share' else k), 2) for q, v in shade.items() if q != 'of'}, 'pairs': len(pairs),
            'rest': rest if rest is None else round(rest, 3)}
    if rest is None or rest > MOST or soft and max(wide) > HARDEST * k:         # (as dark as that further off: a plate stands there)
        return [], [], {**told, 'why': 'something else stands round the letters'}
    good = [p for p in pages if not getattr(p, 'odd', False)]
    if soft and 2 * len(odd) > len(good):       # (the words that are spoken stand in another colour: what is measured beside them is no shadow)
        return [], [], {**told, 'pages': len(good), 'odd': len(odd), 'why': 'too many of these captions have letters of another look'}
    fps = V['fps']
    stays = odd + [(p.on[0] / fps, (p.on[-1] + 1) / fps, p.at) for p in pages if p not in good]
    H = F[0][0].shape[0]
    for p in good:
        p.dress(wide, shade, V, H, k, cv2).closed(F, V, k, cv2)
    return good, stays, {**told, 'pages': len(good), 'stay': len(pages) - len(good), 'odd': len(odd)}
