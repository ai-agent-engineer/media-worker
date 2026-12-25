#!/usr/bin/env python3
"""Take a fixed fine-print line (the legal line) off a stretch of a video, letter by letter, and give back only its strip of rows.

Why (2026-12-23, the caller's localization recipe, issue «disclaimer cover on app screens»): on an app screen recording the
generative remover redraws the words and buttons next to the line, and a blur or a plate over it smears or hides them. The line
itself is a constant overlay: the same white letters with the same shadow at the same pixels for seconds, over a picture that
changes. So nothing has to be invented except under the letters' solid strokes, two or three pixels wide.

The math, per pixel p of the line (letters, their soft edge, their shadow):
    seen(p, t) = wide(p) * (keep(p) * ground(p, t) + add(p))          keep = 1 - opacity, add = opacity * overlay colour
1. Letters: the pixels whose darkest channel stays bright (LIGHT) in nearly every sampled frame of the line's time.
2. The wide soft shadow, if there is one (`_shadow`): the letters blurred and moved, black. Its edge is what the median over the
   frames of the brightness steps between neighbours keeps, whatever the pictures were (Dekel et al. 2017 read watermarks so).
3. ground(p, t) is estimated from the pixels around the letters (normalized convolution, fine to coarse), and keep / add are fitted
   over the sampled frames, frames with a flat ground there counting most and frames that do not fit (a bar of the app right under
   the letters) hardly at all. What the fit still misses at five grounds from dark to white is kept beside it (`off`).
4. Healing a frame: ground = (seen - add) / keep where keep is large enough (edges and shadow come back exactly), and the
   strokes themselves are filled from those pixels and the ground next to them; letters one can see through are computed back too.
A frame on which the line does not show (its strength is measured on every frame) is passed on untouched.

    body = {"heal": 1, "source": URL, "times": [[a, b], ...]   when the line shows (seconds),
            "out": [[a, b], ...]                               the stretches wanted (the file spans first a .. last b),
            "rows": [y0, y1]                                   where to look for the line, in thousandths of the height}
The answer's `heal`: {ok: true, t0, t1, fps, size: [w, h] of the source, rows: [y0, y1] and cols: [x0, x1] in thousandths, left, healed} and an H.264 file of that
strip from t0 (place it at rows / cols, trim_start = t - t0), or {ok: false, why} and that same JSON as the file, when the line cannot
be told from its ground (LIMITS). `left` = how much of the line's pattern is still in the healed frames (0 = none, 1 = all)."""
import concurrent.futures, json, math, os, re, subprocess

import numpy as np

try:
    import cv2                # the worker itself runs without it, lift.py's program has it: the same sums, ten times faster
except ImportError:
    cv2 = None

import stills
from stills import ENV, Refused, probe, sniff

KEYS = {'heal', 'source', 'times', 'out', 'rows'}
SAMPLES = 110             # frames the line is learned from
LIGHT = 140               # a letter pixel's darkest channel stays over this ...
SHARE = 6                 # ... in all but this share of the sampled frames (percent)
REACH = (4, 6, 4, 6)      # the soft edge and the shadow round a letter pixel: left, right, up, down (px of a 1080-wide frame)
KEEP = 0.45               # ground seen through at least this much is computed back, under it the pixel is filled
HALO, EVEN = 1.25, 1.05   # how light a pixel beside a letter may come through; white alone explains a pixel when its misses are at most so many times those of letters and shadow
GLASS = 0.12              # letters that let at least this much of the picture through are computed back, not filled
SIGMAS = (1.0, 2.0, 4.0, 8.0, 16.0)      # the last one reaches over three lines set close: nothing nearer is free of letters there
FREE = 60                 # grey levels a pixel computed back may lie past black and white: cut there, its noise would no longer be even (a white screen came out 4 levels grey)
APART, OUT = 9.0, (12.0, 4.0)     # a letter is so many grey levels lighter than what stands within OUT px (1080 wide) round it, on nearly every frame; the second look is for a light ground
OWN = 60.0, 6.0           # what a pixel's own frames say it misses (its light, its colour) is believed half when so many frames say it
NOISE, EVENLY = (1.0, 10.0), 4.0  # grey levels: the least and the most noise a packed video is believed to have; a ground that varies less is an even one, noise is read there
KNOTS = (25.0, 90.0, 160.0, 215.0, 252.0)     # from a dark ground to a white app screen
WIDE = {'reach': 44, 'sigmas': (3, 4.5, 6.5, 9, 12, 16), 'shifts': (0, 2, 4, 7), 'step': 0.05, 'explains': 0.05, 'dark': 0.97, 'edge': 0.985}
PAD = 24                  # context rows above and below the line
MAX_OUT = 45.0            # s of output
WIDER = 130               # the caller's rows may be off by so much (thousandths): looked at when the line is not whole in the rows given
LIMITS = {'min_letters': 700, 'max_fill': 0.40, 'max_rows': 200, 'min_rows': 8, 'gap': 16, 'left': 0.3, 'contrast': 12.0, 'frames': 24}
EDGE = 30                 # px: letters nearer than this to the end of the rows looked at may be half of the line only
SHOWN = 0.5               # a frame shows the line when its strength is at least this
PARA = 2.6                # line heights: a print of two paragraphs has a gap between them (2026-12-25: only the first one was taken off)


def _each(f, xs):
    """[f(x)] in threads: numpy works outside Python's lock on arrays this big, so the frames share the runner's cores."""
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count() or 1) as ex:
        return list(ex.map(f, xs))


def is_heal(body):
    return isinstance(body, dict) and 'heal' in body


def _spans(x, what):
    if not isinstance(x, list) or not 1 <= len(x) <= 40:
        raise Refused(f'{what}: 1-40 [from, to] pairs expected')
    out = []
    for p in x:
        if not isinstance(p, list) or len(p) != 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in p):
            raise Refused(f'{what}: a pair of seconds expected')
        a, b = max(0.0, float(p[0])), float(p[1])
        if not a < b <= stills.MAX_SECONDS:
            raise Refused(f'{what}: from must be before to')
        out.append((a, b))
    return sorted(out)


def plan(body):
    """Check a heal body; raises Refused."""
    if body.get('heal') != 1 or set(body) - KEYS:
        raise Refused('heal v1 with source, times, out, rows expected')
    src = body.get('source')
    if not isinstance(src, str) or not src.startswith('https://'):
        raise Refused('source must be an https URL')
    r = body.get('rows')
    if not isinstance(r, list) or len(r) != 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in r) or not 0 <= r[0] < r[1] <= 1000:
        raise Refused('rows: two thousandths of the height expected')
    out = _spans(body.get('out'), 'out')
    if out[-1][1] - out[0][0] > MAX_OUT:
        raise Refused(f'out spans over {MAX_OUT:g} s')
    return {'source': src, 'times': _spans(body.get('times'), 'times'), 'out': out, 'rows': (float(r[0]), float(r[1]))}


def _tags(path, fmt):
    r = subprocess.run(['ffprobe', '-v', 'error', '-f', fmt, '-select_streams', 'v:0', '-show_entries',
                        'stream=r_frame_rate,avg_frame_rate,color_range,color_space,color_primaries,color_transfer', '-of', 'json', path],
                       capture_output=True, text=True, timeout=60, env=ENV)
    st = (json.loads(r.stdout or '{}').get('streams') or [{}])[0]
    n, d = (st.get('r_frame_rate') or '30/1').split('/')
    return st, int(n), int(d)


# One matrix for both ways, whatever the file says of itself: a pixel nobody touches goes back to the very same YUV, so the strip and
# the picture round it look alike in any player that reads both files the same way.
MATRIX = 'in_color_matrix=bt601:out_color_matrix=bt601:in_range=tv:out_range=tv'


def _decode(path, fmt, t0, secs, rect, extra=''):
    x0, y0, w, h = rect
    assert not (x0 | y0 | w | h) & 1, rect      # see learn
    r = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-ss', f'{max(0.0, t0):.6f}', '-f', fmt, '-i', path, '-t', f'{secs:.6f}',
                        '-vf', f'{extra}crop={w}:{h}:{x0}:{y0},scale={w}:{h}:{MATRIX.replace("out_range=tv", "out_range=pc")},format=rgb24', '-fps_mode', 'passthrough',
                        '-f', 'rawvideo', '-'], capture_output=True, timeout=300, env=ENV)
    if r.returncode:
        raise RuntimeError('ffmpeg could not read the frames: ' + r.stderr.decode(errors='replace').strip()[-300:])
    return np.frombuffer(r.stdout[:len(r.stdout) // (w * h * 3) * (w * h * 3)], np.uint8).reshape(-1, h, w, 3)


def _blur(a, s):
    """Gaussian blur over the last two axes (edges repeated)."""
    r = max(1, int(3 * s + 0.5))
    if cv2 is not None and a.dtype == np.float32:
        one = lambda p: cv2.GaussianBlur(p, (2 * r + 1,) * 2, s, borderType=cv2.BORDER_REPLICATE)
        return np.stack([one(p) for p in a.reshape(-1, *a.shape[-2:])]).reshape(a.shape)
    x = np.arange(-r, r + 1)
    k = np.exp(-x * x / (2 * s * s)).astype(np.float32)
    k /= k.sum()
    for ax in (a.ndim - 1, a.ndim - 2):
        n, t = a.shape[ax], np.empty_like(a)
        b = np.pad(a, [(r, r) if i == ax else (0, 0) for i in range(a.ndim)], mode='edge')
        at = lambda i: b[(slice(None),) * ax + (slice(i, i + n),)]
        out = k[r] * at(r)
        for i in range(r):                  # the kernel is even: one product for its two sides
            np.add(at(i), at(2 * r - i), out=t)
            t *= k[i]
            out += t
        a = out
    return a


def _far(a, s):
    """_blur for a wide s, made on a picture 2 or 4 times smaller: where the ground is guessed from that far, its detail does not matter."""
    q = 2 if s < 8 else 4
    h, w = a.shape[-2:]
    if cv2 is not None and a.dtype == np.float32:
        small = lambda p: cv2.resize(cv2.copyMakeBorder(p, 0, -h % q, 0, -w % q, cv2.BORDER_REPLICATE), (-(-w // q), -(-h // q)), interpolation=cv2.INTER_AREA)
        wide = lambda p: cv2.resize(p, (p.shape[1] * q, p.shape[0] * q), interpolation=cv2.INTER_LINEAR)[:h, :w]
        return np.stack([wide(p) for p in _blur(np.stack([small(p) for p in a.reshape(-1, h, w)]), s / q)]).reshape(a.shape)
    a = np.pad(a, [(0, 0)] * (a.ndim - 2) + [(0, -h % q), (0, -w % q)], mode='edge')
    a = _blur(a.reshape(*a.shape[:-2], a.shape[-2] // q, q, a.shape[-1] // q, q).mean((-3, -1)), s / q)
    for ax, n in ((a.ndim - 2, h), (a.ndim - 1, w)):
        c = np.clip((np.arange(n) + 0.5) / q - 0.5, 0, a.shape[ax] - 1)
        i = c.astype(int)
        f = (c - i).astype(np.float32).reshape([-1 if d == ax else 1 for d in range(a.ndim)])
        a = np.take(a, i, ax) * (1 - f) + np.take(a, np.minimum(i + 1, a.shape[ax] - 1), ax) * f
    return a


def _grow(m, l, r, u, d):
    out, (h, w) = m.copy(), m.shape
    for dy in range(-u, d + 1):
        for dx in range(-l, r + 1):
            out[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] |= m[max(0, -dy):h + min(0, -dy), max(0, -dx):w + min(0, -dx)]
    return out


def _fill(img, w):
    """Every pixel as the weighted mean of the pixels round it (w = how much each is trusted), as near as there are enough of them."""
    c = np.concatenate([np.moveaxis(img * w[..., None], -1, 0), w[None]]).astype(np.float32)
    out, left = np.zeros_like(img), np.ones(w.shape, np.float32)
    for s in SIGMAS:
        b = _blur(c, s) if s < 4 else _far(c, s)
        a = left if s == SIGMAS[-1] else np.clip(b[3] / 0.35, 0, 1) * left
        out += np.moveaxis(b[:3] / np.maximum(b[3], 1e-4) * a, 0, -1)
        left = left - a
    return out


def _line(letters, k):
    """The rows of the line in the letter mask: runs of rows with letters, lines nearer than LIMITS.gap joined, the fullest block, and the
    paragraphs of the same print above and below it (a gap of up to PARA line heights, lines as tall as its own)."""
    rows = np.flatnonzero(letters.sum(1) >= 3)
    if not len(rows):
        return None
    blocks, a, p = [], rows[0], rows[0]
    for y in [*rows[1:], None]:
        if y is None or y - p > LIMITS['gap'] * k:
            blocks.append((int(a), int(p) + 1))
            a = y
        p = y

    def tall(b):                                               # how tall a line of the block is: its runs of rows with letters
        at = np.diff(np.flatnonzero(np.diff(np.r_[0, letters[b[0]:b[1]].sum(1) >= 3, 0].astype(int))))[::2]
        return float(np.median(at))

    size = lambda b: int(letters[b[0]:b[1]].sum())
    i = max(range(len(blocks)), key=lambda j: size(blocks[j]))
    lo, hi, t = i, i, tall(blocks[i])
    like = lambda b, gap: gap <= PARA * t and t / 1.7 <= tall(b) <= 1.7 * t and size(b) >= 0.05 * size(blocks[i])
    while lo and like(blocks[lo - 1], blocks[lo][0] - blocks[lo - 1][1]):
        lo -= 1
    while hi + 1 < len(blocks) and like(blocks[hi + 1], blocks[hi + 1][0] - blocks[hi][1]):
        hi += 1
    a, b = blocks[lo][0], blocks[hi][1]
    return a, b, size((a, b))


def _knots(v):
    """How near a brightness is to each of the KNOTS (they add up to 1)."""
    past = [np.ones_like(v), *(np.clip((v - a) / (b - a), 0, 1) for a, b in zip(KNOTS, KNOTS[1:])), np.zeros_like(v)]
    return np.stack([p - q for p, q in zip(past, past[1:])])


def _steps(F, ax):
    """The step in log brightness from each pixel to its neighbour below (ax 0) or to the right (ax 1): the median over the third of the
    frames that is brightest there (a dark ground loses a faint shadow to the encoder)."""
    Y = F.astype(np.float32).mean(-1)
    A, B = (Y[:, 1:], Y[:, :-1]) if ax == 0 else (Y[:, :, 1:], Y[:, :, :-1])
    k = max(12, len(Y) // 3)
    out = np.empty(A.shape[1:], np.float32)

    def row(i):
        top = np.argpartition(-np.minimum(A[:, i], B[:, i]), k - 1, axis=0)[:k]
        out[i] = np.median(np.take_along_axis(np.log(np.maximum(A[:, i], 4)) - np.log(np.maximum(B[:, i], 4)), top, 0), 0)

    _each(row, range(A.shape[1]))
    return out


def _shadow(F, L, near, k):
    """The wide soft shadow round the letters L as the share of the picture that gets through (h, w), ones when there is none:
    1 - a * (L blurred by s, moved by dx, dy), the a, s, dx, dy whose steps match the measured ones outside `near` best."""
    (h, w), none = L.shape, np.ones(L.shape, np.float32)
    ys, xs, r = np.flatnonzero(L.any(1)), np.flatnonzero(L.any(0)), round(WIDE['reach'] * k)
    lo, hi, band = max(0, ys[0] - r), min(h, ys[-1] + r), np.zeros((h, w), bool)
    band[lo:hi, max(0, xs[0] - r):xs[-1] + r] = True
    gy, gx = np.zeros((h - 1, w), np.float32), np.zeros((h, w - 1), np.float32)
    gy[lo:hi - 1], gx[lo:hi] = _steps(F[:, lo:hi], 0), _steps(F[:, lo:hi], 1)
    fy, fx = ~(near[1:] | near[:-1]) & band[1:], ~(near[:, 1:] | near[:, :-1]) & band[:, 1:]
    ty, tx = (np.where(np.abs(g[f]) < WIDE['step'], g[f], 0) for g, f in ((gy, fy), (gx, fx)))      # a bigger step is an edge of the app, no shadow
    blurs = {s: _blur(L.astype(np.float32)[None], s * k)[0] for s in WIDE['sigmas']}
    moved = lambda s, dx, dy: np.roll(blurs[s], (round(dy * k), round(dx * k)), (0, 1))

    def steps(a, B):
        g = np.log(np.maximum(1 - a * B, 0.05))
        return (g[1:] - g[:-1])[fy], (g[:, 1:] - g[:, :-1])[fx]

    def fit(q):
        B, a = moved(*q), 0.3
        for _ in range(3):
            y, x = steps(a, B)
            a = min(1.2, a * max(0.05, float((y * ty).sum() + (x * tx).sum()) / max(float((y * y).sum() + (x * x).sum()), 1e-9)))
        y, x = steps(a, B)
        return float(((y - ty) ** 2).sum() + ((x - tx) ** 2).sum()), a, q

    err, a, q = min(_each(fit, [(s, dx, dy) for s in WIDE['sigmas'] for dy in WIDE['shifts'] for dx in WIDE['shifts']]))
    all_ = float((ty ** 2).sum() + (tx ** 2).sum())
    wide = np.maximum(1 - a * moved(*q), 0.05).astype(np.float32)
    return wide if all_ > 0 and 1 - err / all_ >= WIDE['explains'] and wide.min() <= WIDE['dark'] else none


def above(f, s):
    """How much lighter each pixel of a frame is than what stands within s pixels round it"""
    y = f.astype(np.float32).mean(-1)
    return (y - _far(y[None], s)[0]).astype(np.float16)


def learn(F, k=1.0, more=(False, False)):
    """The line's model from sampled frames F (n, h, w, 3) of its time: {'a', 'b' (rows with context), 'M', 'S' (keep), 'add', 'off', 'T' (how far
    a pixel computed back is trusted), 'wide', 'L', 'glass', 'n'} or {'why'}. k = frame width / 1080, more = whether the picture goes on above / below F."""
    if len(F) < LIMITS['frames']:
        return {'why': f'only {len(F)} frames show the line'}
    light = np.percentile(F.min(-1), SHARE, axis=0) > LIGHT
    for out in OUT:
        # a floor, a wall or a pair of trousers can stay as light as the letters in every scene (3438: 455 rows of «letters»): a letter also stands out from what is round it
        m = _model(F, light & (np.percentile(np.stack(_each(lambda f: above(f, out * k), F)), 15, axis=0) > APART), k, more)
        if not m.get('why'):
            break
    return m


def _bend(s, over, much, one):
    """What the straight line of a pixel misses at each of KNOTS (over / much = the sum and the weight of its misses there; one = the weight of a frame) -> to add to the ground
    computed back. First what all pixels let through as much share (letters mixed with the picture another way than by a straight line: 34, on dark ground its
    letters came back as outlines), then a pixel's own, as far as its frames can tell it"""
    q = np.clip((s * 20 + 0.5).astype(int), 0, 25)
    off = np.empty_like(over)
    for j in range(len(over)):
        n = np.bincount(q, much[j], 26) + 200 * one
        off[j] = np.stack([np.bincount(q, over[j, :, c], 26) / n for c in range(3)], -1)[q]
        own = over[j] - off[j] * much[j][:, None]
        light = own.mean(-1, keepdims=True)
        off[j] += light / (much[j] + OWN[0] * one)[:, None] + (own - light) / (much[j] + OWN[1] * one)[:, None]
    return np.clip(-off / np.maximum(s, 0.05)[None, :, None], -60, 60)


def _noise(x, y, even, s, add, M):
    """How far the frames x, y are off the model beside the letters where the ground is even, in grey levels, pixel by pixel: what the packing of the video left there"""
    about = np.maximum(_blur(M[None].astype(np.float32), 3.0)[0][M], 1e-3)
    half, z, got = (s > 0.5) & (s < 0.97), np.zeros(M.shape, np.float32), []
    for i in range(len(x)):
        z[M] = np.clip((y[i] - s[:, None] * x[i]).mean(-1) - add, -40, 40)
        got.append((z[M] - _blur(z[None], 3.0)[0][M] / about)[half & even[i]])
    got = np.concatenate(got)
    return float(np.clip(np.sqrt((got ** 2).mean()), *NOISE)) if len(got) > 1000 else 3.0


def _model(F, letters, k, more, ln=None):
    """learn() for one guess of which pixels are the letters; ln = _line()'s answer when the caller knows it"""
    n, h, w, _ = F.shape
    ln = ln or _line(letters, k)
    if not ln or ln[2] < LIMITS['min_letters'] * k * k:
        return {'why': 'no constant light letters there'}
    if (more[0] and ln[0] < EDGE * k) or (more[1] and ln[1] > h - EDGE * k):
        return {'why': 'the line may go on past the rows looked at'}
    if not LIMITS['min_rows'] * k <= ln[1] - ln[0] <= LIMITS['max_rows'] * k:
        return {'why': f'the light pixels stand {ln[1] - ln[0]} rows tall: not a line of fine print'}
    cols = np.flatnonzero(letters[ln[0]:ln[1]].any(0))
    if ln[2] > LIMITS['max_fill'] * (ln[1] - ln[0]) * (cols[-1] - cols[0] + 1):
        return {'why': 'the ground is as light as the letters in every frame: they cannot be told apart'}
    L = np.zeros((h, w), bool)
    L[ln[0]:ln[1]] = letters[ln[0]:ln[1]]
    M = _grow(L, *(max(2, round(v * k)) for v in REACH))
    wide = _shadow(F, L, M, k)
    pad, ys = round(PAD * k), np.flatnonzero((L | (wide < WIDE['edge'])).any(1))
    # even rows: ffmpeg moves a crop of a 4:2:0 frame to the even row above and cuts an odd height by one, so the frames healed later
    # would sit a pixel off the model, or be stretched by one
    a, b = max(0, int(ys[0]) - pad) & ~1, min(h, int(ys[-1]) + 1 + pad) & ~1
    L, M, wide, N = L[a:b], M[a:b], wide[a:b], int(M[a:b].sum())
    free = (~M).astype(np.float32)
    x, y, wt = np.empty((n, N, 3), np.float32), np.empty((n, N, 3), np.float32), np.empty((n, N, 1), np.float32)

    even = np.zeros((-(-n // 4), N), bool)

    def ground(i):
        G = F[i, a:b].astype(np.float32) / wide[..., None]
        B = _fill(G, free)
        x[i], y[i] = B[M], G[M]
        g = _blur(B.mean(-1)[None], 2.0)[0]
        wt[i, :, 0] = (1 / (4 + np.abs(g - _blur(g[None], 6.0)[0])) ** 2)[M]
        if i % 4 == 0:
            light = G.mean(-1)
            light = _fill(np.dstack([light, light * light, light]), free)
            even[i // 4] = (light[..., 1] - light[..., 0] ** 2)[M] < EVENLY ** 2

    _each(ground, range(n))
    solid = (L & ~_grow(~L, 1, 1, 1, 1))[M]
    if solid.sum() < 500 * k * k:                              # strokes a pixel or two wide are all edge: they tell nothing of the letters' opacity
        solid[:] = False
    s, add, sure = np.empty(N, np.float32), np.empty(N, np.float32), np.empty(N, np.float32)
    over, much = np.empty((len(KNOTS), N, 3), np.float32), np.empty((len(KNOTS), N), np.float32)
    white = 255 / wide[M]                                      # (a letter lies over its shadow: with the shadow taken away it is lighter than white)

    def fit(ix, same=None):
        X, Y = x[:, ix], y[:, ix]
        w = wt[:, ix]
        for last in (False, False, False, True):
            sw = 3 * w.sum((0, 2))
            mx, my = (w * X).sum((0, 2)) / sw, (w * Y).sum((0, 2)) / sw
            cx, cy = X - mx[None, :, None], Y - my[None, :, None]
            xx, xy, yy = (np.maximum((w * p).sum((0, 2)) / sw, 1e-3) for p in (cx * cx, cx * cy, cy * cy))
            # the ground is only a guess, so plain least squares reads keep too low: the ratio of the spreads instead
            keep = np.clip(np.sqrt(yy / xx), np.clip(xy / xx, 0, 1), 1)
            keep = np.where(xy > 1, keep, np.clip(xy / xx, 0, 1))
            rest = my - keep * mx
            dark = (np.abs(rest) < 14) & (keep > KEEP)       # shadow alone: black, it adds no light
            keep = np.where(dark, np.clip(my / np.maximum(mx, 1), 0, 1), keep)
            rest = np.where(dark & (my < mx), 0, my - keep * mx)
            # letters of one colour and any opacity, their soft edge and the halo a sharpened video has round them (keep over 1) all pass through that colour on that
            # colour: one number to find instead of two, so it holds on a ground the frames hardly showed (34: a halo taken for shadow came back dark on a wooden
            # floor). Only a shadow does not, and where there is one the two numbers are kept. More light than the letters add there is none
            c = white[ix]
            q = X - c[None, :, None]
            pure = np.clip((w * q * (Y - c[None, :, None])).sum((0, 2)) / np.maximum((w * q * q).sum((0, 2)), 1e-3), 0, HALO)
            off_by = lambda k, r: (w * (Y - k[None, :, None] * X - r[None, :, None]) ** 2).sum((0, 2))
            fits = (rest > c * (1 - keep)) | (off_by(pure, c * (1 - pure)) <= EVEN * off_by(keep, rest))
            keep, rest = np.where(fits, pure, keep), np.where(fits, c * (1 - pure), rest)
            if same:
                keep, rest = np.where(solid[ix], same[0], keep), np.where(solid[ix], same[1], rest)
            if last:
                break
            e = np.abs(Y - keep[None, :, None] * X - rest[None, :, None]).max(-1, keepdims=True)
            w = wt[:, ix] / (1 + (e / (np.median(e, 0, keepdims=True) * 1.5 + 2)) ** 2) ** 2
        s[ix], add[ix], sure[ix] = keep, rest, np.clip((np.clip(xy * xy / (xx * yy), 0, 1) - 0.35) / 0.3, 0, 1)
        at = _knots(X.mean(-1)) * wt[None, :, ix, 0]
        miss = np.clip(Y - keep[None, :, None] * X - rest[None, :, None], -60, 60)
        over[:, ix], much[:, ix] = np.einsum('jni,nic->jic', at, miss), at.sum(1)

    parts = np.array_split(np.arange(N), 16)
    _each(fit, parts)
    see, light, known = (float(np.median(v[solid])) if solid.any() else 0.0 for v in (s, add, sure))
    glass = GLASS <= see < KEEP and known > 0.8 and light <= float(np.median(white[solid])) * (1 - see) + 12
    if glass:
        _each(lambda ix: fit(ix, (see, light)), parts)
    trust = np.clip((s - KEEP) / (1 - KEEP), 0, 1) * sure
    if glass:
        trust = np.maximum(trust, np.where(solid, 1, sure) * s * s / (s * s + 0.09))
    off = _bend(s, over, much, float(wt.mean()))
    m = {'a': a, 'b': b, 'M': M, 'S': np.ones(M.shape, np.float32), 'add': np.zeros(M.shape, np.float32), 'T': np.ones(M.shape, np.float32),
         'off': np.zeros((len(KNOTS), *M.shape, 3), np.float32), 'wide': wide, 'L': L, 'glass': glass, 'n': n, 'letters': ln[2], 'noise': _noise(x[::4], y[::4], even, s, add, M)}
    m['S'][M], m['add'][M], m['T'][M], m['off'][:, M] = s, add, trust, off
    return m


def _shown(f, B, m):
    """How strongly the line shows on a frame: 1 = as learned, 0 = not there. f = the frame, B = its ground estimate."""
    M = m['M']
    want = ((m['S'] - 1)[M][:, None] * B[M] + m['add'][M][:, None])
    d = (f - B)[M]
    q = float((want * want).sum())
    return float((want * d).sum() / q) if q / want.size > LIMITS['contrast'] else None      # None: the line would hardly show there


def heal(frame, m):
    """One frame's rows a..b (uint8) with the line taken off -> (uint8, strength before, strength after); strengths None when unseen."""
    f, M, S, T = frame.astype(np.float32) / m['wide'][..., None], m['M'], m['S'], m['T']
    B0 = _fill(f, (~M).astype(np.float32))
    g = _shown(f, B0, m)
    if g is not None and g < SHOWN:
        return frame, g, None
    back = np.clip((f - m['add'][..., None]) / np.maximum(S, 0.05)[..., None], -FREE, 255 + FREE)
    back = back + (_knots(S * back.mean(-1) + (1 - S) * B0.mean(-1))[..., None] * m['off']).sum(0)
    B = _fill(back, np.maximum(T * np.where(M, 0.6, 1), 1e-3).astype(np.float32))
    a = np.where(M, np.clip(T * 1.6 - (0.35 if m['glass'] else 0), 0, 1), 1)[..., None]      # a pixel seen through a letter is noisy: the mean of its neighbours
    out = back * a + B * (1 - a)
    out[~M] = f[~M]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), g, None if g is None else _shown(out, B0, m)


def _ghost(out, m, k):
    """What is left of the letters' shape in a healed frame, in grey levels per stretch of the line, -> (there, the same measure with the
    shape moved aside: what the picture's own detail gives by chance)."""
    fine = lambda v: v - _blur(v[None], 6 * k)[0]
    g, shape = fine(out.astype(np.float32).mean(-1)), fine(m['L'].astype(np.float32))
    cuts = np.array_split(np.flatnonzero(m['L'].any(0)), 8)
    read = lambda sh: [abs(float((g[:, c] * sh[:, c]).sum())) / max(float((sh[:, c] ** 2).sum()), 1.0) for c in cuts if len(c)]
    return read(shape), read(np.roll(shape, round(11 * k), 1))


def _no(why, out_path):
    with open(out_path, 'w') as f:
        json.dump({'ok': False, 'why': why}, f)
    return {'heal': {'ok': False, 'why': why}, 'mime': 'application/json', 'format': 'json', 'bytes': os.path.getsize(out_path)}


def render_safe(body, files, base):
    """render() for a batch: whatever goes wrong with this item is its own answer (ok: false), never the end of the batch, whose other
    items the caller waits for. -> the numbers of render() + `path`."""
    try:
        r = render(body, files, base + '.mp4')
    except (Refused, RuntimeError, ValueError, ArithmeticError, IndexError, MemoryError, OSError, subprocess.SubprocessError) as e:
        r = _no('it failed: ' + type(e).__name__, base + '.mp4')
    path = base + ('.mp4' if r['heal']['ok'] else '.json')
    if path != base + '.mp4':
        os.replace(base + '.mp4', path)
    return {**r, 'path': path}


def render(body, files, out_path):
    """body + {source: local path} -> the strip at out_path, or the reason as JSON there. Returns the numbers the job reports
    (`heal`, `mime`, ...)."""
    p = plan(body)
    path = files.get(p['source'])
    if not path or not os.path.isfile(path):
        raise RuntimeError('a source was not downloaded')
    fmt = sniff(path)
    if not fmt:
        raise Refused('a source is not an MP4 / MOV video')
    v = probe(path, fmt)
    st, fn, fd = _tags(path, fmt)
    W, H, fps, k = v['width'], v['height'], fn / fd, v['width'] / 1080

    def no(why):
        return _no(why, out_path)

    if W % 2 or H % 2 or not 10 <= fps <= 61:
        return no(f'{W} x {H} at {fps:g} fps is not handled')
    times = [(a, min(b, v['dur'])) for a, b in p['times'] if a < v['dur'] - 0.1]
    total = sum(b - a for a, b in times)
    if not times or total <= 0:
        return no('the line shows past the end of the video')
    rate = max(0.5, min(fps, SAMPLES / total))
    for more in (0, WIDER):
        y0, y1 = int(max(0, p['rows'][0] - more) / 1000 * H) & ~1, int(math.ceil(min(1000, p['rows'][1] + more) / 1000 * H)) & ~1
        F = np.concatenate(_each(lambda s: _decode(path, fmt, s[0], s[1] - s[0], (0, y0, W, y1 - y0), extra=f'fps={rate:.4f},'), times))
        m = learn(F, k, (y0 > 0, y1 < H - 1))
        del F
        if not m.get('why'):
            break
    if m.get('why'):
        return no(m['why'])
    touched = m['M'] | (m['wide'] < WIDE['edge'])
    xs, ys = np.flatnonzero(touched.any(0)), np.flatnonzero(touched.any(1))
    # the strip that is written: the touched rows and columns on even pixels (4:2:0), the context stays in the model only
    r0, r1 = max(m['a'], (m['a'] + int(ys[0]) - 2) & ~1) + y0, min(m['b'], (m['a'] + int(ys[-1]) + 4) & ~1) + y0
    c0, c1 = max(0, int(xs[0]) - 2) & ~1, min(W, (int(xs[-1]) + 4) & ~1)
    n0, n1 = int(math.floor(p['out'][0][0] * fps + 1e-6)), int(math.ceil(min(p['out'][-1][1], v['dur']) * fps - 1e-6))
    top = y0 + m['a']
    tags = [x for key, opt in (('color_space', '-colorspace'), ('color_primaries', '-color_primaries'), ('color_transfer', '-color_trc'))
            if re.fullmatch(r'[a-z0-9-]{3,20}', str(st.get(key) or '')) and st[key] != 'unknown' for x in (opt, st[key])]
    enc = subprocess.Popen(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{c1 - c0}x{r1 - r0}',
                            '-r', f'{fn}/{fd}', '-i', '-', '-vf', f'scale={c1 - c0}:{r1 - r0}:{MATRIX.replace("in_range=tv", "in_range=pc")},format=yuv420p', '-an', '-c:v', 'libx264',
                            '-preset', 'medium', '-crf', '10', '-color_range', 'tv', *tags, '-movflags', '+faststart', '-f', 'mp4', out_path],
                           stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=ENV)
    seen, after, ghost, n, step = [], [], [], 0, max(1, int(fps * 4))
    try:
        for s in range(n0, n1, step):
            fr = _decode(path, fmt, (s - 0.5) / fps if s else 0.0, (min(step, n1 - s) - 0.25) / fps + (0.5 / fps if s else 0), (0, top, W, m['b'] - m['a']))
            def one(i):
                t = (s + i) / fps
                return heal(fr[i], m) if any(a - 1 / fps <= t < b + 1 / fps for a, b in p['out']) else (fr[i], None, None)

            for f, g, g2 in _each(one, range(min(len(fr), step, n1 - s))):
                if g is not None and g >= SHOWN:
                    seen.append(g)
                    after.append(abs(g2) / g)
                    if len(seen) % max(1, round(fps / 3)) == 1:
                        ghost.append(_ghost(f, m, k))
                enc.stdin.write(f[r0 - top:r1 - top, c0:c1].tobytes())
                n += 1
        enc.stdin.close()
    except BrokenPipeError:
        pass
    with enc.stderr:
        err = enc.stderr.read().decode(errors='replace')
    if enc.wait(timeout=120) or not n:
        raise RuntimeError('ffmpeg could not write the strip: ' + err.strip()[-300:])
    left = round(float(np.median(after)), 3) if after else 0.0
    if n < n1 - n0 - 2:
        return no(f'{n} of {n1 - n0} frames could be read')
    trace = [round(float(np.percentile(np.median([g[i] for g in ghost], 0), 80)), 1) for i in (0, 1)] if ghost else [0.0, 0.0]
    if left > LIMITS['left']:
        return no(f'{round(left * 100)} % of the line would still show')
    return {'heal': {'ok': True, 't0': round(n0 / fps, 4), 't1': round((n0 + n) / fps, 4), 'fps': round(fps, 3), 'size': [W, H], 'rows': [round(r0 / H * 1000, 3), round(r1 / H * 1000, 3)],
                     'cols': [round(c0 / W * 1000, 3), round(c1 / W * 1000, 3)], 'left': left, 'trace': trace, 'healed': len(seen), 'frames': n, 'samples': m['n']},
            'mime': 'video/mp4', 'format': 'mp4', 'width': c1 - c0, 'height': r1 - r0, 'seconds': round(n / fps, 3), 'bytes': os.path.getsize(out_path)}
