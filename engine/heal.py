#!/usr/bin/env python3
"""Take a fixed fine-print line (the legal line) off a stretch of a video, letter by letter, and give back only its strip of rows.

Why (2026-12-23, the caller's localization recipe, issue «disclaimer cover on app screens»): on an app screen recording the
generative remover redraws the words and buttons next to the line, and a blur or a plate over it smears or hides them. The line
itself is a constant overlay: the same white letters with the same shadow at the same pixels for seconds, over a picture that
changes. So nothing has to be invented except under the letters' solid strokes, two or three pixels wide.

The math, per pixel p of the line (letters, their soft edge, their shadow):
    seen(p, t) = keep(p) * ground(p, t) + add(p)          keep = 1 - opacity, add = opacity * overlay colour
1. Letters: the pixels whose darkest channel stays bright (LIGHT) in nearly every sampled frame of the line's time.
2. ground(p, t) is estimated from the pixels around the letters (normalized convolution, fine to coarse), and keep / add are fitted
   over the sampled frames by least squares, frames with a flat ground there counting most.
3. Healing a frame: ground = (seen - add) / keep where keep is large enough (edges and shadow come back exactly), and the
   strokes themselves are filled from those pixels and the ground next to them.
A frame on which the line does not show (its strength is measured on every frame) is passed on untouched.

    body = {"heal": 1, "source": URL, "times": [[a, b], ...]   when the line shows (seconds),
            "out": [[a, b], ...]                               the stretches wanted (the file spans first a .. last b),
            "rows": [y0, y1]                                   where to look for the line, in thousandths of the height}
The answer's `heal`: {ok: true, t0, t1, fps, size: [w, h] of the source, rows: [y0, y1] and cols: [x0, x1] in thousandths, left, healed} and an H.264 file of that
strip from t0 (place it at rows / cols, trim_start = t - t0), or {ok: false, why} and that same JSON as the file, when the line cannot
be told from its ground (LIMITS). `left` = how much of the line's pattern is still in the healed frames (0 = none, 1 = all)."""
import concurrent.futures, json, math, os, re, subprocess

import numpy as np

import stills
from stills import ENV, Refused, probe, sniff

KEYS = {'heal', 'source', 'times', 'out', 'rows'}
SAMPLES = 110             # frames the line is learned from
LIGHT = 140               # a letter pixel's darkest channel stays over this ...
SHARE = 6                 # ... in all but this share of the sampled frames (percent)
REACH = (4, 6, 4, 6)      # the soft edge and the shadow round a letter pixel: left, right, up, down (px of a 1080-wide frame)
KEEP = 0.45               # ground seen through at least this much is computed back, under it the pixel is filled
SIGMAS = (1.0, 2.0, 4.0, 8.0)
PAD = 24                  # context rows above and below the line
MAX_OUT = 45.0            # s of output
LIMITS = {'min_letters': 700, 'max_fill': 0.40, 'max_rows': 200, 'min_rows': 8, 'gap': 16, 'left': 0.3, 'contrast': 12.0, 'frames': 24}
SHOWN = 0.5               # a frame shows the line when its strength is at least this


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
    x = np.arange(-r, r + 1)
    k = np.exp(-x * x / (2 * s * s)).astype(np.float32)
    k /= k.sum()
    for ax in (-1, -2):
        pad = [(0, 0)] * a.ndim
        pad[ax] = (r, r)
        b, out, n = np.pad(a, pad, mode='edge'), np.zeros_like(a), a.shape[ax]
        for i, kv in enumerate(k):
            sl = [slice(None)] * a.ndim
            sl[ax] = slice(i, i + n)
            out += kv * b[tuple(sl)]
        a = out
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
        b = _blur(c, s)
        a = left if s == SIGMAS[-1] else np.clip(b[3] / 0.35, 0, 1) * left
        out += np.moveaxis(b[:3] / np.maximum(b[3], 1e-4) * a, 0, -1)
        left = left - a
    return out


def _line(letters, k):
    """The rows of the line in the letter mask: runs of rows with letters, lines nearer than LIMITS.gap joined, the fullest block."""
    rows = np.flatnonzero(letters.sum(1) >= 3)
    if not len(rows):
        return None
    best, a, p = None, rows[0], rows[0]
    for y in [*rows[1:], None]:
        if y is None or y - p > LIMITS['gap'] * k:
            n = int(letters[a:p + 1].sum())
            if best is None or n > best[2]:
                best = (int(a), int(p) + 1, n)
            a = y
        p = y
    return best


def learn(F, k=1.0):
    """The line's model from sampled frames F (n, h, w, 3) of its time: {'a', 'b' (rows with context), 'M', 'S', 'add', 'n'} or {'why'}.
    k = frame width / 1080."""
    n, h, w, _ = F.shape
    if n < LIMITS['frames']:
        return {'why': f'only {n} frames show the line'}
    letters = np.percentile(F.min(-1), SHARE, axis=0) > LIGHT
    ln = _line(letters, k)
    if not ln or ln[2] < LIMITS['min_letters'] * k * k:
        return {'why': 'no constant light letters there'}
    if not LIMITS['min_rows'] * k <= ln[1] - ln[0] <= LIMITS['max_rows'] * k:
        return {'why': f'the light pixels stand {ln[1] - ln[0]} rows tall: not a line of fine print'}
    cols = np.flatnonzero(letters[ln[0]:ln[1]].any(0))
    if ln[2] > LIMITS['max_fill'] * (ln[1] - ln[0]) * (cols[-1] - cols[0] + 1):
        return {'why': 'the ground is as light as the letters in every frame: they cannot be told apart'}
    pad = round(PAD * k)
    # even rows: ffmpeg moves a crop of a 4:2:0 frame to the even row above and cuts an odd height by one, so the frames healed later
    # would sit a pixel off the model, or be stretched by one
    a, b = max(0, ln[0] - pad) & ~1, min(h, ln[1] + pad) & ~1
    L = np.zeros((b - a, w), bool)
    L[ln[0] - a:ln[1] - a] = letters[ln[0]:ln[1]]
    M = _grow(L, *(max(2, round(v * k)) for v in REACH))
    G = F[:, a:b].astype(np.float32)
    free = (~M).astype(np.float32)
    x, wt = np.empty((n, int(M.sum()), 3), np.float32), np.empty((n, int(M.sum()), 1), np.float32)

    def ground(i):
        B = _fill(G[i], free)
        x[i] = B[M]
        g = _blur(B.mean(-1)[None], 2.0)[0]
        wt[i, :, 0] = (1 / (4 + np.abs(g - _blur(g[None], 6.0)[0])) ** 2)[M]

    _each(ground, range(n))
    y = G[:, M]
    sw = 3 * wt.sum((0, 2))
    mx, my = (wt * x).sum((0, 2)) / sw, (wt * y).sum((0, 2)) / sw
    cx, cy = x - mx[None, :, None], y - my[None, :, None]
    s = np.clip((wt * cx * cy).sum((0, 2)) / np.maximum((wt * cx * cx).sum((0, 2)), 1e-3), 0, 1)
    S, add = np.ones(M.shape, np.float32), np.zeros(M.shape, np.float32)
    S[M], add[M] = s, my - s * mx
    return {'a': a, 'b': b, 'M': M, 'S': S, 'add': add, 'n': n, 'letters': ln[2]}


def _shown(f, B, m):
    """How strongly the line shows on a frame: 1 = as learned, 0 = not there. f = the frame, B = its ground estimate."""
    M = m['M']
    want = ((m['S'] - 1)[M][:, None] * B[M] + m['add'][M][:, None])
    d = (f - B)[M]
    q = float((want * want).sum())
    return float((want * d).sum() / q) if q / want.size > LIMITS['contrast'] else None      # None: the line would hardly show there


def heal(frame, m):
    """One frame's rows a..b (uint8) with the line taken off -> (uint8, strength before, strength after); strengths None when unseen."""
    f, M, S = frame.astype(np.float32), m['M'], m['S']
    B0 = _fill(f, (~M).astype(np.float32))
    g = _shown(f, B0, m)
    if g is not None and g < SHOWN:
        return frame, g, None
    back = np.clip((f - m['add'][..., None]) / np.maximum(S, 0.05)[..., None], 0, 255)
    trust = np.where(M, np.clip((S - KEEP) / (1 - KEEP), 0, 1), 1).astype(np.float32)
    B = _fill(back, np.maximum(trust * np.where(M, 0.6, 1), 1e-3).astype(np.float32))
    a = np.clip(trust * 1.6, 0, 1)[..., None]
    out = np.where(M[..., None], back * a + B * (1 - a), f)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), g, None if g is None else _shown(out, B0, m)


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
    y0, y1 = int(p['rows'][0] / 1000 * H) & ~1, int(math.ceil(p['rows'][1] / 1000 * H)) & ~1
    times = [(a, min(b, v['dur'])) for a, b in p['times'] if a < v['dur'] - 0.1]
    total = sum(b - a for a, b in times)
    if not times or total <= 0:
        return no('the line shows past the end of the video')
    rate = max(0.5, min(fps, SAMPLES / total))
    F = [_decode(path, fmt, a, b - a, (0, y0, W, y1 - y0), extra=f'fps={rate:.4f},') for a, b in times]
    m = learn(np.concatenate(F), k)
    del F
    if m.get('why'):
        return no(m['why'])
    xs = np.flatnonzero(m['M'].any(0))
    ys = np.flatnonzero(m['M'].any(1))
    # the strip that is written: the touched rows and columns on even pixels (4:2:0), the context stays in the model only
    r0, r1 = (m['a'] + int(ys[0]) - 2 + y0) & ~1, min(H, (m['a'] + int(ys[-1]) + 4 + y0) & ~1)
    c0, c1 = max(0, int(xs[0]) - 2) & ~1, min(W, (int(xs[-1]) + 4) & ~1)
    n0, n1 = int(math.floor(p['out'][0][0] * fps + 1e-6)), int(math.ceil(min(p['out'][-1][1], v['dur']) * fps - 1e-6))
    top = y0 + m['a']
    tags = [x for key, opt in (('color_space', '-colorspace'), ('color_primaries', '-color_primaries'), ('color_transfer', '-color_trc'))
            if re.fullmatch(r'[a-z0-9-]{3,20}', str(st.get(key) or '')) and st[key] != 'unknown' for x in (opt, st[key])]
    enc = subprocess.Popen(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{c1 - c0}x{r1 - r0}',
                            '-r', f'{fn}/{fd}', '-i', '-', '-vf', f'scale={c1 - c0}:{r1 - r0}:{MATRIX.replace("in_range=tv", "in_range=pc")},format=yuv420p', '-an', '-c:v', 'libx264',
                            '-preset', 'medium', '-crf', '10', '-color_range', 'tv', *tags, '-movflags', '+faststart', '-f', 'mp4', out_path],
                           stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=ENV)
    seen, after, n, step = [], [], 0, max(1, int(fps * 4))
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
    if left > LIMITS['left']:
        return no(f'{round(left * 100)} % of the line would still show')
    return {'heal': {'ok': True, 't0': round(n0 / fps, 4), 't1': round((n0 + n) / fps, 4), 'fps': round(fps, 3), 'size': [W, H], 'rows': [round(r0 / H * 1000, 3), round(r1 / H * 1000, 3)],
                     'cols': [round(c0 / W * 1000, 3), round(c1 / W * 1000, 3)], 'left': left, 'healed': len(seen), 'frames': n, 'samples': m['n']},
            'mime': 'video/mp4', 'format': 'mp4', 'width': c1 - c0, 'height': r1 - r0, 'seconds': round(n / fps, 3), 'bytes': os.path.getsize(out_path)}
