#!/usr/bin/env python3
"""Draw sheets of small grey cells from the frames of a video: all sheets of a batch from ONE pass over each video.

Why (2026-12-24, the caller's text-free copy): it measures where letters stand by comparing the source with its cleaned copy, strip
beside strip, and finds the cuts on rows of tiny frames. That is 25-60 sheets of up to 124 frames a video. Creatomate drew them one at a
time (18-20 s a sheet, one queue for the whole account): 9-16 minutes a video in which nothing else of the caller could render. Here one
pass over the two videos fills every sheet of the batch in seconds. The caller measures in grey, so the sheets are grey: a third of the
bytes to host, load and unpack.

    body = {"grid": 1, "w": 540, "h": 960, "top": 518.4, "ch": 398, "cols": 2, "src": [URL, ...], "t": [0.2, 0.7, null, ...]}
A frame is scaled to cover w x h (the middle is kept) and the cell shows ch rows of it from row `top` down (a fraction is a place between
two rows). Moment t[j] owns one cell per source, side by side in the order of `src`; cells fill rows of `cols`, left to right, top to
bottom; null leaves its cells black. The sheet is as wide and high as its cells, one pixel more where that would be odd.

What the pixels are (Creatomate's own rules, measured on its sheets of a real job, see README):
    the frame     the FIRST one whose time is at or after the moment, as engine/stills.py
    the scaling   a cell pixel is the mean of a square of the full frame around its centre, whose side is the largest power of two that
                  the scale holds: 2 pixels at half size, 16 (not 24) at a 24th. A square that starts between two rows counts its parts
    the grey      0.299 R + 0.587 G + 0.114 B. Of a BT.601 video, or one that does not say, that is its own brightness; a BT.709 video
                  needs its colours too (a cleaned copy comes back in BT.601: its brightness alone differs from its source's on a red coat)"""
import concurrent.futures, json, math, os, re, subprocess

import numpy as np

from stills import ENV, MAX_PIXELS, MAX_SECONDS, MAX_SIDE, Refused, _num, _side, sniff

KEYS = {'grid', 'w', 'h', 'top', 'ch', 'cols', 'src', 't'}
MAX_CELLS = 400
QUIET = ['-nostdin', '-hide_banner', '-loglevel', 'error']


def is_grid(body):
    return isinstance(body, dict) and 'grid' in body


def plan(body):
    """Check a grid body and return the drawing plan (no files touched). Raises Refused."""
    if body.get('grid') != 1 or isinstance(body.get('grid'), bool) or set(body) != KEYS:
        raise Refused('grid v1 with ' + ', '.join(sorted(KEYS - {'grid'})) + ' expected')
    w, h, ch, cols = _side(body['w'], 'w'), _side(body['h'], 'h'), _side(body['ch'], 'ch'), _side(body['cols'], 'cols')
    top = _num(body['top'], 'top', hi=MAX_SIDE)
    if top + ch > h + 1:                                     # a row count rounded up may reach half a row past the end: its last row stands twice
        raise Refused(f'rows {top} + {ch} leave the frame of {h}')
    src, t = body['src'], body['t']
    if not isinstance(src, list) or not 1 <= len(src) <= 4 or not all(isinstance(u, str) and re.fullmatch(r'https://[^\s"\'<>]{4,2000}', u) for u in src):
        raise Refused('src: 1-4 https URLs expected')
    if not isinstance(t, list) or not t or len(t) * len(src) > MAX_CELLS:
        raise Refused(f't: 1-{MAX_CELLS} cells expected')
    cells = []
    for j, x in enumerate(t):
        if x is None:
            continue
        x = _num(x, f't {j}', hi=MAX_SECONDS)
        for i, u in enumerate(src):
            c = j * len(src) + i
            cells.append((u, x, c % cols * w, c // cols * ch))
    if not cells:
        raise Refused('no cell to draw')
    n = len(t) * len(src)
    W, H = min(cols, n) * w, math.ceil(n / cols) * ch
    W, H = W + W % 2, H + H % 2
    if W > MAX_SIDE or H > MAX_SIDE or W * H > MAX_PIXELS:
        raise Refused(f'{W} x {H} is too large')
    return {'w': w, 'h': h, 'top': top, 'ch': ch, 'W': W, 'H': H, 'cells': cells}


def look(path, fmt):
    """What the drawing has to know of a source: its frame's size, its colours and the seconds from its start to every frame."""
    r = subprocess.run(['ffprobe', '-v', 'error', '-f', fmt, '-select_streams', 'v:0', '-show_entries',
                        'packet=pts_time,flags:stream=width,height,sample_aspect_ratio,color_space:stream_side_data=rotation:format=start_time',
                        '-of', 'json', path], capture_output=True, text=True, timeout=120, env=ENV)
    if r.returncode:
        raise RuntimeError('ffprobe could not read a source: ' + r.stderr.strip()[-300:])
    j = json.loads(r.stdout or '{}')
    st = (j.get('streams') or [{}])[0]
    if not st.get('width'):
        raise Refused('a source has no video stream')
    if any(d.get('rotation') for d in st.get('side_data_list') or []) or st.get('sample_aspect_ratio', '1:1') not in ('1:1', '0:1', 'N/A'):
        raise Refused('a source is turned or has pixels that are not square')
    if st.get('color_space', 'unknown') not in ('unknown', 'bt709', 'smpte170m', 'bt470bg'):
        raise Refused(f'colours of a kind this does not know: {st["color_space"]}')
    pk = [p for p in j.get('packets') or [] if 'D' not in (p.get('flags') or '')]     # D: cut off by the file's own edit list, never shown
    if not pk or any('pts_time' not in p for p in pk):
        raise Refused('a source does not say when its frames are shown')
    start = float((j.get('format') or {}).get('start_time') or 0)
    return {'width': int(st['width']), 'height': int(st['height']), 'bt709': st.get('color_space') == 'bt709',
            'times': np.array(sorted(float(p['pts_time']) for p in pk)) - start}


def frames(path, fmt, v):
    """Every frame of a video, one after the other: its planes (Y, Cb, Cr), Y alone when its colours are not needed."""
    w, h = v['width'], v['height']
    cw, ch = (w + 1) // 2, (h + 1) // 2
    size = w * h + (2 * cw * ch if v['bt709'] else 0)
    vf = 'format=yuv420p' if v['bt709'] else 'format=yuv420p,extractplanes=y'
    p = subprocess.Popen(['ffmpeg', *QUIET, '-f', fmt, '-i', path, '-map', '0:v:0', '-vf', vf, '-fps_mode', 'passthrough', '-f', 'rawvideo', '-'],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV, bufsize=size)
    done = False
    try:
        for b in iter(lambda: p.stdout.read(size), b''):
            if len(b) < size:
                break
            a = np.frombuffer(b, np.uint8)
            c = a[w * h:].reshape(-1, ch, cw)
            yield a[:w * h].reshape(h, w), *c
        done = True
    finally:
        if not done:
            p.kill()
        p.stdout.close()
        if p.wait(timeout=60) and done:
            raise RuntimeError('ffmpeg could not read a source')


def _taps(n, off, scale, box, size):
    """For n cell pixels: which frame pixels each one takes and how much of each. (n, box + 1) both."""
    a = (np.arange(n) + 0.5 + off) / scale - box / 2         # where the square starts
    i = np.floor(a + 1e-6)
    f = np.clip(a - i, 0, 1)
    w = np.ones((n, int(math.ceil(box)) + 1), np.float32)
    w[:, 0], w[:, -1] = 1 - f, f
    return np.clip(i[:, None].astype(np.int64) + np.arange(w.shape[1]), 0, size - 1), w / box


def _shrink(plane, ys, xs):
    (yi, yw), (xi, xw) = ys, xs
    rows = sum(plane[yi[:, k]] * yw[:, k, None] for k in range(yi.shape[1]) if yw[:, k].any())
    return sum(rows[:, xi[:, k]] * xw[None, :, k] for k in range(xi.shape[1]) if xw[:, k].any())


def reader(v, w, h, top, ch):
    """The function that makes a cell of this shape from a frame of the video v."""
    s = max(w / v['width'], h / v['height'])                 # fit «cover»
    if s > 1 + 1e-6:
        raise Refused('a source smaller than its cell')
    box = 2 ** math.floor(math.log2(1 / s) + 1e-6)
    ox, oy = (v['width'] * s - w) / 2, (v['height'] * s - h) / 2 + top
    luma = _taps(ch, oy, s, box, v['height']), _taps(w, ox, s, box, v['width'])
    # a colour pixel stands on 2 x 2 pixels of the frame: the same squares on planes half the size
    chroma = v['bt709'] and [(np.clip(i, 0, (n + 1) // 2 - 1), g) for i, g, n in
                             ((*_taps(ch, oy, 2 * s, box / 2, v['height']), v['height']), (*_taps(w, ox, 2 * s, box / 2, v['width']), v['width']))]

    def cell(y, cb=None, cr=None):
        g = (_shrink(y, *luma) - 16) * (255 / 219) - 0.6           # Creatomate's converter rounds every colour down
        if chroma:                                           # BT.709 colours -> 0.299 R + 0.587 G + 0.114 B
            g = g + (_shrink(cr, *chroma) - 128) * (255 / 224 * 0.1961) + (_shrink(cb, *chroma) - 128) * (255 / 224 * 0.1016)
        return np.clip(g, 0, 255).astype(np.uint8)
    return cell


def encode(img, path):
    h, w = img.shape
    r = subprocess.run(['ffmpeg', *QUIET, '-y', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{w}x{h}', '-i', '-', '-frames:v', '1', '-f', 'image2',
                        '-c:v', 'png', '-pred', 'mixed', path], input=img.tobytes(), capture_output=True, timeout=120, env=ENV)
    if r.returncode or not os.path.isfile(path):
        raise RuntimeError('ffmpeg could not write a sheet: ' + r.stderr.decode(errors='replace').strip()[-300:])


def render_all(jobs, files, workers=4):
    """jobs = [(body, out_path)] of one batch + {source: local path} -> the sheets at their paths, the numbers of each."""
    plans = [plan(b) for b, _ in jobs]
    wanted = {}                                              # source: {moment: [(cell shape, sheet, x, y)]}
    for n, p in enumerate(plans):
        for u, t, x, y in p['cells']:
            wanted.setdefault(u, {}).setdefault(t, []).append(((p['w'], p['h'], p['top'], p['ch']), n, x, y))
    sheets = [np.zeros((p['H'], p['W']), np.uint8) for p in plans]

    def one(u):
        path = files.get(u)
        if not path or not os.path.isfile(path):
            raise RuntimeError('a source was not downloaded')
        fmt = sniff(path)
        if not fmt:
            raise Refused('a source is not an MP4 / MOV video')
        v, at = look(path, fmt), {}
        for t, places in wanted[u].items():
            i = int(np.searchsorted(v['times'], t - 1e-6))   # the first frame at or after the moment
            if i >= len(v['times']):
                raise Refused('a moment is past the end of its source')
            at.setdefault(i, []).extend(places)
        cell = {q: reader(v, *q) for q in {p[0] for places in at.values() for p in places}}
        n = 0
        for n, planes in enumerate(frames(path, fmt, v), 1):
            made = {}
            for shape, s, x, y in at.get(n - 1, ()):
                if shape not in made:
                    made[shape] = cell[shape](*planes)
                c = made[shape]
                sheets[s][y:y + c.shape[0], x:x + c.shape[1]] = c
        if n != len(v['times']):                             # a frame lost or shown twice: every later cell would be another moment
            raise Refused(f'a source shows {n} frames and lists {len(v["times"])}')

    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, wanted))
        list(ex.map(lambda q: encode(q[0], q[1][1]), zip(sheets, jobs)))
    return [{'format': 'png', 'width': p['W'], 'height': p['H'], 'elements': len(p['cells']), 'bytes': os.path.getsize(path)}
            for p, (_, path) in zip(plans, jobs)]
