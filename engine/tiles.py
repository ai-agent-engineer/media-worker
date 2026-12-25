#!/usr/bin/env python3
"""Rows of consecutive frames of one video, very small and side by side, in one grey picture: what a caller reads to see on which frame a
shot or a caption changes.

Why (2026-12-24, the caller's ≤ 60 s versions of finished ads): the same sheet as a Creatomate body is one video element per tile, more
than 60 of them for three joins, and Creatomate timed out or refused some of them: those cuts went out with their joins unchecked.

    body = {"tiles": 1, "source": URL, "fps": 30, "w": 45, "h": 80, "rows": [[first, last], ...]}          (optional "sound": 1, "hiss": 1)
Row r of the picture holds the frames first … last, from left to right, each scaled to cover w x h. Frames are counted as in cut.py (the
source's first frame at or after n / fps), so what is read here is what a cut shows. A frame past the end is black.
sound (2026-12-25): the answer also says how loud the source is during every one of these frames, in the band of a voice. A transcript puts the
first word after a pause up to a second too early and the end of a word a few frames too early or late; the sound itself does not.
hiss (2026-12-25): the same above 4 kHz, where an s, f or t is. The band of a voice hardly lets it through, so a word that ends in one («dress»,
«out») looks over up to 0.3 s before it is.
The answer's `tiles`: {ok: true, n: frames of the grid the source has, rows: as asked, sound and hiss: a list per row, whole dB (0 = full scale,
-99 = nothing) or null for a source without sound; each only when asked}; {ok: false, why} when the source cannot be read (the item's file is
then that JSON). The picture is an 8-bit grey PNG, full range (black 0, white 255), as wide as its longest row."""
import json, math, os, subprocess

import numpy as np

from cut import QUIET, decode, frame_at, https, open_video, times, whole
from stills import ENV, Refused

MAX_ROWS, MAX_COLS, MAX_PIXELS = 60, 240, 40_000_000
RATE = 16000
BANDS = {'sound': 'highpass=f=250,highpass=f=250,lowpass=f=3500,lowpass=f=3500',           # a voice: what is left of music and noise there is far below speech
         'hiss': 'highpass=f=4000,highpass=f=4000'}                                         # an s, f or t


def is_tiles(body):
    return isinstance(body, dict) and 'tiles' in body


def plan(body):
    """Check a tiles body; raises Refused."""
    keys = {'tiles', 'source', 'fps', 'w', 'h', 'rows'}
    if set(body) - set(BANDS) != keys or any(body.get(k, 1) != 1 or isinstance(body.get(k), bool) for k in ('tiles', *BANDS)):
        raise Refused('tiles v1 with ' + ', '.join(sorted(keys - {'tiles'})) + ' expected, "sound": 1 and "hiss": 1 at will')
    fps, w, h = whole(body['fps'], 10, 60, 'fps'), whole(body['w'], 8, 540, 'w'), whole(body['h'], 8, 960, 'h')
    if not isinstance(body['rows'], list) or not 1 <= len(body['rows']) <= MAX_ROWS:
        raise Refused(f'rows: 1-{MAX_ROWS} expected')
    rows = []
    for k, r in enumerate(body['rows']):
        if not isinstance(r, list) or len(r) != 2:
            raise Refused(f'row {k}: [first, last] expected')
        a = whole(r[0], 0, 10 ** 6, f'row {k} first')
        rows.append((a, whole(r[1], a, a + MAX_COLS - 1, f'row {k} last')))
    cols = max(b - a + 1 for a, b in rows)
    if cols * w * len(rows) * h > MAX_PIXELS:
        raise Refused(f'over {MAX_PIXELS} pixels')
    return {'source': https(body['source']), 'fps': fps, 'w': w, 'h': h, 'rows': rows, 'cols': cols, 'bands': [k for k in BANDS if k in body]}


def loudness(path, fmt, rows, fps, band):
    """How loud the source is during each frame of the rows, in one band -> a list of whole dB per row; None = it has no sound"""
    r = subprocess.run([*QUIET, '-f', fmt, '-i', path, '-map', '0:a:0?', '-af', f'aresample={RATE}:async=1:first_pts=0,{BANDS[band]}', '-ac', '1', '-ar', str(RATE), '-f', 'f32le', '-'],
                       capture_output=True, timeout=300, env=ENV)
    x = np.frombuffer(r.stdout[:len(r.stdout) // 4 * 4], np.float32).astype(np.float64)
    if not len(x):
        return None
    if r.returncode:
        raise RuntimeError('ffmpeg could not read the sound')
    total = np.r_[0.0, np.cumsum(x * x)]            # the energy up to each sample: a frame's is a difference
    at = lambda f: min(len(x), round(f * RATE / fps))
    level = lambda f: round(max(-99.0, 10 * math.log10((total[at(f + 1)] - total[at(f)]) / max(1, at(f + 1) - at(f)) + 1e-12)))
    return [[level(f) for f in range(a, b + 1)] for a, b in rows]


def render(body, files, base):
    p = plan(body)
    path, fmt, _, _ = open_video(files, p['source'])
    ts, w, h = times(path, fmt), p['w'], p['h']
    sheet = np.zeros((len(p['rows']) * h, p['cols'] * w), np.uint8)
    put = {}                                        # frame of the file -> its places on the sheet
    for r, (a, b) in enumerate(p['rows']):
        for f in range(a, b + 1):
            i = frame_at(ts, f, p['fps'])
            if i is not None:
                put.setdefault(i, []).append((r * h, (f - a) * w))
    last = max(put, default=-1)
    frames = decode(path, fmt, f'scale={w}:{h}:force_original_aspect_ratio=increase:flags=area,crop={w}:{h},format=gray', w * h)
    seen = -1
    for i, b in enumerate(frames):
        for y, x in put.get(i, ()):
            sheet[y:y + h, x:x + w] = np.frombuffer(b, np.uint8).reshape(h, w)
        seen = i
        if i >= last:
            break
    frames.close()
    if seen < last:
        raise RuntimeError('the source ended before its last frame')
    out = base + '.png'
    r = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{sheet.shape[1]}x{sheet.shape[0]}', '-i', '-',
                        '-frames:v', '1', '-pix_fmt', 'gray', '-f', 'image2', '-c:v', 'png', '-pred', 'mixed', out], input=sheet.tobytes(), capture_output=True, timeout=120, env=ENV)
    if r.returncode or not os.path.isfile(out):
        raise RuntimeError('ffmpeg could not write the picture')
    n = int(ts[-1] * p['fps']) + 2                  # how many frames the grid has: down to the last one the file still shows
    while frame_at(ts, n - 1, p['fps']) is None:
        n -= 1
    heard = {k: loudness(path, fmt, p['rows'], p['fps'], k) for k in p['bands']}
    return {'tiles': {'ok': True, 'n': n, 'rows': [list(x) for x in p['rows']], **heard}, 'mime': 'image/png', 'format': 'png', 'width': sheet.shape[1], 'height': sheet.shape[0],
            'bytes': os.path.getsize(out), 'path': out}


def _answer(c, base):
    with open(base + '.json', 'w') as f:
        json.dump(c, f)
    return {'tiles': c, 'mime': 'application/json', 'format': 'json', 'bytes': os.path.getsize(base + '.json'), 'path': base + '.json'}


def render_safe(body, files, base):
    """render() for a batch: an error here is this item's own answer, never the end of the batch. -> the numbers the job reports + `path`"""
    try:
        return render(body, files, base)
    except Refused as e:
        return _answer({'ok': False, 'why': str(e)[:200]}, base)
    except (RuntimeError, ValueError, ArithmeticError, IndexError, MemoryError, OSError, subprocess.SubprocessError) as e:
        return _answer({'ok': False, 'why': 'it failed: ' + type(e).__name__}, base)
