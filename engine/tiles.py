#!/usr/bin/env python3
"""Rows of consecutive frames of one video, very small and side by side, in one grey picture: what a caller reads to see on which frame a
shot or a caption changes.

Why (2026-12-24, the caller's ≤ 60 s versions of finished ads): the same sheet as a Creatomate body is one video element per tile, more
than 60 of them for three joins, and Creatomate timed out or refused some of them: those cuts went out with their joins unchecked.

    body = {"tiles": 1, "source": URL, "fps": 30, "w": 45, "h": 80, "rows": [[first, last], ...]}
Row r of the picture holds the frames first … last, from left to right, each scaled to cover w x h. Frames are counted as in cut.py (the
source's first frame at or after n / fps), so what is read here is what a cut shows. A frame past the end is black.
The answer's `tiles`: {ok: true, n: frames of the grid the source has, rows: as asked}; {ok: false, why} when the source cannot be read (the
item's file is then that JSON). The picture is an 8-bit grey PNG, full range (black 0, white 255), as wide as its longest row."""
import json, os, subprocess

import numpy as np

from cut import decode, frame_at, https, open_video, times, whole
from stills import ENV, Refused

MAX_ROWS, MAX_COLS, MAX_PIXELS = 60, 240, 40_000_000


def is_tiles(body):
    return isinstance(body, dict) and 'tiles' in body


def plan(body):
    """Check a tiles body; raises Refused."""
    keys = {'tiles', 'source', 'fps', 'w', 'h', 'rows'}
    if body.get('tiles') != 1 or isinstance(body.get('tiles'), bool) or set(body) != keys:
        raise Refused('tiles v1 with ' + ', '.join(sorted(keys - {'tiles'})) + ' expected')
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
    return {'source': https(body['source']), 'fps': fps, 'w': w, 'h': h, 'rows': rows, 'cols': cols}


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
    return {'tiles': {'ok': True, 'n': n, 'rows': [list(x) for x in p['rows']]}, 'mime': 'image/png', 'format': 'png', 'width': sheet.shape[1], 'height': sheet.shape[0],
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
