#!/usr/bin/env python3
"""Find single black frames in a finished video and show the next frame in their place; everything else stays.

Why (2026-12-23, the caller's localization recipe): some source ads have one or two black frames between two shots, a slip of
their edit. On a phone it is a blink. Every copy made from such a source carries it on, so the finished file is what is read here,
whatever put the frame there. A cut to black (three frames or more), a fade and a file's dark first or last frames are the edit's own
and stay.

    body = {"gaps": 1, "source": URL}
The answer's `gaps`: {ok: true, n: frames in the file, fps, found: [[first frame, how many, seconds], ...]}. With something found the
file is the same video with those frames replaced (H.264, its own size, rate and length; the sound is copied), else the answer itself as
JSON; {ok: false, why} (JSON too) when the file could not be read or mended.

What counts as black is read at 72 x 128 per frame: at least DARK of the picture under BLACK (texts and a legal line laid over it stay
bright, so the whole picture is never black), and the frames on both sides brighter by LIT on average."""
import json, os, re, subprocess

import numpy as np

from heal import _tags
from stills import ENV, Refused, probe, sniff

BLACK, DARK, LIT, LONGEST = 20, 0.75, 25.0, 2
HEAVIER = 1.15                  # the file written again may have this many times the bit rate it had
SMALL = (72, 128)


def is_gaps(body):
    return isinstance(body, dict) and 'gaps' in body


def plan(body):
    """Check a gaps body; raises Refused."""
    if body.get('gaps') != 1 or isinstance(body.get('gaps'), bool) or set(body) != {'gaps', 'source'}:
        raise Refused('gaps v1 with source expected')
    if not isinstance(body['source'], str) or not re.fullmatch(r'https://[^\s"\'<>]{4,2000}', body['source']):
        raise Refused('source must be an https URL')
    return {'source': body['source']}


def find(dark, mean):
    """dark = the black share and mean = the mean brightness of every frame -> [[first, how many]]."""
    out, a, n = [], None, len(mean)
    for i in range(n + 1):
        black = i < n and dark[i] >= DARK
        if black and a is None:
            a = i
        if not black and a is not None:
            if a > 0 and i < n and i - a <= LONGEST and min(mean[a - 1], mean[i]) - max(mean[a:i]) >= LIT:
                out.append([a, i - a])
            a = None
    return out


def read(path, fmt):
    """The black share and the mean brightness of every frame."""
    w, h = SMALL
    p = subprocess.Popen(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-f', fmt, '-i', path, '-map', '0:v:0', '-vf',
                          f'scale={w}:{h}:flags=area,format=gray', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-'],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV)
    dark, mean = [], []
    with p.stdout:
        for b in iter(lambda: p.stdout.read(w * h), b''):
            if len(b) < w * h:
                break
            f = np.frombuffer(b, np.uint8)
            dark.append(float((f < BLACK).mean()))
            mean.append(float(f.mean()))
    if p.wait(timeout=60):
        raise RuntimeError('ffmpeg could not read the video')
    return dark, mean


def fill(path, fmt, found, v, st, rate, out_path):
    """The video again with each run of `found` showing the first frame after it. -> frames written"""
    size = v['width'] * v['height'] * 3 // 2
    tags = [x for key, opt in (('color_space', '-colorspace'), ('color_primaries', '-color_primaries'), ('color_transfer', '-color_trc'), ('color_range', '-color_range'))
            if re.fullmatch(r'[a-z0-9-]{2,20}', str(st.get(key) or '')) and st[key] != 'unknown' for x in (opt, st[key])]
    top = int(max(4e6, HEAVIER * 8 * os.path.getsize(path) / max(1.0, v['dur'])))      # crf alone made a 56 MB file 95 MB
    quiet = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error']
    dec = subprocess.Popen([*quiet, '-f', fmt, '-i', path, '-map', '0:v:0', '-pix_fmt', 'yuv420p', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-'],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV)
    enc = subprocess.Popen([*quiet, '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{v["width"]}x{v["height"]}', '-r', rate, '-i', '-', '-f', fmt, '-i', path,
                            '-map', '0:v', '-map', '1:a?', '-c:v', 'libx264', '-preset', 'fast', '-crf', '14', '-maxrate', str(top), '-bufsize', str(top),
                            '-pix_fmt', 'yuv420p', *tags, '-c:a', 'copy',
                            '-movflags', '+faststart', '-f', 'mp4', out_path], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV)
    skip, held, n = {i for a, k in found for i in range(a, a + k)}, 0, 0
    try:
        with dec.stdout:
            for b in iter(lambda: dec.stdout.read(size), b''):
                if len(b) < size:
                    break
                if n + held in skip:
                    held += 1
                    continue
                for _ in range(held + 1):
                    enc.stdin.write(b)
                n, held = n + held + 1, 0
        enc.stdin.close()
    except BrokenPipeError:
        pass
    if dec.wait(timeout=60) or enc.wait(timeout=300):
        raise RuntimeError('ffmpeg could not write the video')
    return n


def _answer(g, base):
    with open(base + '.json', 'w') as f:
        json.dump(g, f)
    return {'gaps': g, 'mime': 'application/json', 'format': 'json', 'bytes': os.path.getsize(base + '.json'), 'path': base + '.json'}


def render(body, files, base):
    p = plan(body)
    path = files.get(p['source'])
    if not path or not os.path.isfile(path):
        raise RuntimeError('a source was not downloaded')
    fmt = sniff(path)
    if not fmt:
        raise Refused('a source is not an MP4 / MOV video')
    v = probe(path, fmt)
    st, fn, fd = _tags(path, fmt)
    fps = fn / fd
    dark, mean = read(path, fmt)
    found = find(dark, mean)
    g = {'ok': True, 'n': len(mean), 'fps': round(fps, 3), 'found': [[a, k, round(a / fps, 3)] for a, k in found]}
    if not found:
        return _answer(g, base)
    if v['width'] % 2 or v['height'] % 2 or st.get('avg_frame_rate') != st.get('r_frame_rate'):
        return _answer({**g, 'ok': False, 'why': 'an odd size or a rate that changes: not written again'}, base)
    out = base + '.mp4'
    n = fill(path, fmt, found, v, st, f'{fn}/{fd}', out)
    after = read(out, 'mov')
    # the check: as many frames as before, no gap left, and every other frame as bright as it was
    keep = [i for i in range(len(mean)) if not any(a <= i < a + k for a, k in found)]
    if n != len(mean) or len(after[1]) != n or find(*after) or max(abs(after[1][i] - mean[i]) for i in keep) > 3 or abs(probe(out, 'mov')['dur'] - v['dur']) > 0.1:
        return _answer({**g, 'ok': False, 'why': 'the file written again is not the same video'}, base)
    return {'gaps': g, 'mime': 'video/mp4', 'format': 'mp4', 'width': v['width'], 'height': v['height'], 'seconds': round(v['dur'], 3), 'bytes': os.path.getsize(out), 'path': out}


def render_safe(body, files, base):
    """render() for a batch: an error here is this item's own answer, never the end of the batch. -> the numbers the job reports + `path`"""
    try:
        return render(body, files, base)
    except (Refused, RuntimeError, ValueError, ArithmeticError, IndexError, MemoryError, OSError, subprocess.SubprocessError) as e:
        return _answer({'ok': False, 'why': 'it failed: ' + type(e).__name__}, base)
