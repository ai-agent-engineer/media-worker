#!/usr/bin/env python3
"""Put parts of several finished videos one after another as one video: the opening of one ad in front of another ad.

Why (2026-12-25, the caller's variations of its best ads): an opening that has won in front of a video that has won is the variation that
wins most often, and nothing in it has to be drawn or spoken again. So nothing is: both parts keep their own frames and their own sound.

    body = {"join": 1, "fps": 30, "width": 1080, "height": 1920,
            "parts": [{"source": URL, "video": [[first, count], ...], "audio": [[at, from, secs], ...]}, ...]}      (optional "level": 1)
parts: 2-8, shown in this order. What `video` and `audio` of a part mean is what they mean in cut.py; `at` counts from the part's own first
    frame, and the part's sound ends with its picture. A part without sound is silent in its place.
Between two parts the picture changes at once; the sound of the first goes down over OUT s and that of the next comes up over IN s.
level: each part is first brought to one loudness by itself (two ads are mixed by two people: 7 LU between a quiet and a loud one is common,
    and the second voice would seem to come from another room), then the whole file as in cut.py.
Colours: the parts are written in one colour space (BT.709, video range); a source tagged BT.601 is converted, an untagged one is BT.709.
The answer's `join`: {ok: true, frames, parts: [the frames of each], worst} beside width, height, seconds, bytes: the file was read back and
every frame compared with the one it should show, as in cut.py; with level also level: {ok, changed, from, to, ..., parts: [{from, to}, ...]}.
{ok: false, why} when a source cannot be read or the file is not what was asked. The item's file is then that JSON."""
import os, subprocess

import numpy as np

import cut
import level
from stills import Refused

MAX_PARTS = 8
OUT, IN = 0.06, 0.02                # s: the last word of an opening is over before its picture is, the first word of the next part often is not late
BT601 = ('smpte170m', 'bt470bg', 'smpte240m', 'fcc')
TAGS = ['-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv']


def is_join(body):
    return isinstance(body, dict) and 'join' in body


def sources(body):
    return [p['source'] for p in body['parts']]


def plan(body):
    """Check a join body; raises Refused. -> the plan of each part, as cut.plan gives it"""
    keys = {'join', 'fps', 'width', 'height', 'parts'}
    if body.get('join') != 1 or isinstance(body.get('join'), bool) or set(body) - {'level'} != keys:
        raise Refused('join v1 with ' + ', '.join(sorted(keys - {'join'})) + ' (level) expected')
    if 'level' in body and (body['level'] != 1 or isinstance(body['level'], bool)):
        raise Refused('level: 1 expected')
    if not isinstance(body['parts'], list) or not 2 <= len(body['parts']) <= MAX_PARTS:
        raise Refused(f'parts: 2-{MAX_PARTS} expected')
    out = []
    for k, p in enumerate(body['parts']):
        if not isinstance(p, dict) or set(p) != {'source', 'video', 'audio'}:
            raise Refused(f'part {k}: source, video, audio expected')
        try:
            q = cut.plan({'cut': 1, 'fps': body['fps'], 'width': body['width'], 'height': body['height'], **p})
        except Refused as e:
            raise Refused(f'part {k}: {e}') from None
        if q['pieces'] and q['pieces'][-1][0] + q['pieces'][-1][2] > q['n'] / q['fps'] + 0.002:
            raise Refused(f'part {k}: its sound ends after its picture')
        out.append(q)
    if sum(q['n'] for q in out) > cut.MAX_SECONDS * body['fps']:
        raise Refused(f'longer than {cut.MAX_SECONDS} s')
    return out


def one_loudness(pcm, base):
    """A part's sound at level.TARGET -> (samples, what was done); as it is when that cannot be done."""
    a, b = base + '.part.wav', base + '.part.level.wav'
    try:
        cut.wav(pcm, a)
        used, g = cut.levelled(a, b)
        if used == b:
            r = subprocess.run([*cut.QUIET, '-f', 'wav', '-i', b, '-ac', '2', '-ar', str(cut.SR), '-f', 'f32le', '-'], capture_output=True, timeout=120, env=cut.ENV)
            got = np.frombuffer(r.stdout[:len(r.stdout) // 8 * 8], np.float32).reshape(-1, 2)
            if r.returncode or abs(len(got) - len(pcm)) > 0.01 * cut.SR:
                return pcm, {'ok': False, 'why': 'the levelled sound has another length'}
            pcm = np.zeros_like(pcm)
            pcm[:len(got)] = got[:len(pcm)]
        return pcm, g
    finally:
        for f in (a, b):
            if os.path.exists(f):
                os.remove(f)


def lay(parts):
    """The parts' samples one after another, each going down at its end and coming up at its start; the file's own start and end stay."""
    out = []
    for k, x in enumerate(parts):
        x = x.copy()
        if k:
            n = min(round(IN * cut.SR), len(x))
            x[:n] *= np.linspace(0, 1, n, endpoint=False, dtype=np.float32)[:, None]
        if k < len(parts) - 1:
            n = min(round(OUT * cut.SR), len(x))
            x[-n:] *= np.linspace(1, 0, n, dtype=np.float32)[:, None]
        out.append(x)
    return np.concatenate(out)


def render(body, files, base):
    ps = plan(body)
    w, h, fps = ps[0]['w'], ps[0]['h'], ps[0]['fps']
    shots, sounds, said, snd, loud = [], [], [], base + '.wav', None
    for p in ps:
        path, fmt, v, st = cut.open_video(files, p['source'])
        to709 = 'scale=in_color_matrix=bt601:out_color_matrix=bt709,' if st.get('color_space') in BT601 else ''
        shots.append((path, fmt, to709 + cut.look(v, st, w, h), cut.wanted(cut.times(path, fmt), p['runs'], fps)))
        pcm = cut.sound(path, fmt, p['pieces'], p['n'] / fps) if p['pieces'] else None
        if pcm is not None and 'level' in body:
            pcm, g = one_loudness(pcm, base)
            said.append({k: g[k] for k in ('from', 'to', 'why') if k in g})
        sounds.append(pcm)
    n = sum(p['n'] for p in ps)
    if any(x is not None for x in sounds):
        starts = np.cumsum([0] + [p['n'] for p in ps]) * cut.SR // fps           # whole frames, so no part drifts from its picture
        full = [np.zeros((int(b - a), 2), np.float32) for a, b in zip(starts, starts[1:])]
        for x, y in zip(full, sounds):
            if y is not None:
                x[:min(len(x), len(y))] = y[:len(x)]
        cut.wav(lay(full), snd)
        if 'level' in body:
            snd, loud = cut.levelled(snd, base + '.level.wav')
    else:
        snd = None
    out, read, why = cut.write(shots, snd, w, h, fps, TAGS, base)
    for f in (base + '.wav', base + '.level.wav'):
        if os.path.exists(f):
            os.remove(f)
    j = {'ok': True, 'frames': read['frames'], 'parts': [p['n'] for p in ps], 'worst': read['worst'], **({'level': {**loud, 'parts': said}} if loud else {})}
    if why:
        return _answer({**j, 'ok': False, 'why': why}, base)
    return {'join': j, 'mime': 'video/mp4', 'format': 'mp4', 'width': w, 'height': h, 'seconds': round(n / fps, 3), 'bytes': os.path.getsize(out), 'path': out}


def _answer(j, base):
    r = cut._answer(j, base)
    return {'join': r.pop('cut'), **r}


def render_safe(body, files, base):
    """render() for a batch: an error here is this item's own answer, never the end of the batch. -> the numbers the job reports + `path`"""
    try:
        return render(body, files, base)
    except Refused as e:
        return _answer({'ok': False, 'why': str(e)[:200]}, base)
    except (RuntimeError, ValueError, ArithmeticError, IndexError, MemoryError, OSError, subprocess.SubprocessError) as e:
        return _answer({'ok': False, 'why': 'it failed: ' + type(e).__name__}, base)
