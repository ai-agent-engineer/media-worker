#!/usr/bin/env python3
"""The two halves of a lip-sync: the shots where somebody speaks, cut out for the lip-sync service with one voice each, and the shots it gives back put into the video.

Why (2026-12-28, the caller's localizations): a service that gets the whole video with the mixed dub moves the mouth of whoever is in the picture, a listener too, and
bills every second. Sent instead: only the shots where a person speaks on camera, joined, and over each shot only the voice of the person who speaks in it.
Who that is, the ORIGINAL sound says: the picture was cut to it, so the voice heard most in a shot is the face in it (94 shots of 7 ads marked by eye: right in all but 2,
both a line whose speaker was wrong already). The new voice does not say it: a longer sentence runs on over the next face.

    ask = {"lips": "ask", "source": URL, "speech": URL, "fps": 30, "width": 1080, "height": 1920,
           "scenes": [[start, end, people], ...], "lines": [{"from": s, "to": s, "at": s, "secs": s, "skip": s, "who": "A", "source": URL}, ...]}
source: the video without its texts; speech: the original with its sound (the service finds the mouth that speaks by it, a clip without sound fails).
scenes: the caller's own idea of the scenes where a person speaks on camera, in seconds (within half a second), and how many people are in them. The real cuts are found here,
    those inside a scene too. lines: from / to = when the line was said in the original, at / secs = when the new one is said,
    source = its sound file, played from `skip` on.
The answer's `lips`: {ok: true, shots: [[first frame, frame after the last, "A"], ...], frames, parts: [{who, shots: [[a, b], ...], frames, clip, voice}, ...]}: one clip for each
    person, voice = the sound that goes with it. With two voices in one clip the service left a close-up alone that it did well in a clip of that person only, for the same money
    (17 shots of one ad, 2026-12-28). {ok: false, why} when there is nothing to send. Then the item's file is that JSON.

    back = {"lips": "back", "source": URL, "fps": 30, "width": 1080, "height": 1920, "parts": [{"made": URL, "voice": URL, "shots": [[a, b], ...]}, ...]}
made: what the service gave back for the clip of a part. Its frames go into the video by their number, never by time: it may give a frame or two less (the last one is held).
The answer's `lips`: {ok: true, shots: [[a, b], ...] of the ones put back, speech, moved, left: [...]}; the item's file = the whole video, without sound. moved of speech = in how many of
    the frames with a voice the picture changed at all: the service leaves a mouth alone when a face is small or turned away. A shot whose picture is another one than was sent
    (`left`: a shift, a jump, a clip that is not as long as asked) stays as it was. {ok: false, why} when nothing changed: the caller goes on without.
    askew: [[first, last, degrees], ...] = where the service drew the mouth crooked (mouth.py): there the source's own frames went in. unread = why nobody looked for that."""
import json, os, subprocess, time

import numpy as np

import cut
from cut import QUIET, SR, _secs, https, whole
from stills import ENV, Refused

SMALL = (68, 120)                   # the size the cuts are looked for at
NEAR = 0.5                          # s a scene's edge may be off
EDGE, INNER = 8, 14                 # grey levels between two frames: a cut near a scene's edge, one nobody told us about
SHORT = 8                           # frames: a shorter shot is not worth sending
SAID = 0.2                          # s of the new voice a shot needs
BOTH = 0.35                         # share of the original's voice in a shot the second person needs to be sent too (two people in the picture only)
MAX_SECONDS, MAX_LINES, MAX_SCENES = 150, 200, 200
LOUD = -17.0                        # dB, the voice's own level while it speaks
GRID, MOVED, ALIEN = (270, 480), 6, 14      # the picture changed where a cell of 8 x 8 did by more than MOVED; a whole picture off by ALIEN is another one
QUIET_DB = -38
LOOKING = 200                       # s the mouths may be looked at; what is not read by then stays as the service gave it


def is_lips(body):
    return isinstance(body, dict) and 'lips' in body


def _who(x, what):
    if not isinstance(x, str) or not 1 <= len(x) <= 60:
        raise Refused(f'{what}: a name expected')
    return x


def plan(body):
    """Check a lips body; raises Refused."""
    step = body.get('lips')
    keys = {'ask': {'lips', 'source', 'speech', 'fps', 'width', 'height', 'scenes', 'lines'}, 'back': {'lips', 'source', 'fps', 'width', 'height', 'parts'}}
    if not isinstance(step, str) or step not in keys or set(body) != keys[step]:
        raise Refused('lips: ask or back with its own keys expected')
    p = {'step': step, 'fps': whole(body['fps'], 10, 60, 'fps'), 'w': whole(body['width'], 16, 2160, 'width'), 'h': whole(body['height'], 16, 3840, 'height'),
         'source': https(body['source'])}
    if p['w'] % 2 or p['h'] % 2:
        raise Refused('width and height must be even')
    if step == 'back':
        p['parts'] = _parts(body['parts'])
        return p
    p['speech'] = https(body['speech'])
    if not isinstance(body['scenes'], list) or not 1 <= len(body['scenes']) <= MAX_SCENES:
        raise Refused(f'scenes: 1-{MAX_SCENES} expected')
    p['scenes'] = []
    for k, s in enumerate(body['scenes']):
        if not isinstance(s, list) or len(s) != 3:
            raise Refused(f'scene {k}: [start, end, people] expected')
        a, b = _secs(s[0], f'scene {k} start'), _secs(s[1], f'scene {k} end')
        if b <= a:
            raise Refused(f'scene {k} ends before it starts')
        p['scenes'].append((a, b, whole(s[2], 0, 1000, f'scene {k} people')))
    if not isinstance(body['lines'], list) or not 1 <= len(body['lines']) <= MAX_LINES:
        raise Refused(f'lines: 1-{MAX_LINES} expected')
    p['lines'] = []
    for k, l in enumerate(body['lines']):
        if not isinstance(l, dict) or set(l) != {'from', 'to', 'at', 'secs', 'skip', 'who', 'source'}:
            raise Refused(f'line {k}: from, to, at, secs, skip, who, source expected')
        p['lines'].append({**{x: _secs(l[x], f'line {k} {x}') for x in ('from', 'to', 'at', 'secs', 'skip')}, 'who': _who(l['who'], f'line {k} who'), 'source': https(l['source'])})
    return p


def _parts(v):
    if not isinstance(v, list) or not 1 <= len(v) <= 40:
        raise Refused('parts: 1-40 expected')
    out, taken = [], []
    for i, q in enumerate(v):
        if not isinstance(q, dict) or set(q) != {'made', 'voice', 'shots'} or not isinstance(q['shots'], list) or not 1 <= len(q['shots']) <= 400:
            raise Refused(f'part {i}: made, voice and 1-400 shots expected')
        shots, last = [], 0
        for k, s in enumerate(q['shots']):
            if not isinstance(s, list) or len(s) != 2:
                raise Refused(f'part {i} shot {k}: [first, after] expected')
            a, b = whole(s[0], last, 10 ** 6, f'part {i} shot {k} first'), whole(s[1], 1, 10 ** 6, f'part {i} shot {k} after')
            if b <= a:
                raise Refused(f'part {i} shot {k} is empty')
            shots.append((a, b))
            last = b
        taken += shots
        out.append({'made': https(q['made']), 'voice': https(q['voice']), 'shots': shots})
    taken.sort()
    if any(x[1] > y[0] for x, y in zip(taken, taken[1:])):
        raise Refused('two parts have the same frames')
    return out


def sources(body):
    return [body['source'], body['speech'], *(l['source'] for l in body['lines'])] if body['lips'] == 'ask' else [body['source'], *(q[x] for q in body['parts'] for x in ('made', 'voice'))]


def cuts(diff, scenes, fps):
    """The shots of the scenes, in frames: [(first, after, people)]. diff[i] = grey levels between frame i and i + 1."""
    n = len(diff) + 1

    def snap(t):
        k = round(t * fps)
        if k <= 3 or k >= n - 3:
            return 0 if k <= 3 else n
        near = round(NEAR * fps)
        lo, hi = max(1, k - near), min(n - 1, k + near)
        j = lo + int(np.argmax(diff[lo - 1:hi]))
        return j if diff[j - 1] > EDGE else k

    def inner(a, b):
        """Cuts the caller did not name: a jump that stands alone (a whip or a flash changes every frame round it)."""
        out = []
        for j in range(a + SHORT, b - SHORT + 1):             # nearer to an end = the caller's edge is a few frames off, or a dissolve
            d, round_ = diff[j - 1], np.r_[diff[max(a, j - 5):j - 1], diff[j:min(b - 1, j + 4)]]
            if d > INNER and len(round_) and d > 3 * float(np.median(round_)) and d >= round_.max():
                out.append(j)
        return out

    out, last = [], 0
    for s, e, people in sorted(scenes):
        a, b = max(last, snap(s)), snap(e)
        if b - a < 2:
            continue
        for x, y in zip([a, *inner(a, b)], [*inner(a, b), b]):
            out.append((x, y, people))
        last = b
    return out


def speakers(shots, lines, fps):
    """[(first, after, who)] of the shots to send: whose voice the original has in the shot; with two people in the picture and both heard, both («A+B»)."""
    out = []
    for a, b, people in shots:
        if b - a < SHORT:
            continue
        s, e, was = a / fps, b / fps, {}
        for l in lines:
            o = min(e, l['to']) - max(s, l['from'])
            if o > 0:
                was[l['who']] = was.get(l['who'], 0) + o
        if not was:
            continue
        top = sorted(was, key=lambda w: -was[w])
        total = sum(was.values())
        who = [top[0], *(w for w in top[1:] if people > 1 and was[w] >= BOTH * total)]
        said = sum(max(0, min(e, l['at'] + l['secs']) - max(s, l['at'])) for l in lines if l['who'] in who)
        if said >= SAID:
            out.append((a, b, '+'.join(sorted(who)), set(who)))
    return out


def _pcm(path, secs=None, skip=0):
    r = subprocess.run([*QUIET, *(['-ss', f'{skip:.3f}'] if skip else []), '-i', path, '-map', '0:a:0?', '-ac', '1', '-ar', str(SR), *(['-t', f'{secs:.3f}'] if secs else []), '-f', 'f32le', '-'],
                       capture_output=True, timeout=300, env=ENV)
    return np.frombuffer(r.stdout[:len(r.stdout) // 4 * 4], np.float32)


def voices(p, files, n):
    """One track for each person over the whole video, each line laid where it is said, all lines at one level."""
    out = {}
    for l in p['lines']:
        x = _pcm(files[l['source']], l['secs'], l['skip']).copy()
        if not len(x):
            raise RuntimeError('a line has no sound')
        f = min(len(x), round(0.02 * SR))
        x[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
        loud = np.sqrt(np.convolve(x * x, np.ones(2400, np.float32) / 2400, 'same')[::1200])
        rms = float(np.sqrt((loud[loud > loud.max() * 0.1] ** 2).mean())) if loud.max() > 1e-5 else 0
        if rms:
            x *= min(10 ** (LOUD / 20) / rms, 0.95 / float(np.abs(x).max()))
        t, i = out.setdefault(l['who'], np.zeros(n, np.float32)), round(l['at'] * SR)
        m = max(0, min(len(x), n - i))
        t[i:i + m] += x[:m]
    return out


def ask(p, files, base):
    path, fmt, v, st = cut.open_video(files, p['source'])
    fps, ts = p['fps'], cut.times(path, fmt)
    n = cut.length(ts, fps)
    size = SMALL[0] * SMALL[1]
    every = np.frombuffer(b''.join(cut.decode(path, fmt, f'scale={SMALL[0]}:{SMALL[1]}:flags=area,format=gray', size)), np.uint8).reshape(-1, size)
    if not len(every):
        raise RuntimeError('ffmpeg could not read the video')
    grid = [min(cut.frame_at(ts, f, fps), len(every) - 1) for f in range(n)]
    diff = np.array([np.abs(every[grid[i + 1]].astype(np.int16) - every[grid[i]]).mean() for i in range(n - 1)])
    send = speakers(cuts(diff, p['scenes'], fps), p['lines'], fps)
    frames = sum(b - a for a, b, *_ in send)
    if not send:
        return _answer({'ok': False, 'why': 'no shot where a person speaks on camera'}, base)
    if frames > MAX_SECONDS * fps:
        return _answer({'ok': False, 'why': f'{frames / fps:.0f} s of speech on camera, over {MAX_SECONDS}'}, base)
    at = lambda f: round(f * SR / fps)
    was, own = _pcm(files[p['speech']]), voices(p, files, at(n))
    if not len(was):
        raise Refused('the original has no sound')
    was = np.r_[was, np.zeros(max(0, at(n) - len(was)), np.float32)]
    parts, more, worst, secs = [], [], 0.0, frames / fps
    for i, who in enumerate(dict.fromkeys(w for _, _, w, _ in send)):
        mine, b0 = [x for x in send if x[2] == who], f'{base}.{i}'
        src = np.concatenate([was[at(a):at(a) + at(b) - at(a)] for a, b, *_ in mine])
        new = np.concatenate([np.clip(sum(own[w][at(a):at(b)] for w in both), -1, 1) for a, b, _, both in mine])
        snd, voice = b0 + '.src.wav', b0 + '.voice.wav'
        cut.wav(np.repeat(src[:, None], 2, 1), snd)
        cut.wav(np.repeat(new[:, None], 2, 1), b0 + '.new.wav')
        subprocess.run([*QUIET, '-y', '-f', 'wav', '-i', b0 + '.new.wav', '-ac', '1', '-c:a', 'pcm_s16le', voice], check=True, timeout=120, env=ENV)
        want = [grid[f] for a, b, *_ in mine for f in range(a, b)]
        clip, read, why = cut.write([(path, fmt, cut.look(v, st, p['w'], p['h']), want)], snd, p['w'], p['h'], fps, cut.colours(st), b0)
        for f in (snd, b0 + '.new.wav'):
            os.remove(f)
        if why:
            return _answer({'ok': False, 'why': why}, base)
        parts.append({'who': who, 'shots': [[a, b] for a, b, *_ in mine], 'frames': read['frames']})
        more += [(parts[-1], 'clip', clip, 'video/mp4'), (parts[-1], 'voice', voice, 'audio/wav')]
        worst = max(worst, read['worst'])
    c = {'ok': True, 'shots': [[a, b, who] for a, b, who, _ in send], 'frames': frames, 'worst': worst, 'parts': parts}
    return {**_answer({**c, 'parts': [dict(q) for q in parts]}, base), 'lips': c, 'more': more, 'seconds': round(secs, 3)}


def spoken(voice, n, fps):
    """Which of n frames have the voice in them."""
    x, k = _pcm(voice), SR // fps
    x = np.r_[x, np.zeros(max(0, n * k - len(x)), np.float32)][:n * k].reshape(n, k)
    return 20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-9) > QUIET_DB


def _look(path, fmt, vf=''):
    """A video seen small, in grey: one (cells high, cells wide) array of 8 x 8 cell sums a frame, not kept whole in memory."""
    w, h = GRID[0] // 8 * 8, GRID[1]
    for b in cut.decode(path, fmt, f'{vf}scale={GRID[0]}:{h}:flags=area,crop={w}:{h}:0:0,format=gray', w * h):
        yield np.frombuffer(b, np.uint8).reshape(h, w)


class Reader:
    """The frames of a video by their number, which only goes up."""
    def __init__(self, frames):
        self.frames, self.i, self.x = frames, -1, None

    def at(self, i):
        while self.i < i:
            self.x = next(self.frames)
            self.i += 1
        return self.x


def straight(p, src, clips, put, where, grid, apart, folder):
    """Look at every mouth the service drew (mouth.py). -> ({frame: share of the source's picture}, {askew, or unread: why})
    OpenCV is imported here only: the farm has it, the other machines have numpy alone, and there nobody looks."""
    w, h, share, found, until = p['w'], p['h'], {}, [], time.monotonic() + LOOKING
    size, bgr = w * h * 3 // 2, lambda b: cv2.cvtColor(np.frombuffer(b, np.uint8).reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_I420)
    readers = {}
    try:
        import cv2
        import mouth
        eye = mouth.Eye(folder, w, h)
        A = readers[-1] = Reader(cut.decode(src[0], src[1], cut.look(src[2], src[3], w, h), size))
        for i, (m, mf, mv, mst) in clips.items():
            readers[i] = Reader(cut.decode(m, mf, cut.look(mv, mst, w, h), size))
        for a, b in put:
            rows = []
            for f in range(a, b, mouth.EVERY):
                if time.monotonic() > until:
                    return share, {'askew': found, 'unread': f'no time left at frame {f}'}
                i, k = where[f]
                bad = mouth.askew(eye, bgr(readers[i].at(k)), lambda f=f: bgr(A.at(grid[f])))
                if bad:
                    rows.append((f, *bad))
            for z in mouth.stretches(rows):
                x0, y0, x1, y1 = z[3]
                cells = np.s_[max(0, int((y0 + y1) / 2 / h * 60)):int(y1 / h * 60) + 1, max(0, int(x0 / w * 33)):int(x1 / w * 33) + 1]
                share |= mouth.fades(z, (a, b), lambda f, c=cells: float(apart[f][c].mean()))
                found.append([z[0], z[1], round(z[2], 1)])
        return share, {'askew': found}
    except Exception as e:       # whatever it is: a look that fails costs nobody the lips
        return {}, {'askew': [], 'unread': 'the look failed: ' + type(e).__name__}
    finally:
        for r in readers.values():
            r.frames.close()


def back(p, files, base):
    path, fmt, v, st = cut.open_video(files, p['source'])
    fps, w, h = p['fps'], p['w'], p['h']
    ts = cut.times(path, fmt)
    n = cut.length(ts, fps)
    if max(q['shots'][-1][1] for q in p['parts']) > n:
        raise Refused('a shot ends after the video')
    grid = [cut.frame_at(ts, f, fps) for f in range(n)]
    where, said, clips, left, why = {}, {}, {}, [], []      # where: frame of the video -> (part, frame of its clip)
    for i, q in enumerate(p['parts']):
        made, mfmt, mv, mst = cut.open_video(files, q['made'])
        mts, asked = cut.times(made, mfmt), sum(b - a for a, b in q['shots'])
        rate = (len(mts) - 1) / (mts[-1] - mts[0]) if len(mts) > 1 and mts[-1] > mts[0] else 0
        if not asked - 4 <= len(mts) <= asked + 4 or abs(rate - fps) > 0.2 or abs(mv['width'] / mv['height'] - w / h) > 0.02:
            left += [list(x) for x in q['shots']]
            why.append(f'the service gave {len(mts)} frames at {rate:.1f} a second for {asked} at {fps}, {mv["width"]} x {mv["height"]}')
            continue
        clips[i], talk = (made, mfmt, mv, mst), spoken(files[q['voice']], asked, fps)
        for k, f in enumerate(f for a, b in q['shots'] for f in range(a, b)):
            where[f], said[f] = (i, min(k, len(mts) - 1)), bool(talk[k])
    if not clips:
        return _answer({'ok': False, 'why': why[0]}, base)
    shots = sorted(x for i in clips for x in p['parts'][i]['shots'])
    # 1. what changed, seen small
    A, B = Reader(_look(path, fmt)), {i: Reader(_look(c[0], c[1])) for i, c in clips.items()}
    moved, put, apart = 0, [], {}
    for a, b in shots:
        off, m = [], 0
        for f in range(a, b):
            i, k = where[f]
            d = np.abs(A.at(grid[f]).astype(np.int16) - B[i].at(k)).reshape(GRID[1] // 8, 8, -1, 8).mean((1, 3))
            off.append(d.mean())
            apart[f] = d
            m += said[f] and bool((d > MOVED).any())
        same = float(np.median(off)) < ALIEN
        (put if same else left).append([a, b])
        moved += m if same else 0
    for x in (A, *B.values()):
        x.frames.close()
    c = {'speech': sum(said.values()), 'moved': moved, 'left': sorted(left)}
    if not put or not moved:
        return _answer({'ok': False, 'why': 'no mouth moved' if put else 'the service gave another picture', **c}, base)
    # 2. where a mouth came back askew, the source's frames
    share, seen = straight(p, (path, fmt, v, st), clips, put, where, grid, apart, os.path.dirname(base) or '.')
    c.update(seen)
    # 3. the video with those shots in it
    out, small = base + '.mp4', base + '.gray'
    tags, gsize = cut.colours(st), cut.SMALL[0] * cut.SMALL[1]
    grey = f'scale={cut.SMALL[0]}:{cut.SMALL[1]}:flags=area,format=gray'
    enc = subprocess.Popen([*QUIET, '-y', *tags, '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-', '-map', '0:v', '-c:v', 'libx264',
                            '-preset', 'fast', '-crf', '15', '-maxrate', str(cut.TOP), '-bufsize', str(cut.TOP), '-pix_fmt', 'yuv420p', *tags, '-movflags', '+faststart',
                            '-f', 'mp4', out, '-map', '0:v', '-vf', grey, '-f', 'rawvideo', small], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV)
    size, mine = w * h * 3 // 2, {f for a, b in put for f in range(a, b)}
    A = Reader(cut.decode(path, fmt, cut.look(v, st, w, h), size))
    B = {i: Reader(cut.decode(m, mf, cut.look(mv, mst, w, h), size)) for i, (m, mf, mv, mst) in clips.items() if any(where[f][0] == i for f in mine)}
    try:
        for f in range(n):
            x = A.at(grid[f])
            if f in mine:
                y, k = B[where[f][0]].at(where[f][1]), share.get(f, 0)
                x = y if not k else x if k == 1 else (np.frombuffer(x, np.uint8) * np.float32(k) + np.frombuffer(y, np.uint8) * np.float32(1 - k) + 0.5).astype(np.uint8).tobytes()
            enc.stdin.write(x)
        enc.stdin.close()
    except (BrokenPipeError, StopIteration):
        enc.stdin.close()
        raise RuntimeError('the video could not be written') from None
    finally:
        for x in (A, *B.values()):
            x.frames.close()
    if enc.wait(timeout=600):
        raise RuntimeError('ffmpeg could not write the video')
    got, asked_, worst = 0, np.fromfile(small, np.uint8).reshape(-1, gsize).astype(np.int16), 0.0
    for b in cut.decode(out, 'mov', grey, gsize):
        if got < len(asked_):
            worst = max(worst, float(np.abs(np.frombuffer(b, np.uint8) - asked_[got]).mean()))
        got += 1
    os.remove(small)
    if got != n or worst > cut.WORST:
        return _answer({'ok': False, 'why': f'the file is not what was asked: {got} of {n} frames, a frame off by {worst:.1f}', **c}, base)
    return {'lips': {'ok': True, 'shots': put, **c, 'frames': got, 'worst': round(worst, 2)}, 'mime': 'video/mp4', 'format': 'mp4', 'width': w, 'height': h,
            'seconds': round(n / fps, 3), 'bytes': os.path.getsize(out), 'path': out}


def _answer(c, base):
    with open(base + '.json', 'w') as f:
        json.dump(c, f)
    return {'lips': c, 'mime': 'application/json', 'format': 'json', 'bytes': os.path.getsize(base + '.json'), 'path': base + '.json'}


def render_safe(body, files, base):
    """For a batch: an error here is this item's own answer, never the end of the batch. -> the numbers the job reports + `path` (and `more`: (the dict that names it, its key, path, mime) of every further file)"""
    try:
        p = plan(body)
        return (ask if p['step'] == 'ask' else back)(p, files, base)
    except Refused as e:
        return _answer({'ok': False, 'why': str(e)[:200]}, base)
    except (RuntimeError, ValueError, ArithmeticError, IndexError, KeyError, MemoryError, OSError, StopIteration, subprocess.SubprocessError) as e:
        return _answer({'ok': False, 'why': 'it failed: ' + type(e).__name__}, base)
