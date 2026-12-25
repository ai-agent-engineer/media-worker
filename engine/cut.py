#!/usr/bin/env python3
"""Cut one finished video into a shorter one: runs of its frames back to back, its own sound joined under them.

Why (2026-12-24, the caller's ≤ 60 s versions of finished ads): Creatomate rendered them one at a time in a queue every other flow
waits in, could only lay whole pieces side by side (so a shot that belonged to a removed piece showed for a few frames where the
source changes picture under the voice), and faded the sound to silence at every join.

    body = {"cut": 1, "source": URL, "fps": 30, "width": 1080, "height": 1920,
            "video": [[first, count], [first, count, span], ...],
            "audio": [[at, from, secs], ...]}                      (optional "level": 1)
video: the picture, run after run. Frame n of the source is what a player shows at n / fps: its first frame at or after that moment
    (floored to the millisecond, as in stills.py), so a source of another rate is read on the same grid. A run shows `count` frames
    from `first` on; with `span` it shows only `span` source frames in that time (1 = a still, less than count = slower), which is how
    a caller covers a few frames it does not want to show. Runs go forward in the source: no run starts before a frame already shown.
audio: the sound, piece after piece, in seconds: `secs` of the source from `from` on, laid at `at`. Where a piece starts before the one
    before it has ended the two are cross-faded over that time (at most FADE_MAX) at equal loudness, so the music has no hole; two pieces
    that only touch get a fade of a few milliseconds each. A source without sound gives a video without sound.
level: the joined sound is brought to one loudness (level.py, -14 LUFS / -1 dBTP) before it is encoded, so it is encoded once.
The answer's `cut`: {ok: true, frames, joins, worst, of} beside width, height, seconds, bytes: the file was read back and every one of its frames
compared with the source frame it should show (`worst` = the largest mean difference, 0-255, of a frame seen small); of = how many frames the
source has on this grid, so a caller that puts the piece back (join.py) knows where the video ends; with level also
level: {ok, changed, from, to, peak, gain, ...}, where ok: false only means the sound stayed as it was. {ok: false, why} when the source
cannot be read or the file is not what was asked. The item's file is then that JSON."""
import bisect, json, math, os, re, struct, subprocess

import numpy as np

import level
from heal import _tags
from stills import ENV, Refused, probe, sniff

SR = 48000
MAX_RUNS, MAX_SECONDS, FADE_MAX, BUTT = 400, 600, 0.5, 0.003
CRF, TOP = '17', 12_000_000         # bits a second at most: a minute stays under 90 MB, and past 100 MB the callers refuse a file
SMALL = (54, 96)                    # the size at which the file is compared with what it should show
WORST = 6.0                         # grey levels: re-encoding moves a small frame by 1-2, the next frame of a moving shot by more
QUIET = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error']


def is_cut(body):
    return isinstance(body, dict) and 'cut' in body


def whole(x, lo, hi, what):
    if isinstance(x, bool) or not isinstance(x, int) or not lo <= x <= hi:
        raise Refused(f'{what}: a whole number from {lo} to {hi} expected')
    return x


def _secs(x, what, lo=0.0):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not lo <= x <= 7200:
        raise Refused(f'{what}: {x!r}')
    return float(x)


def https(u):
    if not isinstance(u, str) or not re.fullmatch(r'https://[^\s"\'<>]{4,2000}', u):
        raise Refused('source must be an https URL')
    return u


def plan(body):
    """Check a cut body; raises Refused. -> {source, fps, w, h, runs: [(first, count, span)], n, pieces: [(at, from, secs)]}"""
    keys = {'cut', 'source', 'fps', 'width', 'height', 'video', 'audio'}
    if body.get('cut') != 1 or isinstance(body.get('cut'), bool) or set(body) - {'level'} != keys:
        raise Refused('cut v1 with ' + ', '.join(sorted(keys - {'cut'})) + ' (level) expected')
    if 'level' in body and (body['level'] != 1 or isinstance(body['level'], bool)):
        raise Refused('level: 1 expected')
    fps = whole(body['fps'], 10, 60, 'fps')
    w, h = whole(body['width'], 16, 2160, 'width'), whole(body['height'], 16, 3840, 'height')
    if w % 2 or h % 2:
        raise Refused('width and height must be even')
    if not isinstance(body['video'], list) or not 1 <= len(body['video']) <= MAX_RUNS:
        raise Refused(f'video: 1-{MAX_RUNS} runs expected')
    runs, last = [], -1
    for k, r in enumerate(body['video']):
        if not isinstance(r, list) or len(r) not in (2, 3):
            raise Refused(f'video run {k}: [first, count] or [first, count, span] expected')
        first, count = whole(r[0], 0, 10 ** 6, f'video run {k} first'), whole(r[1], 1, 10 ** 6, f'video run {k} count')
        span = whole(r[2], 1, count, f'video run {k} span') if len(r) == 3 else count
        if first < last:
            raise Refused(f'video run {k} goes back in the source')
        last = first + span - 1
        runs.append((first, count, span))
    n = sum(c for _, c, _ in runs)
    if n > MAX_SECONDS * fps:
        raise Refused(f'longer than {MAX_SECONDS} s')
    if not isinstance(body['audio'], list) or len(body['audio']) > MAX_RUNS:
        raise Refused(f'audio: at most {MAX_RUNS} pieces expected')
    pieces, end, before = [], 0.0, -1.0
    for k, p in enumerate(body['audio']):
        if not isinstance(p, list) or len(p) != 3:
            raise Refused(f'audio piece {k}: [at, from, secs] expected')
        at, frm, secs = _secs(p[0], f'audio piece {k} at'), _secs(p[1], f'audio piece {k} from'), _secs(p[2], f'audio piece {k} secs', 0.01)
        over = end - at
        if at <= before or over > FADE_MAX or (pieces and over > min(secs, pieces[-1][2]) / 2):
            raise Refused(f'audio piece {k} must start after the one before it and meet it for {FADE_MAX} s at most')
        if at + secs > n / fps + 0.05:
            raise Refused(f'audio piece {k} ends after the picture')
        before, end = at, at + secs
        pieces.append((at, frm, secs))
    return {'source': https(body['source']), 'fps': fps, 'w': w, 'h': h, 'runs': runs, 'n': n, 'pieces': pieces}


def times(path, fmt):
    """The moment of every frame of the video in the order they are shown (s)."""
    r = subprocess.run(['ffprobe', '-v', 'error', '-f', fmt, '-select_streams', 'v:0', '-show_entries', 'packet=pts_time,flags', '-of', 'csv=p=0', path],
                       capture_output=True, text=True, timeout=120, env=ENV)
    rows = [x.split(',') for x in r.stdout.split()]
    out = sorted(float(x[0]) for x in rows if len(x) > 1 and x[0] != 'N/A' and 'D' not in x[1])      # D = cut off by the file's edit list
    if r.returncode or not out:
        raise RuntimeError('ffprobe could not read the frame times')
    return out


def frame_at(ts, f, fps):
    """Which frame of the file is frame f of the grid: the first one at or after its floored moment; None past the end."""
    i = bisect.bisect_left(ts, math.floor(f * 1000 / fps + 1e-6) / 1000 - 5e-4)
    return i if i < len(ts) else None


def open_video(files, src):
    """-> (path, demuxer, probe, stream tags) of a downloaded source."""
    path = files.get(src)
    if not path or not os.path.isfile(path):
        raise RuntimeError('a source was not downloaded')
    fmt = sniff(path)
    if not fmt:
        raise Refused('a source is not an MP4 / MOV video')
    v, (st, _, _) = probe(path, fmt), _tags(path, fmt)
    if st.get('color_transfer') in ('smpte2084', 'arib-std-b67'):
        raise Refused('an HDR source')
    return path, fmt, v, st


def decode(path, fmt, vf, size):
    """Every frame of the video as raw bytes, in order."""
    p = subprocess.Popen([*QUIET, '-f', fmt, '-i', path, '-map', '0:v:0', '-vf', vf, '-fps_mode', 'passthrough', '-f', 'rawvideo', '-'],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV, bufsize=size)
    try:
        while True:
            b = p.stdout.read(size)
            if len(b) < size:
                break
            yield b
        if p.wait(timeout=60):
            raise RuntimeError('ffmpeg could not read the video')
    finally:
        p.stdout.close()
        if p.poll() is None:
            p.kill()
            p.wait()


def sound(path, fmt, pieces, total):
    """The joined sound: (samples, 2) float32 at 48 kHz, `total` s long; None = the source has no sound."""
    r = subprocess.run([*QUIET, '-f', fmt, '-i', path, '-map', '0:a:0?', '-af', f'aresample={SR}:async=1:first_pts=0', '-ac', '2', '-ar', str(SR), '-f', 'f32le', '-'],
                       capture_output=True, timeout=300, env=ENV)
    pcm = np.frombuffer(r.stdout[:len(r.stdout) // 8 * 8], np.float32).reshape(-1, 2)
    if not len(pcm):
        return None
    if r.returncode:
        raise RuntimeError('ffmpeg could not read the sound')
    return join(pcm, pieces, round(total * SR))


def join(pcm, pieces, n):
    """The pieces of pcm laid over n samples, neighbours cross-faded where they overlap."""
    out, end = np.zeros((n, 2), np.float32), 0
    for k, (at, frm, secs) in enumerate(pieces):
        i, j = round(at * SR), round(frm * SR)
        m = min(round((at + secs) * SR), n) - i
        seg = np.zeros((m, 2), np.float32)
        got = pcm[j:j + m]
        seg[:len(got)] = got
        over = end - i
        if k and over <= 0:                         # they only touch (or a pause lies between): no click
            b = min(round(BUTT * SR), m, end)
            ramp = np.linspace(0, 1, b, endpoint=False, dtype=np.float32)[:, None]
            seg[:b] *= ramp
            out[end - b:end] *= 1 - ramp
        elif k:
            t = (np.arange(over, dtype=np.float32) + 0.5)[:, None] / over * (np.pi / 2)
            a, b, x, y = np.cos(t), np.sin(t), out[i:i + over], seg[:over]
            # at equal loudness whatever the two have in common: cos / sin alone would lift the same music by 3 dB in the middle
            power = float(np.sqrt((x * x).sum(dtype=np.float64) * (y * y).sum(dtype=np.float64)))
            same = min(1.0, max(0.0, float((x * y).sum(dtype=np.float64)) / power)) if power > 1e-9 else 0.0
            seg[:over] = (x * a + y * b) / np.sqrt(1 + 2 * same * a * b)
        out[i:i + m] = seg
        end = i + m
    return out


def wav(pcm, path):
    """The samples as a 32-bit float WAV: nothing is rounded or clipped before the last encoding."""
    b = pcm.astype('<f4').tobytes()
    with open(path, 'wb') as f:
        f.write(b'RIFF' + struct.pack('<I', 36 + len(b)) + b'WAVEfmt ' + struct.pack('<IHHIIHH', 16, 3, 2, SR, SR * 8, 8, 32) + b'data' + struct.pack('<I', len(b)))
        f.write(b)


def levelled(snd, out):
    """The joined sound at one loudness -> (the file to use, what was done). Left as it is when that cannot be done."""
    try:
        g = level.level_file(snd, out, peak=level.PEAK - level.AAC_ROOM)
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as e:
        g = {'ok': False, 'why': 'it failed: ' + type(e).__name__}
    return (out if g['ok'] and g['changed'] else snd), g


def look(v, st, w, h):
    """The filter that brings a source's frames to the size, range and pixel format of the file that is written."""
    fit = '' if (v['width'], v['height']) == (w, h) else f'scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},'
    return fit + ('scale=in_range=pc:out_range=tv,' if st.get('color_range') == 'pc' else '') + 'format=yuv420p'


def colours(st):
    """The colour tags the written file carries: the source's own, always in video range."""
    tags = [x for key, opt in (('color_space', '-colorspace'), ('color_primaries', '-color_primaries'), ('color_transfer', '-color_trc'))
            if re.fullmatch(r'[a-z0-9-]{3,20}', str(st.get(key) or '')) and st[key] != 'unknown' for x in (opt, st[key])]
    return tags + (['-color_range', 'tv'] if st.get('color_range') in ('pc', 'tv') else [])


def write(shots, snd, w, h, fps, tags, base):
    """Encode shots = [(path, demuxer, filter, the source frame of every frame shown), ...] one after another over the sound file snd (None = silent),
    then read the file back. -> (path, {frames, worst}, why it is not what was asked or None)"""
    small, out = base + '.gray', base + '.mp4'
    grey = f'scale={SMALL[0]}:{SMALL[1]}:flags=area,format=gray'
    # the tags stand on the raw frames too: ffmpeg 7 and later take untagged ones for BT.601 and convert them to what the file is tagged
    enc = subprocess.Popen([*QUIET, '-y', *tags, '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-',
                            *(['-f', 'wav', '-i', snd, '-map', '0:v', '-map', '1:a', '-c:a', 'aac', '-b:a', '256k'] if snd else ['-map', '0:v']),
                            '-c:v', 'libx264', '-preset', 'fast', '-crf', CRF, '-maxrate', str(TOP), '-bufsize', str(TOP), '-pix_fmt', 'yuv420p', *tags,
                            '-movflags', '+faststart', '-f', 'mp4', out, '-map', '0:v', '-vf', grey, '-f', 'rawvideo', small],
                           stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV)
    whole_ = True
    try:
        for path, fmt, vf, want in shots:
            at, frames = 0, decode(path, fmt, vf, w * h * 3 // 2)
            try:
                for i, b in enumerate(frames):
                    while at < len(want) and want[at] == i:
                        enc.stdin.write(b)
                        at += 1
                    if at == len(want):
                        break
            finally:
                frames.close()
            whole_ = whole_ and at == len(want)
        enc.stdin.close()
    except BrokenPipeError:
        pass
    if enc.wait(timeout=600) or not whole_:
        raise RuntimeError('ffmpeg could not write the cut' if whole_ else 'the source ended before the cut did')
    # the file read back: as many frames as asked, each the one it should be, the sound as long as the picture
    size, worst, n, asked_n = SMALL[0] * SMALL[1], 0.0, 0, sum(len(s[3]) for s in shots)
    asked = np.fromfile(small, np.uint8).reshape(-1, size).astype(np.int16)
    for b in decode(out, 'mov', grey, size):
        if n < len(asked):
            worst = max(worst, float(np.abs(np.frombuffer(b, np.uint8) - asked[n]).mean()))
        n += 1
    os.remove(small)
    dur, total = probe(out, 'mov')['dur'], asked_n / fps
    why = None
    if n != asked_n or len(asked) != n or worst > WORST or abs(dur - total) > 0.1:
        why = f'the file is not the cut that was asked: {n} of {asked_n} frames, {dur:.2f} of {total:.2f} s, a frame off by {worst:.1f}'
    return out, {'frames': n, 'worst': round(worst, 2)}, why


def length(ts, fps):
    """How many frames of the grid the source shows: frame length - 1 is its last one."""
    n = int(ts[-1] * fps) + 2
    while n and frame_at(ts, n - 1, fps) is None:
        n -= 1
    return n


def wanted(ts, runs, fps):
    """The source frame of every frame the runs show; raises Refused when one is past the end."""
    want = [frame_at(ts, first + i * span // count, fps) for first, count, span in runs for i in range(count)]
    if None in want:
        raise Refused('the cut goes past the end of the source')
    return want


def render(body, files, base):
    p = plan(body)
    path, fmt, v, st = open_video(files, p['source'])
    w, h, fps = p['w'], p['h'], p['fps']
    ts = times(path, fmt)
    want = wanted(ts, p['runs'], fps)
    total = p['n'] / fps
    pcm = sound(path, fmt, p['pieces'], total) if p['pieces'] else None
    snd, loud = base + '.wav', None
    if pcm is not None:
        wav(pcm, snd)
        if 'level' in body:
            snd, loud = levelled(snd, base + '.level.wav')
    out, read, why = write([(path, fmt, look(v, st, w, h), want)], snd if pcm is not None else None, w, h, fps, colours(st), base)
    for f in (base + '.wav', base + '.level.wav'):
        if os.path.exists(f):
            os.remove(f)
    c = {'ok': True, 'frames': read['frames'], 'joins': len(p['pieces']) - 1 if p['pieces'] else 0, 'worst': read['worst'], 'of': length(ts, fps), **({'level': loud} if loud else {})}
    if why:
        return _answer({**c, 'ok': False, 'why': why}, base)
    return {'cut': c, 'mime': 'video/mp4', 'format': 'mp4', 'width': w, 'height': h, 'seconds': round(total, 3), 'bytes': os.path.getsize(out), 'path': out}


def _answer(c, base):
    with open(base + '.json', 'w') as f:
        json.dump(c, f)
    return {'cut': c, 'mime': 'application/json', 'format': 'json', 'bytes': os.path.getsize(base + '.json'), 'path': base + '.json'}


def render_safe(body, files, base):
    """render() for a batch: an error here is this item's own answer, never the end of the batch. -> the numbers the job reports + `path`"""
    try:
        return render(body, files, base)
    except Refused as e:
        return _answer({'ok': False, 'why': str(e)[:200]}, base)
    except (RuntimeError, ValueError, ArithmeticError, IndexError, MemoryError, OSError, subprocess.SubprocessError) as e:
        return _answer({'ok': False, 'why': 'it failed: ' + type(e).__name__}, base)
