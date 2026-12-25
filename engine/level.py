#!/usr/bin/env python3
"""Bring a finished video (or a sound file) to one loudness: -14 LUFS, true peak at most -1 dBTP; the picture is copied, never touched.

Why (2026-12-24): the finished videos of one week lay between -13.6 and -21.4 LUFS, whatever their makers' voices and source ads
happened to be. In a feed the quiet one is heard as weaker than the ad before it.

    body = {"level": 1, "source": URL}                     (optional "target": -14, "peak": -1)
The answer's `level`: {ok: true, changed, from, fromPeak, to, peak, gain, limited} (LUFS, dBTP, dB). changed: the file is the same video
with its sound levelled (the picture copied bit for bit); not changed (already within NEAR of the target, no peak over the limit): the answer
itself as JSON, the caller keeps its own file. {ok: false, why} (JSON too): no sound, silence, or it could not be done; keep the file.

How: the whole file gets ONE gain, so what is loud against what (voice over music, a pause, a whisper) stays as the mix made it. Never
loudnorm's own second pass: with a target its peak limit does not allow it turns into a compressor without a word, and one that has
already been through it pumps. Where the gain would push a peak over the limit, a limiter takes the peaks only, at most DEEPEST dB of
them; a file that would need more stays a little under the target instead, and `to` says so.

For another engine: level_file(src, dst, target, peak) → the same numbers. dst .wav gets 48 kHz 16-bit PCM, dst .mp4 the picture copied and
AAC sound. src = any local file ffmpeg reads (pass fmt to name the demuxer of a file that came from outside).
By hand: python3 engine/level.py IN.mp4 OUT.mp4"""
import json, os, re, subprocess, sys

from stills import ENV, Refused, _num, probe, sniff

TARGET, PEAK = -14.0, -1.0
NEAR, OVER = 1.0, 0.5            # LU from the target and dB over the peak limit: this close is levelled already (nobody hears it, and the
                                 # sound is not encoded once more for it)
DEEPEST = 7.0                    # dB: the most a limiter may take off a peak
SILENT = -50.0                   # LUFS: under this there is nothing to level
AAC_ROOM = 0.4                   # dB: AAC gives back peaks a little higher than it was handed (more on sharp clicks: measured, then done again)
ROUNDS = 4                       # a limiter eats loudness, so the gain is corrected on the measured result
QUIET = ['ffmpeg', '-nostdin', '-hide_banner', '-y']


def is_level(body):
    return isinstance(body, dict) and 'level' in body


def plan(body):
    """Check a level body; raises Refused."""
    if body.get('level') != 1 or isinstance(body.get('level'), bool) or 'source' not in body or set(body) - {'level', 'source', 'target', 'peak'}:
        raise Refused('level v1 with source (target, peak) expected')
    if not isinstance(body['source'], str) or not re.fullmatch(r'https://[^\s"\'<>]{4,2000}', body['source']):
        raise Refused('source must be an https URL')
    return {'source': body['source'], 'target': _num(body.get('target', TARGET), 'target', lo=-24, hi=-9), 'peak': _num(body.get('peak', PEAK), 'peak', lo=-6, hi=0)}


def _run(args, what):
    r = subprocess.run([*QUIET, *args], capture_output=True, text=True, errors='replace', timeout=600, env=ENV)
    if r.returncode:
        raise RuntimeError(f'ffmpeg could not {what}')
    return r.stderr


def has_sound(path, fmt=None):
    r = subprocess.run(['ffprobe', '-v', 'error', *(['-f', fmt] if fmt else []), '-select_streams', 'a:0', '-show_entries', 'stream=codec_name', '-of', 'csv=p=0', path],
                       capture_output=True, text=True, timeout=60, env=ENV)
    return bool(r.stdout.strip())


def measure(path, fmt=None):
    """(integrated loudness in LUFS, true peak in dBTP) of the file's first sound track; -inf for silence."""
    err = _run([*(['-f', fmt] if fmt else []), '-i', path, '-map', '0:a:0', '-af', 'loudnorm=print_format=json', '-f', 'null', '-'], 'measure the sound')
    m = re.findall(r'\{[^{}]*"input_i"[^{}]*\}', err)
    if not m:
        raise RuntimeError('ffmpeg gave no loudness')
    d = json.loads(m[-1])
    return float(d['input_i']), float(d['input_tp'])


def _write(src, fmt, wav, gain, ceiling):
    """The sound of src with one gain; ceiling = the limiter's (None = no peak comes near it). first_pts=0: a track that starts late keeps its place."""
    af = ['aresample=48000:async=1:first_pts=0', f'volume={gain:.3f}dB:precision=double']
    if ceiling is not None:             # at 192 kHz a sample peak is the true peak; latency=1 gives back the time the limiter looks ahead
        af += ['aresample=192000', f'alimiter=limit={10 ** (ceiling / 20):.6f}:attack=5:release=80:level=0:latency=1', 'aresample=48000']
    _run([*(['-f', fmt] if fmt else []), '-i', src, '-map', '0:a:0', '-af', ','.join(af), '-c:a', 'pcm_s16le', wav], 'write the sound')


def level_file(src, dst, target=TARGET, peak=PEAK, fmt=None):
    """src → dst at `target` LUFS, true peak at most `peak`. → {ok, changed, from, fromPeak, to, peak, gain, limited} or {ok: false, why}.
    dst counts only when changed is true (an answer {ok: false} may leave a file there: do not use it)."""
    if not has_sound(src, fmt):
        return {'ok': False, 'why': 'no sound track'}
    i0, p0 = measure(src, fmt)
    if not i0 > SILENT:
        return {'ok': False, 'why': 'silent'}
    said = {'ok': True, 'changed': False, 'from': round(i0, 1), 'fromPeak': round(p0, 1), 'to': round(i0, 1), 'peak': round(p0, 1), 'gain': 0.0, 'limited': False}
    if abs(target - i0) <= NEAR and p0 <= peak + OVER:
        return said
    video, wav, room = not dst.lower().endswith('.wav'), dst + '.level.wav', 0.0
    if video:
        room = AAC_ROOM
    most = peak - room - p0 + DEEPEST            # the gain whose highest peak the limiter still takes
    try:
        for _ in range(3):
            top, gain = peak - room, min(target - i0, most)
            for _ in range(ROUNDS):
                limited = p0 + gain > top
                _write(src, fmt, wav, gain, top if limited else None)
                i1, p1 = measure(wav)
                step = min(target - i1, most - gain)
                if not limited or abs(step) <= 0.2:
                    break
                gain += step
            if not video:
                os.replace(wav, dst)
                break
            _run([*(['-f', fmt] if fmt else []), '-i', src, '-i', wav, '-map', '0:v:0?', '-map', '1:a:0', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '256k',
                  '-map_metadata', '0', '-movflags', '+faststart', '-f', 'mp4', dst], 'write the video')
            i1, p1 = measure(dst, 'mov')
            if p1 <= peak + OVER:
                break
            room += min(2.0, p1 - peak)          # sharp clicks: AAC gave back more than AAC_ROOM, the limiter leaves more room for it
    finally:
        if os.path.exists(wav):
            os.remove(wav)
    # worse than it was = further from the target and no longer near it (a peak taken off a track at -13.9 may leave it at -14.2), or a higher peak
    if abs(target - i1) > max(abs(target - i0), NEAR) or p1 > max(peak + OVER, p0):
        return {'ok': False, 'why': f'the sound would come out at {i1:.1f} LUFS, peak {p1:.1f}, from {i0:.1f}, {p0:.1f}'}
    return {**said, 'changed': True, 'to': round(i1, 1), 'peak': round(p1, 1), 'gain': round(gain, 1), 'limited': limited}


def _answer(g, base):
    with open(base + '.json', 'w') as f:
        json.dump(g, f)
    return {'level': g, 'mime': 'application/json', 'format': 'json', 'bytes': os.path.getsize(base + '.json'), 'path': base + '.json'}


def _picture(path):
    """What was copied: the md5 of the video track's packets."""
    r = subprocess.run([*QUIET, '-v', 'error', '-f', 'mov', '-i', path, '-map', '0:v:0', '-c', 'copy', '-f', 'streamhash', '-hash', 'md5', '-'], capture_output=True, text=True, timeout=120, env=ENV)
    return r.stdout.strip() if not r.returncode else None


def render(body, files, base):
    p = plan(body)
    path = files.get(p['source'])
    if not path or not os.path.isfile(path):
        raise RuntimeError('a source was not downloaded')
    fmt = sniff(path)
    if not fmt:
        raise Refused('a source is not an MP4 / MOV video')
    v, out = probe(path, fmt), base + '.mp4'
    g = level_file(path, out, p['target'], p['peak'], fmt)
    if not g['ok'] or not g['changed']:
        return _answer(g, base)
    # the check: the picture is the very same track, and the length too
    same = _picture(path)
    if not same or same != _picture(out) or abs(probe(out, 'mov')['dur'] - v['dur']) > 0.1:
        return _answer({'ok': False, 'why': 'the file written again is not the same video'}, base)
    return {'level': g, 'mime': 'video/mp4', 'format': 'mp4', 'width': v['width'], 'height': v['height'], 'seconds': round(v['dur'], 3), 'bytes': os.path.getsize(out), 'path': out}


def render_safe(body, files, base):
    """render() for a batch: an error here is this item's own answer, never the end of the batch. -> the numbers the job reports + `path`"""
    try:
        return render(body, files, base)
    except (Refused, RuntimeError, ValueError, ArithmeticError, IndexError, KeyError, OSError, subprocess.SubprocessError) as e:
        return _answer({'ok': False, 'why': 'it failed: ' + type(e).__name__}, base)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(json.dumps(level_file(sys.argv[1], sys.argv[2])))
