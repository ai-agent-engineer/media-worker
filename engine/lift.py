#!/usr/bin/env python3
"""Take the captions that stand on a see-through plate off a video: the plate by its own sum, the letters from the frames beside.

Why (2026-12-24, the caller's cleaner): burned-in captions are erased by a model that redraws the picture where it finds letters. Over a dark
plate that lets a fifth of the picture through it erased nothing (nine seconds of one hook kept every word), or the words and not the plate,
and where it did erase, it painted other hands than the actor's. But such a plate hides nothing: what is seen is `through` x the picture + a constant, the
same numbers on every pixel of every caption of a video. Taken off by that sum the real picture comes back; what is left to find is the thin
strokes of the letters, and most of them stand elsewhere a caption earlier or later. No model, no cost, no invention.

    body = {"lift": 1, "source": URL, "bands": [[from, to, y0, y1], ...], "keep": [[from, to], ...]}        (bands as in lines.py: where captions stand;
           keep, optional = the seconds that stay as they are: shots the caller does not show from this file. Their captions are read all the same;
           print, optional = where the fine print stands, fineprint.py's asks: it goes off every frame in the same pass, kept shots too. With it bands may be [];
           title, optional = where titles stand, title.py's asks: those on a calm ground go off in the same pass. With it bands may be [] as well. An ask with
           "card": 1 is of a shot the caller shows as it is, an end card: its words go off in a second file only, which is the first one but for them)
The file is the video without those captions (H.264, no sound, same size, rate and number of frames; everything else is only encoded again).
The answer has `lines` (lines.py's own answer: this item reads the bands first) and
    lift: {ok: true, pages, frames, plates: [{through, pages}], done: [[from, to, x0, x1, y0, y1, frames, missed, near], ...], opaque, unclear, dense, seconds, took}
done = the captions taken off: the seconds of their first frame and of the end of their last one, the plate's box in thousandths of the frame, on how
many frames, how many frames inside that time kept it, and the share of the letters' pixels that frames of other captions had (a hand's come from its own).
opaque = captions on a plate nothing shows through, unclear = whose letters or sides do not stand out, dense = whose letters with their outline hide most of
the plate, so that too much would have to be painted: all three stay as they are. took = seconds by step.
{ok: false, why} = no caption to take off or it could not be done. print = fineprint.py's report, when it was asked, {lines: [], asked: [], why} when that
failed or there was no time left for it: a line that came off is reason enough for a video. title = title.py's report in the same way, {asked: []} with a `why`
when nothing could be tried: a title that came off is reason enough too. Without any of them there is no video and the caller goes on with its source.
of, rate = how many frames the video has and how many a second. The second file is hosted beside the first and its link is `cards`; it is made only when there is a first one and
such a title went.

How: lines.py says which lines stand where and when. In three frames of each caption every straight line near its letters is tried as a side of the plate:
the samples inside must be the same function of the samples outside, in brightness and in both colours (`proof`). The few functions that explain most
captions are the video's plates (`styles`). What the captions it is sure about have in common, the middle between the sides, the padding and the rows
they stand on (`common`), then places the others: over a dark coat nothing shows a side. The same rows are searched on frames where nobody read a caption.
Sides are placed to a tenth of a pixel, the corners' radius is the one that leaves the least behind, and the way the plate sets in across its sides is
measured. In every frame the plate's presence is measured again on its own rim (a fade is a share of it), and in the dark on its letters, so a caption that
changes is taken off on the very frame it changes. A solid plate, a button of an app and a box with a side where none is (`astray`) are left alone.
A letter is what the plate could not let through, with the dark outline all letters of the video may have (`outline`). Its pixels are looked up in the
nearest frames of the shot where other words or none stand, moved along with the picture (optical flow), when what stands round them agrees; what moves by
itself, a hand, a few frames on, when it has come out from under the letter. The rest is painted from round it. Print that stays on the video (a legal
line) is no source, and where a plate reaches it its letters stay whole (`Print`).

This file runs twice, like lines.py: the worker imports it (numpy only, plan and render), and render() starts it as a program of its own with the
reader's packages (opencv among them) and without the job's secrets."""
import collections, concurrent.futures, json, math, mmap, multiprocessing, os, subprocess, sys, time

import numpy as np

import bare
import lines as reading
import scroll
from stills import ENV, Refused, probe, sniff
from sweep import _packages

GAP, DEEP = 3, 3            # pixels at 1080: the samples beside a line start GAP away and are DEEP deep
TOL, REL = 6.0, 0.03        # grey levels a sample may be off, plus a share of its brightness
TELL, TELLS = 14, 30        # a sample tells a plate from no plate when the two differ by more; and says it with full weight from this on
FAR_X, FAR_Y = 150, 90      # pixels at 1080: how far outside the letters a side is looked for
CLEAR, MOST = 0.12, 0.85    # less of the picture than this comes through: opaque; more than this: no plate
LOOKS = (0.5, 0.2, 0.8)     # the frames of a caption that are measured
SCORE, SURE, KNOWN, SEEN = 0.35, 0.6, 0.8, 0.2     # the four sides' mean: a caption with less has no plate; each side's proof for one the others learn from; for one nothing has to be asked about; and for a side that shows at all
OTHER = 1.12                # so many times what the plate takes from the picture is gone: it is another one
ROWS = 12                   # how many places for its plates a video has
ROUND = range(0, 64, 2)     # pixels at 1080: the corners' radius
KEEPS = 200                 # stretches that stay as they are
ASKS, TITLE_ASKS = 60, 40   # times a line of fine print (fineprint.py) and titles (title.py) of one video
AROUND = 0.35               # seconds before and after a caption in which its plate is looked for
BLINK = 5                   # frames between two frames of a caption that do not tell: it stands there too
RIM, BESIDE = 3, 5          # pixels at 1080: the rim itself is bridged from BESIDE pixels on both sides
INK, ON, OFF = 8, 0.8, 0.25     # a letter's pixel: this many levels more than the plate can let through; the letters are on: this share of theirs, and at most OFF of the ring round them
STAYS = 0.05                # another plate takes over from the one of the frame before only when its letters match by so much more
WIDE, ISLE = 11, 500         # pixels at 1080: the letters are widened by a disc of this size (their soft edge, the encoder's ringing) and what they close in goes too, up to this many pixels
RING, SHADE = 18, 0.15       # pixels at 1080: how far round the letters an outline or a shadow is looked for, and by what share it changes what comes through the plate there
FLOW = 60                   # pixels at 1080 round the plate that are compared with the other frame
EDGE, STILL = 50, 12        # grey levels: how sharp small print stands out, and how much of it may change from frame to frame
PRINT, THIN, PRINTS = 24, 80, (24, 4, 0.7)      # small print a plate reaches: the same letters (grey levels), that much brighter than what is round them, on frames of another picture: of the nearest so many, at least so many that show the place, on this share
WHOLE = 0.3                 # … and at least this share of each letter
DENSE = 0.5                 # letters that hide more of their plates than this (the middle caption's share): too little is seen between them to find what is under them
LIKE, AGREES = 0.4, (5.0, 16.0)    # … how well counts by how much the picture round it differs in itself: that share of its spread, within these grey levels
WINDOW, AGREE, NEAR = 31, 9.0, 35   # the pixels round a letter that must agree with the other frame, how well (grey levels), and how far (at half the size) the brightest and the darkest are looked for
LEAF, LEAVES, SHOWN, ROUNDS = 5.0, 4, 0.985, 3   # a page that is scrolled: seconds back and forth in which its frames are looked at, how many of them a frame
                                    # may use at a time, the share of the letters with which it is content, how often it looks again for what is left
CRUMB, TINT, TINY = 12, 8, 15       # a filled pixel's grey levels off a thin line of its neighbours, its colour's off a wide one, and how wide (at half the size)
STEPS, SOME, WELL = (4, 8, 12, 18, 26), 0.02, 4     # frames back and forth in which a hand that moves shows what it hid; from which share of the letters on they are asked; and how well (grey levels) nine tenths of the pixels must agree to ask no more
BACK, STATES, RANKS = 2.5, 4, 3     # seconds and captions back and forth in which the letters' pixels are looked for, and how many frames a pixel may try
LONG, MORE = (8, 10), 12        # the same seconds and captions when those do not show enough, and at most so many frames of them
EVEN = 2.0, 8.0             # the spread, in grey levels, of a picture in which nobody sees that a piece is painted, and of one in which everybody does
WORTH = 0.25                    # captions of which less than this can go stay altogether: letters that jump up on every word had 0.14, their look was measured wrong and what went left a thin dark edge; the others of a month have 0.34 at least
GUESS, RESTLESS = 0.28, 20.0    # a bare caption stays when so much of it would be painted; so many grey levels from frame to frame count as all of it
SAMELIGHT = 6.0             # grey levels between two of them where no letter stands: more is another light
CALM = 3                    # frames back and forth of which the middle one stays
SEAM = 8.0                  # grey levels a frame that shows nothing else is behind one that shows all
STANDS = 0.4                # of what two frames show round a caption agrees as it stands: the picture has not moved
TINTED = 1.5                # grey levels: less than this is no other light
PIECE, ENOUGH, BETTER = 6, 0.95, 0.03     # a caption's frames are taken together while the frames beside show this share of its letters on all of them; halves shorter than PIECE / 2 are not made, nor such that show no more than BETTER more
CUT = 18                    # grey levels between two small frames: another shot
CRF, LONGEST, SECONDS = 14, 150, 420
LEAVE = 45, 0.03              # seconds the fine print takes at most, and more per frame: with less left of SECONDS it stays, so that the captions are not lost with it
TITLES = 60, 0.03             # the same for titles: their reading, and the writing of the file


def is_lift(body):
    return isinstance(body, dict) and 'lift' in body


def plan(body):
    """Check a lift body; raises Refused."""
    if body.get('lift') != 1 or isinstance(body.get('lift'), bool) or set(body) - {'keep', 'print', 'title'} != {'lift', 'source', 'bands'}:
        raise Refused('lift v1 with source and bands expected')
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1000
    spans = lambda v, most: isinstance(v, list) and len(v) <= most and all(isinstance(q, list) and len(q) == 2 and all(map(number, q)) and q[0] < q[1] for q in v)
    keep, ask, titles = body.get('keep', []), body.get('print', []), body.get('title', [])
    if not spans(keep, KEEPS):
        raise Refused(f'keep = at most {KEEPS} times [from, to] in seconds')
    if not isinstance(ask, list) or len(ask) > ASKS or not all(isinstance(q, dict) and set(q) == {'rows', 'times', 'text'} and isinstance(q['text'], str) and len(q['text']) <= 1500 and q['times'] and spans([q['rows']], 1) and spans(q['times'], KEEPS) for q in ask):
        raise Refused(f'print = at most {ASKS} times {{rows: [y0, y1], times: [[from, to], ...], text}}')
    if not isinstance(titles, list) or len(titles) > TITLE_ASKS or not all(isinstance(q, dict) and set(q) - {'card'} == {'rows', 'times', 'shot', 'text'} and q.get('card', 1) == 1 and not isinstance(q.get('card'), bool) and isinstance(q['text'], str) and len(q['text']) <= 1500
                                                                           and q['times'] and spans([q['rows'], q['shot']], 2) and spans(q['times'], KEEPS) for q in titles):
        raise Refused(f'title = at most {TITLE_ASKS} times {{rows: [y0, y1], times: [[from, to], ...], shot: [from, to], text, card: 1 or nothing}}')
    # a video with fine print or a title and no caption is asked with no bands: no caption is read then
    got = reading.plan({'lines': 1, 'source': body['source'], 'bands': body['bands'] or ([[0, 1, 0, 100]] if ask or titles else [])})
    return {**got, 'bands': got['bands'] if body['bands'] else [], 'keep': [[float(v) for v in q] for q in keep],
            'print': [{'rows': [float(v) for v in q['rows']], 'times': [[float(v) for v in t] for t in q['times']], 'text': q['text']} for q in ask],
            'title': [{'rows': [float(v) for v in q['rows']], 'times': [[float(v) for v in t] for t in q['times']], 'shot': [float(v) for v in q['shot']], 'text': q['text'], **({'card': 1} if 'card' in q else {})} for q in titles]}


# ── the captions ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def stacks(on):
    """Lines that stand under one another -> [[line, ...], ...]"""
    left, out = sorted(on, key=lambda l: l[4]), []
    while left:
        g = [left.pop(0)]
        for l in left[:]:
            p = g[-1]
            tall = min(p[5] - p[4], l[5] - l[4])
            both = min(p[3], l[3]) - max(p[2], l[2])
            if l[4] - p[5] <= 0.9 * tall and l[4] > p[4] + 0.4 * tall and both >= 0.5 * min(p[3] - p[2], l[3] - l[2]):
                g.append(l)
                left.remove(l)
        out.append(g)
    return out


def captions(lines):
    """lines.py's lines -> [{a, b, box: [x0, x1, y0, y1] of the letters in thousandths}]: what stands together, from when to when"""
    L = [l for l in lines if l[1] - l[0] > 0.05]
    ts = sorted({l[0] for l in L} | {l[1] for l in L})
    out = []
    for a, b in zip(ts, ts[1:]):
        for g in stacks([l for l in L if l[0] <= a + 1e-6 and l[1] >= b - 1e-6]):
            ids = [id(l) for l in g]
            was = next((p for p in out if p['ids'] == ids and abs(p['b'] - a) < 1e-6), None)
            if was:
                was['b'] = b
            else:
                out.append({'a': a, 'b': b, 'ids': ids, 'box': [min(l[2] for l in g), max(l[3] for l in g), min(l[4] for l in g), max(l[5] for l in g)]})
    for p in out:
        del p['ids']
    return [p for p in out if p['b'] - p['a'] >= 0.1]


# ── reading and writing frames ───────────────────────────────────────────────────────────────────────────────────────────────
def info(path, fmt):
    j = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-f', fmt, '-select_streams', 'v:0', '-show_entries',
                                   'stream=width,height,avg_frame_rate,r_frame_rate,pix_fmt,color_range,color_space,color_transfer,color_primaries:stream_side_data=rotation',
                                   '-of', 'json', path], capture_output=True, text=True, env=ENV, timeout=60, check=True).stdout)['streams'][0]
    f = lambda s: (lambda a, b: a / b if b else 0.0)(*(float(v) for v in str(s).split('/')))
    avg, real = f(j.get('avg_frame_rate') or '0/1'), f(j.get('r_frame_rate') or '0/1')
    if not 10 <= avg <= 61 or abs(avg - real) > 0.01 * avg:
        raise Refused('the video has no steady frame rate')
    if j['width'] % 2 or j['height'] % 2 or j['height'] < j['width'] or j['width'] < 540 or any((d.get('rotation') or 0) for d in j.get('side_data_list') or []):
        raise Refused('not an upright video of even sides')
    if j.get('pix_fmt') not in ('yuv420p', 'yuvj420p'):
        raise Refused('not an 8 bit 4:2:0 video')
    full = j.get('color_range') == 'pc' or j['pix_fmt'] == 'yuvj420p'
    return {'w': j['width'], 'h': j['height'], 'fps': avg, 'rate': j['avg_frame_rate'], 'pix': 'yuvj420p' if full else 'yuv420p', 'lo': 0 if full else 16, 'hi': 255 if full else 235,
            'tags': [x for k, o in (('color_range', '-color_range'), ('color_space', '-colorspace'), ('color_primaries', '-color_primaries'), ('color_transfer', '-color_trc'))
                     if j.get(k) and j[k] not in ('unknown', 'reserved') for x in (o, j[k])]}


def frames(path, fmt, V, rows=None, shared=False):
    """Every frame -> its bytes (4:2:0), or only the rows (from, to) of it; shared: in memory that a forked process can write into"""
    h = rows[1] - rows[0] if rows else V['h']
    size = V['w'] * h * 3 // 2
    p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-f', fmt, '-i', path, '-map', '0:v:0', *(['-vf', f'crop={V["w"]}:{h}:0:{rows[0]}:exact=1'] if rows else []),
                          '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', V['pix'], '-'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV, bufsize=size * 2)
    try:
        while True:
            b = mmap.mmap(-1, size) if shared else bytearray(size)
            if p.stdout.readinto(b) < size:
                return
            yield b
    finally:
        p.kill()
        p.stdout.close()
        p.wait()


def planes(b, w, h):
    f = np.frombuffer(b, np.uint8)
    return [f[:w * h].reshape(h, w), f[w * h:w * h * 5 // 4].reshape(h // 2, w // 2), f[w * h * 5 // 4:].reshape(h // 2, w // 2)]


# ── the plate ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
def both_sides(F, a, b, step, turned=False):
    """What stands before and after every edge between two columns (two rows when turned), in every step-th of the rows a..b -> two arrays [colour plane,
    sample, edge]. Edge x is the one before column x. Read are the 3 pixels from 3 off on, in the half-size colour planes the 2 from 2 off on"""
    at, out = np.arange(max(0, a), b, step), ([], [])
    for P, z, gap, deep in zip(F, (1, 2, 2), (GAP, 2, 2), (DEEP, 2, 2)):
        P = P.T if turned else P
        g, n = gap + deep, P.shape[1] + 1
        c = np.cumsum(np.pad(P[np.minimum(at // z, len(P) - 1)], ((0, 0), (g + 1, g)), 'edge'), 1, dtype=np.float32)
        M = (c[:, deep:] - c[:, :-deep]) / deep
        for v, Q, first in zip(out, (M[:, :n], M[:, gap + g:gap + g + n]), (0, 1)):
            v.append(Q if z == 1 else np.repeat(Q, 2, 1)[:, first:first + 2 * n - 1])
    return [np.stack(v) for v in out]


def proof(O, I, kind):
    """How well the samples outside and inside each line say that a plate (inside = through x outside + its own colour) begins there: 1 = all of them,
    0 = nothing can tell, -1 = the picture goes on as if there was none"""
    P = kind[0] * O + np.array(kind[1], np.float32)[:, None, None]
    w, no, yes = (np.abs(v, v).sum(0) for v in (P - O, I - P, I - O))
    w = np.minimum(1, w / TELLS)
    return (w * (yes - no) / (yes + no + 2)).sum(0) / np.maximum(w.sum(0), 0.3 * O.shape[1])


def across(F, a, b, step, kind, turned=False):
    """Every edge of the rows a..b as the plate's left side and as its right one (as its top and its bottom when turned) -> two rows of proofs"""
    A, B = both_sides(F, a, b, step, turned)
    return np.stack([proof(A, B, kind), proof(B, A, kind)])


def beside(F, box, k):
    """The samples outside and inside every line near the letters box, were it a side of the plate -> [(outside, inside), ...] of the sides that fit"""
    x0, x1, y0, y1 = (int(round(v)) for v in box)
    A, B = both_sides(F, y0, y1, 3)
    C, D = both_sides(F, x0, x1, 6, True)
    l, r = slice(max(0, int(x0 - FAR_X * k)), max(0, x0 - 2)), slice(x1 + 3, int(x1 + FAR_X * k) + 1)
    t, u = slice(max(0, int(y0 - FAR_Y * k)), max(0, y0 - 2)), slice(y1 + 3, int(y1 + FAR_Y * k) + 1)
    return [(O[..., q], I[..., q]) for O, I, q in ((A, B, l), (B, A, r), (C, D, t), (D, C, u)) if O[..., q].shape[2]]


def through(O, I):
    """Robust straight line I = s O + o -> (s, o, share of the samples on it) or None when the outside is all of one brightness"""
    O, I = O.ravel(), I.ravel()
    if O.std() < 10:
        return None
    w = np.ones_like(O)
    for _ in range(8):
        A, B = (w * O).sum() / w.sum(), (w * I).sum() / w.sum()
        s = (w * (O - A) * (I - B)).sum() / max(1e-6, (w * (O - A) ** 2).sum())
        o = B - s * A
        w = 1 / np.maximum(2, np.abs(I - s * O - o))
    return float(s), float(o), float((np.abs(I - s * O - o) < TOL).mean())


def middle(v, i, w):
    """The middle of the places round i that are as good as it"""
    lo = max(0, i - w)
    return lo + int(round(float(np.median(np.nonzero(v[lo:i + w + 1] > v[i] - 0.05)[0]))))


def styles(caps, black):
    """The video's plates: [(through, [what it adds to brightness, U, V])], the one that explains most captions first. caps = beside() of each caption"""
    none, guess = lambda s: (s, (black * (1 - s), 128 * (1 - s), 128 * (1 - s))), {}
    for S in caps:
        for O, I in S:
            for i in np.argsort(-np.abs(I - O).sum(0).mean(0))[:4]:
                f = through(O[0, :, i], I[0, :, i])
                if f and f[2] > 0.85 and -0.03 < f[0] < MOST:
                    guess.setdefault((round(f[0] / 0.02), round(f[1] / 4)), []).append((f[0], *np.median(I[..., i] - f[0] * O[..., i], 1)))
    pool = [none(t / 20) for t in range(13)] + [(float(g[0]), tuple(float(v) for v in g[1:])) for g in (np.median(np.array(g), 0) for g in sorted(guess.values(), key=len, reverse=True)[:16])]
    worth = lambda kind: np.array([max(SCORE + 0.1, sum(float(proof(O, I, kind).max()) for O, I in S) / 4) for S in caps])
    best, all_, out = np.full(len(caps), SCORE + 0.1), {kind: worth(kind) for kind in pool}, []
    while len(out) < 3 and all_:
        kind = max(all_, key=lambda kind: np.maximum(all_[kind], best).sum())
        mine = [n for n, v in enumerate(all_[kind]) if v > best[n] + 0.05]
        if not mine or (all_[kind] - best)[mine].sum() < max(0.5, 0.01 * len(caps)):
            break
        del all_[kind]
        # sharper on all the sides it explains; an editor's slider has round shares, and most plates are black: then only the share is to be found
        got = [(O[..., i], I[..., i]) for S in (caps[n] for n in mine) for O, I in S for v in [proof(O, I, kind)] if v.max() > SURE for i in [middle(v, int(v.argmax()), 6)]]
        if got:
            O, I = (np.concatenate([g[i] for g in got], 1) for i in (0, 1))
            s, dark = kind[0], max(abs(a - b) for a, b in zip(kind[1], none(kind[0])[1])) < 5
            for _ in range(4 if dark else 0):
                ok = np.abs(I[0] - s * O[0] - black * (1 - s)) < TOL
                s = float(((I[0, ok] - black) * (O[0, ok] - black)).sum() / max(1, ((O[0, ok] - black) ** 2).sum()))
            t = round(s / 0.05) * 0.05
            s = max(0.0, t if abs(s - t) < 0.02 else s)
            kind = none(s) if dark else (s, tuple(float(v) for v in np.median(I - s * O, 1)))
        out.append(kind)
        best = np.maximum(best, worth(kind))
    return out


def middle_ends(F, mid, kind, k):
    """Every edge between two rows as a plate's top and as its bottom, seen only at the middle of the video's plates, where the shortest of them stands too"""
    return across(F, int(mid - 45 * k), int(mid + 45 * k), 6, kind, True)


def place(looks, box, kind, k, know=None):
    """Where the plate round the letters box stands -> (how sure, the proof of its four sides, [x0, x1, y0, y1]); -1 = another plate stands there, less comes
    through. looks = its frames. Without know each side is
    looked for near the letters. know = what the sure captions of the video have in common: {mid: the middle between their sides or None, off: how far twice
    that is off at most, pad: from the letters to the left and the right side, rows: [(top, bottom), ...]}: then it is looked for on those rows only"""
    H, W = looks[0][0].shape
    x0, x1, y0, y1 = (int(round(v)) for v in box)
    near, wide, x, far = int(9 * k), int(FAR_X * k), np.arange(W + 1), int(FAR_Y * k)
    most = lambda v: np.sort(v, 0)[-2:].mean(0)         # (the two best frames: a caption may be gone a little before the reader says so)
    best = lambda v, lo, hi: max(0, lo) + int(v[max(0, lo):hi + 1].argmax())

    def ends(l, r, t, b, up, down):
        """The top within up of t and the bottom within down of b, seen between the columns l..r -> (y0, y1, both proofs)"""
        lo, hi, e = max(0, t - up[0] - 12) // 2 * 2, min(H, b + down[1] + 12) // 2 * 2, max(int(20 * k), (r - l) // 10)
        T, B = most([across([P[lo // z:hi // z] for P, z in zip(F, (1, 2, 2))], l + e, r - e, 6, kind, True) for F in looks])
        i, j = best(T, t - up[0] - lo, t + up[1] - lo), best(B, b - down[0] - lo, b + down[1] - lo)
        return lo + middle(T, i, near), lo + middle(B, j, near), float(T[i]), float(B[j])

    def best_of(got):
        got = max(got, key=lambda v: v[0])
        return (-1.0, [0.0] * 4, got[2]) if got[2] and kind[0] >= CLEAR and another(looks, got[2], kind, k) else got

    got = [(0.0, [0.0] * 4, None)]
    if know is None:
        L, R = most([across(F, y0, y1, 3, kind) for F in looks])
        l, r = best(L, x0 - wide, x0 + int(12 * k)), best(R, x1 - int(12 * k), x1 + wide)
        if r - l > 50 * k:
            t, u, c, d = ends(l, r, y0, y1, (far, int(6 * k)), (int(6 * k), far))
            got.append(((L[l] + R[r] + c + d) / 4, [float(L[l]), float(R[r]), c, d], [middle(L, l, near), middle(R, r, near), t, u]))
        return best_of(got)
    mid = know['mid']
    shows = most([middle_ends(F, mid, kind, k) for F in looks]) if mid else None
    odd = lambda dist, usual: 0.4 * np.clip((np.abs(dist - usual) - 6 * k) / (15 * k), 0, 1)
    for t, u in know['rows']:
        ours = min(u, y1) - max(t, y0) > 0.5 * min(u - t, y1 - y0)          # (a line the app shows beside the plate tells only when to look)
        if t - y1 > far or y0 - u > far or (min(shows[0][t - 2:t + 3].max(), shows[1][u - 2:u + 3].max()) < -SEEN if mid else not ours):
            continue
        L, R = most([across(F, t + (u - t) // 5, u - (u - t) // 5, 3, kind) for F in looks])
        l_, r_ = (L - odd(x0 - x, know['pad'][0]), R - odd(x - x1, know['pad'][1])) if ours else (L, R)
        l, r = best(l_, x0 - wide, x0 + int(12 * k)), best(r_, x1 - int(12 * k), x1 + wide)
        v = float(l_[l] + r_[r]) - (1.2 if mid else 0)          # (off the middle only when the middle is out of the question)
        if mid:                                                 # as far from the middle on both sides
            off = np.arange(-know['off'], know['off'] + 1)[:, None]
            twice = int(round(2 * mid)) + off
            y = l_ + r_[np.clip(twice - x, 0, W)] - 0.01 * np.abs(off) - 9.0 * ((x < twice - W) | (x > twice / 2 - 25 * k))
            i, j = divmod(int(y.argmax()), W + 1)
            if y[i, j] > v:
                v, l, r = float(y[i, j]), j, int(twice[i, 0]) - j
        a, b = float(L[l]), float(R[r])
        l, r = middle(L, l, near) if a > SEEN else l, middle(R, r, near) if b > SEEN else r
        if mid and (a > SEEN) != (b > SEEN):                    # the side nothing shows
            l, r = (l, int(round(2 * mid)) - l) if a > SEEN else (int(round(2 * mid)) - r, r)
        if r - l > 50 * k:
            *_, c, d = ends(l, r, t, u, (2, 2), (2, 2))
            if min(a, b, c, d) > -SEEN:
                got.append(((v + c + d) / 4, [a, b, c, d], [l, r, t, u]))
    return best_of(got)


def another(looks, rc, kind, k):
    """Does less come through here than this kind lets, by what stands beside the four sides on all these frames: a darker plate or an opaque one"""
    (x0, x1, y0, y1), e, t = (int(round(v)) for v in rc), int(6 * k), int(18 * k)
    xs, ys, held = np.arange(x0 + t, x1 - t, 3), np.arange(y0 + t, y1 - t, 3), []
    for Y, *_ in looks:
        H, W = Y.shape
        px = lambda y, x: Y[np.clip(y, 0, H - 1), np.clip(x, 0, W - 1)].astype(np.float32)
        O, I = (np.concatenate([px(ys, x0 - q), px(ys, x1 - 1 + q), px(y0 - q, xs), px(y1 - 1 + q, xs)]) for q in (e, -e))
        P = kind[0] * O + kind[1][0]
        tell = O - P > TELL
        held.append((O[tell] - I[tell]) / (O[tell] - P[tell]))
    held = np.concatenate(held)
    return len(held) > 20 and float(np.median(held)) >= OTHER


def common(sure, k):
    """What the sure captions [(letters box, plate box), ...] have in common, as place() wants it"""
    if len(sure) < 3:
        return None
    L, P = (np.array([v[i] for v in sure], np.float32) for i in (0, 1))
    c, rows = (P[:, 0] + P[:, 1]) / 2, {}
    for t, b in P[:, 2:].tolist():
        rows.setdefault(next((r for r in rows if max(abs(r[0] - t), abs(r[1] - b)) <= 3 * k), (t, b)), []).append((t, b))
    mid = float(np.median(c))
    off = float(np.median(np.abs(c - mid)))
    return {'mid': mid if len(c) >= 5 and off <= 3 * k else None, 'off': int(5 * off + 2 * k), 'pad': [float(v) for v in np.median((L - P)[:, :2] * (1, -1), 0)],
            'rows': [[int(round(float(v))) for v in np.median(np.array(g), 0)] for g in sorted(rows.values(), key=len, reverse=True)[:ROWS]]}


def sets_in(Y, rc, s, o, k):
    """How the plate sets in across its sides -> {side: (place of half coverage, to a tenth of a pixel; coverage at -9..9 pixels from the rough side)}"""
    H, W = Y.shape
    x0, x1, y0, y1 = rc
    r, c, out = np.arange(-9, 10), int(45 * k), {}
    mid = lambda a, b: np.arange(a + c, b - c) if b - a > 2 * c + 24 else np.arange((a + b) // 2 - 12, (a + b) // 2 + 12)
    ys, xs = np.clip(mid(y0, y1), 0, H - 1), np.clip(mid(x0, x1), 0, W - 1)
    cols, rows = lambda c: Y[ys][:, np.clip(c, 0, W - 1)].T.astype(np.float32), lambda c: Y[np.clip(c, 0, H - 1)][:, xs].astype(np.float32)
    for q, P in (('l', cols(x0 + r)), ('r', cols(x1 - 1 - r)), ('t', rows(y0 + r)), ('b', rows(y1 - 1 - r))):
        O, I = P[:3].mean(0), P[-3:].mean(0)
        ok = (np.abs(s * O + o - O) > 8) & (np.abs(I - s * O - o) < TOL + REL * O)
        if ok.sum() < 12:
            continue
        P, O, I = P[:, ok], O[ok], I[ok]
        f = ((r + 9) / 18)[:, None]
        E = O * (1 - f) + (I - o) / s * f
        v = np.median((E - P) / np.where(np.abs(E - s * E - o) < 1, 1, E - s * E - o), 1)
        i = int(np.argmax(v >= 0.5))
        if 5 < i < 13 and v[i] >= 0.5 and v[-3:].min() > 0.8 and v[:3].max() < 0.2:
            out[q] = (float(r[i - 1] + (0.5 - v[i - 1]) / (v[i] - v[i - 1])) + 0.5, v)
    return out


def exact(found, know, k):
    """[(caption, kind, plate box, {side: its place to a tenth of a pixel}, its sides' proofs)] -> [(caption, kind, exact box, proofs)]: captions on the same
    rows share them, and a side nothing shows stands as far from the middle as the other one"""
    out = []
    for n, j, (l, r, t, b), e, sure in found:
        rc = [l + e['l'] if 'l' in e else None, r - e['r'] if 'r' in e else None, t + e['t'] if 't' in e else None, b - e['b'] if 'b' in e else None]
        for i, q, was in ((2, 't', t), (3, 'b', b)):
            same = [g[2][i] + (g[3][q] if q == 't' else -g[3][q]) for g in found if g[1] == j and q in g[3]]
            same = [v for v in same if abs(v - (was if rc[i] is None else rc[i])) <= (4 if rc[i] is None else 1) * k]
            rc[i] = float(np.median(same)) if len(same) >= 3 else rc[i] if rc[i] is not None else float(was)
        mid = know[j] and know[j]['mid']
        if mid and rc[1] is None and sure[1] <= SEEN and rc[0] is not None:
            rc[1] = 2 * mid - rc[0]
        elif mid and rc[0] is None and sure[0] <= SEEN and rc[1] is not None:
            rc[0] = 2 * mid - rc[1]
        out.append((n, j, [float(was) if v is None else v for v, was in zip(rc, (l, r, t, b))], sure))
    return out


def one(found, caps, letters, k):
    """[(caption, kind, box, proofs)] -> [(cap, kind, box, [the captions it is made of])]: the reader sees new lines when an app scrolls behind a plate; what
    stands on the same rows with the same letters without a gap is one caption, each of its sides where it shows best"""
    out = []
    for n, j, rc, sure in sorted(found, key=lambda f: caps[f[0]]['a']):
        c = caps[n]
        for g in out:
            off = [abs(a - b) for a, b in zip(rc, g['rc'])]
            if j == g['kind'] and c['a'] <= g['b'] + 0.15 and max(off[2:]) <= 2 * k and min(off[:2]) <= 2 * k and max(off[:2]) <= 14 * k:
                a, b = letters(n, rc, j), letters(g['of'][-1], rc, j)
                if (a & b).sum() > 0.6 * (a | b).sum():
                    g['rc'], g['sure'] = ([v[i] for v, i in zip(zip(*z), [int(q > p) for p, q in zip(g['sure'], sure)])] for z in ((g['rc'], rc), (g['sure'], sure)))
                    g['b'], g['of'] = max(g['b'], c['b']), g['of'] + [n]
                    break
        else:
            out.append({'a': c['a'], 'b': c['b'], 'kind': j, 'rc': rc, 'sure': sure, 'of': [n]})
    return [({'a': g['a'], 'b': g['b']}, g['kind'], g['rc'], g['of']) for g in out]


def inside(x0, x1, y0, y1, rad, X, Y):
    """How far each point lies inside the box with round corners (pixels, negative outside)"""
    dx, dy = np.maximum(np.maximum(x0 + rad - X, X - x1 + rad), 0), np.maximum(np.maximum(y0 + rad - Y, Y - y1 + rad), 0)
    flat = np.minimum(np.minimum(X - x0, x1 - X), np.minimum(Y - y0, y1 - Y))
    return np.where((dx > 0) & (dy > 0), rad - np.hypot(dx, dy), flat)


def corner(Y, rc, s, o, ramp, k):
    """How much is left over along the corners' arc with each radius of ROUND: the least with the right one, and the brighter the picture there the clearer"""
    x0, x1, y0, y1 = rc
    n, out, (at, val) = int(70 * k), [], ramp
    for rad in ROUND:
        rad, tv = min(rad * k, (y1 - y0) / 2), 0.0
        for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
            ax, ay = int(cx - 8 if cx == x0 else cx + 8 - n), int(cy - 8 if cy == y0 else cy + 8 - n)
            if ax < 0 or ay < 0 or ax + n > Y.shape[1] or ay + n > Y.shape[0]:
                continue
            gx, gy = np.meshgrid(np.arange(ax, ax + n) + 0.5, np.arange(ay, ay + n) + 0.5)
            cv = np.interp(inside(x0, x1, y0, y1, rad, gx, gy), at, val)
            v = np.clip((Y[ay:ay + n, ax:ax + n] - cv * o) / (1 - cv * (1 - s)), 0, 255)
            tv += np.minimum(40, np.abs(np.diff(v, axis=0))).sum() + np.minimum(40, np.abs(np.diff(v, axis=1))).sum()
        out.append(tv)
    return np.array(out) - min(out)


class Plate:
    """One caption's plate: is it on a frame, and off with it. rc = its box in pixels of the band, const = [brightness, U, V] it adds"""

    def __init__(self, cap, kind, rc, rad, s, const, ramp, V, h, k):
        self.a, self.b, self.kind, self.rc, self.s, self.const, self.k, self.on = cap['a'], cap['b'], kind, rc, s, const, k, []
        x0, x1, y0, y1 = rc
        m = int(10 * k) + 2
        a, b, c, d = self.bx = [max(0, int(x0) - m) // 2 * 2, min(V['w'], int(math.ceil(x1)) + m + 1) // 2 * 2, max(0, int(y0) - m) // 2 * 2, min(h, int(math.ceil(y1)) + m + 1) // 2 * 2]
        gx, gy = np.meshgrid(np.arange(a, b) + 0.5, np.arange(c, d) + 0.5)
        dist = inside(x0, x1, y0, y1, rad, gx, gy)
        two = lambda z: z.reshape((d - c) // 2, 2, (b - a) // 2, 2).mean((1, 3))
        self.cov = np.interp(dist, *ramp).astype(np.float32)
        self.half, self.deep = two(self.cov).astype(np.float32), dist
        self.heal = [self._bridge(dist, RIM * k + 0.5, BESIDE * k + 0.5), self._bridge(two(dist) / 2, RIM * k / 2 + 1, BESIDE * k / 2 + 1.5)]
        # the samples on both sides of its rim, clear of the corners
        e, t = 6 * k, max(rad, 12 * k) + 6 * k
        xs, ys = np.arange(x0 + t, x1 - t, 3), np.arange(y0 + t, y1 - t, 3)
        at = lambda e: [np.concatenate(v) for v in zip(*[(np.full(len(ys), x0 + e), ys), (np.full(len(ys), x1 - e), ys), (xs, np.full(len(xs), y0 + e)), (xs, np.full(len(xs), y1 - e))])]
        px = lambda p: (np.clip(p[1].astype(int), 0, h - 1), np.clip(p[0].astype(int), 0, V['w'] - 1))
        self.i, self.x, self.side = px(at(e)), px(at(-e)), np.repeat(range(4), (len(ys), len(ys), len(xs), len(xs)))
        self.lim = [(c + s * p - INK * q, c + s * r + INK * q) for c, (p, r, q) in zip(const, ((V['lo'], V['hi'], 1), (16, 240, 1.5), (16, 240, 1.5)))]
        self.rim, self.ink, self.ring, self.mask, self.rad, self.print, self.lo = (np.abs(dist) <= (RIM + 1) * k).astype(np.uint8), None, None, None, rad, None, V['lo']

    @staticmethod
    def _bridge(dist, rim, far):
        """The rim's pixels, and for each the two pixels beside the rim it is bridged from"""
        gy, gx = np.gradient(dist)
        n = np.maximum(1e-3, np.hypot(gx, gy))
        yy, xx = np.nonzero(np.abs(dist) <= rim)
        d, ux, uy = dist[yy, xx], (gx / n)[yy, xx], (gy / n)[yy, xx]
        h, w = dist.shape
        to = lambda v: (np.clip(np.rint(yy + uy * (v - d)).astype(int), 0, h - 1), np.clip(np.rint(xx + ux * (v - d)).astype(int), 0, w - 1))
        return (yy, xx), to(-far), to(far), ((d + far) / (2 * far)).astype(np.float32)

    def share(self, Y):
        """How much of the plate is on this frame: 0 none, 1 all of it, between them a fade; -1 = another plate, less comes through; None = its rim cannot tell"""
        I, O = Y[self.i].astype(np.float32), Y[self.x].astype(np.float32)
        P = self.s * O + self.const[0]
        tell = np.abs(P - O) > TELL
        if tell.sum() < 24:
            return None
        I, O, P = I[tell], O[tell], P[tell]
        m = float(np.median((O - I) / (O - P)))
        if (np.abs(I - (1 - m) * O - m * P) < TOL + REL * O).mean() < 0.6 or m <= -0.1:
            return None
        return -1.0 if m >= OTHER else 1.0 if m > 0.93 else 0.0 if m < 0.07 else m

    def astray(self, looks):
        """Does one of its sides stand where none is, by all these frames [(Y, U, V), ...] together: the picture goes on across it"""
        side = lambda at: np.stack([np.concatenate([F[c][at[0] // z, at[1] // z] for F in looks]) for c, z in enumerate((1, 2, 2))]).astype(np.float32)
        O, I, q = side(self.x), side(self.i), np.tile(self.side, len(looks))
        return min((float(proof(O[:, q == n, None], I[:, q == n, None], (self.s, self.const))[0]) for n in range(4) if (q == n).sum() > 20), default=1) < -SEEN

    def cannot(self, F, step=1):
        """The pixels no plate lets through: letters"""
        a, b, c, d = self.bx
        y = F[0][c:d:step, a:b:step]
        m = (y > self.lim[0][1]) | (y < self.lim[0][0])
        if step == 1:
            for P, (lo, hi) in zip(F[1:], self.lim[1:]):
                z = P[c // 2:d // 2, a // 2:b // 2]
                m |= np.repeat(np.repeat((z > hi) | (z < lo), 2, 0), 2, 1)
        return m & (self.deep[::step, ::step] > 5 * self.k)

    def learn(self, F, cv2):
        """The letters' shape from a frame that shows them all"""
        m = self.cannot(F).astype(np.uint8)
        if not 0.02 < m.sum() / max(1, (self.deep > 0).sum()) < 0.6:
            return False
        n = lambda v: max(3, int(round(v * self.k)) // 2 * 2 + 1)
        disc = lambda v: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n(v), n(v)))
        self.ink = m[::2, ::2] > 0
        self.ring = ((cv2.dilate(m, disc(19)) - cv2.dilate(m, disc(11))) > 0)[::2, ::2] & (self.deep[::2, ::2] > 5 * self.k)
        return self.ring.sum() > 40

    def words(self, F):
        """Do its letters stand on this frame: 0 = no, up to 1 = every pixel of theirs and none round them"""
        m = self.cannot(F, 2)
        ink, ring = m[self.ink].mean(), m[self.ring].mean()
        return ink - ring if ink >= ON and ring <= OFF else 0.0

    def take(self, F, m, V, cv2):
        a, b, c, d = self.bx
        for n, P in enumerate(F):
            z = P[c:d, a:b] if n == 0 else P[c // 2:d // 2, a // 2:b // 2]
            own = None if self.print is None else self.print if n == 0 else self.print.reshape(self.half.shape[0], 2, -1, 2).any((1, 3))
            held = None if own is None else z[own]
            cv = (self.cov if n == 0 else self.half) * m
            v = (z.astype(np.float32) - cv * self.const[n]) / (1 - cv * (1 - self.s))
            to, p, q, f = self.heal[0 if n == 0 else 1]
            v[to] = v[p] * (1 - f) + v[q] * f
            v = np.clip(np.rint(v), V['lo'], V['hi'] if n == 0 else 240).astype(np.uint8)
            # one level of the source is 1 / s levels now: its steps are smoothed, edges stay
            if self.s < 0.6:
                soft = cv2.bilateralFilter(v, 5, 2.5 / self.s, 2.0) if n == 0 else cv2.bilateralFilter(cv2.medianBlur(v, 5), 7, 4 / self.s, 3.0)
                v = np.where(cv > 0.5, soft, v)
            z[:] = v
            if own is not None:
                z[own] = held


def unread(F, V, caps, found, kinds, know, k):
    """Plates on frames where no caption was read or found (one of three frames, a fade), looked for on the rows the others stand on
    -> [(cap, frame, kind, are its letters measured)]"""
    held, out = np.zeros(len(F), bool), []
    for n, *_ in found:
        held[max(0, int(caps[n]['a'] * V['fps'])):int(caps[n]['b'] * V['fps']) + 1] = True

    def letters(Y, t, b, mid, over):
        """From where to where bright letters stand round the middle of these rows; None = the picture is as bright there"""
        at = np.nonzero((Y[t + int(8 * k):b - int(8 * k)] > over).sum(0) > 1)[0]
        for g in np.split(at, np.nonzero(np.diff(at) > 45 * k)[0] + 1):
            if len(g) and g[0] < mid + 40 * k and g[-1] > mid - 40 * k:
                return [int(g[0]), int(g[-1])] if g[0] > 30 * k and g[-1] < len(Y[0]) - 30 * k and abs(g[0] + g[-1] - 2 * mid) <= 12 * k and g[-1] - g[0] > 20 * k else None
    for j, (kind, kn) in enumerate(zip(kinds, know)):
        if kind[0] < CLEAR or not kn or not kn['mid']:
            continue
        for n in np.nonzero(~held)[0][::2].tolist():
            T, B = middle_ends(F[n], kn['mid'], kind, k)
            for t, b in kn['rows']:
                if min(T[t], B[b]) > SURE:
                    x = letters(F[n][0], t, b, kn['mid'], kind[0] * V['hi'] + kind[1][0] + INK)
                    out.append(({'a': n / V['fps'], 'b': (n + 2) / V['fps'], 'unread': 1, 'box': [*(x or (kn['mid'] - 25 * k, kn['mid'] + 25 * k)), t, b]}, n, j, x is not None))
                    break
    return out


def find(F, V, caps, top, scan=True):
    """The plates of all captions -> (plates, kinds, the opaque ones [(caption, box)]). scan = look for the ones nobody read too"""
    k, h = V['w'] / 1080, F[0][0].shape[0]
    at = [[min(len(F) - 1, int(round((c['a'] + (c['b'] - c['a']) * q) * V['fps']))) for q in LOOKS] for c in caps]
    box = [[c['box'][0] * V['w'] / 1000, c['box'][1] * V['w'] / 1000, c['box'][2] * V['h'] / 1000 - top, c['box'][3] * V['h'] / 1000 - top] for c in caps]
    kinds = styles([beside(F[a[0]], b, k) for a, b in list(zip(at, box))[::len(caps) // 40 + 1]], V['lo'])
    if not kinds:
        return [], [], []

    # where: first each caption for itself, then on the rows and round the middle the sure ones have in common: over a dark coat nothing shows a side
    # (no threads here: these are small sums, and four threads take half as long again)
    first, solid, dark = [], [0.15 * (kind[0] < CLEAR) for kind in kinds], {}         # (a white card of the app is a fine white plate too: a see-through one comes first)

    def put(n, j, *known):
        v = place([F[f] for f in at[n]], box[n], kinds[j], k, *known)
        if v[0] < 0:
            dark[n] = v[2]
        return (*v, j)
    for n in range(len(caps)):
        some = []
        for j in range(len(kinds)):
            some.append(put(n, j))
            if min(some[-1][1]) > KNOWN:
                break
        first.append(max(some, key=lambda v: v[0] - solid[v[3]]))
    know = [common([(b, rc) for b, (_, sure, rc, i) in zip(box, first) if i == j and min(sure) >= SURE], k) for j in range(len(kinds))]

    def second(n):
        """(how sure, proofs, box, kind) of caption n"""
        sc, sure, rc, j = first[n]
        if not know[j]:
            return first[n] if solid[j] or min(sure) >= SURE else (0.0, *first[n][1:])
        mid, pad, b = know[j]['mid'], know[j]['pad'], box[n]
        odd = max(abs(b[0] - rc[0] - pad[0]), abs(rc[1] - b[1] - pad[1])) if rc else 0
        if min(sure) > KNOWN and mid and abs(rc[0] + rc[1] - 2 * mid) <= know[j]['off'] and odd <= 8 * k:
            return first[n]
        # (elsewhere than the others stand: only a sure one, and as wide round its letters as they are)
        there = rc and (solid[j] or odd <= 12 * k or any(max(abs(rc[2] - t), abs(rc[3] - u)) <= 4 * k for t, u in know[j]['rows']))
        some = [first[n]] if there and min(sure) > SEEN and sum(sure) > 4 * SURE else []
        some += [put(n, i, know[i]) for i in range(len(kinds)) if know[i] and kinds[i][0] >= CLEAR]
        return max(some, key=lambda v: v[0] - solid[v[3]] - 0.3 * (v is first[n] and not solid[j])) if some else (0.0, [0.0] * 4, None, j)
    second = [second(n) for n in range(len(caps))]
    opaque = [(c, rc if sc >= SCORE else dark[n]) for n, (c, (sc, _, rc, j)) in enumerate(zip(caps, second)) if (kinds[j][0] < CLEAR if sc >= SCORE else n in dark)]
    got = [(n, *f) for n, f in enumerate(second) if f[0] >= SCORE and kinds[f[3]][0] >= CLEAR]
    if scan:
        for c, n, j, letters_ in unread(F, V, caps, got, kinds, know, k):
            f = place([F[n]], c['box'], kinds[j], k, know[j] if letters_ else {**know[j], 'pad': [25 * k, 25 * k]})
            if f[0] < 0:
                opaque.append((c, f[2]))
            elif f[2] and (f[0] >= SCORE if letters_ else min(f[1]) > SURE):        # (a side beside letters nobody measured must show by itself)
                got.append((len(caps), *f, j))
                caps, at = caps + [c], at + [[n] * len(LOOKS)]
    found, ramps = [], []
    for n, _, sure, rc, j in got:
        fine = [sets_in(F[f][0], rc, kinds[j][0], kinds[j][1][0], k) for f in sorted(set(at[n]))]
        ramps += [np.interp(np.arange(-6, 6.01, 0.5) + f[q][0] - 0.5, np.arange(-9, 10), f[q][1]) for f in fine for q in f]
        found.append((n, j, rc, {q: float(np.median([f[q][0] for f in fine if q in f])) for q in 'lrtb' if any(q in f for f in fine)}, sure))
    if not found or not ramps:
        return [], kinds, opaque

    def letters(n, rc, j):
        l, r, t, b = (int(v) for v in rc)
        return F[at[n][0]][0][t:b:2, l:r:2] > kinds[j][0] * V['hi'] + kinds[j][1][0] + INK
    found = one(exact(found, know, k), caps, letters, k)
    ramp = (np.arange(-6, 6.01, 0.5), np.maximum.accumulate(np.clip(np.median(np.array(ramps), 0), 0, 1)))
    ramp[1][:3], ramp[1][-3:] = 0, 1
    out = []
    for j in sorted({f[1] for f in found}):
        s, rough = kinds[j]
        mine = [f for f in found if f[1] == j]
        # captions with the same top or bottom have the same corners (the smaller ones over the app have smaller ones); the rest counts where they show nothing
        left = np.stack([corner(F[at[of[0]][0]][0], rc, s, rough[0], ramp, k) for _, _, rc, of in mine])
        rows = np.array([f[2][2:] for f in mine])
        size = np.array(ROUND)[(np.where(np.abs(rows[:, None] - rows).min(2) <= 4 * k, 1, 0.1) @ left).argmin(1)] * k
        flat = lambda const: [Plate(cap, j, rc, min(rad, (rc[3] - rc[2]) / 2, (rc[1] - rc[0]) / 2), s, const, ramp, V, h, k) for (cap, _, rc, _), rad in zip(mine, size)]
        ps = flat(rough)
        # what the plate adds, to a part of a level: the middle over every sample of its rims (one level off is 1 / s levels in the picture)
        const, on = [], [(p, f) for p, (_, _, _, of) in zip(ps, mine) for n in of[:3] for f in at[n] if p.share(F[f][0]) == 1.0]
        for c, was in enumerate(rough):
            z = (lambda q: q) if c == 0 else (lambda q: (q[0] // 2, q[1] // 2))
            v = [F[f][c][z(p.i)].astype(np.float32) - s * F[f][c][z(p.x)].astype(np.float32) for p, f in on]
            v = np.concatenate(v) if v else np.array([was])
            v = v[np.abs(v - was) < 8]
            # (the mean of the middle half: the middle value of whole numbers is a step of s, not finer)
            lo, hi = np.quantile(v, (0.25, 0.75)) if len(v) > 50 else (was, was)
            const.append(float(v[(v >= lo) & (v <= hi)].mean()) if len(v) > 50 else was)
        out += flat(const)
    return out, kinds, opaque


def apart(p, q):
    """Do two boxes [x0, x1, y0, y1] not touch"""
    return min(p[1], q[1]) <= max(p[0], q[0]) or min(p[3], q[3]) <= max(p[2], q[2])


# ── the letters ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
class Fill:
    """The pixels of the letters (and of the plate's rim) from other frames of the shot. F = the frames without their plates, own[n] = the captions
    that stood on frame n. The picture is followed from frame to frame (optical flow, letters smoothed over), so a hand is found again a second
    later; what it shows there is taken only where everything round the letter agrees too."""

    def __init__(self, F, own, shut, fps, k, cv2, ex, stay):
        self.F, self.own, self.fps, self.k, self.cv2 = F, own, fps, k, cv2
        self.H, self.W = F[0][0].shape
        self.bright = [f[0] for f in F]
        # the plates that stay hide the picture too
        self.shut = [[] for _ in F]
        for a, b, (x0, x1, y0, y1) in shut:
            box = [max(0, int(x0 - 4 * k)), min(self.W, int(x1 + 5 * k)), max(0, int(y0 - 4 * k)), min(self.H, int(y1 + 5 * k))]
            for n in range(max(0, int((a - AROUND) * fps)), min(len(F), int((b + AROUND) * fps) + 1)):
                if all(apart(box, p.bx) for p in own[n]):
                    self.shut[n].append(box)
        small = [cv2.resize(f[0], (72, max(8, self.H // 15)), interpolation=cv2.INTER_AREA).astype(np.int16) for f in F]
        # (frames that stay as they are, with their plates, are a shot of their own: nothing is looked up there)
        far, held = int(BACK * fps) + 2, np.zeros(len(F) + 1, int)
        for n, o in enumerate(own):
            if o:
                held[max(0, n - far)] += 1
                held[min(len(F), n + far + 1)] -= 1
        self.used = (np.cumsum(held)[:-1] > 0) & ~stay
        self.grey = list(ex.map(self._grey, range(len(F))))
        self.hidden = [None] * len(F)
        self.page = scroll.Page(self.grey, self.bare, self.used, ex.map)
        self.shot = np.cumsum([0] + [int((np.abs(b - a).mean() > CUT and not self.page.moved[n + 1]) or p != q)      # (a quick scroll changes as much as a cut)
                                     for n, (a, b, p, q) in enumerate(zip(small, small[1:], stay, stay[1:]))])
        self.far, self.last = {}, {}
        self.edges = [None] * len(F)
        self.to = {1: [None] * len(F), -1: [None] * len(F)}      # the picture's way to the next and to the last frame, at a quarter of the size
        list(ex.map(self._way, range(len(F) - 1)))
        self.grid = np.stack(np.meshgrid(np.arange(self.W // 4, dtype=np.float32), np.arange(self.H // 4, dtype=np.float32)), -1)

    def unknown(self, n, w, half=False):
        """Where letters or a rim stood on frame n, inside the window [x0, x1, y0, y1] (at half the size when asked)"""
        x0, x1, y0, y1 = (v // 2 for v in w) if half else w
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for p in self.own[n]:
            a, b, c, d = (v // 2 for v in p.bx) if half else p.bx
            l, r, t, u = max(a, x0), min(b, x1), max(c, y0), min(d, y1)
            if r > l and u > t:
                m[t - y0:u - y0, l - x0:r - x0] |= (p.lost_h if half else p.lost)[t - c:u - c, l - a:r - a]
        for box in self.shut[n]:
            a, b, c, d = (v // 2 for v in box) if half else box
            m[max(0, c - y0):max(0, d - y0), max(0, a - x0):max(0, b - x0)] = 1
        return m

    def bare(self, n):
        """Which pixels of the whole of frame n no letter and no rim hides, at half the size"""
        if self.hidden[n] is None:
            self.hidden[n] = self.unknown(n, (0, self.W, 0, self.H), True) == 0
        return self.hidden[n]

    def scrolled(self, n, g):
        """How many rows the page has moved from frame n to frame g; None: it is no page, or it stands"""
        if not self.page.apart(n, g):
            return None
        if (n, g) not in self.far:
            self.far[n, g] = self.page.between(n, g, self.bright)
        return self.far[n, g]

    def _grey(self, n):
        cv2 = self.cv2
        if not self.used[n]:
            return None
        g = cv2.resize(self.F[n][0], (self.W // 2, self.H // 2), interpolation=cv2.INTER_AREA)
        for p in self.own[n]:
            a, b, c, d = (v // 2 for v in p.bx)
            a, b, c, d = max(0, a - 24), min(self.W // 2, b + 24), max(0, c - 24), min(self.H // 2, d + 24)
            u = self.unknown(n, (a * 2, b * 2, c * 2, d * 2), True)
            g[c:d, a:b] = np.where(u, np.clip(smooth(g[c:d, a:b], u, cv2), 0, 255), g[c:d, a:b])
        return g

    def _way(self, n):
        if self.used[n] and self.used[n + 1] and self.shot[n] == self.shot[n + 1]:
            cv2 = self.cv2
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            for way, a, b in ((1, n, n + 1), (-1, n + 1, n)):
                self.to[way][a] = np.clip(cv2.resize(dis.calc(self.grey[a], self.grey[b], None), (self.W // 4, self.H // 4), interpolation=cv2.INTER_AREA) * 64, -32000, 32000).astype(np.int16)

    def ways(self, run, g, w):
        """Where the picture of each frame of the run stands on frame g -> {frame: its way there, in pixels, at a quarter of the size, in the window}"""
        cv2, out = self.cv2, {}
        turned = {n: self.scrolled(n, g) for n in run if self.page.apart(n, g)}
        run = [n for n in run if n not in turned]
        for way in (1, -1) if run else ():
            D = np.zeros((self.H // 4, self.W // 4, 2), np.float32)
            n = g
            while (n > run[0] if way == 1 else n < run[-1]):
                n -= way
                f = self.to[way][n]
                if f is None:
                    break
                f = f.astype(np.float32) / 32           # (half-size pixels / 64 -> whole pixels)
                at = self.grid + f / 4
                D = f + cv2.remap(D, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                if run[0] <= n <= run[-1]:
                    out[n] = D[w[2] // 4:w[3] // 4, w[0] // 4:w[1] // 4]
        for n, d in turned.items():             # a page moves as one piece: one way for every place, or none that is known
            out.pop(n, None)
            if d is not None:
                out[n] = np.full(((w[3] - w[2]) // 4, (w[1] - w[0]) // 4, 2), (0, d), np.float32)
        return out

    def standing(self, run, g, w):
        """The same as ways() for a picture that stands, letter for letter: followed from frame to frame it goes along with a card that opens over it, and a thin
        line that is hidden on one of the two frames pulls what is round it along. {} where it does not stand"""
        at, thin = (run[0] + run[-1]) // 2, (slice(w[2] // 2, w[3] // 2, 3), slice(w[0] // 2, w[1] // 2, 3))
        if g in run or self.page.apart(at, g):
            return {}
        sees = self.bare(at)[thin] & self.bare(g)[thin]
        if (np.abs(self.grey[at][thin].astype(np.int16) - self.grey[g][thin]) < AGREE)[sees].sum() < STANDS * max(1, sees.sum()):
            return {}
        none = np.zeros(((w[3] - w[2]) // 4, (w[1] - w[0]) // 4, 2), np.float32)
        return {n: none for n in run}

    def fits(self, n, g, D, w, dis):
        """Frame g on frame n in the window, at half the size -> (the way there, which pixels g knows, how far it is off round each pixel, by how much)"""
        cv2 = self.cv2
        hh, ww = (w[3] - w[2]) // 2, (w[1] - w[0]) // 2
        cut = slice(w[2] // 2, w[3] // 2), slice(w[0] // 2, w[1] // 2)
        stands, D = not D.any(), cv2.resize(D, (ww, hh), interpolation=cv2.INTER_LINEAR) / 2
        here = np.ascontiguousarray(self.grey[n][cut])
        if not stands and self.far.get((n, g)) is None:     # the way was added up frame by frame: made exact between the two frames themselves
            D = dis.calc(here, np.ascontiguousarray(self.grey[g][cut]), D)
        dx, dy = cv2.split(D)
        mx, my = dx + np.arange(ww, dtype=np.float32) + w[0] // 2, dy + np.arange(hh, dtype=np.float32)[:, None] + w[2] // 2
        there = cv2.remap(self.grey[g], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        whole = 0, self.W, 0, self.H
        known = (cv2.remap(self.unknown(g, whole, True), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1) == 0)
        both = (known & (self.unknown(n, w, True) == 0)).astype(np.float32)
        if self.far.get((n, g)) is not None:            # small print over a page: known by all the places the page has been at
            known &= cv2.remap(self.page.stuck(n, cv2).astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1) == 0
        elif n != g:            # small print over the video stands still while the picture moves: nothing to take a pixel from
            if self.edges[g] is None:
                self.edges[g] = cv2.morphologyEx(self.grey[g], cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > EDGE
            still = cv2.dilate(((cv2.absdiff(self.grey[n], self.grey[g]) < STILL) & self.edges[g]).astype(np.uint8), np.ones((7, 7), np.uint8))
            known &= (cv2.magnitude(dx, dy) < 3) | (cv2.remap(still, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1) == 0)
        dif = (here - there) * both
        dif = np.where(both > 0, cv2.blur(dif, (3, 3)) / np.maximum(cv2.blur(both, (3, 3)), 1e-3), 0)      # (a lifted picture is grainy: one level of the source is five now)
        lean, err = np.zeros_like(dif), np.full_like(dif, 99)
        for z in (int(q * WINDOW * self.k / 2) | 1 for q in (1, 2, 4)):          # in a thick letter's middle only a wider window sees anything
            many = cv2.blur(both, (z, z))
            of = np.maximum(many, 1e-3)
            l_ = cv2.blur(dif, (z, z)) / of
            e_ = cv2.blur(np.abs(dif - l_ * both), (z, z)) / of + 0.3 * np.abs(l_)
            new = (err == 99) & (many > 0.12)
            lean, err = np.where(new, l_, lean), np.where(new, e_, err)
        return D, known, err * self.strict(n, w), lean

    def strict(self, n, w):
        """What an error counts for round each pixel of frame n, inside the window at half the size: on dark cloth nine grey levels are another fold, on the
        black and white of an app's screen they are half a pixel"""
        if self.last.get('at') != (n, *w):
            cv2, z = self.cv2, int(2 * WINDOW * self.k / 2) | 1
            sees = (self.unknown(n, w, True) == 0).astype(np.float32)
            Y = self.grey[n][w[2] // 2:w[3] // 2, w[0] // 2:w[1] // 2].astype(np.float32) * sees
            of = np.maximum(cv2.blur(sees, (z, z)), 1e-3)
            spread = np.sqrt(np.maximum(cv2.blur(Y * Y, (z, z)) / of - (cv2.blur(Y, (z, z)) / of) ** 2, 0))
            self.last = {'at': (n, *w), 'by': AGREE / np.clip(LIKE * spread, *AGREES), 'tells': np.clip((spread - EVEN[0]) / (EVEN[1] - EVEN[0]), 0, 1)}
        return self.last['by']

    def picture(self, g, D, w, box):
        """[Y, U, V] of frame g as it lies on the box [x0, x1, y0, y1] of the window (even numbers), and which pixels it knows; D = the way at half the size"""
        cv2 = self.cv2
        l, r, t, u = box
        d = D[t // 2:u // 2, l // 2:r // 2]
        out = []
        for P, s in zip(self.F[g], (1, 2, 2)):
            z = cv2.resize(d, ((r - l) // s, (u - t) // s), interpolation=cv2.INTER_LINEAR) * 2 / s if s == 1 else d
            mx, my = z[..., 0] + np.arange((r - l) // s, dtype=np.float32) + (w[0] + l) // s, z[..., 1] + np.arange((u - t) // s, dtype=np.float32)[:, None] + (w[2] + t) // s
            out.append(cv2.remap(P, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
            if s == 1:
                known = cv2.remap(self.unknown(g, (0, self.W, 0, self.H)), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1) == 0
        return out, known

    def tint(self, U, V, im, both):
        """How far this frame's colours are from another one's picture, the middle over the place (a flash, a filter that sets in) -> [U, V]"""
        off = [np.median(P[both] - Q[both].astype(np.float32)) if both.sum() > 200 else 0.0 for P, Q in ((U, im[1]), (V, im[2]))]
        return [float(v) if abs(v) > TINTED else 0.0 for v in off]

    def near(self, a, b, back=BACK, states=STATES):
        """The frames of the shot that may show what the letters hide on the frames a..b of a caption: the captions before and after it (or none), and
        its own frames, where the picture has moved on under the letters"""
        out, most = [a, (a + b) // 2, b] if b - a >= 12 else [], int(back * self.fps)
        for way, at in ((-1, a), (1, b)):
            n, got = at + way, 0
            free = lambda n: 0 <= n < len(self.F) and self.used[n] and self.shot[n] == self.shot[at] and abs(n - at) <= most
            while free(n) and got < states:
                e = n
                while free(e + way) and self.own[e + way] == self.own[n]:
                    e += way
                out += sorted({n + way if abs(e - n) > 2 else n, (n + e) // 2}, key=lambda v: abs(v - at))
                got, n = got + 1, e + way
        return out

    def caption(self, p):
        """Fill the letters and the rim of one caption on all its frames -> (the share of their pixels other frames had, on each frame the share of the letters that
        is painted, less where the picture round them is even)"""
        cv2 = self.cv2
        a, b, c, d = p.bx
        f = int(FLOW * self.k)
        w = [max(0, a - f) // 8 * 8, min(self.W, b + f) // 8 * 8, max(0, c - f) // 8 * 8, min(self.H, d + f) // 8 * 8]
        box = [max(a, w[0]) - w[0], min(b, w[1]) - w[0], max(c, w[2]) - w[2], min(d, w[3]) - w[2]]     # the plate in the window
        l, r, t, u = box
        put = lambda m: m[w[2] + t - c:w[2] + u - c, w[0] + l - a:w[0] + r - a] > 0
        M, ink = put(p.lost), put(p.mask)
        cut = slice(t // 2, u // 2), slice(l // 2, r // 2)
        Mh = p.lost_h[(w[2] + t - c) // 2:(w[2] + u - c) // 2, (w[0] + l - a) // 2:(w[0] + r - a) // 2] > 0
        inkh = ink.reshape(ink.shape[0] // 2, 2, -1, 2).any((1, 3)) if p.mask is not p.lost else Mh
        big = lambda z: cv2.resize(z, (M.shape[1], M.shape[0]), interpolation=cv2.INTER_LINEAR)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        ring = np.ones((int(NEAR * self.k) | 1,) * 2, np.uint8)
        had, every, guess = 0, 0, []

        def ranked(run, cand, ways, looks=None, seen=None):
            """The frames that show each pixel best, on these frames of the caption together -> [(the frames, the best ones by pixel, are they good,
            which of them show the whole place just as it is)]. What no one
            frame shows on all of them (a hand goes by, a card of the app opens) is asked again for each half. looks = the frames of the run that are looked at,
            seen = what is known of them already"""
            if looks is None:
                parts = 1 if len(run) < PIECE else 2 if len(run) < 2 * PIECE else 4 if len(run) < 4 * PIECE else 8
                looks, seen = [run[(2 * i + 1) * len(run) // (2 * parts)] for i in range(parts)], {}
            off, seam = np.full((len(cand) + 1,) + Mh.shape, 99, np.float32), np.full((len(cand) + 1, 1, 1), SEAM, np.float32)
            for i, g in enumerate(cand):
                errs = []
                for n in (looks if len(looks) < 3 else [looks[len(looks) // 8], looks[len(looks) // 2], looks[-1 - len(looks) // 8]]):
                    if n in ways[i] and (i, n) not in seen:
                        _, known, err, _ = self.fits(n, g, ways[i][n], w, dis)
                        seen[i, n] = np.where(known, err, 99)[cut]
                    if n in ways[i]:
                        errs.append(seen[i, n])
                if errs:
                    e = sum(errs) / len(errs) + 0.02 * max(0, run[0] - g, g - run[-1])
                    # (of two frames that fit here the one that fits everywhere: on white paper each page fits, only one has the word that is hidden; and fewer seams)
                    off[i], seam[i] = np.where(e < 90, cv2.blur(np.minimum(e, 40), (5, 5)), 99), SEAM * (1 - ((e < AGREE) & Mh).sum() / max(1, Mh.sum()))
            best = np.argsort(off + seam, 0)[:RANKS]
            good = np.take_along_axis(off, best, 0) < AGREE + 1
            shown = (good[0] & Mh).sum() / max(1, Mh.sum())
            if shown < ENOUGH and len(looks) > 1:
                m = len(looks) // 2
                at = (looks[m - 1] + looks[m] + 1) // 2
                half = [ranked([n for n in run if (n < at) == first], cand, ways, looks[:m] if first else looks[m:], seen) for first in (True, False)]
                if sum((g[0] & Mh).sum() * len(z) for h in half for z, _, g, _ in h) > (shown + BETTER) * Mh.sum() * len(run):
                    return half[0] + half[1]
            return [(run, best, good, {i for i, z in enumerate(ways) if seam[i] <= SEAM * (1 - ENOUGH) and not any(D.any() for D in z.values())})]

        def both_ways(run, cand):
            ways = [self.ways(run, g, w) for g in cand]
            stand = [(g, z) for g, z in ((g, self.standing(run, g, w)) for g in cand) if z]
            return cand + [g for g, _ in stand], ways + [z for _, z in stand]
        pieces = []
        for run in self.runs(p.on):
            cand, ways = both_ways(run, self.near(run[0], run[-1]))
            got = ranked(run, cand, ways)
            if sum((g[0] & Mh).sum() * len(z) for z, _, g, _ in got) < ENOUGH * Mh.sum() * len(run):
                # further away in the shot: a screen that stands still has the same picture under the caption before the last one
                more = [g for g in self.near(run[0], run[-1], *LONG) if g not in cand]
                more = more[::len(more) // MORE + 1]
                if more:
                    more, far = both_ways(run, more)
                    cand, ways = cand + more, ways + far
                    got = ranked(run, cand, ways)
            pieces += [(cand, ways, *z) for z in got]
        for cand, ways, run, best, good, same in pieces:
            had, every = had + int((good[0] & Mh).sum()) * len(run), every + int(Mh.sum()) * len(run)
            use = [[i for i in range(len(cand)) if ((r == i) & g & Mh).sum() > max(10, 0.01 * Mh.sum())] for r, g in zip(best, good)]
            for n in run:
                at = [P[(w[2] + t) // s:(w[2] + u) // s, (w[0] + l) // s:(w[0] + r) // s] for P, s in zip(self.F[n], (1, 2, 2))]
                Y, U, V = (P.astype(np.float32) for P in at)
                left, lh, got, was, whole = M.copy(), Mh.copy(), {}, np.full(M.shape, np.nan, np.float32), np.zeros(M.shape, bool)
                # nothing darker or brighter than what is seen round the letter, it is a scrap of a hand that has moved on; unless a second frame shows
                # the same there, or the one that shows it is this very picture (a word of the app under the caption)
                see = self.unknown(n, w, True) > 0
                here = self.grey[n][w[2] // 2:w[3] // 2, w[0] // 2:w[1] // 2]
                low, high = (big(f(np.where(see, z, here).astype(np.uint8), ring)[cut].astype(np.float32)) for f, z in ((cv2.erode, 255), (cv2.dilate, 0)))
                for rank, g, some in zip(best, good, use):
                    for i in some:
                        zh = lh & g & (rank == i)
                        if zh.sum() <= 10 or n not in ways[i]:
                            continue
                        if i not in got:
                            D, sees, err, lean = self.fits(n, cand[i], ways[i][n], w, dis)
                            im, known = self.picture(cand[i], D, w, box)
                            got[i] = im, known, np.where(sees, err, 99)[cut], lean[cut], self.tint(at[1], at[2], im, known[::2, ::2] & ~Mh)
                        im, known, err, lean, tint = got[i]
                        zh &= (err < 1.6 * AGREE) & known[::2, ::2]
                        y = im[0] + big(lean)
                        z = np.repeat(np.repeat(zh, 2, 0), 2, 1) & left & known
                        odd = z & (i not in same) & (low <= high) & ((y <= low - AGREE) | (y >= high + AGREE))
                        z &= ~odd | (np.abs(y - was) < AGREE)
                        was[odd] = y[odd]
                        zh &= z[::2, ::2]
                        Y[z], U[zh], V[zh] = y[z], (im[1] + tint[0])[zh], (im[2] + tint[1])[zh]
                        left &= ~z
                        lh &= ~zh
                        if i in same:
                            whole |= z
                if self.page.turns(n) and (left & ink).any():
                    self.turned(n, w, box, (Y, U, V), left, lh)
                left, lh = left & ink, lh & inkh                # (a rim nobody knows stays bridged)
                if left.sum() > SOME * ink.sum():
                    self.beside(n, (w[0] + l, w[2] + t), (Y, U, V), left, lh, dis)
                self.strict(n, w)
                guess.append(round(float((lh * self.last['tells'][cut]).sum() / max(1, inkh.sum())), 2))
                for P, q in ((Y, left), (U, lh), (V, lh)):
                    if q.any():
                        P[q] = self.paint(P, q)[q]
                Y, U, V = (np.clip(np.rint(z), 0, 255).astype(np.uint8) for z in (Y, U, V))
                if not self.page.turns(n):
                    # crumbs: a line of pixels between two pieces, a scrap of a hand on a coat (its colour is nowhere round it); on a page, and in what one
                    # frame shows just as it is, they are its small words
                    made = Y, U, V
                    calm = [cv2.medianBlur(z, TINY) for z in (U, V)]
                    odd = cv2.dilate((np.maximum(*(cv2.absdiff(z, c) for z, c in zip((U, V), calm))) > TINT).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    wide = np.repeat(np.repeat(odd, 2, 0), 2, 1)
                    if (odd & Mh).any():
                        Y = np.where(wide, cv2.medianBlur(Y, 2 * TINY - 1), Y)
                    line = cv2.medianBlur(Y, 5)
                    Y, U, V = np.where(cv2.absdiff(Y, line) > CRUMB, line, Y), np.where(odd, calm[0], U), np.where(odd, calm[1], V)
                    Y, U, V = (np.where(m, z, q) for m, z, q in zip((whole, whole[::2, ::2], whole[::2, ::2]), made, (Y, U, V)))
                for P, z, q in zip(at, (Y, U, V), (M, Mh, Mh)):         # (nobody else reads these pixels: known = where no letter stood)
                    P[q] = z[q]
        self.steady(p, w, box, M, Mh)
        return had / max(1, every), guess, self.calm(p, w)

    def steady(self, p, w, box, M, Mh):
        """Each frame was filled by itself: what differs from the frames before and after it, followed as the picture moves, flickers. The middle one of them stays"""
        cv2, (l, r, t, u) = self.cv2, box
        size = lambda s: (slice((w[2] + t) // s, (w[2] + u) // s), slice((w[0] + l) // s, (w[0] + r) // s))
        old = {n: [P[size(s)].copy() for P, s in zip(self.F[n], (1, 2, 2))] for n in p.on}
        seen = ~M
        grid = [np.stack(np.meshgrid(np.arange((r - l) // s, dtype=np.float32), np.arange((u - t) // s, dtype=np.float32)), -1) for s in (1, 2)]
        for n in p.on:
            if self.page.turns(n):
                continue
            got = [[P] for P in old[n]]
            for way in (1, -1):
                D, m = np.zeros((self.H // 4, self.W // 4, 2), np.float32), n
                for _ in range(CALM):
                    f = self.to[way][m]
                    m += way
                    if f is None or m not in old:
                        break
                    at = self.grid + D / 4
                    D = D + cv2.remap(f, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / 32
                    d = cv2.resize(D[w[2] // 4:w[3] // 4, w[0] // 4:w[1] // 4], (w[1] - w[0], w[3] - w[2]), interpolation=cv2.INTER_LINEAR)[t:u, l:r]
                    new = []
                    for P, s in zip(old[m], (1, 2, 2)):
                        to = (d if s == 1 else d[::2, ::2] / 2) + grid[s - 1]
                        new.append(cv2.remap(P, to[..., 0], to[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
                    # in a flash, or while one shot fades into the next, a frame earlier has another light: what was never hidden there tells
                    if not seen.any() or cv2.absdiff(new[0], old[n][0])[seen].mean() > SAMELIGHT:
                        break
                    for z, q in zip(got, new):
                        z.append(q)
            if len(got[0]) >= 3:
                for P, z, q, s in zip(self.F[n], got, (M, Mh, Mh), (1, 2, 2)):
                    P[size(s)][q] = np.median(np.stack([v[q] for v in z]), 0).astype(np.uint8)

    def calm(self, p, w):
        """How still what was put under the letters stays as the picture moves on -> [(grey levels from a frame to the next there, the same round the letters), ...]"""
        cv2, out = self.cv2, []
        cut, x0, y0 = (slice(w[2] // 2, w[3] // 2), slice(w[0] // 2, w[1] // 2)), w[0] // 2, w[2] // 2
        half = lambda n: cv2.resize(self.F[n][0][w[2]:w[3], w[0]:w[1]], ((w[1] - w[0]) // 2, (w[3] - w[2]) // 2), interpolation=cv2.INTER_AREA)
        grid = np.stack(np.meshgrid(np.arange((w[1] - w[0]) // 2, dtype=np.float32), np.arange((w[3] - w[2]) // 2, dtype=np.float32)), -1)
        last, at = None, None
        for n in p.on:
            if at == n - 1 and self.to[-1][n] is not None:
                D = self.to[-1][n][w[2] // 4:w[3] // 4, w[0] // 4:w[1] // 4].astype(np.float32) / 64
                D = cv2.resize(D, grid.shape[1::-1], interpolation=cv2.INTER_LINEAR) + grid
                now = half(n)
                was = cv2.remap(last, D[..., 0], D[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                e = cv2.absdiff(now, was)
                lost = self.unknown(n, w, True) > 0
                there = np.zeros(lost.shape, bool)
                there[p.bx[2] // 2 - y0:p.bx[3] // 2 - y0, p.bx[0] // 2 - x0:p.bx[1] // 2 - x0] = True
                out.append((float(e[lost & there].mean()), float(e[~lost].mean())))
                last = now
            else:
                last = half(n)
            at = n
        return out

    def beside(self, n, at, P, left, lh, dis):
        """What moves by itself, a hand under the letters: a few frames on it has come out from under them, and the way there is short. Puts into P (the
        plate's [Y, U, V] on frame n, its corner at `at`) what the caption's own frames know of the pixels left, each from the one that agrees best round it"""
        f = int(FLOW * self.k)
        ys, xs = np.nonzero(left.any(1))[0].tolist(), np.nonzero(left.any(0))[0].tolist()
        l, r, t, u = xs[0] // 2 * 2, xs[-1] // 2 * 2 + 2, ys[0] // 2 * 2, ys[-1] // 2 * 2 + 2
        x0, x1, y0, y1 = l + at[0], r + at[0], t + at[1], u + at[1]
        w = [max(0, x0 - f) // 8 * 8, min(self.W, x1 + f + 7) // 8 * 8, max(0, y0 - f) // 8 * 8, min(self.H, y1 + f + 7) // 8 * 8]
        u, y1 = u - max(0, y1 - w[3]), min(y1, w[3])
        box = [x0 - w[0], x1 - w[0], y0 - w[2], y1 - w[2]]
        ways = ((g, self.ways([n], g, w).get(n)) for d in STEPS for g in (n - d, n + d) if 0 <= g < len(self.F) and self.shot[g] == self.shot[n])
        self.taken(n, w, box, (l, r, t, u), P, left, lh, ways, dis)

    def turned(self, n, w, box, P, left, lh):
        """A page that is scrolled: what stands under the letters stands whole on a frame where the page has moved on. Puts it into P, like beside()"""
        page, reach, near = self.page, int(LEAF * self.fps), {}
        for g in sorted((g for g in range(max(0, n - reach), min(len(self.F), n + reach + 1)) if page.apart(n, g)), key=lambda g: abs(g - n)):
            near.setdefault(int(page.at[g] - page.at[n]) // 6, g)       # the nearest of the frames on which the page stands there
        over = page.stuck(n, self.cv2) if near else None
        for _ in range(ROUNDS):
            rows, cols = (z * 2 + 1 + a // 2 for z, a in zip(np.nonzero(left[1::4, 1::4]), (box[2] + w[2], box[0] + w[0])))     # at half the size
            if len(rows) < 12 or not near:
                return
            sees = {}
            for g in near.values():
                to = rows + int(round((page.at[g] - page.at[n]) / 2))
                ok = (to >= 2) & (to < self.H // 2 - 2)
                ok[ok] = self.bare(g)[to[ok], cols[ok]] & ~over[to[ok], cols[ok]]
                sees[g] = ok
            seen, ways = np.zeros(len(rows), bool), []
            while sees and len(ways) < LEAVES and seen.mean() < SHOWN:
                g = max(sees, key=lambda g: (sees[g] & ~seen).mean() - 0.1 * abs(g - n) / reach)
                new = sees.pop(g) & ~seen
                if new.mean() < 0.01:
                    break
                near = {k: v for k, v in near.items() if v != g}
                D = self.ways([n], g, w).get(n)
                if D is not None:
                    seen |= new
                    ways.append((g, D))
            if not ways:
                return
            self.taken(n, w, box, (0, box[1] - box[0], 0, box[3] - box[2]), P, left, lh, ways, None)

    def taken(self, n, w, box, part, P, left, lh, ways, dis):
        """Puts into P what the frames of `ways` know of the pixels left, each from the frame that agrees best round it. box = the place in the window w, part =
        the same place in P"""
        cv2, (l, r, t, u) = self.cv2, part
        cut = slice(box[2] // 2, box[3] // 2), slice(box[0] // 2, box[1] // 2)
        want = lh[t // 2:u // 2, l // 2:r // 2]
        best, got = np.full(want.shape, AGREE, np.float32), [z[t // s:u // s, l // s:r // s].copy() for z, s in zip(P, (1, 2, 2))]
        for g, D in ways:
            if D is None:
                continue
            D, sees, err, lean = self.fits(n, g, D, w, dis)
            im, known = self.picture(g, D, w, box)
            e = np.where(sees, err, 99)[cut] + 0.05 * abs(g - n)
            z = (e < best) & known[::2, ::2] & known[1::2, 1::2]
            best[z] = e[z]
            half = slice(t // 2, u // 2), slice(l // 2, r // 2)
            tint = self.tint(P[1][half], P[2][half], im, known[::2, ::2] & ~lh[half])
            im[0], im[1], im[2] = im[0] + cv2.resize(lean[cut], (r - l, u - t), interpolation=cv2.INTER_LINEAR), im[1] + tint[0], im[2] + tint[1]
            for q, v, m in zip(got, im, (np.repeat(np.repeat(z, 2, 0), 2, 1), z, z)):
                q[m] = v[m]
            if (best[want] < WELL).mean() > 0.9:
                break
        z = best < AGREE
        for q, v, m, s in zip(P, got, (np.repeat(np.repeat(z, 2, 0), 2, 1), z, z), (left, lh, lh)):
            h = 1 if s is left else 2
            here = slice(t // h, u // h), slice(l // h, r // h)
            m = m & s[here]
            q[here][m] = v[m]
        left[t:u, l:r] &= ~np.repeat(np.repeat(z, 2, 0), 2, 1)
        lh[t // 2:u // 2, l // 2:r // 2] &= ~z

    def paint(self, P, q):
        """P with the pixels q painted from round them"""
        cv2 = self.cv2
        ys, xs = np.nonzero(q.any(1))[0], np.nonzero(q.any(0))[0]
        t, u, l, r = max(0, ys[0] - 12), ys[-1] + 13, max(0, xs[0] - 12), xs[-1] + 13
        out = P.copy()
        out[t:u, l:r] = cv2.inpaint(np.clip(np.rint(P[t:u, l:r]), 0, 255).astype(np.uint8), q[t:u, l:r].astype(np.uint8), 4, cv2.INPAINT_TELEA)
        return out

    def runs(self, on):
        """Frame numbers -> runs of one shot without a gap"""
        out = []
        for n in on:
            if out and n == out[-1][-1] + 1 and self.shot[n] == self.shot[n - 1]:
                out[-1].append(n)
            else:
                out.append([n])
        return out


def smooth(im, m, cv2):
    """im with the masked pixels smoothed over from round them, coarse to fine"""
    w = np.equal(m, 0).astype(np.float32)
    lv = [(im.astype(np.float32) * w, w)]
    while min(lv[-1][1].shape) > 6 and (lv[-1][1] < 0.05).any():
        a, b = lv[-1]
        lv.append((cv2.pyrDown(a), cv2.pyrDown(b)))
    a, b = lv[-1]
    c = a / np.maximum(b, 1e-3)
    for a, b in lv[-2::-1]:
        f = np.minimum(1, b * 1.5)
        c = np.where(b > 1e-3, a / np.maximum(b, 1e-3), 0) * f + cv2.pyrUp(c, dstsize=(b.shape[1], b.shape[0])) * (1 - f)
    return c


JOB = []


def _filled(i):
    return JOB[0].caption(JOB[1][i])


# ── the whole ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
def told(F, V, p):
    """What every frame round its time says of a plate -> {frame: (its letters stand there, its rim shows it, how well the letters match, how much of it is there)}"""
    out = {}
    for n in range(max(0, int((p.a - AROUND) * V['fps'])), min(len(F), int(math.ceil((p.b + AROUND) * V['fps'])) + 1)):
        m, w = p.share(F[n][0]), p.words(F[n])
        rim = m is not None and m >= 0
        m = m if rim else 1.0 if w else 0.0             # in the dark its rim tells nothing, or too little: its letters do
        if m and (w or m >= 0.3):
            out[n] = w > 0, rim, w, m
    return out


def stand(F, V, plates):
    """Which plates stand on which frame, and how much of each -> [{plate: share}]"""
    seen, on = [[] for _ in F], []
    for p in plates:
        p.told = getattr(p, 'told', None) or told(F, V, p)
        for n, v in p.told.items():
            seen[n].append((v, p))
    for s in seen:
        # the next caption's words can look like this one's for a few frames: its own rim, then the better match, decides. A caption that was read twice
        # is one: what stood on the frame before goes on while it matches as well
        was, here = on[-1] if on else {}, {}
        for (*_, m), p in sorted(s, key=lambda v: (v[0][0], v[0][1], v[0][2] + STAYS * (v[1] in was), v[0][3]), reverse=True):
            if all(apart(p.bx, q.bx) for q in here):
                here[p] = m
        on.append(here)
    for p in plates:
        p.on = [n for n, h in enumerate(on) if p in h]
        for a, b in zip(p.on, p.on[1:]):            # captions do not blink: a frame between two of its frames has it too
            for n in range(a + 1, b) if b - a <= BLINK else ():
                if all(apart(p.bx, q.bx) for q in on[n]):
                    on[n][p] = 1.0
        p.on = [n for n, h in enumerate(on) if p in h]
    return on


def settle(F, V, plates):
    """The plates that hold two frames or more and stand where one is -> (they, stand() of them, {plate: the frames that show all of it}, how many stand where
    none is). A frame that one took (a second reading of the same caption) and does not keep is asked again"""
    wrong = 0
    while True:
        on = stand(F, V, plates)
        full = {p: [n for n in p.on if on[n][p] == 1] for p in plates}
        off = [p for p in plates if full[p] and p.astray([F[n] for n in full[p][::len(full[p]) // 5 + 1]])]
        keep, wrong = [p for p in plates if len(p.on) >= 2 and p not in off], wrong + len(off)
        if len(keep) == len(plates):
            last(F, plates, on)
            return plates, on, {p: [n for n in p.on if on[n][p] == 1] for p in plates}, wrong
        plates = keep


def last(F, plates, on):
    """A plate can stand longer than its words are read there (an empty one after them, a caption known from one frame only): it has every frame beside its
    own on which its rim shows all of it and no other plate stands. In the dark, where the rim tells nothing, it ends where its letters do"""
    for p in plates:
        for n, step in ((p.on[0], -1), (p.on[-1], 1)):
            while 0 <= n + step < len(F) and all(apart(p.bx, q.bx) for q in on[n + step]) and p.share(F[n + step][0]) == 1:
                n += step
                on[n][p] = 1.0
        p.on = [n for n, h in enumerate(on) if p in h]


class Print:
    """Small print over the video (a legal line) that a plate reaches: its letters stand on the plate, not under it, and belong to no caption"""

    def __init__(self, F, on, shut, fps, k, cv2):
        self.F, self.fps, self.k, self.cv2 = F, fps, k, cv2
        self.every = max(1, int(fps / 4))
        self.shut = [[box for a, b, box in shut if a - AROUND <= n / fps <= b + AROUND] for n in range(0, len(F), self.every)]
        self.plates = [[q.bx for q in on[n]] + s for n, s in zip(range(0, len(F), self.every), self.shut)]
        h, w = F[0][0].shape
        self.small = [cv2.resize(f[0], (54, max(8, h // 20)), interpolation=cv2.INTER_AREA).astype(np.int16) for f in F[::self.every]]
        self.free = [self._free(z, (0, w, 0, h), (w / 54, h / max(8, h // 20))) for z in self.plates]

    def _free(self, boxes, at, cell=(1, 1)):
        """Which cells of the box `at` no plate hides"""
        x, y, t, u = at[0], at[2], cell[0], cell[1]
        m = np.ones((int(round((at[3] - y) / u)), int(round((at[1] - x) / t))), bool)
        for l, r, c, d in boxes:
            m[max(0, int((c - y) / u)):max(0, int((d - y) / u) + 1), max(0, int((l - x) / t)):max(0, int((r - x) / t) + 1)] = False
        return m

    def of(self, p):
        """The pixels in p.bx where the same bright letters stand on frames of another picture, with their soft edge; None = none"""
        cv2, (a, b, c, d) = self.cv2, p.bx
        mid = p.on[len(p.on) // 2] // self.every
        y = np.median([self.F[n][0][c:d, a:b] for n in p.on[::len(p.on) // 5 + 1]], 0).astype(np.uint8)
        bright, had, same = y > p.lim[0][1], np.zeros(y.shape, np.uint8), np.zeros(y.shape, np.uint8)
        round_, looks = np.ones((int(9 * self.k) | 1,) * 2, np.uint8), 0
        for g in sorted(range(len(self.small)), key=lambda n: abs(n - mid)):
            both = self.free[g] & self.free[mid]
            if both.sum() < 40 or np.abs(self.small[g] - self.small[mid])[both].mean() <= CUT:
                continue
            see, z = self._free(self.plates[g], p.bx), self.F[g * self.every][0][c:d, a:b]
            had += see
            same += see & (cv2.absdiff(z, y) < PRINT) & (cv2.subtract(z, cv2.erode(z, round_)) > THIN)
            looks += 1
            if looks == PRINTS[0]:
                break
        m = bright & (had >= PRINTS[1]) & (same >= PRINTS[2] * had)
        # a letter of print is found whole. Where a bright line lies under the plate (the border of a split screen) only the pieces of the caption's own letters are that cross it
        on = p.deep > 3 * self.k
        isle = cv2.connectedComponents((bright & on).astype(np.uint8))[1]
        m &= ~on | (np.bincount(isle[m & on], minlength=isle.max() + 1) >= WHOLE * np.bincount(isle.ravel()))[isle]
        if m.sum() < 60 * self.k ** 2:
            return None
        n = int(7 * self.k) | 1
        count, isle, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))))
        # print is a line that stands on the plate. What is only beside it (something bright in a picture that keeps still) would hold the plate's rim there
        ours = np.bincount(isle[on], minlength=count) > 0
        ours[0] = False
        rows = ours[isle].any(1)
        ours[1:] |= [rows[y:y + t].mean() > 0.5 for y, t in st[1:, [1, 3]].tolist()]
        return ours[isle] if ours.any() else None


def outline(plates, F, k, cv2):
    """How far round their letters these captions hide the picture as well (a dark outline, a shadow), in pixels: up to where what comes through the plate is what it is further out"""
    far = int(RING * k)
    rings = [[] for _ in range(far + 1)]
    for p, n in plates[::len(plates) // 40 + 1]:
        a, b, c, d = p.bx
        v = (F[n][0][c:d, a:b].astype(np.float32) - p.const[0]) / p.s - p.lo
        off = cv2.distanceTransform((~p.cannot(F[n])).astype(np.uint8), cv2.DIST_L2, 5)
        gy, gx = np.gradient(cv2.GaussianBlur(off, (5, 5), 0))
        clear = p.deep > 4 * k
        y, x = np.nonzero((off > 0) & (off <= far) & clear)
        to = (far - off[y, x]) / np.maximum(1e-3, np.hypot(gx, gy)[y, x])
        ty, tx = [np.clip(np.rint(t + g[y, x] * to).astype(int), 0, m - 1) for t, g, m in ((y, gy, off.shape[0]), (x, gx, off.shape[1]))]
        ok = clear[ty, tx] & (off[ty, tx] >= far - 1.5) & (v[ty, tx] > 50)        # a dark picture does not show a dark outline
        share, ring = (v[y, x] / np.maximum(1, v[ty, tx]))[ok], np.ceil(off[y, x][ok]).astype(int)
        for n in range(1, far + 1):
            rings[n].append(share[ring == n])
    seen = [np.concatenate(r) if r else np.zeros(0) for r in rings]
    return max((n for n in range(1, far - 3) if len(seen[n]) > 300 and abs(np.median(seen[n]) - 1) > SHADE), default=0)


def write(path, fmt, V, F, top, out, prints=(), threads=4, back=None, cards=()):
    """The video again with the rows of F in their place, but for the boxes of back {frame: [box, ...]}, and then without the lines of fine print and the titles;
    and with cards, titles of shots that stay as they are, once more without them as well, beside out (`other_file`). -> frames written"""
    w, h, rows, n = V['w'], V['h'], F[0][0].shape[0] if F else 0, 0

    def done(n, b):
        P = planes(b, w, h)
        if n < len(F):
            for p, z, k in zip(P, F[n], (1, 2, 2)):
                for a, b_, c, d in (back or {}).get(n, ()):
                    z[c // k:d // k, a // k:b_ // k] = p[top // k + c // k:top // k + d // k, a // k:b_ // k]
                p[top // k:(top + rows) // k] = z
        for line in prints:
            line.off(n, P, V)
        if not any(t.first <= n <= t.last for t in cards):
            return [b] * len(encs)
        c = bytearray(b)
        for t in cards:
            t.off(n, planes(c, w, h), V)
        return b, c

    encs = [subprocess.Popen(['ffmpeg', '-nostdin', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', V['pix'], '-s', f'{w}x{h}', '-r', V['rate'], '-i', '-',
                              '-c:v', 'libx264', '-preset', 'veryfast', '-crf', str(CRF), '-pix_fmt', V['pix'], *V['tags'], '-movflags', '+faststart', '-f', 'mp4', o],
                             stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV) for o in (out, *([other_file(out)] if cards else []))]
    try:
        with concurrent.futures.ThreadPoolExecutor(threads) as ex:
            wait = collections.deque()

            def put():
                for enc, b in zip(encs, wait.popleft().result()):
                    enc.stdin.write(b)
            for b in frames(path, fmt, V):
                wait.append(ex.submit(done, n, b))
                n += 1
                if len(wait) > 3 * threads:
                    put()
            while wait:
                put()
        for enc in encs:
            enc.stdin.close()
    except BrokenPipeError:
        pass
    if any([enc.wait(timeout=120) for enc in encs]):
        raise RuntimeError('ffmpeg could not write the video')
    return n


def other_file(out):
    """The second file's name"""
    return out[:-4] + '.cards.mp4'


def lift(path, fmt, lines, out, threads=4, keep=(), ask=(), until=math.inf, titles=()):
    """The video at path without its captions on a see-through plate -> the answer; the file at out only when something was taken off. ask = lines of fine
    print that go off as well (fineprint.py): what became of them is in `print`, and one that went is reason enough for a file; titles = the same for title.py, in `title`.
    until = when all must be done"""
    t0, V = time.time(), info(path, fmt)
    got, F, top = off(path, fmt, V, lines, threads, keep)
    prints, cards, told, back = [], [], {}, got.pop('back', None)
    if ask:
        prints, told = _prints(path, fmt, V, ask, F, top, threads, until)
        got.setdefault('took', {})['print'] = round(time.time() - t0 - got['seconds'], 1)
    if titles:
        t, (gone, more) = time.time(), _titles(path, fmt, V, titles, F, top, until, os.path.dirname(os.path.abspath(out)))
        of = [bool(q.get('card')) for q, a in zip(titles, more['title']['asked']) if a['ok']]
        prints, cards, told = [*prints, *(g for g, c in zip(gone, of) if not c)], [g for g, c in zip(gone, of) if c], {**told, **more}
        got.setdefault('took', {})['title'] = round(time.time() - t, 1)
    t = time.time()
    if got['ok'] or prints:
        n = write(path, fmt, V, F, top, out, prints, threads, back, cards)
        got.update(of=n, rate=round(V['fps'], 3), **({'cards': len(cards)} if cards else {}))
        if F and n != len(F):
            raise RuntimeError('not as many frames as were read')
        got.setdefault('took', {})['write'] = round(time.time() - t, 1)
    return {**got, 'seconds': round(time.time() - t0, 1), **told}


def _prints(path, fmt, V, ask, F, top, threads, until):
    """The lines of fine print and what is told of them. Whatever goes wrong here costs the caller no caption: they then stay, and `print` says why"""
    count = len(F) or int(probe(path, fmt)['dur'] * V['fps']) + 1
    no = lambda why: ([], {'print': {'lines': [], 'asked': [], 'why': why}})
    if time.time() + LEAVE[0] + LEAVE[1] * count > until:
        return no('no time left for it')
    try:
        import fineprint
        prints, asked = fineprint.learn(path, fmt, V, ask, count, F, top)
        fineprint.measure(path, fmt, V, prints, F, top, threads)
        return prints, {'print': fineprint.report(prints, asked, V)}
    except Exception as e:
        return no('it failed: ' + type(e).__name__)


def _titles(path, fmt, V, asks, F, top, until, folder=None):
    """The titles that go off and what is told of all. Whatever goes wrong here costs the caller nothing else. folder = where redraw.py keeps its model"""
    count = len(F) or int(probe(path, fmt)['dur'] * V['fps']) + 1
    no = lambda why: ([], {'title': {'asked': [], 'why': why}})
    if time.time() + TITLES[0] + TITLES[1] * count > until:
        return no('no time left for it')
    try:
        import redraw, title
        find, say = reading.reader()
        read = reading.lines(path, title.bands(asks), find, say)

        def some(ns, see):
            got, last = {}, max(ns)
            for n, b in enumerate(frames(path, fmt, V)):
                P = planes(b, V['w'], V['h'])
                for p, z, k in zip(P, F[n] if n < len(F) else (), (1, 2, 2)):
                    p[top // k:top // k + z.shape[0]] = z
                see(n, P)
                if n in ns:
                    got[n] = P
                if n == last:
                    break
            return {n: got[n] if n in got else got[max(got)] for n in ns}

        def words(light):
            import cv2
            img = cv2.cvtColor(light, cv2.COLOR_GRAY2BGR)
            return [say(img, b)[0] for b in find(img)]
        gone, told = title.learn(asks, read['lines'], V, count, some, words, folder and (lambda: redraw.painter(folder)), until - LEAVE[0] - LEAVE[1] * count)
        return gone, {'title': {'asked': told}}
    except Exception as e:
        return no('it failed: ' + type(e).__name__)


def off(path, fmt, V, lines, threads, keep):
    """The captions off the rows they stand on -> (the answer, those rows of every frame, the first of them); no rows when nothing came off"""
    import cv2
    cv2.setNumThreads(1)
    t0, at = time.time(), {}
    mark = lambda name: at.update({name: round(time.time() - t0 - sum(at.values()), 1)})
    caps, k = captions(lines), V['w'] / 1080
    no = lambda why, **more: ({'ok': False, 'why': why, 'pages': len(caps), **more, 'seconds': round(time.time() - t0, 1)}, [], 0)
    if not caps:
        return no('no lines in the bands')
    reach = (FAR_Y + 30) * k
    top = max(0, int(min(c['box'][2] for c in caps) * V['h'] / 1000 - reach)) // 2 * 2
    bottom = min(V['h'], int(max(c['box'][3] for c in caps) * V['h'] / 1000 + reach)) // 2 * 2
    F = [planes(b, V['w'], bottom - top) for b in frames(path, fmt, V, (top, bottom), True)]
    if not F:
        raise RuntimeError('no frames')
    mark('read')
    plates, kinds, opaque = find(F, V, caps, top)
    mark('find')
    if not plates:
        with concurrent.futures.ThreadPoolExecutor(threads) as ex:
            pages, stays, seen = bare.find(F, V, lines, top, k, cv2, ex)
        mark('bare')
        why = {'opaque': sum('unread' not in c for c, _ in opaque), 'bare': seen}
        if not pages:
            return no('no see-through plate', **why)
        stay = kept(F, V, keep)
        pages = [p for p in pages if p.keep_off(stay)]
        if not pages:
            return no('such captions stand on kept shots only', **why)
        on = [{} for _ in F]
        for p in pages:
            for n in p.on:
                on[n][p] = 1.0
        return filled(F, V, pages, on, stays, stay, k, cv2, threads, mark, t0, at, {'pages': len(caps), 'plates': [], 'unclear': seen['odd'], 'dense': 0, **why}, top)
    clear, solid = [], []
    for p in plates:
        mid = [min(len(F) - 1, int(round((p.a + (p.b - p.a) * q) * V['fps']))) for q in LOOKS]
        held = [p.share(F[n][0]) for n in mid]
        if -1 in held:
            solid.append(p)
        elif any(m in (None, 1) and p.learn(F[n], cv2) for m, n in zip(held, mid)):
            clear.append(p)
    shut = [(c['a'], c['b'], rc) for c, rc in opaque] + [(p.a, p.b, p.rc) for p in solid]
    opaque = sum('unread' not in c for c, _ in opaque) + len(solid)
    good, on, full, wrong = settle(F, V, clear)
    unclear = len(plates) - len(solid) - len(clear) + wrong
    lone = lambda p: sum(any(not apart(p.bx, q.bx) for q in on[n]) for n in range(int(p.a * V['fps']), min(len(F), int(p.b * V['fps']) + 1))) < (p.b - p.a) * V['fps'] / 2
    shut += [(p.a, p.b, p.rc) for p in plates if p not in good and p not in solid and lone(p)]
    plates = good
    if not plates:
        return no('no caption held its plate', opaque=opaque, unclear=unclear)
    round_ = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r) + 1,) * 2)
    around = {j: outline([(p, full[p][len(full[p]) // 2]) for p in plates if p.kind == j and full[p]], F, k, cv2) for j in {p.kind for p in plates}}
    small = Print(F, on, shut, V['fps'], k, cv2)
    stay = kept(F, V, keep)
    if stay.any():
        on = [{} if s else h for s, h in zip(stay, on)]
        for p in plates:
            p.on = [n for n in p.on if not stay[n]]
        plates = [p for p in plates if p.on]
        if not plates:
            return no('such captions stand on kept shots only', opaque=opaque, unclear=unclear)
    for p in plates:
        p.print = small.of(p)
        some, far = p.on[::max(1, len(p.on) // 7)], around[p.kind]
        letters = np.mean([p.cannot(F[n]) for n in some], 0) > 0.3
        letters = (letters if p.print is None else letters & ~p.print).astype(np.uint8)
        p.mask = cv2.dilate(letters, round_(max(int(WIDE * k) // 2, far + 2)))
        if far:                 # its sharp corners reach further than its sides: what is as black as the plate can be, near it
            black = np.mean([F[n][0][p.bx[2]:p.bx[3], p.bx[0]:p.bx[1]] <= p.const[0] + p.s * p.lo + 4 for n in some], 0) > 0.7
            p.mask |= cv2.dilate((black & (cv2.dilate(letters, round_(2 * far + 3)) > 0) & (p.deep > 3 * k)).astype(np.uint8), round_(2 * k))
        _, isle, st, _ = cv2.connectedComponentsWithStats((p.mask == 0).astype(np.uint8), connectivity=4)
        p.mask[np.isin(isle, np.nonzero(st[:, 4] < ISLE * k * k)[0])] = 1
        if p.print is not None:
            p.mask[p.print] = p.rim[p.print] = 0
        p.lost = p.mask | p.rim
        p.lost_h = p.lost.reshape(p.lost.shape[0] // 2, 2, -1, 2).max((1, 3))
    hide = {j: np.median([p.mask[p.deep > 0].mean() for p in plates if p.kind == j]) for j in {p.kind for p in plates}}
    dense = [p for p in plates if hide[p.kind] > DENSE]
    if dense:
        plates = [p for p in plates if p not in dense]
        if not plates:
            return no('the letters hide most of their plates', opaque=opaque, unclear=unclear, dense=len(dense))
        on = [{p: m for p, m in h.items() if p not in dense} for h in on]
        shut += [(p.a, p.b, p.rc) for p in dense]
    mark('stand')
    return filled(F, V, plates, on, shut, stay, k, cv2, threads, mark, t0, at, {
        'pages': len(caps), 'plates': [{'through': round(s, 3), 'pages': sum(p.kind == j for p in plates)} for j, (s, _) in enumerate(kinds)], 'opaque': opaque, 'unclear': unclear, 'dense': len(dense)}, top)


def kept(F, V, keep):
    """Which frames stay as they are"""
    return np.array([any(a <= n / V['fps'] < b for a, b in keep) for n in range(len(F))])


def guessed(shares, calm):
    """How badly the place of a caption's letters is known: the share of them that is painted, by frame, and how much more it moves than what is round it"""
    more = np.median([into - round_ for into, round_ in calm]) if calm else 0       # (a card that pops up moves once)
    return float(np.mean(shares)) + max(0.0, float(more)) / RESTLESS


def filled(F, V, plates, on, shut, stay, k, cv2, threads, mark, t0, at, told, top):
    """These captions off their frames: what they let through by its sum, the rest from the frames beside -> what off() answers"""
    with concurrent.futures.ThreadPoolExecutor(threads) as ex:
        list(ex.map(lambda n: [p.take(F[n], m, V, cv2) for p, m in on[n].items()], range(len(F))))
        mark('take')
        fill = Fill(F, [list(h) for h in on], shut, V['fps'], k, cv2, ex, stay)
        mark('flow')
    # a process for each core: this is many small sums, and threads wait for one another there. They write into the frames themselves
    JOB[:] = [fill, plates]
    with concurrent.futures.ProcessPoolExecutor(threads, multiprocessing.get_context('fork')) as ex:
        long_first = sorted(range(len(plates)), key=lambda i: -len(plates[i].on) * plates[i].cov.size)
        near, guess, calm = zip(*(s for _, s in sorted(zip(long_first, ex.map(_filled, long_first)))))
    mark('fill')
    bad, back = [p.kind == 'bare' and guessed(*z) > GUESS for p, *z in zip(plates, guess, calm)], {}
    for p, b in zip(plates, bad):           # these letters stay where they are: nobody has seen what is under them
        for n in p.on if b else ():
            back.setdefault(n, []).append(p.bx)
    near = [s for s, b in zip(near, bad) if not b]
    plates = [p for p, b in zip(plates, bad) if not b]
    if any(bad):
        told, was = {**told, 'unknown': sum(bad)}, sum(1 for h in on if h)
        on = [{p: m for p, m in h.items() if p in plates} for h in on]
        if sum(1 for h in on if h) < WORTH * was:
            return {'ok': False, 'why': 'nobody has seen what is under ' + ('most of the letters' if plates else 'the letters'), **told, 'seconds': round(time.time() - t0, 1)}, [], 0
    X, Y = 1000 / V['w'], 1000 / V['h']
    held = np.cumsum(stay)      # a caption with a kept shot in the middle is told in two parts
    done = [[round(r[0] / V['fps'], 2), round((r[-1] + 1) / V['fps'], 2), *(round(v, 1) for v in (p.rc[0] * X, p.rc[1] * X, (p.rc[2] + top) * Y, (p.rc[3] + top) * Y)),
             len(r), r[-1] + 1 - r[0] - len(r), round(s, 2)] for p, s in zip(plates, near) for r in ([n for n in p.on if held[n] == j] for j in sorted({held[n] for n in p.on}))]
    return {'ok': True, **told, 'back': back, 'frames': sum(1 for h in on if h), 'done': done, 'seconds': round(time.time() - t0, 1), 'took': at}, F, top


# ── the worker's side ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _answer(got, base):
    with open(base + '.json', 'w') as f:
        json.dump(got, f, ensure_ascii=False)
    return {**got, 'mime': 'application/json', 'format': 'json', 'bytes': os.path.getsize(base + '.json'), 'path': base + '.json'}


def render(body, files, base):
    p = plan(body)
    path = files.get(p['source'])
    if not path or not os.path.isfile(path):
        raise RuntimeError('the source was not downloaded')
    fmt = sniff(path)
    if not fmt:
        raise Refused('the source is not an MP4 / MOV video')
    if probe(path, fmt)['dur'] > LONGEST:
        raise Refused(f'the source is longer than {LONGEST} s')
    env = {**ENV, 'PYTHONPATH': _packages(os.path.dirname(os.path.abspath(base)))}
    subprocess.run([sys.executable, os.path.abspath(__file__), path, *(json.dumps(p[k]) for k in ('bands', 'keep', 'print', 'title')), base + '.mp4', base + '.read.json'], check=True, timeout=SECONDS, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(base + '.read.json') as f:
        got = json.load(f)
    if 'of' not in got['lift']:                 # nothing went, or only words on a shot that stays as it is: no file
        return _answer(got, base)
    v = probe(base + '.mp4', 'mov')
    return {**got, **({'cards': other_file(base + '.mp4')} if got['lift'].pop('cards', 0) else {}), 'mime': 'video/mp4', 'format': 'mp4', 'width': v['width'], 'height': v['height'], 'seconds': round(v['dur'], 3), 'bytes': os.path.getsize(base + '.mp4'), 'path': base + '.mp4'}


def render_safe(body, files, base):
    """render() for a batch: an error here is this item's own answer, never the end of the batch. -> the numbers the job reports + `path`"""
    try:
        return render(body, files, base)
    except (Refused, RuntimeError, ValueError, ArithmeticError, LookupError, MemoryError, OSError, subprocess.SubprocessError) as e:
        return _answer({'lift': {'ok': False, 'why': 'it failed: ' + type(e).__name__}}, base)


def main(source, bands, keep, ask, titles, out, answer):
    until, bands = time.time() + SECONDS - 5, json.loads(bands)
    read = reading.lines(source, bands, *reading.reader()) if bands else {'ok': False, 'why': 'no bands'}
    try:
        got = lift(source, sniff(source), read.get('lines', []), out, keep=json.loads(keep), ask=json.loads(ask), until=until, titles=json.loads(titles))
    except Exception as e:              # the lines are an answer of their own
        got = {'ok': False, 'why': str(e) if isinstance(e, Refused) else 'it failed: ' + type(e).__name__}
    with open(answer, 'w') as f:
        json.dump({'lift': got, 'lines': read}, f)


if __name__ == '__main__':
    main(*sys.argv[1:8])
