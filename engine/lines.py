#!/usr/bin/env python3
"""Read the text lines that stand in some bands of a video: which, from when to when, where, and where the plate behind them ends.

Why (2026-12-24, the caller's localization recipe): the source's captions get a new plate laid over them, one size for the whole video.
Its size came from some 25 stills, and a caption that shows between two of them can be wider than all the others: its old plate then
sticks out beside the new one for a second (40 thousandths of the width on both sides). Here the bands are looked at six
times a second, so no caption that a viewer can read falls between two looks.

    body = {"lines": 1, "source": URL, "bands": [[from, to, y0, y1], ...]}
a band = seconds and rows (thousandths of the frame's height; the whole width is read), in order of time, one at a time, BANDS at most.
What is outside them is not read: the narrower the rows, the faster.
The answer's `lines`: {ok: true, n: frames looked at, rate, read: how many of them were read, seconds, lines: [[from, to, x0, x1, y0, y1,
left, right, up, down, text], ...]}; {ok: false, why} when it could not be read. The item's file is that JSON.
from, to = seconds, the first and the last look that shows the line there, half a step more on both sides; x0 … y1 = the letters' box,
thousandths of the frame; left … down = how far outside the letters the nearest straight edge runs along the whole line (thousandths): the
end of a plate behind it. null = no such edge near. One line proves little (a door frame is an edge too); the middle value over a
video's captions is the plate's own margin, and captions without a plate mostly have null.
Every line at least 20 thousandths tall is told, a price tag or an app's own words too: which are captions is the caller's to say, it knows
what is spoken.

A frame is read (rapidocr, no network) only when the letters of the last one read are no longer where they were or hard edges came up
somewhere else in the band (a new caption above a legal line that stays), so a page that stands for two seconds over a calm picture is read once.
Reading has two steps: where are lines, and what does each say. The second one costs more, and a legal line that stays costs the most, so a line
whose own pixels did not change keeps its words. The reader's boxes are 1-3 thousandths wider than the ink.

This file runs twice: the worker imports it (numpy only, plan and render), and render() starts it as a program of its own, with the
reader's packages (sweep.READER) and without the job's secrets in its environment."""
import difflib, json, os, re, subprocess, sys

from stills import ENV, Refused, probe, sniff
from sweep import _packages

W, H, FPS, STEP = 540, 960, 30, 5   # every STEP-th frame of 30 a second is looked at
SURE = 0.6                          # the reader's own confidence
CHANGED, SHARE = 45, 0.05           # a line is still there while under SHARE of its box changed by more than CHANGED grey levels
SMALL = 19                          # pixels (20 thousandths of the height): a line less tall is fine print, not told and not read (over a moving picture it was read again at every look, half of all the work)
TILE, HARD, MORE = (24, 27), 160, 50   # new text: a tile of the band (rows, columns) with MORE edge pixels over HARD than in the frame read last
SAME = 12                           # thousandths: two looks show one line when no side of its box moved further and it reads alike (small print is never read twice the same)
EDGE, ALONG_X, ALONG_Y = 24, 0.6, 0.5   # a plate's end: a step of EDGE levels on this share of the line's rows (columns)
OUT_X, OUT_Y = 60, 40               # pixels: how far outside the letters it is looked for
NOT_INK = 3                         # and from where: an upright first letter is an edge of its own
MOST = 240                          # lines told at most: the answer travels in the job's record (~90 characters a line)
LONGEST = 200                       # seconds of video
BANDS = 40
PAD = 40                            # pixels added above and below a band for the reader (its edge rows again): in a tight band it missed a short word whole
SECONDS = 170                       # the program's own limit: the other answers of the batch wait for it


def is_lines(body):
    return isinstance(body, dict) and 'lines' in body


def plan(body):
    """Check a lines body; raises Refused."""
    if body.get('lines') != 1 or isinstance(body.get('lines'), bool) or set(body) != {'lines', 'source', 'bands'}:
        raise Refused('lines v1 with source and bands expected')
    if not isinstance(body['source'], str) or not re.fullmatch(r'https://[^\s"\'<>]{4,2000}', body['source']):
        raise Refused('source must be an https URL')
    bands, at = body['bands'], 0.0
    if not isinstance(bands, list) or not 1 <= len(bands) <= BANDS:
        raise Refused(f'1-{BANDS} bands expected')
    for b in bands:
        if not isinstance(b, list) or len(b) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1000 for v in b):
            raise Refused('a band is [from, to, y0, y1]: seconds, then thousandths of the height')
        if b[0] < at or b[1] <= b[0] or b[3] - b[2] < 20:
            raise Refused('bands follow each other in time and are at least 20 thousandths tall')
        at = b[1]
    return {'source': body['source'], 'bands': [[float(v) for v in b] for b in bands]}


# ── the program: cv2 and the reader are imported here only ─────────────────────────────────────────────────────────────────�
def looks(path, bands):
    """Every STEP-th frame inside a band -> (frame number at FPS, which band, its first row in pixels, picture)"""
    import numpy as np
    px = [(max(0, int(y0 * H / 1000)), min(H, int(y1 * H / 1000) + 1)) for _, _, y0, y1 in bands]
    top = min(a for a, _ in px) // 2 * 2
    h = (max(b for _, b in px) - top + 1) // 2 * 2
    h = min(h, H - top)
    p = subprocess.Popen(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-f', sniff(path) or 'mov', '-i', path, '-map', '0:v:0', '-vf',
                          f'fps={FPS},select=not(mod(n\\,{STEP})),scale={W}:{H}:flags=area,crop={W}:{h}:0:{top},format=bgr24', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-'],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV, bufsize=W * h * 12)
    try:
        k = 0
        for i, b in enumerate(iter(lambda: p.stdout.read(W * h * 3), b'')):
            t = i * STEP / FPS
            while k < len(bands) and t >= bands[k][1]:
                k += 1
            if len(b) < W * h * 3 or k == len(bands):
                break
            if t >= bands[k][0]:
                y0, y1 = px[k]
                yield i * STEP, k, y0, np.frombuffer(b, np.uint8).reshape(h, W, 3)[y0 - top:y1 - top]
    finally:
        p.kill()
        p.stdout.close()
        p.wait()


def edges(img, box):
    """How far outside the box [x0, x1, y0, y1] a straight edge runs along it: [left, right, up, down] in pixels, None = none near."""
    import cv2, numpy as np
    h, (x0, x1, y0, y1) = img.shape[0], box
    t, b, l, r = max(0, y0 - OUT_Y - 1), min(h, y1 + OUT_Y + 1), max(0, x0 - OUT_X - 1), min(W, x1 + OUT_X + 1)
    a = img[t:b, l:r].astype(np.int16)

    def steps(axis):
        d = np.zeros(a.shape[:2], np.int16)
        if axis:
            d[:, 1:-1] = np.abs(a[:, 2:] - a[:, :-2]).max(2)
        else:
            d[1:-1] = np.abs(a[2:] - a[:-2]).max(2)
        return d > EDGE
    cols = steps(1)[y0 - t + 2:max(y0 - t + 3, y1 - t - 2)].mean(0)
    rows = steps(0)[:, x0 - l + 4:max(x0 - l + 5, x1 - l - 4)].mean(1)

    def out(line, at, way, far, need):
        for d in range(NOT_INK, far):
            i = at + way * d
            if not 0 < i < len(line) - 1:
                return None
            if line[i] >= need:
                return d
        return None
    return [out(cols, x0 - l, -1, OUT_X, ALONG_X), out(cols, x1 - l, 1, OUT_X, ALONG_X), out(rows, y0 - t, -1, OUT_Y, ALONG_Y), out(rows, y1 - t, 1, OUT_Y, ALONG_Y)]


def hard(img):
    """How many strong edge pixels each tile of the band has."""
    import cv2, numpy as np
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    e = np.abs(cv2.Sobel(g, cv2.CV_16S, 1, 0, ksize=3)).astype(np.int32) + np.abs(cv2.Sobel(g, cv2.CV_16S, 0, 1, ksize=3)) > HARD
    th, tw = TILE
    rows, cols = max(1, img.shape[0] // th), W // tw
    return e[:rows * th, :cols * tw].reshape(rows, -1, cols, tw).sum((1, 3))


def _same_pixels(img, box, pic):
    import cv2
    x0, x1, y0, y1 = box
    return (cv2.absdiff(img[y0:y1, x0:x1], pic).max(2) > CHANGED).mean() <= SHARE


def still_there(img, tiles, last):
    """The letters of the frame read last (if it had any) are where they were and nothing like letters came up beside them."""
    pic, was, found = last
    return not (tiles - was >= MORE).any() and all(_same_pixels(img, b, pic[b[2]:b[3], b[0]:b[1]]) for _, b in found)


def _near(a, b):
    return max(abs(p - q) * 1000 / s for p, q, s in zip(a, b, (W, W, H, H))) <= SAME


def _key(t):
    return re.sub(r'\W+', '', t.lower())


def _alike(a, b):
    a, b = _key(a), _key(b)
    return a == b or difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.75


def lines(source, bands, find, say):
    """find(picture) -> [[x0, y0, x1, y1], ...] where lines are; say(picture, box) -> (text, confidence)"""
    out, live, said, last, n, reads, band = [], [], [], None, 0, 0, None
    half = STEP / FPS / 2
    for f, k, y0, img in looks(source, bands):
        n += 1
        if k != band:                   # other rows: nothing of the last read can be compared
            live, said, last, band = [], [], None, k
        tiles = hard(img)
        if last and still_there(img, tiles, last):
            for w in live:
                w['to'] = f
            continue
        reads += 1
        was, said, found = said, [], []
        for b in find(img):
            box = [int(max(0, b[0])), int(min(W, b[2])), int(max(0, b[1])), int(min(img.shape[0], b[3]))]
            if box[1] - box[0] <= 5 or box[3] - box[2] < SMALL:
                continue
            old = next((w for w in was if _near(w[2], box) and _same_pixels(img, w[2], w[3])), None)    # its words were read, and from these very pixels
            text, sure = old[:2] if old else say(img, b)
            said.append(old or (text, sure, box, img[box[2]:box[3], box[0]:box[1]].copy()))
            if sure >= SURE and _key(text):
                found.append((text.strip(), box))
        now = []
        for text, box in found:
            same = next((w for w in live if w not in now and _alike(w['text'], text) and _near(w['box'], box)), None)
            if same:
                same['to'] = f
            else:
                same = {'from': f, 'to': f, 'text': text, 'box': box, 'y0': y0, 'edge': edges(img, box)}
                out.append(same)
            now.append(same)
        live, last = now, (img.copy(), tiles, found)
    x, y = lambda v: round(v * 1000 / W), lambda v: round(v * 1000 / H)
    told = []
    small = sorted(out, key=lambda w: w['box'][3] - w['box'][2])[:max(0, len(out) - MOST)]      # too many: the smallest print goes first
    for w in (w for w in out if not any(w is s for s in small)):
        b, e = w['box'], w['edge']
        told.append([round(max(0, w['from'] / FPS - half), 2), round(w['to'] / FPS + half, 2), x(b[0]), x(b[1]), y(b[2] + w['y0']), y(b[3] + w['y0']),
                     *(None if v is None else s(v) for v, s in zip(e, (x, x, y, y))), w['text'][:60]])
    return {'ok': True, 'n': n, 'rate': FPS / STEP, 'read': reads, **({'cut': len(out)} if len(out) > MOST else {}), 'lines': told}


def reader():
    """-> find, say"""
    import cv2
    from rapidocr import RapidOCR
    engine = RapidOCR(params={'Global.log_level': 'error', 'Global.use_cls': False, 'Det.limit_side_len': 544, 'Det.limit_type': 'max'})   # the band as it is, never blown up

    def find(img):
        r = engine(cv2.copyMakeBorder(img, PAD, PAD, 0, 0, cv2.BORDER_REPLICATE), use_det=True, use_rec=False)
        boxes = getattr(r, 'boxes', None)
        return [] if boxes is None else [[min(p[0] for p in b), min(p[1] for p in b) - PAD, max(p[0] for p in b), max(p[1] for p in b) - PAD] for b in boxes]

    def say(img, box):
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        r = engine(img[max(0, y0):y1, max(0, x0):x1], use_det=False, use_rec=True)
        return (r.txts[0], float(r.scores[0])) if getattr(r, 'txts', None) else ('', 0.0)
    return find, say


# ── the worker's side ────────────────────────────────────────────────────────────────�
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
    subprocess.run([sys.executable, os.path.abspath(__file__), path, json.dumps(p['bands']), base + '.read.json'], check=True, timeout=SECONDS, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(base + '.read.json') as f:
        return _answer(json.load(f), base)


def _answer(s, base):
    with open(base + '.json', 'w') as f:
        json.dump(s, f, ensure_ascii=False)
    return {'lines': s, 'mime': 'application/json', 'format': 'json', 'bytes': os.path.getsize(base + '.json'), 'path': base + '.json'}


def render_safe(body, files, base):
    """render() for a batch: an error here is this item's own answer, never the end of the batch. -> the numbers the job reports + `path`"""
    try:
        return render(body, files, base)
    except (Refused, RuntimeError, ValueError, ArithmeticError, LookupError, MemoryError, OSError, subprocess.SubprocessError) as e:
        return _answer({'ok': False, 'why': 'it failed: ' + type(e).__name__}, base)


if __name__ == '__main__':
    a = sys.argv[1:]
    got = lines(a[0], json.loads(a[1]), *reader())
    with open(a[2], 'w') as f:
        json.dump(got, f)
