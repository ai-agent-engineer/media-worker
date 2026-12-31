#!/usr/bin/env python3
"""Read every frame of a finished video for words of its source that should be gone, and say which and when. Nothing is written again.

Why (2026-12-23, the caller's localization recipe): the finished file is judged from some 25 stills, and a caption that shows through for
3-20 frames sits between them: «FOUND» under the new plate for 0.7 s, «WAIT,» for two frames before the clean copy starts.

    body = {"sweep": 1, "source": URL, "clean": URL, "result": URL}
source = the video as it was, clean = its copy without the texts, result = the finished file: the same cut, frame for frame.
The answer's `sweep`: {ok: true, n: frames compared, moments: how many places were flagged, read: how many of them were read,
words: [{from, to: seconds, box: [x0, x1, y0, y1] in thousandths of the frame, text, seen: how much of its letters shows, px}]}.
With words found the item's file is a picture of them (source | clean copy | result, one row a word), else the answer itself as JSON;
{ok: false, why} (JSON too) when it could not be read.
Optional "erased": URL = the eraser's own output, the whole frame without the texts (the clean copy is often a mix of it and the source).
Then a word also carries block: [x0, x1, y0, y1], thousandths: how far source and eraser differ around it, its old plate and shadow
included, so a caller can lay the eraser's frames over just that. No block when the eraser has the word too or its file is gone.

Two steps, on frames of 540 x 960:
1. Edges that are strong in the source and gone from the clean copy are where something was erased. They are looked for in the result: the
   same edge there, in the same direction and about as strong, is seen. A tile with enough of them is flagged. That is cheap and runs on
   every frame, but the eraser redraws the picture around the letters too, so 9 of 10 flagged places are picture, not text.
2. The flagged place is read (rapidocr, no network) in the source and in the clean copy. A word that only the source has, with at least SEEN
   of its own letter edges in the result, is a leftover.
What the words mean (an app screen that stays in its language, a brand name set again in the same place) is the caller's to judge.

This file runs twice: the worker imports it (numpy only, plan and render), and render() starts it as a program of its own, with the
reader's packages (READER, installed on first use into the job's folder) and without the job's secrets in its environment."""
import importlib.util, json, os, re, subprocess, sys

from stills import ENV, Refused, probe, sniff

READER = ['rapidocr==3.10.1', 'onnxruntime==1.32.0', 'opencv-python-headless==5.0.0.93', 'numpy==2.5.3', 'pillow==13.0.0']
W, H, FPS = 540, 960, 30
TX, TY = 54, 24                 # a tile
EDGE, GONE = 160, (2, 5)        # an edge of the source; under this share of it (2/5) in the clean copy = erased
MANY, SHARE = 60, 0.55          # a tile is flagged with this many erased edges, this share of them seen in the result
LIKE = (0.6, 1.6)               # seen: the result's edge along the source's own, times as strong
NEAR, PIECE = 3, 45             # frames: flagged frames this close are one moment; a longer moment is read once in every PIECE
READS = 16                      # moments read at most, the most visible first
APART, REACH = 28, 0.8          # a block: grey levels between source and eraser; it reaches this many heights of the word up and down
SEEN, SURE = 0.3, 0.5           # a word counts with this share of its edges seen; the reader's own confidence
SECONDS = 150                   # the program's own limit: the other answers of the batch wait for it


def is_sweep(body):
    return isinstance(body, dict) and 'sweep' in body


def plan(body):
    """Check a sweep body; raises Refused."""
    if body.get('sweep') != 1 or isinstance(body.get('sweep'), bool) or set(body) - {'erased'} != {'sweep', 'source', 'clean', 'result'}:
        raise Refused('sweep v1 with source, clean and result (and erased) expected')
    keys = [k for k in ('source', 'clean', 'result', 'erased') if k in body]
    for k in keys:
        if not isinstance(body[k], str) or not re.fullmatch(r'https://[^\s"\'<>]{4,2000}', body[k]):
            raise Refused(f'{k} must be an https URL')
    return {k: body[k] for k in keys}


def sources(body):
    return [body[k] for k in ('source', 'clean', 'result')]


def spare(body):
    """Links the answer is only better with: a file that is gone is no reason to stop."""
    return [body['erased']] if 'erased' in body else []


# ── the program: cv2 and the reader are imported here only ────────────────────────────────────────────────────────────────────────
def _frames(path, first=0):
    import numpy as np
    seek = ['-ss', f'{(first - 0.5) / FPS:.4f}'] if first > 0 else []
    p = subprocess.Popen(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-f', sniff(path) or 'mov', *seek, '-i', path, '-map', '0:v:0',
                          '-vf', f'fps={FPS},scale={W}:{H}:flags=area,format=gray', '-f', 'rawvideo', '-'],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV, bufsize=W * H * 4)
    try:
        for b in iter(lambda: p.stdout.read(W * H), b''):
            if len(b) < W * H:
                break
            yield np.frombuffer(b, np.uint8).reshape(H, W)
    finally:
        p.kill()
        p.stdout.close()
        p.wait()


def _grad(a):
    import cv2
    return cv2.Sobel(a, cv2.CV_16S, 1, 0, ksize=3), cv2.Sobel(a, cv2.CV_16S, 0, 1, ksize=3)


def edges(s, c, r):
    """(erased, seen) masks of one frame: the source's edges gone from the clean copy, and those of them the result still has.
    16-bit sums (an edge is at most 2 x 1020), and the result is looked at only where something is gone: a third of the time it took
    on whole 32-bit frames (2026-12-25: a video of 132 s did not end within SECONDS)."""
    import cv2, numpy as np
    (sx, sy), (cx, cy) = _grad(s), _grad(c)
    a = cv2.add(cv2.absdiff(sx, 0), cv2.absdiff(sy, 0))
    left = cv2.add(cv2.absdiff(cx, 0), cv2.absdiff(cy, 0))
    gone = (a > EDGE) & (left * GONE[1] < a * GONE[0])
    seen = np.zeros_like(gone)
    if np.count_nonzero(gone) < MANY:
        return gone, seen
    at = np.flatnonzero(gone)
    rx, ry = _grad(r)
    ax, ay, bx, by = (m.ravel()[at].astype(np.int32) for m in (sx, sy, rx, ry))
    along, own = ax * bx + ay * by, ax * ax + ay * ay
    seen.ravel()[at] = (along > own * LIKE[0]) & (along < own * LIKE[1])
    return gone, seen


def flag(gone, seen):
    """The flagged tiles of a frame -> [x0, x1, y0, y1] in pixels and how many seen edges they hold, or None."""
    import numpy as np
    rows = H // TY
    t = lambda m: m[:rows * TY].reshape(rows, TY, W // TX, TX).sum((1, 3))
    g, v = t(gone), t(seen)
    hit = (g >= MANY) & (v >= g * SHARE)
    if not hit.any():
        return None
    ys, xs = np.nonzero(hit)
    return [int(xs.min()) * TX, (int(xs.max()) + 1) * TX, int(ys.min()) * TY, (int(ys.max()) + 1) * TY], int(v[hit].sum()), int(hit.sum())


def scan(source, clean, result):
    """Step 1. -> (frames compared, moments): a moment = {a, b: first and last frame, px, at, box, crops: (source, clean, result)}."""
    n, moments = 0, []
    for q in zip(_frames(source), _frames(clean), _frames(result)):
        f = flag(*edges(*q))
        if f:
            box, px, tiles = f
            y0, y1 = max(0, box[2] - TY), min(H, box[3] + TY)      # a row of tiles more on both sides: letters reach out of their tile
            m = moments[-1] if moments else None
            if not m or n - m['b'] > NEAR or n - m['a'] >= PIECE:
                m = {'a': n, 'b': n, 'px': 0, 'tiles': 0}
                moments.append(m)
            m['b'], m['tiles'] = n, max(m['tiles'], tiles)
            if px > m['px']:
                m.update(px=px, at=n, y0=y0, crops=tuple(x[y0:y1].copy() for x in q))
        n += 1
    return n, [m for m in moments if m['px'] >= 100 or m['tiles'] >= 2]


def _key(t):
    return re.sub(r'[^A-Z0-9$€£]', '', t.upper())


def words(m, read):
    """Step 2 on one moment. read(picture) -> [(text, confidence, [x0, y0, x1, y1])]"""
    s, c, r = m['crops']
    gone, seen = edges(s, c, r)
    here = [w for w in read(s) if w[1] >= SURE and len(re.sub(r'[^A-Z]', '', _key(w[0]))) >= 3]
    kept, out = read(c) if here else [], []
    for text, _, (x0, y0, x1, y1) in here:
        if any(_alike(text, t) and abs(b[1] - y0) < 15 for t, _, b in kept):
            continue                # the clean copy has it too: nobody meant to erase it
        x0, y0, x1, y1 = (int(max(0, v)) for v in (x0, y0, x1, y1))
        g, v = int(gone[y0:y1, x0:x1].sum()), int(seen[y0:y1, x0:x1].sum())
        if g >= MANY and v >= MANY and v >= g * SEEN:
            out.append({'from': round(m['a'] / FPS, 3), 'to': round((m['b'] + 1) / FPS, 3),
                        'box': [round(x0 * 1000 / W), round(x1 * 1000 / W), round((m['y0'] + y0) * 1000 / H), round((m['y0'] + y1) * 1000 / H)],
                        'text': text[:120], 'seen': round(v / g, 2), 'px': v})
    return out


def _alike(a, b):
    import difflib
    return difflib.SequenceMatcher(None, _key(a), _key(b)).ratio() > 0.7


def blocks(m, found, source, erased, read):
    """Give the words of one moment their block. Both files are read again there, a frame more on both sides."""
    import cv2, itertools, numpy as np
    a, n = max(0, m['a'] - 1), m['b'] - max(0, m['a'] - 1) + 2
    pairs = list(itertools.islice(zip(_frames(source, a), _frames(erased, a)), n))
    if not pairs:
        return
    there = read(pairs[min(m['at'] - a, len(pairs) - 1)][1][m['y0']:m['y0'] + m['crops'][0].shape[0]])
    for w in found:
        x0, x1, y0, y1 = (round(v * s / 1000) for v, s in zip(w['box'], (W, W, H, H)))
        if any(_alike(w['text'], t) for t, *_ in there):
            continue                # the eraser left it: its frames are no cover
        up = round((y1 - y0) * REACH)
        t, b = max(0, y0 - up), min(H, y1 + up)
        hit = np.zeros((b - t, W), bool)
        for s, e in pairs:
            d = cv2.morphologyEx((cv2.absdiff(s[t:b], e[t:b]) > APART).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 15), np.uint8))
            _, lab = cv2.connectedComponents(d)
            ids, much = np.unique(lab[y0 - t:y1 - t, x0:x1], return_counts=True)
            hit |= np.isin(lab, [i for i, c in zip(ids, much) if i and c > 20])
        ys, xs = np.nonzero(hit)
        if len(xs):
            w['block'] = [round(max(0, xs.min() - 6) * 1000 / W), round(min(W, xs.max() + 7) * 1000 / W),
                          round(max(0, ys.min() + t - 4) * 1000 / H), round(min(H, ys.max() + t + 5) * 1000 / H)]


def reader():
    from rapidocr import RapidOCR
    engine = RapidOCR(params={'Global.log_level': 'error'})

    def read(img):
        import cv2
        r = engine(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        if r.txts is None:
            return []
        return [(t, float(s), [min(p[0] for p in b), min(p[1] for p in b), max(p[0] for p in b), max(p[1] for p in b)]) for t, s, b in zip(r.txts, r.scores, r.boxes)]
    return read


def sweep(source, clean, result, read, sheet=None, erased=None):
    """The whole check. `sheet` = where to put the picture of what was found, `erased` = the eraser's own output for the blocks."""
    n, moments = scan(source, clean, result)
    todo = sorted(sorted(moments, key=lambda m: -m['px'])[:READS], key=lambda m: m['a'])
    found, rows = [], []
    for m in todo:
        w = words(m, read)
        if w:
            if erased:
                blocks(m, w, source, erased, read)
            found += w
            rows.append(m['crops'])
    if rows and sheet:
        import cv2, numpy as np
        pics = [np.hstack([cv2.copyMakeBorder(x, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=128) for x in c]) for c in rows]
        cv2.imwrite(sheet, np.vstack(pics), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return {'ok': True, 'n': n, 'moments': len(moments), 'read': len(todo), 'words': found}


# ── the worker's side ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _packages(folder, need='rapidocr', what=READER, name='reader'):
    """The reader's packages (or others, known by the module `need`) in the job's folder, installed once; the farm's machine has them (farm/Dockerfile). -> PYTHONPATH"""
    if importlib.util.find_spec(need):
        return ''
    lib = os.path.join(folder, name)
    if not os.path.isdir(lib):
        env = {**ENV, 'HOME': os.environ.get('HOME', '/tmp'), **{k: v for k, v in os.environ.items() if k in ('PIP_CACHE_DIR', 'PIP_INDEX_URL', 'HTTPS_PROXY', 'SSL_CERT_FILE', 'PIP_CERT')}}
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '--only-binary', ':all:', '--target', lib + '.part', *what],
                       check=True, timeout=90, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.rename(lib + '.part', lib)
    return lib


def _answer(s, base):
    with open(base + '.json', 'w') as f:
        json.dump(s, f)
    return {'sweep': s, 'mime': 'application/json', 'format': 'json', 'bytes': os.path.getsize(base + '.json'), 'path': base + '.json'}


def render(body, files, base):
    p = plan(body)
    paths = [files.get(p[k]) for k in ('source', 'clean', 'result')]
    if not all(x and os.path.isfile(x) for x in paths):
        raise RuntimeError('a source was not downloaded')
    durs = []
    for x in paths:
        fmt = sniff(x)
        if not fmt:
            raise Refused('a source is not an MP4 / MOV video')
        durs.append(probe(x, fmt)['dur'])
    if durs[2] - min(durs[:2]) > 60:
        raise Refused('the result is far longer than its source')
    env = {**ENV, 'PYTHONPATH': _packages(os.path.dirname(os.path.abspath(base)))}
    more = files.get(p.get('erased')) if p.get('erased') else None
    more = [more] if more and os.path.isfile(more) and sniff(more) else []
    subprocess.run([sys.executable, os.path.abspath(__file__), *paths, base, *more], check=True, timeout=SECONDS, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(base + '.found.json') as f:
        s = json.load(f)
    pic = base + '.jpg'
    if not s['words'] or not os.path.isfile(pic):
        return _answer(s, base)
    return {'sweep': s, 'mime': 'image/jpeg', 'format': 'jpg', 'bytes': os.path.getsize(pic), 'path': pic}


def render_safe(body, files, base):
    """render() for a batch: an error here is this item's own answer, never the end of the batch. -> the numbers the job reports + `path`"""
    try:
        return render(body, files, base)
    except (Refused, RuntimeError, ValueError, ArithmeticError, LookupError, MemoryError, OSError, subprocess.SubprocessError) as e:
        return _answer({'ok': False, 'why': 'it failed: ' + type(e).__name__}, base)


if __name__ == '__main__':
    a = sys.argv[1:]
    out = sweep(*a[:3], reader(), a[3] + '.jpg', *a[4:5])
    with open(a[3] + '.found.json', 'w') as f:
        json.dump(out, f)
