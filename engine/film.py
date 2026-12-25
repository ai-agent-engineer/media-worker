#!/usr/bin/env python3
"""Draw a finished video from a render body: clips, pictures, shapes, masks, words and fades, the way Creatomate draws them from the same body.

Why (2026-12-25): Creatomate draws one file at a time for the whole account, about 3 minutes each, so a finished video waits behind everybody's. Here it is a job like
any other: 47 s of 1080 x 1920 take about 45 s on 4 cores, and two videos are two machines.

    body = {"film": 1, "output_format": "mp4", "width": 1080, "height": 1920, "frame_rate": 30, "duration": D, "elements": [...]}
            (optional "against": URL = a finished file of the same body, to compare with frame by frame)
It is the body the caller sends to Creatomate, so Creatomate stays the way back for it: whatever is not known here (a property, a kind of element, an animation, a
mark in a text, a font, a letter the font lacks) is refused before anything is downloaded. Only a machine with the drawing packages and the fonts takes the job
(farm/Dockerfile); anywhere else it is refused as well.

What the words of a body mean, read off 152 finished videos Creatomate had made (27 localizations and 38 adaptations of an ad compared on every frame, 102,202 in all,
mean SSIM 0.980-0.992 a video; the rest on every fifth):
time     Frame k is the picture at T = k / rate, rounded to a millisecond. An element is on it while 0 <= T - time < duration. The film has duration x rate frames, a
         half goes up. An element with visible: false is not there.
video    shows its source from trim_start on, laid out at the film's own rate, also at another speed: wanted(). It fills the frame (fit cover), a box on even pixels (fit
         fill), or any other box (fit cover, Placed). blur is the sigma of a Gaussian; near the frame's edges a blurred clip turns see-through. color_overlay lies over it.
group    A composition may have a place, a size and a scale of its own. Shares (%) are of the group then, a vmin stays one of the film.
mask     mask_mode alpha on the highest track of a composition: what lies below it there is put together first, then shows where the mask is opaque.
fade     The opacity goes slowly, fast, slowly: 2 p^2, then 1 - 2 (1 - p)^2; quadratic-out goes fast, then slowly. A composition fades as one picture. A colour with keys
         goes from one to the next slowly, fast, slowly too.
text     Outlines without hinting. Kerning is on, also against a space; the line is centred by its width without that last one. No ligatures. A text whose lines at
         font_size_maximum fit its box stands so, a word may go over the edge by NEARLY of the width; else its lines are broken anew a little smaller and grow until
         they fill the box, see layout(). A transcript is shown page by page, see pages(). A block is as high as its lines, the first and last letters included; its
         plate (background_*) goes round that, see plate(), and with its padding it lies inside the box too: the letters of a line on the left begin one padding
         further in. Outlined words are drawn letter by letter (shadow, outline, letter), the outline with round corners.
shadow   A Gaussian of SHADOW of its blur. A text or a shape that casts one is a picture of its own, laid between the pixels of the film: apart(). Of a text on a plate the
         plate casts it, the letters none.
blur     blur_radius with blur_mode box is the old blur of a canvas: Haze; on the canvas of its group: haze_of(), onto().
colours  Everything is mixed in YUV 4:2:0 by the matrix of BT.601, so a pixel no layer touches is the source's own. A source that says bt709 is brought to bt601, one
         that says nothing is taken as it is, and the file says nothing, like Creatomate's.
sound    The body's audio elements and the clips that are heard, mixed by audiomix.py.
Three faults of Creatomate's are not copied: a mask that has no shape at the moment shows everything (a whole screen came out blurred for 4 s; here it hides everything);
the last 4 rows of the frame turn see-through under a plate blurred the old way; a clip shown from the start of an HE-AAC file, as Meta's are, is heard 105-115 ms before its
picture (the encoder's run-in of 5,058 samples is taken off twice; 37 of 37), with silence before the next clip.

The answer's `film`: {ok: true, frames, worst, parts, secs, like?} beside width, height, seconds, bytes. The file was read back: as many frames as asked, each the one
that was drawn (`worst` = the largest mean difference, 0-255, of a frame seen small), its times on the grid, the sound as long as the picture. like: how close it is to
the file of `against`: {ok, frames, mean, low, worst: [[frame, ssim], ...]}, low = how many frames are below LOW. {ok: false, why} when a source cannot be read or the
file is not what was drawn. The item's file is then that JSON."""
import bisect, concurrent.futures, functools, glob, json, math, os, re, subprocess, sys, tempfile, time

import numpy as np

import audiomix
from cut import QUIET, SMALL, WORST, decode, https, open_video, times, whole
from stills import ENV, Refused

try:                                # the runner of media.yml has numpy alone, and worker/media_job.py imports every engine there
    import cv2
    import skia
    import uharfbuzz as hb
except ImportError:
    cv2 = skia = hb = None

FONTS = os.environ.get('FILM_FONTS', '/opt/fonts/node_modules/@expo-google-fonts')      # complete files of the versions Creatomate draws with (farm/Dockerfile)
MAX_SECONDS, MAX_ELEMENTS, MAX_DEPTH = 300, 4000, 4     # a job has 12 minutes, a second of video takes up to one
CRF, PRESET, TOP = 18, 'veryfast', 12_000_000
LOW = 0.97
SILENT = 0.001                      # a clip that never gets louder than this makes no sound
AHEAD = 90                          # frames a reader decodes to get to the one it is asked for; further on a new one is quicker
SHADOW = 0.55                       # sigma of a shadow / its blur
ROUNDS = 3                          # how many times over the old box blur goes
LATE = 2                            # a clip at more than 100 % speed shows its frames so many frames of the film late
SOFT = 8                            # a wide blur is computed at 1/8 size
UNKERNED = {'Plus Jakarta Sans': '\'"'}    # marks Creatomate sets without kerning in this font, though our file of it has pairs for them (L' and 'A: 1.9 px, every such line)
NEARLY = 0.005                      # a word still stands on its line if it goes over the edge by this share of the text's width: 0.4 % did, 1.05 % did not
ALIGNED = 0.2                       # ends of neighbouring lines nearer to each other than this share of the text's width share one edge of the plate

IDLE = {'id', 'dynamic', 'visible'}   # change nothing in the picture (what is switched off is gone before)
ANY = {'name', 'type', 'track', 'time', 'duration'}
BOX = {'x', 'y', 'width', 'height'}
PIN = {'x_anchor', 'y_anchor'}
HAZE = {'blur_radius', 'blur_mode'}
CAST = {'shadow_color', 'shadow_blur', 'shadow_x', 'shadow_y'}
KEYS = {
    'video': ANY | BOX | PIN | HAZE | {'source', 'fit', 'trim_start', 'trim_duration', 'speed', 'blur', 'color_overlay', 'animations',
                                       'volume', 'audio_fade_in', 'audio_fade_out'},
    'composition': ANY | BOX | PIN | HAZE | {'elements', 'mask_mode', 'animations', 'x_scale', 'y_scale'},
    'shape': ANY | BOX | PIN | HAZE | CAST | {'path', 'fill_color', 'fill_mode', 'fill_x0', 'fill_y0', 'fill_x1', 'fill_y1', 'blur', 'mask_mode', 'border_radius'},
    'image': ANY | BOX | PIN | {'source', 'fit'},
    'text': ANY | BOX | PIN | CAST | {'text', 'x_alignment', 'y_alignment', 'font_family', 'font_weight', 'font_style', 'font_size',
                                'font_size_minimum', 'font_size_maximum', 'line_height', 'fill_color', 'text_transform', 'background_color', 'background_x_padding',
                                'background_y_padding', 'background_border_radius', 'stroke_color', 'stroke_width', 'animations',
                                'transcript_source', 'transcript_effect', 'transcript_color', 'transcript_maximum_length'},
}


FITS = {'video': ('cover', 'fill'), 'image': ('contain',)}
EASE = {None: lambda p: 2 * p * p if p < .5 else 1 - 2 * (1 - p) ** 2, 'quadratic-out': lambda p: 1 - (1 - p) ** 2}      # how a fade goes


def is_film(body):
    return isinstance(body, dict) and 'film' in body


# ── the words of a body ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def name(e):
    return str(e.get('name') or e.get('type'))[:40]


def number(x, what, lo=0.0, hi=7200.0):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not lo <= x <= hi:
        raise Refused(f'{what}: {x!r}')
    return float(x)


HERE = (0.0, 0.0, 1.0, 1.0)


class Frame:
    """The frame of the film, and what a length of the body is on it. Or of a group with a place of its own: w, h = its size, at = (where its corner is on the film, how
    many times larger it is shown there), W, H = the film's size. A vmin is of the film in a group too (read off the corners of the logo's plate, four adaptations)."""
    def __init__(self, w, h, fps=30, at=HERE, film=None, unit=None):
        self.w, self.h, self.fps, self.at, (self.W, self.H) = w, h, fps, at, film or (w, h)
        self.unit = unit or {None: 1, 'px': 1, 'vmin': min(w, h) / 100, 'vmax': max(w, h) / 100, 'vw': w / 100, 'vh': h / 100}

    def px(self, v, full, default=0.0):
        """In pixels; «N%» is a share of `full`."""
        if v is None:
            return default
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            return float(v)
        m = re.fullmatch(r'\s*(-?\d+(?:\.\d+)?)\s*(%|vmin|vmax|vw|vh|px)?\s*', v) if isinstance(v, str) else None
        if not m:
            raise Refused(f'a length {v!r}')
        return float(m[1]) * (full / 100 if m[2] == '%' else self.unit[m[2]])

    def box(self, e):
        """Where an element stands: (left, top, width, height)."""
        w, h = self.px(e.get('width', '100%'), self.w), self.px(e.get('height', '100%'), self.h)
        ax, ay = self.px(e.get('x_anchor', '50%'), 1), self.px(e.get('y_anchor', '50%'), 1)
        return self.px(e.get('x', '50%'), self.w) - w * ax, self.px(e.get('y', '50%'), self.h) - h * ay, w, h

    def canvas(self):
        """The same frame by itself, in its own pixels."""
        return Frame(self.w, self.h, self.fps, HERE, (math.ceil(self.w - 1e-6), math.ceil(self.h - 1e-6)), self.unit)

    def group(self, e):
        """The frame its elements stand in. It is made larger from its anchor on."""
        if not (BOX | PIN | {'x_scale', 'y_scale'}) & set(e):
            return self
        x, y, w, h = self.box(e)
        kx, ky = self.px(e.get('x_scale', '100%'), 1), self.px(e.get('y_scale', '100%'), 1)
        if not (w > 0 and h > 0 and kx > 0 and ky > 0):
            raise Refused(f'{name(e)}: a group without a size')
        x, y = x + w * (1 - kx) * self.px(e.get('x_anchor', '50%'), 1), y + h * (1 - ky) * self.px(e.get('y_anchor', '50%'), 1)
        ox, oy, sx, sy = self.at
        return Frame(w, h, self.fps, (ox + sx * x, oy + sy * y, sx * kx, sy * ky), (self.W, self.H), self.unit)


def colour(s):
    """A colour of the body as (r, g, b, a), 0-255."""
    t = s.strip() if isinstance(s, str) else ''
    if re.fullmatch(r'#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})', t):
        t = ''.join(c * 2 for c in t[1:]) if len(t) == 4 else t[1:]
        return (*(int(t[i:i + 2], 16) for i in (0, 2, 4)), int(t[6:8], 16) if len(t) == 8 else 255)
    m = re.fullmatch(r'rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*(?:,\s*([\d.]+)\s*)?\)', t)
    if not m:
        raise Refused(f'a colour {s!r}')
    return (*(min(255, int(float(m[i]))) for i in (1, 2, 3)), min(255, round(float(m[4] or 1) * 255)))


def paint_of(s, alpha=None):
    c = colour(s)
    return skia.Color(*c[:3], c[3] if alpha is None else alpha)


def yuv(s):
    """A colour as (Y, U, V, alpha 0-1): BT.601, video range."""
    r, g, b, a = colour(s)
    return 0.256788 * r + 0.504129 * g + 0.097906 * b + 16, -0.148223 * r - 0.290993 * g + 0.439216 * b + 128, 0.439216 * r - 0.367788 * g - 0.071427 * b + 128, a / 255


def plain(els):
    """The elements in the words check() knows: what is switched off is gone, so are words that change nothing, and a clip without a duration lasts as long as its trimmed
    part."""
    if not isinstance(els, list):
        return els
    out = []
    for e in els:
        if isinstance(e, dict):
            if e.get('visible') is False:
                continue
            if e.get('visible') not in (None, True):
                raise Refused(f'{name(e)}: visible {str(e["visible"])[:40]}')
            e = {k: plain(v) if k == 'elements' else v for k, v in e.items() if k not in IDLE and not (k == 'duration' and v is None)}
            if e.get('type') == 'video' and 'duration' not in e and e.get('trim_duration') is not None:
                e['duration'] = number(e['trim_duration'], name(e) + ' trim_duration', 0.001) / max(0.01, Frame(1, 1).px(e.get('speed', '100%'), 1))
        out.append(e)
    return out


def check(els, total, where='', depth=0):
    """The elements of one group: only what is known here, each with its place in time. `total` = how long the group lasts."""
    if not isinstance(els, list) or depth > MAX_DEPTH:
        raise Refused(f'{where}elements: a list expected' if depth <= MAX_DEPTH else f'{where}groups in groups in groups')
    last = {}
    for e in els:
        if not isinstance(e, dict) or e.get('type') not in KEYS:
            raise Refused(f'{where}an element of type {e.get("type") if isinstance(e, dict) else e!r}'[:80])
        at = where + name(e)
        if set(e) - KEYS[e['type']]:
            raise Refused(f'{at}: {", ".join(sorted(set(e) - KEYS[e["type"]]))}')
        track = whole(e.get('track'), 1, 9999, at + ' track')
        if 'time' not in e and track in last:
            raise Refused(f'{at}: no time')                 # Creatomate would put it after the element before it on its track
        last[track] = True
        t = number(e.get('time', 0), at + ' time')
        if e.get('duration') is None and e['type'] == 'video':
            raise Refused(f'{at}: no duration')             # as long as its source, which nobody has seen yet
        number(e.get('duration', max(0.0, total - t)), at + ' duration')
        if e.get('mask_mode') not in (None, 'alpha'):
            raise Refused(f'{at}: mask_mode {e["mask_mode"]!r}')
        for a in e.get('animations') or []:
            start, end = a.get('time') == 0 and not a.get('reversed'), a.get('time') == 'end' and a.get('reversed') is True
            if a.get('type') != 'fade' or not (start or end) or set(a) - {'type', 'time', 'duration', 'reversed', 'easing'} or a.get('easing') not in EASE:
                raise Refused(f'{at}: an animation {str(a)[:80]}')
            number(a.get('duration'), at + ' fade', 0.001, 60)
        if e.get('blur_mode') not in (None, 'box'):
            raise Refused(f'{at}: blur_mode {e["blur_mode"]!r}')
        if e['type'] in ('video', 'image'):
            https(e.get('source'))
            if e.get('fit', 'cover') not in FITS[e['type']]:
                raise Refused(f'{at}: fit {e["fit"]!r}')
        elif e['type'] == 'composition':
            check(e.get('elements'), e.get('duration', total - t), at + ' > ', depth + 1)
        elif e.get('background_color') and e.get('shadow_color') and colour(e['background_color'])[3] < 255:
            raise Refused(f'{at}: a shadow under a see-through plate')      # seen under a full one only


# ── words ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
class Face:
    """One font file. HarfBuzz places its letters, Skia gives their outlines, both for a size of 1."""
    def __init__(self, path, alone=''):
        self.hb, self.alone = hb.Font(hb.Face(hb.Blob.from_file_path(path))), alone
        self.em = self.hb.face.upem
        self.font = skia.Font(skia.Typeface.MakeFromFile(path), 1000)
        self.font.setSubpixel(True); self.font.setHinting(skia.FontHinting.kNone)
        m = self.font.getMetrics()
        self.asc, self.desc = -m.fAscent / 1000, m.fDescent / 1000
        self.known, self.outlines = {}, {}

    def shape(self, txt):
        """([(glyph, x, y)], width, what letters before a space gave away to it): letters are placed with that kerning, the line is measured without it (read off
        three headlines: 0.2, 0.7 and 1.2 px)."""
        if txt not in self.known:
            b = hb.Buffer(); b.add_str(txt); b.guess_segment_properties()
            hb.shape(self.hb, b, {'liga': False, 'kern': [(i, i + 1, False) for i, c in enumerate(txt) if c in self.alone] or True})
            if any(g.codepoint == 0 for g in b.glyph_infos):
                raise Refused(f'a letter the font lacks: {txt[:40]!r}')
            out, x, free = [], 0, 0
            for i, (g, q) in enumerate(zip(b.glyph_infos, b.glyph_positions)):
                out.append((g.codepoint, (x + q.x_offset) / self.em, -q.y_offset / self.em)); x += q.x_advance
                if i + 1 < len(b.glyph_infos) and txt[b.glyph_infos[i + 1].cluster] == ' ' and txt[g.cluster] != ' ':
                    free += self.hb.get_glyph_h_advance(g.codepoint) - q.x_advance
            self.known[txt] = out, x / self.em, free / self.em
        return self.known[txt]

    def outline(self, glyph):
        if glyph not in self.outlines:
            self.outlines[glyph] = self.font.getPath(glyph)
        return self.outlines[glyph]


@functools.lru_cache(None)
def face(root, family, weight, italic):
    if not (isinstance(family, str) and re.fullmatch(r'[A-Za-z0-9 ]{1,40}', family) and re.fullmatch(r'[1-9]00', weight)):
        raise Refused(f'a font {family!r} {weight!r}')
    got = [p for p in glob.glob(os.path.join(root, family.lower().replace(' ', '-'), f'{family.replace(" ", "")}_{weight}*.ttf')) if p.endswith('_Italic.ttf') == italic]
    if len(got) != 1:
        raise Refused(f'the font {family} {weight}{" italic" if italic else ""} is not here')
    return Face(got[0], UNKERNED.get(family, ''))


def face_of(e, italic=None):
    return face(FONTS, e.get('font_family'), str(e.get('font_weight') or '400'), e.get('font_style') == 'italic' if italic is None else italic)


def runs(txt, e):
    """The marks in a text, [color #B00][style italic]word[/style][/color] -> [(letters, face, colour)]."""
    out, col, it = [], [], []
    for p in re.split(r'(\[/?\w+[^\]]*\])', txt):
        m = re.fullmatch(r'\[(/?)(\w+)\s*([^\]]*)\]', p)
        if not m:
            if p:
                out.append((p.upper() if e.get('text_transform') == 'uppercase' else p, face_of(e, it[-1] if it else None), col[-1] if col else e.get('fill_color', '#000')))
        elif m[2] == 'color' and (col if m[1] else m[3]):
            col.pop() if m[1] else col.append(m[3])
        elif m[2] == 'style' and (it if m[1] else m[3] in ('italic', 'normal')):
            it.pop() if m[1] else it.append(m[3] == 'italic')
        else:
            raise Refused(f'a mark {p[:40]!r} in a text')
    return out


def words_of(rs):
    """The paragraphs of a text, each a list of words, each word a list of (letters, face, colour). A word after a space begins with that space: it is as wide as in
    the face it was written in."""
    paras = [[[]]]
    for txt, fc, col in rs:
        for bit in re.split(r'(\n| )', txt):
            if bit == '\n':
                paras.append([[]])
            elif bit == ' ':
                paras[-1].append([(' ', fc, col)])
            elif bit:
                paras[-1][-1].append((bit, fc, col))
    return paras


def pieces(words):
    """Words -> the pieces of one line, neighbours of one face and colour as one. The space before the first word is dropped."""
    out = []
    for i, w in enumerate(words):
        for n, (t, fc, col) in enumerate(w):
            if i == 0 and n == 0 and t == ' ':
                continue
            if out and out[-1][1] is fc and out[-1][2] == col:
                out[-1][0] += t
            else:
                out.append([t, fc, col])
    return out


def width(words):
    return sum(sum(fc.shape(t)[1:]) for t, fc, _ in pieces(words))


def wrap(words, w):
    lines, cur = [], []
    for x in words:
        if cur and width(cur + [x]) > w:
            lines.append(cur); cur = [x]
        else:
            cur = cur + [x]
    return lines + [cur]


def padding(e, B, size):
    """How far a text's plate goes beyond its letters, sideways and up and down: it lies inside the text's box."""
    return tuple(B.px(e.get(f'background_{k}_padding'), size) if e.get('background_color') else 0.0 for k in 'xy')


def layout(paras, e, B):
    """The size and the lines of a text -> (size, lines, the height of a line, the box). The lines are broken at the largest size, where a word may go NEARLY over the
    edge: as high as the box or less, they stay so. Otherwise they are broken at 0.9 of the largest size that fits: a line less is taken unless the letters lose a
    tenth by it. The letters are then as large as these lines, with their plate, find room for."""
    w, h, vmin = B.px(e.get('width'), B.w, B.w), B.px(e.get('height'), B.h, B.h), B.unit['vmin']
    lo, hi = B.px(e.get('font_size_minimum'), vmin, vmin), B.px(e.get('font_size_maximum'), vmin, 100 * vmin)
    if e.get('font_size') is not None:
        lo = hi = B.px(e['font_size'], vmin)
    if not 1 <= lo <= hi <= 4000:
        raise Refused(f'{name(e)}: a letter size of {lo:.1f} to {hi:.1f} px')
    high, fc = B.px(e.get('line_height', '115%'), 1), face_of(e)
    (x0, y0), (x1, y1) = padding(e, B, 0), padding(e, B, 1)

    def broken(size, over=0.0):
        return [x for p in paras for x in wrap(p, (w * (1 + over) - 2 * padding(e, B, size)[0] + 0.01) / size)]

    def room(lines):
        """The largest size at which these lines are not too high, and not too wide."""
        tall = (len(lines) - 1) * high + max(high, fc.asc + fc.desc)
        return (h - 2 * y0 + 0.01) / (tall + 2 * (y1 - y0)), (w - 2 * x0 + 0.01) / max(1e-6, max(map(width, lines)) + 2 * (x1 - x0))
    lines = broken(hi, NEARLY)
    if room(lines)[0] < hi:
        size, top = lo, hi
        for _ in range(22):
            m = (size + top) / 2
            size, top = (m, top) if min(room(broken(m))) >= m else (size, m)
        lines = broken(max(lo, 0.9 * size))
    size = max(lo, min(hi, *room(lines)))
    return size, lines, high * size, w, h


def letters(line, size, x, y):
    """[(the outline of a letter on the frame, its colour)] of a line that begins at x on the baseline y. Outlines: Skia's own text gets thicker when it is light on dark."""
    out = []
    for t, fc, col in pieces(line):
        gl, adv, _ = fc.shape(t)
        for g, gx, gy in gl:
            o = fc.outline(g)
            if o is not None and not o.isEmpty():
                p = skia.Path()
                p.addPath(o, skia.Matrix().setScale(size / 1000, size / 1000).postTranslate(x + gx * size, y + gy * size))
                out.append((p, col))
        x += adv * size
    return out


def soft(paint, sigma):
    if sigma > 0:
        paint.setImageFilter(skia.ImageFilters.Blur(sigma, sigma))
    return paint


def plate(rows, r, near):
    """The outline of the plate behind lines of text, `rows` = what each line covers. Edges of neighbours less than `near` apart stand in one line, the outer one;
    else the plate has a step there, where the wider line ends. Every corner is round, the inner ones too."""
    def edge(k, outer):
        run, out = [rows[0][k]], []
        for a, b in zip(rows, rows[1:] + [None]):
            if b is None or abs(b[k] - a[k]) >= near:
                out += [outer(run)] * len(run)
                run = []
            if b:
                run.append(b[k])
        return out
    left, right = edge(0, min), edge(2, max)

    def side(xs, wider):
        """From the top to the bottom, corner by corner."""
        pts = [(xs[0], rows[0][1])]
        for i in range(len(rows) - 1):
            if xs[i] != xs[i + 1]:
                y = rows[i][3] if wider(xs[i], xs[i + 1]) else rows[i + 1][1]
                pts += [(xs[i], y), (xs[i + 1], y)]
        return pts + [(xs[-1], rows[-1][3])]
    pts = side(right, lambda a, b: a > b) + side(left, lambda a, b: a < b)[::-1]
    path = skia.Path()
    path.moveTo((left[0] + right[0]) / 2, rows[0][1])
    for i, p in enumerate(pts):
        a, b = pts[i - 1], pts[(i + 1) % len(pts)]
        short = min(abs(p[0] - q[0]) + abs(p[1] - q[1]) for q in (a, b)) / 2
        path.arcTo(*p, *b, min(r, short))
    path.close()
    return path


def stand(e, B):
    """Where a text stands -> (size, [(line, left, right, baseline)], top of the block, the height of a line, ascent, descent, padding of the plate)."""
    size, lines, L, w, h = layout(words_of(runs(e['text'], e)), e, B)
    x, y = B.px(e.get('x', '50%'), B.w) - w * B.px(e.get('x_anchor', '50%'), 1), B.px(e.get('y', '50%'), B.h) - h * B.px(e.get('y_anchor', '50%'), 1)
    ax, ay, fc = B.px(e.get('x_alignment', '0%'), 1), B.px(e.get('y_alignment', '0%'), 1), face_of(e)
    asc, desc, (px, py) = fc.asc * size, fc.desc * size, padding(e, B, size)
    tall = (len(lines) - 1) * L + max(L, asc + desc)
    top, rows = y + py + (h - 2 * py - tall) * ay, []
    for i, line in enumerate(lines):
        lw = width(line) * size
        x0 = x + px + (w - 2 * px - lw) * ax
        rows.append((line, x0, x0 + lw, top + max(0.0, (L - asc - desc) / 2) + asc + i * L))
    return size, rows, top, L, asc, desc, (px, py)


def draw_text(c, e, B):
    size, rows, top, L, asc, desc, (px, py) = stand(e, B)
    glyphs, ends, w = [g for line, x0, _, y in rows for g in letters(line, size, x0, y)], [r[1:3] for r in rows], B.px(e.get('width'), B.w, B.w)
    edge = B.px(e.get('stroke_width'), 1)
    ink = skia.Paint(AntiAlias=True, Color=paint_of(e.get('stroke_color') or '#000'), Style=skia.Paint.kStroke_Style, StrokeWidth=edge, StrokeJoin=skia.Paint.kRound_Join)
    cast = None
    if e.get('shadow_color'):
        cast = skia.Paint(ink) if edge else skia.Paint(AntiAlias=True)
        r, g, b, a = colour(e['shadow_color'])
        cast.setColor(skia.Color(r, g, b))
        cast.setAlphaf(a / 255 * (skia.ColorGetA(ink.getColor()) / 255 if edge else 1))
        soft(cast, B.px(e.get('shadow_blur'), 1) * SHADOW)
    dx, dy = B.px(e.get('shadow_x'), B.w), B.px(e.get('shadow_y'), B.h)

    def shade(p):
        c.save(); c.translate(dx, dy); c.drawPath(p, cast); c.restore()
    if e.get('background_color'):
        under = [(a - px, top + i * L - py, b + px, top + i * L + max(L, asc + desc) + py) for i, (a, b) in enumerate(ends)]
        under = plate(under, B.px(e.get('background_border_radius'), size), ALIGNED * w)
        if cast:                                            # the plate casts it, the letters on it none
            cast.setStyle(skia.Paint.kFill_Style)
            shade(under)
            cast = None
        c.drawPath(under, skia.Paint(AntiAlias=True, Color=paint_of(e['background_color'])))
    if cast and not edge:
        whole_ = skia.Path()
        for p, _ in glyphs:
            whole_.addPath(p)
        shade(whole_)
    for p, col in glyphs:                                   # outlined words letter by letter: the outline of one lies over the letter before it
        if edge:
            if cast:
                shade(p)
            c.drawPath(p, ink)
        c.drawPath(p, skia.Paint(AntiAlias=True, Color=paint_of(col)))


def pages(e, d):
    """What a text shows when: [(from, to, text)]. A transcript is shown page by page: a page takes words of its sentence as long as it is shorter than
    transcript_maximum_length, spaces counted. So its last word may go over the limit, and a word (or a mark) after that stands on a page of its own."""
    said = e.get('transcript_source')
    if said is None:
        if not isinstance(e.get('text'), str):
            raise Refused(f'{name(e)}: no text')
        return [(0.0, d, e['text'])]
    if e.get('text') or e.get('transcript_effect') not in (None, 'color') or not isinstance(said, list):
        raise Refused(f'{name(e)}: a transcript with ' + ('a text' if e.get('text') else f'effect {e.get("transcript_effect")!r}'))
    if e.get('transcript_effect') and colour(e.get('transcript_color') or '') != colour(e.get('fill_color', '#000')):
        raise Refused(f'{name(e)}: the spoken word in another colour')
    most, out, cur = whole(e.get('transcript_maximum_length', 10 ** 6), 1, 10 ** 6, name(e) + ' transcript_maximum_length'), [], []
    for w in said:
        if not isinstance(w, dict) or not isinstance(w.get('value'), str):
            raise Refused(f'{name(e)}: a word of the transcript')
        number(w.get('time'), name(e) + ' word'); number(w.get('duration'), name(e) + ' word')
        if cur and (w.get('sentence') != cur[-1].get('sentence') or len(' '.join(x['value'] for x in cur)) >= most):
            out.append(cur); cur = []
        cur.append(w)
    out += [cur] if cur else []
    return [(p[0]['time'], q[0]['time'] if q else p[-1]['time'] + p[-1]['duration'], ' '.join(x['value'] for x in p)) for p, q in zip(out, out[1:] + [None])]


# ── shapes ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def shape_path(e, B):
    x, y, w, h = B.box(e)
    src = e.get('path') if isinstance(e.get('path'), str) else ''
    t = re.findall(r'[MLCZ]|-?\d+(?:\.\d+)?', src)
    if not t or re.sub(r'[MLCZ]|-?\d+(?:\.\d+)?|[\s,%]', '', src):
        raise Refused(f'{name(e)}: a path {src[:40]!r}')
    p, i = skia.Path(), 0
    try:
        while i < len(t):
            c, n = t[i], {'M': 2, 'L': 2, 'C': 6, 'Z': 0}[t[i]]
            v = [float(q) / 100 * (h if k % 2 else w) + (y if k % 2 else x) for k, q in enumerate(t[i + 1:i + 1 + n])]
            if len(v) != n:
                raise ValueError
            {'M': p.moveTo, 'L': p.lineTo, 'C': p.cubicTo, 'Z': p.close}[c](*v)
            i += 1 + n
    except (KeyError, ValueError):
        raise Refused(f'{name(e)}: a path {src[:40]!r}') from None
    if e.get('border_radius'):
        if ''.join(t) not in ('M00L1000L100100L0100Z', 'M00L1000L100100L0100L00Z'):
            raise Refused(f'{name(e)}: round corners on a shape that is no box')
        p = skia.Path().addRoundRect(skia.Rect.MakeXYWH(x, y, w, h), *[min(B.px(e['border_radius'], 1), w / 2, h / 2)] * 2)
    return p, (x, y, w, h)


def draw_shape(c, e, B):
    p, (x, y, w, h) = shape_path(e, B)
    paint, fill = skia.Paint(AntiAlias=True), e.get('fill_color', '#000')
    if e.get('fill_mode') == 'linear' and isinstance(fill, list) and len(fill) > 1:
        a, b = (skia.Point(x + w * B.px(e.get('fill_x' + k, '50%'), 1), y + h * B.px(e.get('fill_y' + k, f'{k}00%'), 1)) for k in '01')
        paint.setShader(skia.GradientShader.MakeLinear([a, b], [paint_of(s.get('color')) for s in fill], [B.px(s.get('offset'), 1) for s in fill]))
    elif e.get('fill_mode') in (None, 'solid'):
        paint.setColor(paint_of(fill))
    else:
        raise Refused(f'{name(e)}: fill_mode {e["fill_mode"]!r}')
    if e.get('shadow_color'):
        c.save(); c.translate(B.px(e.get('shadow_x'), B.w), B.px(e.get('shadow_y'), B.h))
        c.drawPath(p, soft(skia.Paint(AntiAlias=True, Color=paint_of(e['shadow_color'])), B.px(e.get('shadow_blur'), 1) * SHADOW))
        c.restore()
    c.drawPath(p, soft(paint, B.px(e.get('blur'), 1)))


def apart(B, how, e):
    """A text or a shape with a shadow is a picture of its own. It begins as far to the left of it and above it as the shadow reaches (a text's box is a quarter of the
    letters' size and the outline larger), between two pixels of the film, and is laid there smoothly: letters and edges are softer than those of one without a shadow.
    Read off 63 texts of localizations and 38 of adaptations (blur 4 to 22 px) and the plates under captions: the place is right to 0.03 px, letters come out 3.2 grey
    levels from Creatomate's instead of 8.2. -> premultiplied RGBA"""
    far = 1.5 * B.px(e.get('shadow_blur'), 1)
    if e['type'] == 'text':
        size, rows, _, _, asc, _, (px, py) = stand(e, B)
        far += size / 4 + (B.px(e.get('stroke_width'), 1) or 0.05 * B.unit['vmin'])
        left, top = min(r[1] for r in rows) - px, rows[0][3] - asc - py
    else:
        q = shape_path(e, B)[0].computeTightBounds()
        left, top = q.left(), q.top()
    fx, fy = (left - far + B.px(e.get('shadow_x'), B.w)) % 1, (top - far + B.px(e.get('shadow_y'), B.h)) % 1
    r = skia.PictureRecorder()
    c = r.beginRecording(skia.Rect.MakeWH(B.W + 1, B.H + 1))
    c.translate(1 - fx, 1 - fy)
    how(c, e, B)
    return cv2.warpAffine(pixels(B, r.finishRecordingAsPicture(), 1), np.float32([[1, 0, fx - 1], [0, 1, fy - 1]]), (B.W, B.H), flags=cv2.INTER_LINEAR)


PICTURES = {}                       # source -> the picture, for the drawings of this process


def load(src, path):
    with open(path, 'rb') as f:
        b = f.read()
    if not (b[:8] == b'\x89PNG\r\n\x1a\n' or b[:3] == b'\xff\xd8\xff' or b[:4] == b'RIFF' and b[8:12] == b'WEBP'):
        raise Refused('a picture is not a png, jpg or webp')
    im = skia.Image.MakeFromEncoded(skia.Data.MakeWithCopy(b))
    if im is None or im.width() * im.height() > 40_000_000:
        raise Refused('a picture cannot be read')
    PICTURES[src] = im.withDefaultMipmaps()


def draw_image(c, e, B):
    x, y, w, h = B.box(e)
    im = PICTURES.get(e['source'])
    if im is not None:                                      # before the download it only says where it will stand
        k = min(w / im.width(), h / im.height())
        w, h, x, y = im.width() * k, im.height() * k, x + (w - im.width() * k) / 2, y + (h - im.height() * k) / 2
        c.drawImageRect(im, skia.Rect.MakeXYWH(x, y, w, h), skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear), skia.Paint(AntiAlias=True))


def draw_group(c, e, B):
    """A group of drawings as one picture."""
    G = B.group(e)
    c.save()
    c.translate((G.at[0] - B.at[0]) / B.at[2], (G.at[1] - B.at[1]) / B.at[3]); c.scale(G.at[2] / B.at[2], G.at[3] / B.at[3])
    for y in sorted(e.get('elements') or [], key=lambda y: y['track']):
        {'shape': draw_shape, 'image': draw_image}[y['type']](c, y, G)
    c.restore()


def drawing(B, how, els):
    """Elements drawn on an empty frame, written down as strokes: it costs little, says at once what is refused, and becomes pixels when they are needed."""
    r = skia.PictureRecorder()
    c = r.beginRecording(skia.Rect.MakeWH(B.W, B.H))
    if B.at != HERE:
        c.translate(*B.at[:2]); c.scale(*B.at[2:])
    for e in els:
        how(c, e, B)
    return r.finishRecordingAsPicture()


def still(B, how, e):
    """One element as strokes. One with a picture in it is drawn again when its pixels are needed: the picture is here then. One that is blurred the old way is drawn on
    the canvas of its group and comes as pixels."""
    C = B.canvas() if e.get('blur_radius') and not e.get('blur') else B
    strokes = drawing(C, how, [e])
    if C is not B:
        return functools.partial(hazy, B, C, functools.partial(drawing, C, how, [e]), haze_of(e, B))
    if e['type'] in ('text', 'shape') and e.get('shadow_color') and B.at == HERE:
        return functools.partial(apart, B, how, e)
    return functools.partial(drawing, B, how, [e]) if pictures([e]) else strokes


def pictures(els):
    return [u for e in els for u in ([e['source']] if e['type'] == 'image' else pictures(e.get('elements') or []))]


def pixels(B, strokes, more=0):
    """-> the frame, premultiplied RGBA; more: so many pixels go on past its right and lower edge."""
    strokes = strokes() if callable(strokes) else strokes
    if isinstance(strokes, np.ndarray):
        return strokes
    s = skia.Surface.MakeRaster(skia.ImageInfo.Make(B.W + more, B.H + more, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType))
    s.getCanvas().drawPicture(strokes)
    return np.array(s.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType))


# ── the old blur ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
class Haze:
    """blur_radius with blur_mode box: Klingemann's box blur of a canvas, ROUNDS times over, in whole numbers. What is blurred stands on the canvas of its group, in the
    group's own pixels; beyond the canvas its last pixels go on. Colour and alpha are summed apart and the colour is divided by the alpha each time, so from the second
    round on whatever stands near something see-through turns lighter, up to white (read off the plate over the pages of the quiz, three films: 0.6-0.9 grey levels)."""
    def __init__(self, radius, alpha):
        """alpha: h x w, 0-255, None = nothing see-through."""
        self.n, area = 2 * radius + 1, (2 * radius + 1) ** 2
        shift = next(k for k in range(40, 0, -1) if -(-2 ** k // area) <= 255)
        self.by, self.gains, self.alpha = -(-2 ** shift // area) / 2 ** shift, [None] * ROUNDS, alpha
        if alpha is not None and alpha.min() < 255:
            for i in range(ROUNDS):
                self.alpha = self.once(self.alpha)
                self.gains[i] = np.where(self.alpha > 0, 255 / np.maximum(self.alpha, 1), 0).astype(np.float32)[..., None].repeat(3, 2)

    def once(self, px):
        return cv2.convertScaleAbs(cv2.boxFilter(px, cv2.CV_32S, (self.n, self.n), normalize=False, borderType=cv2.BORDER_REPLICATE), alpha=self.by, beta=-0.4999)

    def colours(self, rgb):
        for g in self.gains:
            rgb = self.once(rgb)
            rgb = rgb if g is None else cv2.multiply(rgb, g, dtype=cv2.CV_8U)
        return rgb


def haze_of(e, B):
    """The radius on the canvas of the group, which is a whole number of pixels wide: 25 px of a group 469.15 wide are 24.99 there, and the blur drops the fraction."""
    r = B.px(e.get('blur_radius'), 1)
    if r != int(r) or not 1 <= r <= 180 or e.get('blur_mode') != 'box':
        raise Refused(f'{name(e)}: blur_radius {str(e["blur_radius"])[:40]} {str(e.get("blur_mode"))[:20]}')
    return max(1, int(r * round(B.w) / B.w + 1e-9))


def hazy(B, C, strokes, radius):
    """-> the frame, premultiplied RGBA: a drawing on the canvas C of its group, blurred there, as large as the group is shown."""
    px = pixels(C, strokes)
    a = px[..., 3]
    h = Haze(radius, a)
    rgb = h.colours(np.clip(px[..., :3] * (255 / np.maximum(a, 1))[..., None] + .5, 0, 255).astype(np.uint8))
    a = h.alpha[..., None]
    px = np.concatenate([(rgb * (a / 255) + .5).astype(np.uint8), a], 2)
    return cv2.warpAffine(px, onto(B), (B.W, B.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def onto(B, left=0, top=0, x0=0, y0=0, n=1):
    """From the pixels of a group's canvas, begun at (left, top), to those of the film's box at (x0, y0); n = 2: to a half plane of the film. The canvas is as high as the
    next even number and stands on the group's lower edge, so what is on it shows that much higher (1.02 px of a group 926.98 high)."""
    ox, oy, kx, ky = (v / n for v in B.at)
    oy -= ky * (2 * math.ceil(B.h / 2 - 1e-6) - B.h)
    return np.float32([[kx, 0, ox + kx * left - x0 / n + kx / 2 - .5], [0, ky, oy + ky * top - y0 / n + ky / 2 - .5]])


# ── layers as pixels ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def bounds(a):
    """The box of what is not zero, on even pixels."""
    ys, xs = np.flatnonzero(a.max(1)), np.flatnonzero(a.max(0))
    if not len(ys):
        return None
    return ys[0] & ~1, min((ys[-1] + 2) & ~1, a.shape[0]), xs[0] & ~1, min((xs[-1] + 2) & ~1, a.shape[1])


def half(m):
    return cv2.resize(m, (m.shape[1] // 2, m.shape[0] // 2), interpolation=cv2.INTER_AREA)


class Mask:
    """What a mask lets through: 0-1 for every pixel."""
    def __init__(self, B, strokes):
        self.B, self.strokes = B, strokes

    def alpha(self):
        return pixels(self.B, self.strokes)[..., 3].astype(np.float32) / 255


def through(masks):
    """What several masks let through together, None = everything."""
    return functools.reduce(np.multiply, [m.alpha() for m in masks]) if masks else None


class Within:
    """The box that masks lie in: enough for a layer that is drawn whole, before they are laid on the group it is in."""
    def __init__(self, masks):
        self.masks = masks

    def alpha(self):
        a = through(self.masks)
        b, a[:] = bounds(a > 0.002), 0
        if b is not None:
            a[b[0]:b[1], b[2]:b[3]] = 1
        return a


class Still:
    """A drawing as three planes and what of the frame shows through: out = colour + frame x (1 - alpha)."""
    covers = False

    def __init__(self, B, strokes, masks):
        rgba, alpha = pixels(B, strokes), through(masks)
        if alpha is not None:
            rgba = (rgba * alpha[..., None] + .5).astype(np.uint8)
        self.bb = bounds(rgba[..., 3])
        if self.bb is None:
            return
        y0, y1, x0, x1 = self.bb
        r, g, b, a = (rgba[y0:y1, x0:x1, i].astype(np.float32) for i in range(4))
        a /= 255
        Y, U, V = (0.256788 * r + 0.504129 * g + 0.097906 * b + 16 * a, -0.148223 * r - 0.290993 * g + 0.439216 * b + 128 * a,
                   0.439216 * r - 0.367788 * g - 0.071427 * b + 128 * a)
        self.planes = [(Y, 1 - a), (half(U), 1 - half(a)), (half(V), 1 - half(a))]

    def put(self, fr, _, k):
        if self.bb is None or k <= 0:
            return fr
        y0, y1, x0, x1 = self.bb
        for i, (c, ia) in enumerate(self.planes):
            s = 1 if i == 0 else 2
            d = fr[i][y0 // s:y1 // s, x0 // s:x1 // s]
            if k < 1:
                c, ia = c * k, 1 - (1 - ia) * k
            d[:] = cv2.add(cv2.multiply(d, ia, dtype=cv2.CV_32F), c, dtype=cv2.CV_8U)
        return fr


def box_of(e, B):
    """The box a clip is laid into, [top, bottom, left, right]; None = the whole frame; False = it stands off the pixels, larger or smaller than its source: Placed."""
    x, y, w, h = B.box(e)
    if B.at != HERE or e.get('blur_radius') or not (w > 0 and h > 0):
        return False
    if [x, y, w, h] == [0, 0, B.w, B.h] and e.get('fit', 'cover') == 'cover':
        return None
    b = [round(v) for v in (y, y + h, x, x + w)]
    if e.get('fit') != 'fill' or e.get('blur') or any(v % 2 or abs(v - u) > 0.02 for v, u in zip(b, (y, y + h, x, x + w))) or not (0 <= b[0] < b[1] <= B.h and 0 <= b[2] < b[3] <= B.w):
        return False
    return b


class Clip:
    """A video laid over the frame: whole, in a box, through a mask, blurred, tinted, faded. Only the box where it shows is computed."""
    def __init__(self, B, e, box, masks):
        W, H = B.w, B.h
        self.sigma, self.box = B.px(e.get('blur'), 1), box
        self.over = yuv(e['color_overlay']) if e.get('color_overlay') else None
        alpha = through(masks)
        if box:
            a = np.zeros((H, W), np.float32); a[box[0]:box[1], box[2]:box[3]] = 1
            alpha = a if alpha is None else alpha * a
        if self.sigma:
            g = lambda n: np.array([0.5 * (math.erf((x + .5) / self.sigma / 2 ** .5) + math.erf((n - x - .5) / self.sigma / 2 ** .5)) for x in range(n)], np.float32)
            edge = g(W)[None, :] * g(H)[:, None]
            alpha = edge if alpha is None else alpha * edge
        self.whole = alpha is None or bool((alpha >= 0.998).all())
        self.covers = self.whole and not box
        self.bb, self.w, self.hole = (0, H, 0, W), None, None
        if not self.whole:
            self.bb = bounds((alpha > 0.002).astype(np.uint8))
            if self.bb is None:
                return
            hole, area = bounds((alpha < 0.998).astype(np.uint8)), lambda b: (b[1] - b[0]) * (b[3] - b[2])
            # a plain clip that covers nearly all: its whole frame is taken and the old one put back in the hole
            if hole is not None and not self.sigma and not self.over and not box and area(hole) < area(self.bb) * 0.8:
                self.hole, self.wh = hole, self.weights(alpha, hole)
            self.w = self.weights(alpha, self.bb)
        if self.sigma:                                      # what the blur looks at: the box and 3 sigma around it, on pixels that divide by 16
            y0, y1, x0, x1 = self.bb
            m = int(self.sigma * 3) // 16 * 16 + 16
            self.around = (max(0, y0 - m) // 16 * 16, min(H, -(-(y1 + m) // 16) * 16), max(0, x0 - m) // 16 * 16, min(W, -(-(x1 + m) // 16) * 16))

    @staticmethod
    def weights(alpha, bb):
        a = np.ascontiguousarray(alpha[bb[0]:bb[1], bb[2]:bb[3]], np.float32)
        return a, half(a), half(a)

    def part(self, i, pic):
        """Plane i of the picture inside the box, blurred and tinted."""
        (y0, y1, x0, x1), s = self.bb, 1 if i == 0 else 2
        if self.box:
            p = pic[i][(y0 - self.box[0]) // s:(y1 - self.box[0]) // s, (x0 - self.box[2]) // s:(x1 - self.box[2]) // s]
        elif self.sigma:
            cy0, cy1, cx0, cx1 = self.around
            q, d = pic[i][cy0 // s:cy1 // s, cx0 // s:cx1 // s], SOFT // s
            small = cv2.resize(q, (q.shape[1] // d, q.shape[0] // d), interpolation=cv2.INTER_AREA).astype(np.float32)
            up = cv2.resize(cv2.GaussianBlur(small, (0, 0), self.sigma / SOFT, borderType=cv2.BORDER_REPLICATE), (q.shape[1], q.shape[0]), interpolation=cv2.INTER_LINEAR)
            p = np.clip(up[(y0 - cy0) // s:(y1 - cy0) // s, (x0 - cx0) // s:(x1 - cx0) // s] + .5, 0, 255).astype(np.uint8)
        else:
            p = pic[i][y0 // s:y1 // s, x0 // s:x1 // s]
        return cv2.convertScaleAbs(p, alpha=1 - self.over[3], beta=self.over[3] * self.over[i]) if self.over else p

    def put(self, fr, pic, k):
        """-> the frame to go on with: fr itself, changed, or a new one."""
        if k <= 0 or self.bb is None:
            return fr
        if k >= 1 and (self.covers or self.hole):           # nothing of the old frame is left, or only what shows through the hole
            out = [np.array(self.part(i, pic)) for i in range(3)] if self.covers else [p.copy() for p in pic]
            for i in range(3 if self.hole else 0):
                y0, y1, x0, x1 = (v // (1 if i == 0 else 2) for v in self.hole)
                out[i][y0:y1, x0:x1] = cv2.blendLinear(pic[i][y0:y1, x0:x1], fr[i][y0:y1, x0:x1], self.wh[i], 1 - self.wh[i])
            return out
        for i in range(3):
            y0, y1, x0, x1 = (v // (1 if i == 0 else 2) for v in self.bb)
            p, d = self.part(i, pic), fr[i][y0:y1, x0:x1]
            if self.whole:
                d[:] = p if k >= 1 else cv2.addWeighted(p, k, d, 1 - k, 0)
            else:
                w = self.w[i] if k >= 1 else self.w[i] * k
                d[:] = cv2.blendLinear(p, np.ascontiguousarray(d), w, 1 - w)
        return fr


class Placed:
    """A clip in a box of any size and place, in a group that is made larger, or blurred the old way. It covers its box (fit cover), what goes over is cut."""
    covers = False

    def __init__(self, B, e, masks):
        self.B, (x, y, w, h), self.haze = B, B.box(e), None
        ox, oy, kx, ky = B.at
        self.size, self.at = (w, h), (ox + kx * x, oy + ky * y, kx, ky)

        def there(n, a, long):
            """How much of the clip lies on each pixel along one side."""
            i = np.arange(n)
            return np.clip(np.minimum(i + 1, a + long) - np.maximum(i, a), 0, 1).astype(np.float32)
        mask = through(masks)
        if e.get('blur_radius'):
            C, radius = B.canvas(), haze_of(e, B)
            own = there(C.H, y, h)[:, None] * there(C.W, x, w)[None, :]
            if x <= 0 and y <= 0 and x + w >= B.w and y + h >= B.h:        # it covers its group: nothing of the canvas is left out
                own[:] = 1
            seen = (0, B.H, 0, B.W) if mask is None else bounds((mask > 0.002).astype(np.uint8))
            if seen is None:
                self.bb = None
                return
            far = ROUNDS * radius + 4                           # what lies further off does not come into what is seen
            t, b = (min(C.H, max(0, f((v - oy) / ky) + d)) for v, d, f in ((seen[0], -far, math.floor), (seen[1], far, math.ceil)))
            l, r = (min(C.W, max(0, f((v - ox) / kx) + d)) for v, d, f in ((seen[2], -far, math.floor), (seen[3], far, math.ceil)))
            self.part = t, b, l, r
            if t >= b or l >= r:
                self.bb = None
                return
            self.haze = Haze(radius, (own[t:b, l:r] * 255 + .5).astype(np.uint8))
            alpha = self.haze.alpha.astype(np.float32) / 255
            alpha = cv2.warpAffine(alpha, onto(B, l, t), (B.W, B.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            alpha = there(B.H, self.at[1], ky * h)[:, None] * there(B.W, self.at[0], kx * w)[None, :]
        alpha = alpha if mask is None else alpha * mask
        self.bb = bounds((alpha > 0.002).astype(np.uint8))
        self.w = None if self.bb is None else Clip.weights(alpha, self.bb)

    def read(self, s):
        """The size its source is read at: as it is; one that is blurred about as large as its group shows it, one that is made much smaller as large as the film does."""
        sw, sh = self.source = s['size']
        kx, ky = (1, 1) if self.haze else self.at[2:]
        k = max(self.size[0] * kx / sw, self.size[1] * ky / sh)
        if not self.haze and k > 0.75:
            return sw, sh
        return max(2, round(sw * k / 2) * 2), max(2, round(sh * k / 2) * 2)

    def put(self, fr, pic, k):
        if k <= 0 or self.bb is None:
            return fr
        (h, w), (W, H), (sw, sh), (ox, oy, kx, ky) = pic[0].shape, self.size, self.source, self.at
        c = max(W / sw, H / sh) / max(w / sw, h / sh)           # pixels of the group for one of the picture
        y0, y1, x0, x1 = self.bb
        if self.haze:
            t, b, l, r = self.part
            rgb = red_green_blue(pic)
            left, top = (ox - self.B.at[0]) / kx + (W - w * c) / 2 - l, (oy - self.B.at[1]) / ky + (H - h * c) / 2 - t
            M = np.float32([[c, 0, left + c / 2 - .5], [0, c, top + c / 2 - .5]])
            rgb = self.haze.colours(cv2.warpAffine(rgb, M, (r - l, b - t), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
            pic, Ms = planes(rgb), [onto(self.B, l, t, x0, y0, n) for n in (1, 2, 2)]
        else:
            left, top = ox + kx * (W - w * c) / 2, oy + ky * (H - h * c) / 2
            Ms = [np.float32([[c * kx, 0, (left - x0) / n + c * kx / 2 - .5], [0, c * ky, (top - y0) / n + c * ky / 2 - .5]]) for n in (1, 2, 2)]
        for i, p in enumerate(pic):
            n = 1 if i == 0 else 2
            q = cv2.warpAffine(p, Ms[i], ((x1 - x0) // n, (y1 - y0) // n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            d, a = fr[i][y0 // n:y1 // n, x0 // n:x1 // n], self.w[i] if k >= 1 else self.w[i] * k
            d[:] = cv2.blendLinear(q, np.ascontiguousarray(d), a, 1 - a)
        return fr


def red_green_blue(pic):
    """Y, U, V of a clip as RGB, each part cut to a whole number like swscale's fast way does it: one grey level darker on the whole, white stays white."""
    y, u, v = (t[p] for p, t in zip(pic, TO_RGB))
    u, v = (cv2.resize(p, y.shape[1::-1], interpolation=cv2.INTER_NEAREST) for p in (u, v))
    return cv2.convertScaleAbs(np.maximum(cv2.merge([y + v[..., 0], y + u[..., 0] + v[..., 1], y + u[..., 1]]), 0))


def table(*by):
    """What a level of U or V adds to two of the colours."""
    return np.floor(np.outer(np.arange(-128, 128) * 255 / 224, by) + 1e-6).astype(np.int16)


TO_RGB = np.floor(np.clip((np.arange(256) - 16) * 255 / 219, 0, 255) + 1e-6).astype(np.int16), table(-0.344136, 1.772), table(1.402, -0.714136)


def planes(rgb):
    """An RGB picture as Y, U, V of its own size: BT.601, video range."""
    return cv2.split(cv2.transform(rgb, np.float32([[0.256788, 0.504129, 0.097906, 16], [-0.148223, -0.290993, 0.439216, 128], [0.439216, -0.367788, -0.071427, 128]])))


# ── the film, laid flat ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def strength(fades, T):
    """How far something with these fades has come at the moment T, 0-1."""
    out = 1.0
    for at, d, up, how in fades:
        out *= EASE[how](min(1.0, max(0.0, (T - at) / d if up else (at - T) / d)))
    return out


class Group:
    """Layers that show at the same time under one mask or one fade: drawn whole, then mixed with what was there before them, so none shines through another."""
    def __init__(self, fades, masks, t1):
        self.fades, self.masks, self.t1, self.made = fades, masks, t1, None

    def look(self):
        """-> (where the masks let anything through, how much of it: a plane each)"""
        if self.made is None:
            a = through(self.masks)
            bb = None if a is None else bounds(a > 0.002)
            self.made = bb, None if bb is None else Clip.weights(a, bb)
        return self.made

    def mix(self, fr, k, draw):
        """The group laid over the frame; draw(frame) lays its layers there."""
        bb, w = self.look()
        if k <= 0 or self.masks and bb is None:
            return fr
        if not self.masks and k >= 1:
            return draw(fr)
        cut = [tuple(slice(bb[n] // s, bb[n + 1] // s) for n in (0, 2)) if bb else (slice(None),) * 2 for s in (1, 2, 2)]
        before = [p[c].copy() for p, c in zip(fr, cut)]
        fr = draw(fr)
        for i, (p, c, old) in enumerate(zip(fr, cut, before)):
            now = np.ascontiguousarray(p[c])
            p[c] = cv2.blendLinear(now, old, w[i] * k, 1 - w[i] * k) if w else cv2.addWeighted(now, k, old, 1 - k, 0)
        return fr


class Layer:
    """One clip or drawing from t0 to t1 (s of the film): its own fades and masks, and from the outside in the groups it is mixed with. `make` gives its pixels when they
    are needed."""
    def __init__(self, t0, t1, fades, make, clip=None):
        self.t0, self.t1, self.fades, self.make, self.clip, self.masks, self.groups, self.made = t0, t1, fades, make, clip, [], [], None

    def live(self, T):
        return T - self.t0 >= -1e-9 and T - self.t1 < -1e-9

    def look(self):
        if self.made is None:
            self.made = self.make(self.masks)
        return self.made

    def hides(self, T):
        """Is nothing of what lies below it to be seen?"""
        return bool(self.clip) and not any(g.masks for g in self.groups) and min(strength(f, T) for f in (self.fades, *(g.fades for g in self.groups))) >= 1 and self.look().covers


def fades(e, t, d):
    return [(t, a['duration'], True, a.get('easing')) if a['time'] == 0 else (t + d, a['duration'], False, a.get('easing')) for a in e.get('animations') or []]


def between(a, b, p):
    """The colour a share p of the way from a to b."""
    r, g, b_, al = (u + (v - u) * p for u, v in zip(colour(a), colour(b)))
    return f'rgba({r + .5:.3f},{g + .5:.3f},{b_ + .5:.3f},{al / 255:.4f})'


def stands(e, d, t=0.0, fps=30):
    """An element that changes on the way: [(from, to, the element as it stands then)]. x and y may jump ([{time, value}, ...], a jump = two keys a millisecond apart), a
    colour may go to another one, slowly, fast, slowly like a fade: a drawing for every frame of the film. t = when the element begins there."""
    out = [(0.0, d, e)]
    for key in ('fill_color', 'shadow_color'):
        v = e.get(key)
        if not isinstance(v, list) or e.get('fill_mode') == 'linear':
            continue
        if not v or any(set(q) != {'time', 'value'} for q in v) or any(b['time'] < a['time'] for a, b in zip(v, v[1:])):
            raise Refused(f'{name(e)}: {key} {str(v)[:60]}')
        marks = [(0.0, v[0]['value'])]
        for a, b in zip(v, v[1:]):
            if a['value'] == b['value']:
                continue
            for k in range(math.ceil((t + a['time']) * fps - 1e-6), math.ceil((t + b['time']) * fps - 1e-6) + 1):
                now = round(k / fps, 3) - t
                p = max(0.0, (now - a['time']) / (b['time'] - a['time'])) if b['time'] - a['time'] > 1e-6 else 1
                marks.append((now, b['value'] if p >= 1 else between(a['value'], b['value'], EASE[None](p))))
        out = [(max(p, q), min(r, s), {**x, key: val}) for p, r, x in out for (q, val), (s, _) in zip(marks, marks[1:] + [(d, None)]) if min(r, s) - max(p, q) > 1e-4]
    for key in ('x', 'y'):
        v = e.get(key)
        if not isinstance(v, list):
            continue
        spans, at = [], 0.0
        for a, b in zip(v, v[1:]):
            if a['value'] != b['value']:
                if b['time'] - a['time'] > 0.0021 or a.get('easing') or b.get('easing'):
                    raise Refused(f'{name(e)}: it moves')
                spans.append((at, b['time'], a['value'])); at = b['time']
        spans.append((at, d, v[-1]['value']))
        out = [(max(p, q), min(r, s), {**x, key: val}) for p, r, x in out for q, s, val in spans if min(r, s) - max(p, q) > 1e-4]
    return out


def under(sub, fd, masks):
    """Layers under the same fades and masks: laid on each of them when only one shows at a time, on all as a Group when some show together."""
    if not sub or not fd and not masks:
        return sub
    far = [max(y.t1 for y in sub if y.t0 <= x.t0 and y is not x) if any(y.t0 <= x.t0 and y is not x for y in sub) else -1.0 for x in sub]
    if any(x.t0 < t - 1e-4 for x, t in zip(sub, far)):
        group = Group(fd, masks, max(x.t1 for x in sub))
        for x in sub:
            x.groups.insert(0, group)
            x.masks = x.masks + ([Within(masks)] if masks else [])
    else:
        for x in sub:
            x.fades, x.masks = x.fades + fd, x.masks + masks
    return sub


def lay(els, w0, w1, shift, total, fd, B):
    """The elements of one group -> layers in drawing order. w0..w1 = the time it is seen in, shift = when the group itself begins, total = how long it lasts, fd = its
    fades. Its mask and its fades go down to layers that are shown one at a time; those that are shown together stay a Group."""
    span = lambda e: (shift + e.get('time', 0), e.get('duration', total - e.get('time', 0)))
    masks, rest = [e for e in els if e.get('mask_mode')], sorted((e for e in els if not e.get('mask_mode')), key=lambda e: e['track'])
    if masks and rest and min(m['track'] for m in masks) < rest[-1]['track']:
        raise Refused(f'{name(rest[-1])}: a layer over a mask')
    cuts = {w0, w1}
    for m in masks:                                         # a mask, or a shape in it, may live shorter than the group: one mask for each stretch
        t, d = span(m)
        cuts |= {t, t + d}
        for y in m.get('elements') or []:
            cuts |= {t + y.get('time', 0), t + y.get('time', 0) + y.get('duration', d)}
    cuts, out = sorted(c for c in {round(c, 6) for c in cuts} if w0 - 1e-6 <= c <= w1 + 1e-6), []
    for a, b in zip(cuts, cuts[1:]):
        if b - a < 1e-4:
            continue
        inside, mid, sub = [], (a + b) / 2, []
        for m in masks:
            t, d = span(m)
            if t <= mid < t + d:
                held = [m] if m['type'] == 'shape' else [y for y in m.get('elements') or [] if t + y.get('time', 0) <= mid <= t + y.get('time', 0) + y.get('duration', d)]
                if any(y['type'] != 'shape' for y in held):
                    raise Refused(f'{name(m)}: a mask of something else than shapes')
                inside.append(Mask(B, drawing(B, draw_shape, held)))
        for e in rest:
            t, d = span(e)
            t0, t1, f = max(a, t), min(b, t + d), fades(e, t, d)
            if t1 - t0 < 1e-4:
                continue
            if e['type'] == 'composition' and e.get('blur_radius'):
                if any(y['type'] not in ('shape', 'image') or y.get('time') or 'duration' in y or y.get('mask_mode') for y in e['elements']):
                    raise Refused(f'{name(e)}: a blurred group of more than drawings')
                sub.append(Layer(t0, t1, f, functools.partial(Still, B, still(B, draw_group, e))))
            elif e['type'] == 'composition':
                sub += lay(e['elements'], t0, t1, t, d, f, B.group(e))
            elif e['type'] == 'video':
                speed, trim, box = B.px(e.get('speed', '100%'), 1), number(e.get('trim_start', 0), name(e) + ' trim_start'), box_of(e, B)
                if not 0.1 <= speed <= 10 or number(e.get('trim_duration', d * speed), name(e) + ' trim_duration') < (math.ceil(d * B.fps - 1e-6) - 1) / B.fps * speed - 1e-3:
                    raise Refused(f'{name(e)}: speed or trim_duration')      # its last frame would lie beyond its trimmed part: it would vanish on the way
                yuv(e.get('color_overlay') or '#000'), B.px(e.get('blur'), 1)
                if box is False and (e.get('blur') or e.get('color_overlay') or e.get('fit', 'cover') != 'cover' or not min(B.box(e)[2:]) > 0):
                    raise Refused(f'{name(e)}: a clip off the pixels with blur, color_overlay or fit fill')
                if e.get('blur_radius'):
                    haze_of(e, B)
                make = functools.partial(Placed, B, e) if box is False else functools.partial(Clip, B, e, box)
                sub.append(Layer(t0, t1, f, make, (e['source'], t, trim, speed, trim + float(e.get('trim_duration', 1e6)), box)))
            else:
                for p0, p1, txt in pages(e, d) if e['type'] == 'text' else [(0.0, d, None)]:
                    for q0, q1, now in stands(e, d, t, B.fps):
                        r0, r1 = max(t0, t + max(p0, q0)), min(t1, t + min(p1, q1))
                        if r1 - r0 > 1e-4:
                            strokes = still(B, {'text': draw_text, 'shape': draw_shape, 'image': draw_image}[e['type']], now if txt is None else {**now, 'text': txt})
                            sub.append(Layer(r0, r1, f, functools.partial(Still, B, strokes)))
        out += under(sub, fd, inside)
    return out


def plan(body):
    """Check a film body and lay it out; nothing is downloaded, nothing drawn yet. Raises Refused. -> {B, fps, n, total, layers, audio, against}"""
    if skia is None:
        raise Refused('this machine does not draw films')
    keys = {'film', 'output_format', 'width', 'height', 'frame_rate', 'elements'}
    if body.get('film') != 1 or isinstance(body.get('film'), bool) or set(body) - {'against', 'duration', 'fonts', 'emoji_style'} != keys or body['output_format'] != 'mp4':
        raise Refused('film v1 as mp4 with ' + ', '.join(sorted(keys - {'film', 'output_format'})) + ' (against, duration, fonts, emoji_style) expected')
    fps = whole(body['frame_rate'], 10, 60, 'frame_rate')
    B = Frame(whole(body['width'], 16, 2160, 'width'), whole(body['height'], 16, 3840, 'height'), fps)
    if B.w % 2 or B.h % 2:
        raise Refused('width and height must be even')
    els = body['elements']
    if not isinstance(els, list) or not 1 <= len(json.dumps(els).split('"type"')) - 1 <= MAX_ELEMENTS:
        raise Refused(f'elements: 1-{MAX_ELEMENTS} expected')
    els = plain(els)
    ends = [e.get('time', 0) + e['duration'] for e in els
            if isinstance(e, dict) and 'duration' in e and all(isinstance(e.get(k, 0), (int, float)) for k in ('time', 'duration'))]
    total = number(body.get('duration', max(ends, default=None)), 'duration', 0.1, MAX_SECONDS)
    audio = [e for e in els if isinstance(e, dict) and e.get('type') == 'audio']
    seen = [e for e in els if e not in audio]
    try:
        check(seen, total)
        own, fast = heard(seen)
        layers = lay(seen, 0.0, total, 0.0, total, [], B)
    except (KeyError, TypeError, AttributeError, IndexError, ZeroDivisionError) as e:       # a body that is not built as one
        raise Refused(f'the body cannot be read: {type(e).__name__}') from None
    if not layers:
        raise Refused('nothing to be seen')
    if audio + own:
        try:
            audiomix.plan({'duration': total, 'elements': audio + own})
        except audiomix.Refused as e:
            raise Refused(f'sound: {e}') from None
    return {'B': B, 'fps': fps, 'n': math.floor(total * fps + .5), 'total': total, 'layers': layers, 'audio': audio, 'own': own, 'fast': fast,
            'pictures': list(dict.fromkeys(pictures(seen))), 'against': https(body['against']) if 'against' in body else None}


def heard(els, inside=False):
    """(the sound of the clips that are heard, as elements of audiomix.py; the sources of those at another speed: they have to be silent)."""
    out, fast, keep = [], set(), ('name', 'track', 'duration', 'source', 'trim_start', 'trim_duration', 'volume', 'audio_fade_in', 'audio_fade_out')
    for e in els:
        if e['type'] == 'composition':
            heard(e['elements'], True)
        elif e['type'] == 'video' and e.get('volume', '100%') != '0%':
            if inside:
                raise Refused(f'{name(e)}: a clip that is heard in a group')
            if Frame(1, 1).px(e.get('speed', '100%'), 1) != 1:
                fast.add(e['source'])
                continue
            out.append({'type': 'audio', 'time': e.get('time', 0), **{k: e[k] for k in keep if k in e}})
    return out, sorted(fast)


def sources(body):
    """Every link a film body needs, clips, sound and the file to compare with."""
    p = plan(body)
    out = [x.clip[0] for x in p['layers'] if x.clip] + p['pictures'] + [e['source'] for e in p['audio'] + p['own']]
    return list(dict.fromkeys(out + ([p['against']] if p['against'] else [])))


# ── the clips' own frames ────────────────────────────────────────────────────────────────────────────────────────────────────────
def source(files, src):
    """What a downloaded clip is, as the parts need it."""
    path, fmt, v, st = open_video(files, src)
    r = subprocess.run(['ffprobe', '-v', 'error', '-f', fmt, '-show_entries', 'format=start_time', '-of', 'csv=p=0', path], capture_output=True, text=True, timeout=60, env=ENV)
    try:
        start = float(r.stdout.strip())
    except ValueError:
        start = 0.0
    if st.get('color_space') not in (None, 'unknown', 'bt709', 'smpte170m', 'bt470bg'):
        raise Refused('a source of other colours than bt709 or bt601')
    return {'path': path, 'fmt': fmt, 'size': [v['width'], v['height']], 'start': start, 'ts': times(path, fmt),
            'full': st.get('color_range') == 'pc', 'bt709': st.get('color_space') == 'bt709'}


def at_or_after(ts, t, loose=5e-4):
    """The number of a clip's first frame at or after a moment (floored to the millisecond); None past the end."""
    i = bisect.bisect_left(ts, math.floor(t * 1000 + 1e-6) / 1000 - loose)
    return i if i < len(ts) else None


def wanted(clip, s, T, fps):
    """Which frame of its source a clip shows at the moment T of the film, None past its end. Creatomate first makes a strip of the source, as many frames a second as the
    film has, counted from trim_start: a frame of the source stands on it from the place on that is nearest to its time (a half goes up), and the first one, strictly at
    or after trim_start, from the beginning. The clip goes on along the strip when a whole frame of the film has gone by since it began, never by a part of one: `time` is
    cut to a millisecond, or stands between two frames. At less than 100 % speed it shows place n x speed, rounded up; at more than that it runs LATE frames behind, but
    never slower than the film. The last frame of the trimmed part stands until the clip is over."""
    _, t, trim, speed, until, _ = clip
    ts, first = s['ts'], at_or_after(s['ts'], trim, 1e-4)
    if first is None:
        return None
    last = max(first, bisect.bisect_right(ts, math.floor(until * 1000 + 1e-6) / 1000 + 1e-4) - 1)
    n = max(0, math.floor(round(T * fps) - t * fps + 0.02))
    if speed != 1:
        n = max(n if speed > 1 else 0, math.ceil(speed * (n - (LATE if speed > 1 else 0)) - 1e-6))
    step = (ts[-1] - ts[0]) / (len(ts) - 1) if len(ts) > 1 else 1 / fps
    if n > max(0, math.floor((ts[-1] + step - trim) * fps + 0.5) - 1) + (0 if speed == 1 else 3):
        return None                                         # a clip at another speed keeps its last frame for a moment
    return min(max(first, bisect.bisect_left(ts, trim + (n + 0.5) / fps - 1e-4) - 1), last)


class Reader:
    """The frames of one clip in order, from number i on, at the size it is shown at."""
    def __init__(self, s, i, w, h):
        self.s, self.w, self.h, self.next, self.last = s, w, h, i, None
        ts, (sw, sh) = s['ts'], s['size']
        fit = [] if (sw, sh) == (w, h) else [f'scale={w}:{h}:force_original_aspect_ratio=increase:flags={"area" if sw > w and sh > h else "bicubic"}', f'crop={w}:{h}']
        vf = fit + (['scale=in_range=pc:out_range=tv'] if s['full'] else []) + (['colormatrix=bt709:bt601'] if s['bt709'] else []) + ['format=yuv420p']
        seek = [] if i == 0 else ['-ss', f'{(ts[i - 1] + ts[i]) / 2 - s["start"]:.6f}']
        self.p = subprocess.Popen([*QUIET, '-threads', '1', *seek, '-f', s['fmt'], '-i', s['path'], '-map', '0:v:0', '-vf', ','.join(vf), '-fps_mode', 'passthrough',
                                   '-f', 'rawvideo', '-'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV, bufsize=w * h * 3)

    def get(self, i):
        size = self.w * self.h * 3 // 2
        while self.next <= i:
            b = self.p.stdout.read(size)
            if len(b) < size:
                raise RuntimeError('a source ended before its last frame')
            self.last = np.frombuffer(b, np.uint8)
            self.next += 1
        q, W, H, b = self.w * self.h, self.w, self.h, self.last
        return [b[:q].reshape(H, W), b[q:q + q // 4].reshape(H // 2, W // 2), b[q + q // 4:].reshape(H // 2, W // 2)]

    def close(self):
        self.p.stdout.close()
        self.p.kill()
        self.p.wait()


class Readers:
    """The open readers; one clip shown at two moments at once has two."""
    def __init__(self, most=12):
        self.most, self.open = most, []

    def get(self, key, s, i, w, h):
        for r in self.open:
            if r[0] == (key, w, h) and r[1].next - 1 <= i < r[1].next + AHEAD and (i >= r[1].next or r[1].last is not None):
                break
        else:
            r = ((key, w, h), Reader(s, i, w, h))
            self.open.append(r)
        self.open.remove(r); self.open.append(r)            # the last one used is the last one closed
        while len(self.open) > self.most:
            self.open.pop(0)[1].close()
        return r[1].get(i)

    def close(self):
        for _, r in self.open:
            r.close()


def over(fr, live, T, deep, show):
    """Layers laid over the frame in their order, those of a group together."""
    i = 0
    while i < len(live):
        group = live[i].groups[deep] if len(live[i].groups) > deep else None
        j = next((n for n in range(i + 1, len(live)) if group is None or len(live[n].groups) <= deep or live[n].groups[deep] is not group), len(live))
        fr = show(fr, live[i]) if group is None else group.mix(fr, strength(group.fades, T), lambda f: over(f, live[i:j], T, deep + 1, show))
        i = j
    return fr


def picture(p, srcs, readers, k):
    """Frame k of the film as three planes."""
    B, fps = p['B'], p['fps']
    T = round(k / fps, 3)
    live = [x for x in p['layers'] if x.live(T)]
    first = next((i for i in range(len(live) - 1, -1, -1) if live[i].hides(T)), None)
    fr = [np.full((B.h, B.w), 16, np.uint8), *(np.full((B.h // 2, B.w // 2), 128, np.uint8) for _ in 'UV')] if first is None else None

    def show(fr, x):
        pic = None
        if x.clip:
            src, *_, box = x.clip
            s = srcs[src]
            w, h = x.look().read(s) if box is False else (box[3] - box[2], box[1] - box[0]) if box else (B.w, B.h)
            pic = readers.get(src, s, wanted(x.clip, s, T, fps), w, h)
        return x.look().put(fr, pic, strength(x.fades, T))
    return over(fr, live[first or 0:], T, 0, show)


def part(spec, i, base):
    """Draw and encode the frames of one part of the film -> <base>.mp4, and <base>.gray = the same frames small and grey, as they were drawn."""
    cv2.setNumThreads(1)
    globals()['FONTS'] = spec['fonts']
    p, (k0, k1) = plan(spec['body']), spec['cuts'][i]
    for src in p['pictures']:
        load(src, spec['pictures'][src])
    B, fps = p['B'], p['fps']
    enc = subprocess.Popen([*QUIET, '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{B.w}x{B.h}', '-r', str(fps), '-i', '-', '-map', '0:v', '-c:v', 'libx264',
                            '-preset', PRESET, '-crf', str(CRF), '-maxrate', str(TOP), '-bufsize', str(TOP), '-threads', '1', '-pix_fmt', 'yuv420p', '-bf', '2', '-g', str(2 * fps),
                            '-video_track_timescale', str(fps * 512), '-f', 'mp4', base + '.mp4',
                            '-map', '0:v', '-vf', f'scale={SMALL[0]}:{SMALL[1]}:flags=area,format=gray', '-f', 'rawvideo', base + '.gray'],
                           stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV)
    readers = Readers()
    try:
        for k in range(k0, k1):
            for x in picture(p, spec['sources'], readers, k):
                enc.stdin.write(x.tobytes())
            for x in p['layers']:
                for y in (x, *x.groups):
                    if y.made is not None and y.t1 <= k / fps:
                        y.made = None                       # its pixels are not needed any more
    finally:
        readers.close()
        enc.stdin.close()
    if enc.wait(timeout=600):
        raise RuntimeError('ffmpeg could not write a part')


# ── the file ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def likeness(ours, theirs, fmt, fps, tmp):
    """How close two files of one body are, frame by frame: {ok, frames, mean, low, worst}."""
    grid = f'setpts=N/{fps}/TB,format=yuv420p'
    subprocess.run([*QUIET, '-f', 'mov', '-i', ours, '-f', fmt, '-i', os.path.abspath(theirs), '-lavfi', f'[0:v]{grid}[a];[1:v]{grid}[b];[a][b]ssim=stats_file=ssim.txt:shortest=1',
                    '-f', 'null', '-'], check=True, capture_output=True, timeout=600, env=ENV, cwd=tmp)
    with open(os.path.join(tmp, 'ssim.txt')) as f:
        v = [float(m[1]) for m in re.finditer(r' Y:([\d.]+)', f.read())]
    n = [len(times(ours, 'mov')), len(times(theirs, fmt))]
    if not v:
        return {'ok': False, 'why': 'nothing to compare'}
    bad = sorted(range(len(v)), key=lambda i: v[i])[:5]
    return {'ok': n[0] == n[1], 'frames': n, 'mean': round(sum(v) / len(v), 4), 'low': sum(x < LOW for x in v), 'worst': [[i, round(v[i], 3)] for i in bad]}


def render(body, files, base):
    base = os.path.abspath(base)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(base)) as tmp:
        return _render(body, files, base, tmp)


def _render(body, files, base, tmp):
    t0, p = time.time(), plan(body)
    B, fps, n = p['B'], p['fps'], p['n']
    clips = list(dict.fromkeys(x.clip[0] for x in p['layers'] if x.clip))
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        srcs = dict(zip(clips, ex.map(lambda u: source(files, u), clips)))
    for x in p['layers']:
        if x.clip:
            seen = [T for T in (round(k / fps, 3) for k in range(max(0, int(x.t1 * fps) - 2), min(n, int(x.t1 * fps) + 2))) if x.live(T)]
            if seen and wanted(x.clip, srcs[x.clip[0]], seen[-1], fps) is None:
                raise Refused('a clip is shown past the end of its source')
    for u in p['pictures']:
        load(u, files.get(u) or '')
    loud = {u: peak(files, u) for u in dict.fromkeys([e['source'] for e in p['own']] + p['fast'])}
    if any((loud[u] or 0) > SILENT for u in p['fast']):
        raise Refused('a clip that is heard at another speed')
    audio = p['audio'] + [e for e in p['own'] if loud[e['source']] is not None]
    jobs = max(1, min(len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1, n // fps))
    cuts = [round(n * i / jobs) for i in range(jobs + 1)]
    spec = os.path.join(tmp, 'spec.json')
    with open(spec, 'w') as f:
        json.dump({'body': body, 'sources': srcs, 'pictures': {u: files[u] for u in p['pictures']}, 'cuts': list(zip(cuts, cuts[1:])), 'fonts': FONTS}, f)
    parts = [subprocess.Popen([sys.executable, os.path.abspath(__file__), spec, str(i)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV) for i in range(jobs)]
    wav, out = os.path.join(tmp, 'sound.wav'), base + '.mp4'
    try:
        snd = audiomix.mix({'duration': p['total'], 'elements': audio}, files, wav, tmp) if audio else None
        bad = [i for i, x in enumerate(parts) if x.wait(timeout=1500)]
    finally:
        for x in parts:
            if x.poll() is None:
                x.kill()
                x.wait()
    if bad:
        raise RuntimeError(f'part {bad[0]} of {jobs} could not be drawn')
    with open(os.path.join(tmp, 'parts.txt'), 'w') as f:
        f.write(''.join(f"file '{tmp}/{i}.mp4'\n" for i in range(jobs)))
    sound = ['-f', 'wav', '-i', wav, '-map', '0:v', '-map', '1:a', '-c:a', 'aac', '-b:a', '192k'] if snd else []
    subprocess.run([*QUIET, '-y', '-f', 'concat', '-safe', '0', '-i', os.path.join(tmp, 'parts.txt'), *sound, '-c:v', 'copy', '-t', f'{n / fps:.6f}',
                    '-movflags', '+faststart', '-f', 'mp4', out], check=True, capture_output=True, timeout=600, env=ENV)
    # the file read back: as many frames as asked, on the grid, each the one that was drawn, the sound as long as the picture
    size = SMALL[0] * SMALL[1]
    asked = np.concatenate([np.fromfile(os.path.join(tmp, f'{i}.gray'), np.uint8) for i in range(jobs)]).reshape(-1, size).astype(np.int16)
    got, worst = 0, 0.0
    for b in decode(out, 'mov', f'scale={SMALL[0]}:{SMALL[1]}:flags=area,format=gray', size):
        if got < len(asked):
            worst = max(worst, float(np.abs(np.frombuffer(b, np.uint8) - asked[got]).mean()))
        got += 1
    ts = times(out, 'mov')
    drift = max(abs(t - ts[0] - i / fps) for i, t in enumerate(ts))
    film = {'ok': True, 'frames': got, 'worst': round(worst, 2), 'parts': jobs}
    if got != n or len(asked) != n or worst > WORST or drift > 0.002 or (snd and abs(snd['seconds'] - n / fps) > 0.1):
        return _answer({**film, 'ok': False, 'why': f'the file is not what was drawn: {got} of {n} frames, a frame off by {worst:.1f}, a time off by {drift:.3f} s'}, base)
    film['secs'] = round(time.time() - t0, 1)
    if p['against']:
        film['like'] = likeness(out, *open_video(files, p['against'])[:2], fps, tmp)
    return {'film': film, 'mime': 'video/mp4', 'format': 'mp4', 'width': B.w, 'height': B.h, 'seconds': round(n / fps, 3), 'bytes': os.path.getsize(out), 'path': out}


def peak(files, src):
    """How loud a clip gets, 0-1; None = it has no sound."""
    path, fmt = open_video(files, src)[:2]
    try:
        audiomix.probe(path, fmt)
    except audiomix.Refused:
        return None
    r = subprocess.run([*QUIET, '-f', fmt, '-i', path, '-map', '0:a:0', '-ac', '1', '-ar', '16000', '-f', 's16le', '-'], capture_output=True, timeout=600, env=ENV)
    if r.returncode:
        raise RuntimeError('the sound of a clip cannot be read')
    return float(np.abs(np.frombuffer(r.stdout, np.int16).astype(np.int32)).max(initial=0)) / 32768


def _answer(f, base):
    with open(base + '.json', 'w') as o:
        json.dump(f, o)
    return {'film': f, 'mime': 'application/json', 'format': 'json', 'bytes': os.path.getsize(base + '.json'), 'path': base + '.json'}


def render_safe(body, files, base):
    """render() for a batch: an error here is this item's own answer, never the end of the batch. -> the numbers the job reports + `path`"""
    try:
        return render(body, files, base)
    except (Refused, audiomix.Refused) as e:
        return _answer({'ok': False, 'why': str(e)[:300]}, base)
    except (RuntimeError, ValueError, ArithmeticError, LookupError, MemoryError, OSError, subprocess.SubprocessError) as e:
        return _answer({'ok': False, 'why': f'it failed: {str(e)[:200] if type(e) is RuntimeError else type(e).__name__}'}, base)


if __name__ == '__main__':
    with open(sys.argv[1]) as f_:
        part(json.load(f_), int(sys.argv[2]), os.path.join(os.path.dirname(sys.argv[1]), sys.argv[2]))
