"""engine/bare.py through lift.lift() on drawn videos (no media files, no network): white letters with a black line round them, over the picture itself."""
import os, subprocess, sys, tempfile, unittest
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'engine'))
sys.path.insert(0, HERE)
import bare, lift  # noqa: E402
from test_lift import GROUND, H, W, Y0, Y1, grey, letters, words  # noqa: E402

LINE = 7                                    # pixels the black line reaches from the letters
ROWS = Y0 - 120, Y1 + 120                   # the part of the frame that is compared
#         first frame, frame after the last, words
MOVES = [(4, 30, 'every morning'), (30, 60, 'and now'), (66, 78, 'so easy'), (86, 104, 'I love it'), (112, 120, 'never seen')]
BUTTONS = [(82, 87, 'so'), (87, 92, 'it')]
STANDS = [(4, 26, 'every morning'), (26, 48, 'and now'), (54, 80, 'I love it')]


def street(n):
    """A street the camera goes along, a light screen that stands, a street again; and a picture of eight frames"""
    if n < 60:
        return GROUND[n:n + H, 5 * n:5 * n + W].copy()
    if n < 86:
        return (GROUND[:H, :W] // 24 + 240).astype(np.uint8)
    return GROUND[60 - n % 4:, 400 - 5 * (n - 86):][:H, :W][::-1].copy() if n < 112 else GROUND[50:50 + H, 300:300 + W][:, ::-1].copy()


def app(n):
    """A screen of cards that stands still, and a card that comes in from below over a part of it and stays"""
    f = GROUND[:H, :W].copy()
    for y in range(40, H - 200, 230):
        for x in range(30, W - 200, 205):
            f[y:y + 200, x:x + 180] = 248
            cv2.circle(f, (x + 90, y + 95), 50, tuple(int(v) for v in GROUND[y, x]), -1, cv2.LINE_AA)
            cv2.rectangle(f, (x + 20, y + 150), (x + 160, y + 185), (40, 30, int(x * y) % 200), -1)
    if n >= 58:
        f[max(1000, 1500 - 60 * (n - 58)):1700, 560:900] = (200, 180, 240)
    return f


def wall(n):
    """A picture that stands still and has nothing white: beside white a letter with a hard shadow on one side has no edge on the other"""
    return GROUND[:H, :W] // 4 * 3


def paper(n):
    """Two white pages of a quiz, one after the other: the caption stands half over the answer of the second"""
    f = np.full((H, W, 3), 252, np.uint8)
    cv2.rectangle(f, (60, Y0 - 70), (W - 60, Y1 + 40), (215, 215, 215), 4)
    cv2.putText(f, 'US 7' if n < 30 else 'Fine, but I want more comfort', (100, Y0 - 90 if n < 30 else Y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 1.7, (20, 20, 20), 4, cv2.LINE_AA)
    return f


def printed(n):
    """The same with a line of fine print, in white with a shadow like the captions', that stands under them all the time"""
    f = wall(n).astype(np.float32)
    m = np.zeros((H, W), np.uint8)
    cv2.putText(m, 'Generative content, not a real customer', (200, Y1 + 90), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 2, cv2.LINE_AA)
    m = m[..., None].astype(np.float32) / 255
    return np.rint(f * (1 - 0.8 * np.roll(m, (2, 2), (0, 1))) * (1 - m) + 255 * m).astype(np.uint8)


def buttons(n):
    """The same, and on it for a moment each, on the captions' rows but beside them, short words in white with a black line round them"""
    f = app(n)
    for a, b, t in BUTTONS:
        if a <= n < b:
            ink, both = (np.roll(m, -300, 1) for m in letters(t, LINE))
            f = np.rint(f * (1 - both) + 255 * ink).astype(np.uint8)
    return f


def video(path, ground, frames, captions, soft=0.0, box=None, line=LINE, hard=None):
    """soft = the share of black of a shadow round the letters; box = a coloured box that stands behind a part of them; line = the black line's width; hard = how far
    down and to the right a hard shadow of the letters stands"""
    p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '30', '-i', '-',
                          '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '8', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
    cut = slice(ROWS[0], ROWS[1])
    ink = {t: [z[cut] for z in letters(t, line)] for *_, t in captions}
    dark = {t: 1 - soft * cv2.GaussianBlur(both, (0, 0), 14)[..., None] for t, (_, both) in ink.items()}
    if hard:
        dark = {t: d * (1 - 0.9 * cv2.GaussianBlur(np.roll(ink[t][0], (hard, hard), (0, 1)), (0, 0), 1.2)[..., None]) for t, d in dark.items()}
    for n in range(frames):
        f = ground(n)
        for a, b, t in captions:
            if a <= n < b:
                z = f[cut].astype(np.float32) * dark[t]
                if box:
                    z[60:170, box[0]:box[1]] = z[60:170, box[0]:box[1]] * 0.4 + np.float32((180, 90, 250)) * 0.6
                f[cut] = np.rint(z * (1 - ink[t][1]) + 255 * ink[t][0]).astype(np.uint8)
        p.stdin.write(f.tobytes())
    p.stdin.close()
    assert p.wait() == 0


def read(captions):
    """What lines.py answers about them: a little early, a little late"""
    X, Y = 1000 / W, 1000 / H
    return [[round(a / 30 + 0.05, 2), round(b / 30 - 0.05, 2), round(words(t)[0] * X, 1), round(words(t)[1] * X, 1), round(Y0 * Y, 1), round(Y1 * Y, 1), None, None, None, None, t] for a, b, t in captions]


class Bare(unittest.TestCase):
    def run_(self, ground, frames, captions, also=(), **more):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        src, out = (os.path.join(t.name, k) for k in ('s.mp4', 'o.mp4'))
        video(src, ground, frames, captions, **more)
        r = lift.lift(src, 'mov', [*read(captions), *also], out)
        made = grey(out, ROWS).astype(np.int16) if r['ok'] else None
        return r, made, grey(src, ROWS).astype(np.int16), np.stack([cv2.cvtColor(ground(n)[ROWS[0]:ROWS[1]], cv2.COLOR_BGR2GRAY) for n in range(frames)]).astype(np.int16)

    def test_letters_go_and_the_picture_comes_back_and_what_nobody_has_seen_stays(self):
        r, made, src, want = self.run_(street, 120, MOVES)
        self.assertEqual((r['ok'], r['plates'], r['bare']['pages'], r['bare']['stay'], r['bare']['shade'], r['unknown']), (True, [], 5, 0, None, 1), r)
        self.assertEqual([(round(d[0] * 30), round(d[1] * 30), d[6], d[7]) for d in r['done']], [(a, b, b - a, 0) for a, b, _ in MOVES[:4]], 'on their very frames, and not on the light screen that goes on')
        self.assertTrue(all(abs(v - LINE) <= 1.5 for v in r['bare']['line']), r['bare'])
        off = np.abs(made - want)
        for a, b, t in MOVES[:4]:
            here = off[a:b, :, words(t)[0] - 20:words(t)[1] + 20]
            self.assertLess(here.mean(), 5, t)
            self.assertLess((here > 40).mean(), 0.01, t)
        a, b, t = MOVES[4]
        self.assertLess(np.abs(made - src)[a:b].mean(), 2, 'a caption nobody has seen the picture under stays whole')
        self.assertLess(np.abs(made - src)[78:86].mean(), 2)

    def test_a_soft_shadow_goes_too_and_a_card_that_comes_in_takes_nothing_along(self):
        r, made, _, want = self.run_(app, 90, STANDS, soft=0.6)
        self.assertEqual((r['ok'], r['bare']['pages'], len(r['done'])), (True, 3, 3), r)
        self.assertAlmostEqual(r['bare']['shade']['share'], 0.6, delta=0.12)
        off = np.abs(made - want)
        for a, b, t in STANDS:
            self.assertLess(off[a:b].mean(), 4, t)
            self.assertLess((off[a:b] > 40).mean(), 0.012, t)

    def test_a_word_of_the_app_under_the_caption_is_the_one_of_this_page(self):
        captions = [(4, 26, 'and now'), (30, 48, 'every morning')]
        r, made, _, want = self.run_(paper, 60, captions)
        self.assertEqual((r['ok'], len(r['done']), 'unknown' in r), (True, 2, False), r)
        off = np.abs(made - want)
        self.assertLess((off[30:48] > 60).mean(), 0.0005, 'white paper fits on every page')

    def test_a_coloured_box_behind_the_words_is_told_and_nothing_is_touched(self):
        r, made, *_ = self.run_(app, 56, STANDS[:2], box=(420, 760))
        self.assertEqual((r['ok'], made), (False, None), r)
        self.assertGreater(r['bare'].get('rest', 1), bare.MOST, r)

    def test_letters_with_a_shadow_and_no_line_go_too(self):
        small = [[0.0, 3.0, 185, 780, 1000 * (Y1 + 66) / H, 1000 * (Y1 + 96) / H, None, None, None, None, 'Generative content, not a real customer']]
        for name, ground, also, more in (('soft', app, (), {'soft': 0.6}), ('hard', wall, (), {'hard': 5}), ('both, over fine print', printed, small, {'soft': 0.6, 'hard': 5})):
            with self.subTest(name):
                r, made, _, want = self.run_(ground, 90, STANDS, also=also, line=0, **more)
                self.assertEqual((r['ok'], r['bare'].get('soft'), r['bare']['pages']), (True, True, 3), r)
                self.assertEqual([(round(d[0] * 30), round(d[1] * 30)) for d in r['done']], [(a, b) for a, b, _ in STANDS], r)
                self.assertLess(r['bare']['rest'], 0.02, r)
                off = np.abs(made - want)
                for a, b, t in STANDS:
                    self.assertLess(off[a:b].mean(), 4, t)
                    self.assertLess((off[a:b] > 40).mean(), 0.012, t)

    def test_letters_without_a_line_leave_the_ones_with_one_as_they_were(self):
        """The second search begins only where the first gives nothing"""
        with mock.patch.object(bare, 'cast_of', side_effect=AssertionError('not asked for')):
            self.assertTrue(self.run_(app, 90, STANDS, soft=0.6)[0]['ok'])

    def test_a_look_that_only_a_few_of_the_captions_have_is_not_theirs(self):
        """Seven round buttons of an app were the "captions" of a video, and its 64 real ones stayed"""
        also = [[a / 30, b / 30, 1000 * (words(t)[0] - 300) / W, 1000 * (words(t)[1] - 300) / W, 1000 * Y0 / H, 1000 * Y1 / H, None, None, None, None, t] for a, b, t in BUTTONS]
        r, made, _, want = self.run_(buttons, 92, STANDS, also=also, line=0, soft=0.6)
        self.assertEqual((r['ok'], r['bare'].get('soft'), r['bare']['pages']), (True, True, 3), r)
        self.assertLess(np.abs(made - want)[82:].mean(), 3, 'the buttons stay')
        with mock.patch.object(bare, 'MANY', 1.01):
            r = self.run_(buttons, 92, STANDS, also=also, line=0, soft=0.6)[0]
        self.assertEqual((r['ok'], r['bare']['why']), (False, 'only a few of the captions have this look'), r)


class Steady(unittest.TestCase):
    """What was filled frame by frame is held still over time, in the light of each frame"""
    def steadied(self, light, slips={}):
        h, w, fill = 64, 96, lift.Fill.__new__(lift.Fill)
        fill.F = [[np.full((h, w), v, np.uint8), *(np.full((h // 2, w // 2), 128, np.uint8) for _ in 'UV')] for v in light]
        for n, v in slips.items():
            fill.F[n][0][24:40, 32:64] = v
        fill.cv2, fill.H, fill.W, fill.page = cv2, h, w, mock.Mock(turns=lambda n: False)
        fill.to = {way: [np.zeros((h // 4, w // 4, 2), np.int16) for _ in light] for way in (1, -1)}
        fill.grid = np.stack(np.meshgrid(np.arange(w // 4, dtype=np.float32), np.arange(h // 4, dtype=np.float32)), -1)
        M = np.zeros((h, w), bool)
        M[24:40, 32:64] = True
        fill.steady(mock.Mock(on=list(range(len(light)))), [0, w, 0, h], [0, w, 0, h], M, M[::2, ::2])
        return [int(f[0][30, 40]) for f in fill.F]

    def test_a_frame_that_was_filled_otherwise_is_like_the_ones_round_it(self):
        self.assertEqual(self.steadied([100] * 9, {4: 140}), [100] * 9)

    def test_while_the_light_rises_each_frame_keeps_its_own(self):
        light = [100, 100, 100, 115, 130, 145, 160]
        self.assertEqual(self.steadied(light), light)


if __name__ == '__main__':
    unittest.main()
