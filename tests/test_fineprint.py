"""engine/fineprint.py on the drawn picture of test_lift.py (no media files, no network): a legal line over captions on see-through plates.

The way it works was checked by eye on the lines of 25 real 9:16 videos (2026-12-25): shoes, floors, hands and app screens came back under them. These
tests pin what that rests on: which light pixels are taken for the line, on which frames it stands, and that nothing else changes."""
import importlib.util, os, subprocess, sys, tempfile, time, unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_lift as T  # noqa: E402  (its drawn picture; it sets the paths of engine and worker)
import fineprint, heal, lift, media_job, sweep  # noqa: E402

W, H, N, WORDS = T.W, T.H, T.N, 'Actor portrayal, not a real customer'
PAGES = [(4, 36, 'every morning', T.SHARE), (36, 70, 'and now', T.SHARE), (98, 126, 'and now', T.SHARE)]
FROM, TO, RISE = 12, 118, 6         # the frames the line stands on, and how many of them it needs to be whole
BADGE = 420, 1372, 660, 1450        # a white plate with a dark word on it right under the line: x0, y0, x1, y1


def plain(n):
    """T.bare without its line"""
    f = T.GROUND[n // 4:n // 4 + H, 3 * n:3 * n + W]
    return f.copy() if n < T.CUTS[0] else np.maximum(f[::-1, ::-1] // 12, 1) + 226 if n < T.CUTS[1] else f[::-1, ::-1].copy()


def there(n):
    return min(1.0, (n - FROM + 1) / RISE) if FROM <= n < TO else 0.0


def badge(f):
    x0, y0, x1, y1 = BADGE
    cv2.rectangle(f, (x0, y0), (x1, y1), (255,) * 3, -1)
    cv2.putText(f, 'BRAND', (x0 + 40, y1 - 24), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20,) * 3, 5, cv2.LINE_AA)
    return f


def write(path, draw, count):
    p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '30', '-i', '-',
                          '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '8', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
    for n in range(count):
        p.stdin.write(draw(n).tobytes())
    p.stdin.close()
    assert p.wait() == 0


def video(path):
    def draw(n):
        f = plain(n)
        for a, b, text, share in PAGES:
            if a <= n < b:
                f = (f * (1 - T.cover(text) * (1 - share))).round().astype(np.uint8)
        s = there(n)
        if s:
            f = cv2.addWeighted(T.printed(f.copy()), s, f, 1 - s, 0)
        for a, b, text, _ in PAGES:
            if a <= n < b:
                own, both = T.letters(text, 0)
                f = (f * (1 - both) + 255 * own).round().astype(np.uint8)
        return badge(f)
    write(path, draw, N)


# a first picture that stands still, with other words in dark letters a little higher; then the line for longer than anybody says
DARK, STILL, WHITE, COUNT, GONE = 'Brand names belong to their owners', 45, 88, 112, 104


def scene(n):
    if WHITE <= n < GONE:
        return np.full((H, W, 3), 252, np.uint8)            # an app's empty screen
    return 215 + T.GROUND[40:40 + H, 100:100 + W] // 7 if n < STILL else T.GROUND[(n - STILL) // 3:(n - STILL) // 3 + H, 5 * (n - STILL):5 * (n - STILL) + W].copy()


def two(n):
    f = scene(n)
    if n < STILL:
        return cv2.putText(f.copy(), DARK, (230, 1330), cv2.FONT_HERSHEY_SIMPLEX, 1, (12,) * 3, 2, cv2.LINE_AA)
    return T.printed(f) if n < GONE else f


class Read(unittest.TestCase):
    """A test of the whole way: the words are read by the real reader, installed for it as in a job, only where SWEEP_READER is set"""
    @classmethod
    def setUpClass(cls):
        if not importlib.util.find_spec('rapidocr'):
            if cls is Read or not os.environ.get('SWEEP_READER'):
                raise unittest.SkipTest('the real reader is installed only where SWEEP_READER is set')
            Read.kept = tempfile.TemporaryDirectory()
            unittest.addModuleCleanup(Read.gone)
            sys.path.append(sweep._packages(Read.kept.name))

    @staticmethod
    def gone():
        """The next test file must not find the reader here: what it starts as a program of its own would look for it in vain"""
        sys.path[:] = [p for p in sys.path if not p.startswith(Read.kept.name)]
        for m in [m for m in sys.modules if m.split('.')[0] == 'rapidocr']:
            del sys.modules[m]
        Read.kept.cleanup()


class Print(Read):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.t = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.t.cleanup)
        cls.src, cls.out = (os.path.join(cls.t.name, k) for k in ('s.mp4', 'o.mp4'))
        video(cls.src)
        other = {'rows': [100, 180], 'times': [[0.5, 3.8]], 'text': 'Generative AI content. Results may vary'}
        cls.r = lift.lift(cls.src, 'mov', T.read(PAGES), cls.out, ask=[{'rows': [670, 720], 'times': [[0.7, 3.8]], 'text': WORDS + '. Results may vary.'}, other])

    def test_the_line_is_read_and_its_time_is_told_to_the_frame(self):
        r, = self.r['print']['lines']
        self.assertEqual((heal.LIMITS['frames'] <= r['samples'], r['text']), (True, WORDS), r)
        (a, b), = r['shown']
        self.assertTrue(FROM <= round(a * 30) <= FROM + 1, 'its first tenth cannot be told from nothing')
        self.assertEqual(round(b * 30), TO)
        self.assertTrue(685 < r['rows'][0] < 692 and 706 < r['rows'][1] < BADGE[1] / H * 1000, r)

    def test_every_ask_has_its_answer(self):
        own, none = self.r['print']['asked']
        self.assertEqual((own['ok'], own['lines'], 0.6 < own['cover'] < 0.85, 'rest' in own), (True, [0], True, False), 'the asked text has two words more')
        self.assertEqual(none, {'ok': False, 'lines': [], 'cover': 0.0, 'why': 'nobody reads it there'})

    def test_the_picture_comes_back_under_captions_and_line(self):
        self.assertEqual((self.r['ok'], len(self.r['done'])), (True, 3), self.r)
        rows = T.Y0 - T.PAD[1], BADGE[1] - 4
        a, s = (T.grey(p, rows).astype(np.int16) for p in (self.out, self.src))
        self.assertEqual(len(a), N)
        want = np.stack([cv2.cvtColor(plain(n)[rows[0]:rows[1]], cv2.COLOR_BGR2GRAY) for n in range(N)]).astype(np.int16)
        at = slice(1326 - rows[0], None), slice(228, 728)
        for f, l in ((FROM + RISE, 72), (72, 98), (98, TO)):        # a street, a light screen, a street
            off, was = (np.abs(v - want)[f:l][(slice(None), *at)] for v in (a, s))
            self.assertLess(off.mean(), 0.25 * was.mean() if f != 72 else 2.0, (f, was.mean()))
            self.assertLess((off > 40).mean(), 0.004, f)
        fading = np.abs(a - want)[FROM:FROM + RISE][(slice(None), *at)]
        self.assertLess((fading > 60).mean(), 0.01)
        same = np.abs(a - s)[[*range(0, FROM - 2), *range(TO + 2, N)]][(slice(None), *at)]
        self.assertLess(same.mean(), 2, 'before and after it nothing changes')

    def test_a_white_plate_with_a_word_right_under_it_is_no_letter(self):
        x0, y0, x1, y1 = BADGE
        a, s = (T.grey(p, (y0, y1)).astype(np.int16)[:, :, x0:x1] for p in (self.out, self.src))
        self.assertLess(np.percentile(np.abs(a - s), 99.9), 25)
        self.assertLess(np.abs(a - s).mean(), 1)

    def test_a_line_alone_is_reason_enough_for_a_file(self):
        out = os.path.join(self.t.name, 'alone.mp4')
        r = lift.lift(self.src, 'mov', [], out, ask=[{'rows': [670, 720], 'times': [[0.7, 3.8]], 'text': WORDS}])
        self.assertEqual((r['ok'], r['print']['asked'][0]['ok'], r['print']['asked'][0]['cover']), (False, True, 1.0), r)
        a, s = (T.grey(p, (T.Y0, T.Y1)) for p in (out, self.src))
        self.assertLess(np.abs(a.astype(np.int16) - s).mean(), 2, 'the captions stay')

    def test_words_that_stay_are_told_with_their_time_and_there_is_no_file(self):
        out = os.path.join(self.t.name, 'none.mp4')
        r = lift.lift(self.src, 'mov', [], out, ask=[{'rows': [670, 720], 'times': [[2, 2.5]], 'text': WORDS}])
        got, = r['print']['asked']
        self.assertEqual((r['ok'], r['why'], r['print']['lines'], got['ok'], got['why'], os.path.exists(out)), (False, 'no lines in the bands', [], False, 'only 16 frames show the line', False), r)
        self.assertEqual(got['rest'], [[2.0, 2.533]])


class TwoLines(Read):
    """768 and 43 of the real ones: the first picture has a line of its own, and the asked times and rows are a guess"""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.t = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.t.cleanup)
        cls.src, cls.out = (os.path.join(cls.t.name, k) for k in ('s.mp4', 'o.mp4'))
        write(cls.src, two, COUNT)
        cls.r = lift.lift(cls.src, 'mov', [], cls.out, ask=[{'rows': [630, 660], 'times': [[0, 1.5]], 'text': DARK}, {'rows': [740, 760], 'times': [[1.5, 2.9]], 'text': WORDS}])

    def test_both_are_found_where_and_while_they_stand(self):
        by = {l['text']: l for l in self.r['print']['lines']}
        self.assertEqual(set(by), {DARK, WORDS}, self.r)
        self.assertEqual([[round(v * 30) for v in by[t]['shown'][0]] for t in (DARK, WORDS)], [[0, STILL], [STILL, GONE]], 'the second one stands longer than was said')
        self.assertEqual([len(l['shown']) for l in by.values()], [1, 1])
        self.assertTrue(all(q['ok'] and q['cover'] >= 0.95 for q in self.r['print']['asked']), self.r)

    def test_dark_letters_go_too_and_a_still_picture_is_painted_only_under_them(self):
        rows = 1290, 1360
        a, s = (T.grey(p, rows).astype(np.int16)[5:STILL - 5].mean(0) for p in (self.out, self.src))
        want = cv2.cvtColor(scene(0)[rows[0]:rows[1]], cv2.COLOR_BGR2GRAY).astype(np.int16)
        ink = np.abs(s - want) > 60
        self.assertGreater(ink.sum(), 1500)
        self.assertLess(np.abs(a - want)[ink].mean(), 6)
        text = slice(16, 48), slice(228, 800)
        self.assertLess((np.abs(a - s) > 3)[text].mean(), 0.6, 'the picture between the letters is not touched')

    def test_an_even_ground_keeps_nothing_of_the_letters(self):
        a, s = (T.grey(p, (1290, 1360)).astype(np.int16)[WHITE + 1:GONE - 1] for p in (self.out, self.src))
        self.assertGreater((np.abs(s - 252) > 30).mean(), 0.015)
        self.assertLess((np.abs(a - 252) > 4).mean(), 0.0005)

    def test_after_its_last_frame_nothing_changes(self):
        a, s = (T.grey(p, (1290, 1360)).astype(np.int16)[GONE + 1:] for p in (self.out, self.src))
        self.assertLess(np.abs(a - s).mean(), 2)


class Parts(unittest.TestCase):
    def test_which_lines_are_the_print(self):
        light = np.zeros((300, 1080), bool)
        light[:, ::6] = True                    # letters fill a sixth of their lines
        line = lambda y, text, x=200, w=600, h=30: [x, y, x + w, y + h, text]
        asked = 'Generative AI content. Actor portrayal, not a real customer. All trademarks belong to their owners.'
        a, b, c = line(100, 'GenerativeAl content. Actor portrayal -'), line(136, 'not a realcustomer. All trademarks'), line(172, 'belong to their owners.', 380, 240)
        got = lambda *lines, on=light: [l[4] for l in fineprint.pick(list(lines), [asked], on)[0]]
        self.assertEqual(got(c, a, b), [a[4], b[4], c[4]], 'from top to bottom, whatever the reader takes for one another')
        self.assertEqual(fineprint.pick([a, b, c], [asked], light)[1], 1.0)
        self.assertLess(fineprint.pick([a], [asked], light)[1], 0.45)
        self.assertEqual(got(a, b, line(172, 'Includes synthetic performer.', 300, 400)), [a[4], b[4], 'Includes synthetic performer.'], 'a line of the same print the caller did not read')
        self.assertEqual(got(a, b, line(240, 'BRAND', 420, 200, 60), line(280, 'Outfits'), line(20, 'Shop the look')), [a[4], b[4]], 'other words of the screen')
        self.assertEqual(got(line(100, 'Outfits'), line(136, 'THIS AMAZON CAPSULE')), [])
        shown = line(20, 'Sample outfit shown.')
        self.assertEqual([l[4] for l in fineprint.pick([shown, line(200, 'Outfits')], ['Sample outfit shown. Prices vary'], light)[0]], [shown[4]], 'a word of it elsewhere on the screen')
        dark = light.copy()
        dark[136:166] = False
        self.assertEqual(got(a, b, on=dark), [a[4]], 'no light in it: a dark word')
        full = light.copy()
        full[100:130, 200:800] = True
        self.assertEqual(got(a, b, on=full), [b[4]], 'light all over: a plate with dark words')

    def test_a_pixel_nobody_touches_keeps_its_bytes(self):
        r = np.random.default_rng(1)
        for lo in (16, 0):
            V = {'lo': lo}
            P = [r.integers(lo, 235 + (20 if not lo else 0), s, dtype=np.uint8) for s in ((40, 60), (20, 30), (20, 30))]
            keep, f, at = [p.copy() for p in P], fineprint.rgb(P, V), np.arange(5 * 60 + 4, 5 * 60 + 9)
            fineprint.put(P, f, at, V)
            for p, q in zip(P, keep):
                self.assertLessEqual(np.abs(p.astype(int) - q).max(), 1)
            f.reshape(-1, 3)[at] += 60
            fineprint.put(P, f, at, V)
            moved = [np.argwhere(np.abs(p.astype(int) - q) > 1) for p, q in zip(P, keep)]
            self.assertTrue(len(moved[0]) and all(y == 5 and 4 <= x < 9 for y, x in moved[0]))

    def test_the_fill_is_the_models(self):
        r = np.random.default_rng(2)
        f, m = r.random((60, 90, 3)).astype(np.float32) * 255, np.zeros((60, 90), bool)
        m[20:36, 10:80] = True
        at, free = np.flatnonzero(m), (~m).astype(np.float32)
        self.assertLess(np.abs(fineprint.fill(f, free, at) - heal._fill(f, free).reshape(-1, 3)[at]).max(), 1)

    def test_white_letters_pass_through_white(self):
        # a halo beside the letters of a sharpened video was taken for shadow, and faint letters for see-through ones: their shape came back on dark grounds
        k = np.zeros((60, 400), np.float32)
        for x in range(20, 380, 12):
            k[24:40, x:x + 5] = 1
        near = heal._blur(k[None], 1.0)[0]
        share = near + 1.2 * (near - heal._blur(near[None], 1.5)[0])                 # letters of white, sharpened: over 1 inside, under 0 beside them
        r = np.random.default_rng(3)
        level = lambda n: 150 + 60 * np.sin(n / 3) + 12 * np.sin(np.arange(400) / 40 + n)[None]     # the frames it is learned from are light ones
        seen = lambda g: np.clip(g * (1 - share) + 255 * share + r.normal(0, 3, share.shape), 0, 255)
        F = np.repeat(np.stack([seen(np.broadcast_to(level(n), share.shape)) for n in range(60)])[..., None], 3, 3).astype(np.uint8)
        m = heal._model(F, share > 0.8, 1.0, (False, False), (24, 40, 2000))
        self.assertNotIn('why', m)
        beside, real = (m['L'] == 0) & m['M'] & (share[m['a']:m['b']] < -0.05), share[m['a']:m['b']]
        self.assertGreater(beside.sum(), 100)
        self.assertLess(np.abs((1 - m['S']) - real)[beside].mean(), 0.03)
        self.assertLess(np.abs((1 - m['S']) - np.minimum(real, 1))[m['L']].mean(), 0.05)

    def test_a_dark_word_of_a_white_screen_stays_under_the_letters(self):
        # 3153 (2026-12-25): the app's «Hourglass» stood right under three lines of the print, next to nothing of it showed beside the letters, and it was painted white
        k = np.zeros((60, 400), np.float32)
        for x in range(20, 380, 9):
            k[24:40, x:x + 4] = 1
        share, r = heal._blur(k[None], 1.0)[0], np.random.default_rng(5)
        level = lambda n: 110 + 70 * np.sin(n / 3) + 12 * np.sin(np.arange(400) / 40 + n)[None]
        seen = lambda g: np.repeat(np.clip(g * (1 - share) + 255 * share + r.normal(0, 3, share.shape), 0, 255)[..., None], 3, -1).astype(np.uint8)
        L = fineprint.Line(heal._model(np.stack([seen(np.broadcast_to(level(n), share.shape)) for n in range(60)]), share > 0.8, 1.0, (False, False), (24, 40, 2000)), 0)
        word = np.full(share.shape, 250, np.float32)
        for x in range(104, 200, 9):
            word[26:38, x:x + 4] = 20                                       # its strokes: half under a letter's edge, half in the narrow gap beside it
        for name, ground in ('word', word), ('white', np.full_like(word, 250)):
            got = L.clean(seen(ground)[L.top:L.top + L.h].astype(np.float32)).mean(-1)
            off = np.abs(got - ground[L.top:L.top + L.h])[share[L.top:L.top + L.h] < 0.4]
            self.assertLess((off > 60).mean(), 0.01, name)

    def test_every_frame_is_judged_with_those_round_it(self):
        def judged(g, like=0.9, near=range(0, 200), fps=30):
            L = object.__new__(fineprint.Line)
            L.near = set(near)
            L.decide([(v, like if v is None or v > 0.05 else 0.0) for v in g], fps)
            return L.runs, L.part
        up = [round(i / 60, 3) for i in range(60)]
        runs, part = judged([0.0] * 10 + up + [1.0] * 60 + [0.0] * 5)
        self.assertEqual(runs, [[16, 130]], 'a slow fade: from a tenth of its strength on')
        self.assertTrue(abs(part[40] - 0.5) < 0.03 and part[70] == part[129] == 1.0 and 9 not in part and 130 not in part)
        runs, part = judged([0.0] * 5 + [0.95] * 40 + [0.7] * 40 + [0.0] * 5)
        self.assertEqual((runs, {part[i] for i in range(5, 85)}), ([[5, 85]], {1.0}), 'on a light ground it reads low, and is whole all the same')
        runs, part = judged([0.0] * 5 + [1.0] * 30 + [0.6, 0.45, 0.3, 0.15] + [0.0] * 5)
        self.assertEqual((runs, [part[i] for i in range(34, 39)]), ([[5, 39]], [1.0, 0.6, 0.45, 0.3, 0.15]), 'a fade of four frames')
        self.assertEqual(judged([1.0] * 20 + [0.0] * 2 + [1.0] * 20)[0], [[0, 42]], 'a flash in the middle')
        self.assertEqual(judged([1.0] * 20 + [0.0] * 9 + [1.0] * 20)[0], [[0, 20], [29, 49]])
        self.assertEqual(judged([1.0] * 20 + [None] * 40 + [1.0] * 20)[0], [[0, 80]], 'it could not be seen there')
        runs, part = judged([1.0] * 20 + [None] * 9)
        self.assertEqual((runs, len(part)), ([[0, 20]], 29))
        far = lambda n, g=1.0: judged([1.0] * 20 + [0.0] * 60 + [g] * n + [0.0] * 5, near=range(0, 40))[0]
        self.assertEqual((far(30), far(3), far(30, 0.55)), ([[0, 20], [80, 110]], [[0, 20]], [[0, 20]]), 'far from its time it is asked for more')

    def test_a_line_that_can_still_be_read_was_not_taken_off(self):
        # black words on a drawing that stands still (2026-12-25): the model left 23 % of them, every word still legible, and called it done
        def why(after, trace=0.0):
            L, r = object.__new__(fineprint.Line), np.random.default_rng(4)
            M = np.zeros((60, 200), bool)
            M[20:36, 20:180:6] = True
            L.m = {'M': M}
            L.strength, L.stands = (lambda f: (1.0, 0.9)), (lambda g, like: True)
            L.clean = lambda f, tell=False: (f + (trace * M)[..., None], after)
            return fineprint.tried(L, r.integers(90, 110, (40, 60, 200, 3), dtype=np.uint8), 1.0)
        self.assertIsNone(why(0.03))
        self.assertIn('23 % of the line', why(0.23))
        self.assertIn('leave a trace', why(0.0, 20.0))

    def test_what_goes_wrong_with_the_line_costs_no_caption(self):
        F, learn = [None] * 100, fineprint.learn
        told = lambda until: lift._prints('x.mp4', 'mp4', {'fps': 30}, [{}], F, 0, 1, until)
        self.assertEqual(told(time.time() + 20), ([], {'print': {'lines': [], 'asked': [], 'why': 'no time left for it'}}))
        try:
            fineprint.learn = lambda *a: 1 / 0
            self.assertEqual(told(time.time() + 1000), ([], {'print': {'lines': [], 'asked': [], 'why': 'it failed: ZeroDivisionError'}}))
        finally:
            fineprint.learn = learn

    def test_what_an_ask_may_hold(self):
        good = {'lift': 1, 'source': T.S, 'bands': [[0, 3, 400, 600]], 'print': [{'rows': [700, 800], 'times': [[0, 3.5], [5, 9]], 'text': WORDS}]}
        ask = lambda **k: {**good, 'print': [{**good['print'][0], **k}]}
        for b in good, {**good, 'print': []}, {**good, 'bands': []}, {**good, 'print': good['print'] * 60}, {**good, 'keep': [[1, 2]]}:
            self.assertEqual(media_job.batch_plan({'items': [{'k': 'lift1', 'body': b}]})[0][:2], ('lift1', 'lift'))
        for b in ({**good, 'print': [], 'bands': []}, {**good, 'print': good['print'] * 61}, {**good, 'print': WORDS}, ask(rows=[800, 700]), ask(rows=[700]), ask(times=[]), ask(times=[[3, 2]]),
                  ask(times=[[0, True]]), ask(text=5), ask(text='x' * 1501), ask(more=1), {**good, 'print': [{'rows': [700, 800], 'text': WORDS}]}):
            with self.assertRaises(Exception, msg=b):
                media_job.batch_plan({'items': [{'k': 'lift1', 'body': b}]})


if __name__ == '__main__':
    unittest.main()
