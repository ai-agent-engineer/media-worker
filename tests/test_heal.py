"""engine/heal.py on a drawn video (no media files, no network): a fixed white line with a shadow over a ground that changes.

The engine itself was checked by eye on three real app screens (2026-12-23, the caller's localizations of 9:16 videos: the size
picker, a style quiz and a card grid behind three rows of legal text): the words, buttons and clothes under the line came back.
These tests pin what that rests on: the exact math at the letters' edges, the even crop row, and every case it must leave alone."""
import json, os, subprocess, sys, tempfile, unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'engine'))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'worker'))
import heal, media_job  # noqa: E402

FPS, W, H, N = 30, 360, 640, 90          # 3 s
URL = 'https://v3b.fal.media/files/x/clip.mp4'
LINE = (500, 511)                        # the rows the drawn letters stand on


def ground(n, kind):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    if kind == 'white':
        g = np.full((H, W), 252.0)       # as light as the letters
    else:                                # cards of other tones that pass behind the line, a scene change each 0.5 s
        step = n // 15
        g = 60 + 150 * (((x + 25 * step + n) // 60 + step) % 2) + 20 * np.sin(y / 30 + step)
    return np.repeat(g[..., None], 3, 2) * np.array([1.0, 0.95, 0.9])


def letters(step=9):
    """Bars and rings two pixels thick, as fine print is, with soft edges; alpha of the white and of the shadow under it."""
    a = np.zeros((H, W), np.float32)
    for i, x in enumerate(range(40, 320, step)):
        a[LINE[0]:LINE[1], x:x + 2] = 1
        a[LINE[0] + (i % 3) * 4:LINE[0] + (i % 3) * 4 + 2, x:x + 6] = 1
    soft = heal._blur(a[None], 0.5)[0]
    sh = np.zeros_like(a)
    sh[1:, 1:] = heal._blur(a[None], 0.8)[0][:-1, :-1]
    return np.clip(soft * 1.15, 0, 1)[..., None], 0.8 * np.clip(sh, 0, 1)[..., None]


def video(path, kind='cards', shown=lambda n: True, wide=0.0, opacity=1.0, fat=0, bar=False, second=0):
    """wide = the darkness of a soft shadow far round the letters, opacity = of the letters, fat = more px per stroke, bar = a black bar of the
    app that stands under the line for half a second, second = a second paragraph so many rows below the first."""
    wa, sa = letters(20 if fat else 9)
    if second:
        wa, sa = (np.maximum(v, np.roll(v, second, 0)) for v in (wa, sa))
    if fat:
        solid = heal._grow(wa[..., 0] > 0.6, 0, fat, 0, 0)
        wa = np.clip(heal._blur(solid[None].astype(np.float32), 0.5)[0] * 1.15, 0, 1)[..., None]
        sa = 0.4 * np.roll(wa, (1, 1), (0, 1))
    far = wide * heal._blur(wa[None, ..., 0], 3.0)[0][..., None]
    clean = np.stack([ground(n, kind) for n in range(N)])
    if bar:
        clean[40:55, LINE[0] + 2:LINE[0] + 9, 120:240] = 4
    fr = np.stack([(g * (1 - far) * (1 - sa)) * (1 - opacity * wa) + 255 * opacity * wa if shown(n) else g for n, g in enumerate(clean)])
    p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-crf', '8', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
    p.communicate(np.clip(fr + 0.5, 0, 255).astype(np.uint8).tobytes())
    return clean


def body(**kw):
    return {'heal': 1, 'source': URL, 'times': [[0, 3]], 'out': [[0.5, 2.0]], 'rows': [700, 900], **kw}


class Heal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.d = cls.dir.name
        cls.src = os.path.join(cls.d, 'src.mp4')
        cls.clean = video(cls.src)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def run_it(self, b, src=None, name='o'):
        r = heal.render_safe(b, {URL: src or self.src}, os.path.join(self.d, name))
        return r, r['heal']

    def strip(self, r):
        return heal._decode(r['path'], 'mov', 0, r['seconds'], (0, 0, r['width'], r['height'])).astype(np.float32)

    def test_the_ground_comes_back_and_the_strip_says_where_it_goes(self):
        r, h = self.run_it(body())
        self.assertTrue(h['ok'], h)
        self.assertEqual((r['mime'], h['t0'], h['t1'], h['frames'], h['healed']), ('video/mp4', 0.5, 2.0, 45, 45))
        self.assertEqual(h['size'], [W, H])
        y0, y1, x0, x1 = (round(v) for v in (h['rows'][0] / 1000 * H, h['rows'][1] / 1000 * H, h['cols'][0] / 1000 * W, h['cols'][1] / 1000 * W))
        self.assertTrue(y0 < LINE[0] and LINE[1] < y1 <= LINE[1] + 12 and x0 < 40 and x1 > 318, h)
        self.assertEqual((y0 % 2, y1 % 2, x0 % 2, x1 % 2, y1 - y0, x1 - x0), (0, 0, 0, 0, r['height'], r['width']))
        got, want = self.strip(r), self.clean[15:60, y0:y1, x0:x1]
        seen = heal._decode(self.src, 'mov', 0.49, 1.5, (0, 0, W, H)).astype(np.float32)[:45, y0:y1, x0:x1]
        self.assertEqual(len(got), 45)
        before, after = np.abs(seen - want).mean(), np.abs(got - want).mean()
        self.assertLess(after, 0.15 * before, f'{before:.1f} -> {after:.1f}')
        self.assertLess(h['left'], 0.1)

    def test_an_odd_first_row_does_not_shift_the_letters(self):
        # ffmpeg moves an odd crop row of a 4:2:0 frame up by one: the model and the frames then sat a pixel apart
        for y0 in (700.0, 701.6, 703.2):
            r, h = self.run_it(body(rows=[y0, 900]), name='odd')
            self.assertTrue(h['ok'] and h['left'] < 0.1, (y0, h))

    def error(self, r, h, clean, n0):
        y0, y1, x0, x1 = (round(v) for v in (h['rows'][0] / 1000 * H, h['rows'][1] / 1000 * H, h['cols'][0] / 1000 * W, h['cols'][1] / 1000 * W))
        got = self.strip(r)
        return np.abs(got - clean[n0:n0 + len(got), y0:y1, x0:x1]).mean((1, 2, 3)), y1 - y0

    def test_a_wide_soft_shadow_goes_with_the_letters(self):
        # 3080: a shadow that reached far past the letters stayed as a grey patch on a white app screen
        src = os.path.join(self.d, 'wide.mp4')
        clean = video(src, wide=0.8)
        r, h = self.run_it(body(), src, 'wide')
        self.assertTrue(h['ok'], h)
        err, rows = self.error(r, h, clean, 15)
        self.assertGreater(rows, 18)                   # the strip holds the shadow too
        self.assertLess(err.mean(), 6)
        none = self.run_it(body(), name='narrow')[1]
        self.assertLess(none['rows'][1] - none['rows'][0], h['rows'][1] - h['rows'][0])      # no wide shadow, no wide strip

    def test_a_second_paragraph_goes_with_the_first(self):
        # 3438: «… Results may vary.», an empty line, «Sample outfit shown …»: only the first paragraph was taken off, so the caller blurred both
        src = os.path.join(self.d, 'two.mp4')
        clean = video(src, second=28)
        r, h = self.run_it(body(), src, 'two')
        self.assertTrue(h['ok'], h)
        err, rows = self.error(r, h, clean, 15)
        self.assertGreater(rows, 39)
        self.assertLess(err.mean(), 6)

    def test_the_rows_of_the_line(self):
        def mask(*blocks):
            m = np.zeros((400, 300), bool)
            for a, b, w in blocks:
                m[a:b, 20:20 + w] = True
            return m
        two = ((100, 120, 200), (128, 148, 90))                                       # two lines of one paragraph
        self.assertEqual(heal._line(mask(*two), 1.0)[:2], (100, 148))
        self.assertEqual(heal._line(mask(*two, (190, 210, 150), (218, 238, 60)), 1.0)[:2], (100, 238))     # an empty line, then the next one
        self.assertEqual(heal._line(mask((58, 78, 80), *two), 1.0)[:2], (58, 148))                           # the paragraph above
        self.assertEqual(heal._line(mask(*two, (205, 225, 150)), 1.0)[:2], (100, 148))                      # too far away
        self.assertEqual(heal._line(mask(*two, (180, 220, 60)), 1.0)[:2], (100, 148))                       # letters twice as tall: not the print
        self.assertEqual(heal._line(mask(*two, (180, 200, 4)), 1.0)[:2], (100, 148))                        # a few light pixels, not a paragraph

    def test_letters_one_can_see_through_show_what_is_under_them(self):
        # 1811: letters at 78 % over the black bar at the foot of a phone screen; filled from beside, the bar was gone
        src = os.path.join(self.d, 'glass.mp4')
        clean = video(src, opacity=0.78, fat=5, bar=True)
        r, h = self.run_it(body(), src, 'glass')
        self.assertTrue(h['ok'], h)
        y, x = LINE[0] + 5 - round(h['rows'][0] / 1000 * H), 180 - round(h['cols'][0] / 1000 * W)
        self.assertLess(self.strip(r)[30:36, y, x - 50:x + 50].mean(), 15)      # frames 45-50: the bar is there, end to end
        self.assertLess(self.error(r, h, clean, 15)[0].mean(), 5.2)

    def test_rows_that_miss_the_line_are_widened_once(self):
        # 906, 1593: the caller's box sat 90 thousandths too low, half of the line was in the rows, and the strip came out as an empty file
        whole = self.run_it(body(), name='whole')[1]
        for rows in ([786, 990], [600, 790], [810, 990]):
            r, h = self.run_it(body(rows=rows), name='off')
            self.assertTrue(h['ok'], (rows, h))
            self.assertEqual((h['rows'], h['cols']), (whole['rows'], whole['cols']), rows)
            self.assertEqual(len(self.strip(r)), 45)

    def test_a_frame_without_the_line_is_passed_on_untouched(self):
        src = os.path.join(self.d, 'gone.mp4')
        clean = video(src, shown=lambda n: n < 60)
        r, h = self.run_it(body(times=[[0, 1.95]], out=[[1.5, 2.5]]), src, 'gone')
        self.assertTrue(h['ok'], h)
        self.assertEqual((h['frames'], h['healed']), (30, 15))
        y0, y1, x0, x1 = (round(v) for v in (h['rows'][0] / 1000 * H, h['rows'][1] / 1000 * H, h['cols'][0] / 1000 * W, h['cols'][1] / 1000 * W))
        self.assertLess(np.abs(self.strip(r)[16:] - clean[61:75, y0:y1, x0:x1]).mean(), 3)

    def test_what_cannot_be_told_from_its_ground_is_left_alone(self):
        white = os.path.join(self.d, 'white.mp4')
        video(white, 'white')
        bare = os.path.join(self.d, 'bare.mp4')
        video(bare, shown=lambda n: False)
        for src, b in ((white, body()), (bare, body()), (self.src, body(rows=[100, 300])), (self.src, body(times=[[0, 0.3]])), (self.src, body(times=[[50, 60]]))):
            r, h = self.run_it(b, src, 'no')
            self.assertFalse(h['ok'], b)
            with open(r['path']) as f:
                self.assertEqual((r['mime'], json.load(f)), ('application/json', h))

    def test_a_bad_body_is_refused_before_anything_is_downloaded(self):
        for b in (body(heal=2), body(more=1), body(source='http://x/a.mp4'), body(rows=[900, 700]), body(out=[]), body(out=[[0, 60]]), body(times=[[2, 1]]),
                  body(times=[[0, True]]), body(times=[[0, float('nan')]])):
            with self.assertRaises(media_job.audiomix.Refused, msg=str(b)):
                media_job.batch_plan({'items': [{'k': 'heal1', 'body': b}]})

    def test_in_a_batch_its_failure_is_its_own_answer(self):
        broken = os.path.join(self.d, 'broken.mp4')
        with open(broken, 'wb') as f:
            f.write(b'\0' * 4000)
        files = os.path.join(self.d, 'files.json')
        u2 = URL.replace('clip', 'broken')
        with open(files, 'w') as f:
            json.dump({URL: self.src, u2: broken}, f)
        still = {'output_format': 'jpg', 'width': 72, 'height': 128, 'snapshot_time': 1, 'elements': [{'type': 'video', 'source': URL, 'fit': 'cover', 'time': 0, 'duration': 2, 'width': 72, 'height': 128, 'x': 36, 'y': 64, 'trim_start': 0}], 'duration': 2}
        res = {}
        media_job.run_batch({'items': [{'k': 1, 'body': still}, {'k': 'heal1', 'body': body()}, {'k': 'heal2', 'body': body(source=u2)}]},
                            None, type('A', (), {'files': files})(), self.d, res)
        self.assertEqual([(o['k'], o['format'], o.get('heal', {}).get('ok')) for o in res['outs']], [(1, 'jpg', None), ('heal1', 'mp4', True), ('heal2', 'json', False)])


if __name__ == '__main__':
    unittest.main()
