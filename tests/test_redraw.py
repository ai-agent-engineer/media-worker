"""engine/redraw.py on drawn pictures (no media files, no network; the model is a stand-in that paints one colour): a title over a ground that is not calm.

By eye on seven real ads (2026-12-29): titles over houses, a plaid, a window, blurred flower pots and a coat went clean, one over a room the camera leaves was left alone."""
import os, sys, time, unittest
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_title as TT  # noqa: E402  (its drawn title; it sets the paths)
import redraw, title  # noqa: E402

W, H, WORDS, box, line, planes, words = TT.W, TT.H, TT.WORDS, TT.box, TT.line, TT.planes, TT.words
BUSY = cv2.resize(np.random.default_rng(3).integers(40, 200, (96, 54, 3)).astype(np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)


def painter(ground, seen=None):
    """The stand-in: it paints the true ground of the first square, so that what is laid can be compared; seen = the masks it was given"""
    def paint(img, m):
        if seen is not None:
            seen.append((img, m))
        side = W
        c = (box()[2] + box()[3]) // 2
        y0 = max(0, min(H - side, c - side // 2)) // 2 * 2
        return cv2.resize(ground[y0:y0 + side], (redraw.SIZE,) * 2, interpolation=cv2.INTER_AREA).astype(np.float32)
    return paint


def learn(draw, lines=None, paint=None, until=None, read=None, count=20, more=()):
    lines = lines or [line(0, count / 30, box(), WORDS)]
    shot = [0, count / 30]
    asks = [{'rows': [170, 215], 'times': [shot], 'shot': shot, 'text': WORDS}, *more]

    def some(ns, see):
        got = {n: planes(draw(n)) for n in range(max(ns) + 1)}
        for n, P in got.items():
            see(n, P)
        return {n: got[n] for n in ns}
    return title.learn(asks, lines, TT.V, count, some, read, lambda: paint, until or time.time() + 60)


class Drawn(unittest.TestCase):
    def test_the_words_go_and_nothing_else_changes(self):
        seen = []
        (t,), told = learn(lambda n: words(BUSY), paint=painter(BUSY, seen))
        self.assertEqual((told[0]['ok'], told[0]['drawn'], len(seen)), (True, 1, 1), told)
        self.assertNotIn('why', told[0])
        P, was = planes(words(BUSY)), planes(words(BUSY))
        t.off(10, P)
        x0, x1, y0, y1 = box()
        self.assertLess(np.percentile(TT.off(P, BUSY, box()), 95), 14)
        r = 60
        for p, q, k in zip(P, was, (1, 2, 2)):
            q[(y0 - r) // k:(y1 + r) // k, max(0, x0 - r) // k:(x1 + r) // k] = p[(y0 - r) // k:(y1 + r) // k, max(0, x0 - r) // k:(x1 + r) // k]
            np.testing.assert_array_equal(p, q)

    def test_the_drawing_goes_along_with_the_picture_and_its_light(self):
        def ground(n):
            f = cv2.warpAffine(BUSY, np.float32([[1, 0, 1.5 * (n - 10)], [0, 1, 0]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
            return np.clip(f.astype(np.float32) + n, 0, 255).astype(np.uint8)
        (t,), told = learn(lambda n: words(ground(n)), paint=painter(ground(10)))
        self.assertEqual((told[0]['ok'], told[0]['drawn']), (True, 1), told)
        P = planes(words(ground(17)))
        t.off(17, P)
        self.assertLess(np.percentile(TT.off(P, ground(17), box(), 0), 90), 18)

    def test_a_picture_that_is_another_one_every_moment_is_left_alone(self):
        grounds = [cv2.resize(np.random.default_rng(i).integers(40, 200, (96, 54, 3)).astype(np.uint8), (W, H), interpolation=cv2.INTER_CUBIC) for i in range(20)]
        gone, told = learn(lambda n: words(grounds[n]), paint=painter(BUSY))
        self.assertEqual((gone, told[0]['ok']), ([], False), told)
        self.assertIn('the picture behind it moves', told[0]['why'])

    def test_a_plate_wider_than_the_words_goes_with_them_and_a_wall_is_no_plate(self):
        x0, x1, y0, y1 = box()
        wide = cv2.rectangle(BUSY.copy(), (x0 - 60, y0 - 40), (x1 + 60, y1 + 40), (255,) * 3, -1)
        (t,), told = learn(lambda n: words(wide, ink=(10,) * 3, rim=None), paint=painter(BUSY))
        self.assertTrue(told[0]['ok'], told)
        P = planes(words(wide, ink=(10,) * 3, rim=None))
        t.off(10, P)
        self.assertLess(np.percentile(TT.off(P, BUSY, box(), 60), 95), 14)
        wall = cv2.rectangle(BUSY.copy(), (0, 0), (W, y1 + 200), (180,) * 3, -1)
        S = redraw.Shot([box()], [], TT.V)
        y = np.nonzero(S.plate(S.cut(S.own(planes(words(wall))))))[0] + S.y0
        self.assertTrue(not len(y) or y.min() > y0 - 30 and y.max() < y1 + 30, 'the letters and their outline at most')

    def test_what_can_still_be_read_or_has_no_time_or_no_model_stays(self):
        gone, told = learn(lambda n: words(BUSY), paint=painter(BUSY), read=lambda light: [WORDS])
        self.assertEqual((gone, told[0]['why']), ([], 'it can still be read, drawn too'))
        gone, told = learn(lambda n: words(BUSY), paint=painter(BUSY), until=time.time() - 1)
        self.assertEqual((gone, told[0]['why']), ([], 'no calm ground, and no time left to draw it'))

        with mock.patch.object(title, 'drawn', side_effect=RuntimeError):
            gone, told = learn(lambda n: words(BUSY), paint=painter(BUSY))
        self.assertEqual((gone, told[0]['why']), ([], 'no calm ground, and drawing it failed: RuntimeError'))
        with mock.patch.object(redraw, 'LONG', 10):
            gone, told = learn(lambda n: words(BUSY), paint=painter(BUSY))
        self.assertEqual((gone, told[0]['why']), ([], 'no calm ground, and too long to draw it'))

    def test_a_file_that_is_not_the_model_is_not_used(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d, mock.patch('urllib.request.urlopen') as get:
            get.return_value.__enter__.return_value.read.return_value = b'another file'
            with self.assertRaises(RuntimeError):
                redraw.model(d)
            self.assertEqual((get.call_count, os.listdir(d)), (2, []))


if __name__ == '__main__':
    unittest.main()
