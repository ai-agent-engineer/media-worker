"""engine/scroll.py on a drawn screen of an app (no media files, no network) that is scrolled under a caption and a line of fine print.

What it takes was checked on whole videos (2026-12-25): the longest move of a camera in one piece was 130 rows of 1920 in 20 videos, a scrolled app moves by 170 to 3000."""
import os, sys, tempfile, unittest
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_lift as T  # noqa: E402  (its captions; it sets the paths of engine and worker)
import lift, scroll  # noqa: E402

W, H, N, SHARE = T.W, T.H, 100, 0.2
CAPTIONS = [(3, 28, 'every morning', SHARE), (28, 66, 'and now', SHARE), (66, N - 3, 'I love it', SHARE)]
# rows the page has moved: it stands, a quick flick (every frame of it another picture), it stands a line lower, a slow drag, it stands
AT = np.cumsum([0] * 30 + [40, 90, 120, 125, 110, 80, 50, 25, 10] + [0] * 21 + [7] * 24 + [0] * 16)


def page():
    """Things of every colour in rows with a line of words under each, on a light ground, higher than the frame"""
    r = np.random.default_rng(5)
    f = np.full((H + int(AT[-1]) + 8, W, 3), 238, np.uint8)
    for y in range(20, f.shape[0] - 170, 150):
        for x in range(20, W - 60, 80):
            w, h, top = (int(v) for v in r.integers((30, 40, 0), (72, 74, 20)))
            cv2.rectangle(f, (x, y + top), (x + w, y + top + h), tuple(int(v) for v in r.integers(10, 235, 3)), -1)
        text = ' '.join(''.join(chr(97 + c) for c in r.integers(0, 26, k)) for k in r.integers(3, 8, 6))
        cv2.putText(f, text, (24, y + 132), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (40, 30, 30), 3, cv2.LINE_AA)
    return cv2.GaussianBlur(f, (0, 0), 1.6)         # (a real video is never sharper)


PAGE = page()


def screen(n, _=False):
    return T.printed(PAGE[AT[n]:AT[n] + H].copy())


def half(f):
    return cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (W // 2, H // 2), interpolation=cv2.INTER_AREA)


class Scroll(unittest.TestCase):
    ALL = np.ones((H // 2, W // 2), bool)

    def test_a_page_moves_by_one_number_of_rows_with_print_standing_still_over_it(self):
        s = [half(screen(n)) for n in (0, 31, 32, 60, 70)]
        for i, j in ((0, 1), (1, 2), (3, 4)):
            want = (AT[(0, 31, 32, 60, 70)[i]] - AT[(0, 31, 32, 60, 70)[j]]) / 2
            self.assertLessEqual(abs(scroll.step(s[i], self.ALL, s[j], self.ALL) - want), 1, (i, j))
        self.assertEqual(scroll.step(s[0], self.ALL, half(screen(5)), self.ALL), 0)

    def test_pictures_that_have_nothing_to_do_with_each_other_are_no_page(self):
        a, b = half(screen(0)), half(T.bare(0))
        self.assertIsNone(scroll.step(a, self.ALL, b, self.ALL))
        self.assertIsNone(scroll.step(np.full_like(a, 128), self.ALL, a, self.ALL))

    def test_the_little_move_of_a_camera_is_no_page_and_a_long_one_is(self):
        for rows, there in ((4, False), (20, True)):
            F = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in [T.bare(0)] + [PAGE[rows * k:rows * k + H] for k in range(12)]]       # (another picture, then the page)
            p = scroll.Page([cv2.resize(f, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for f in F], lambda n: self.ALL, [True] * len(F))
            self.assertEqual((p.turns(5), bool(p.moved[5]), p.turns(0), bool(p.moved[1])), (there, there, False, False), rows)
            self.assertEqual(p.apart(3, 9), there)
            if there:
                self.assertAlmostEqual(p.between(3, 9, F), -6 * rows, delta=0.3)

    def test_what_the_letters_hide_comes_from_where_the_page_has_moved_on(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(T, N=N, bare=screen, LOW={}):
            src, out, old = (os.path.join(t, k) for k in ('s.mp4', 'o.mp4', 'old.mp4'))
            T.video(src, CAPTIONS)
            r = lift.lift(src, 'mov', T.read(CAPTIONS), out)
            self.assertEqual((r['ok'], len(r.get('done', []))), (True, 3), r)
            with mock.patch.multiple(scroll.Page, turns=lambda *_: False, apart=lambda *_: False):
                lift.lift(src, 'mov', T.read(CAPTIONS), old)
            wrong = [[], []]
            for a, b, text, _ in CAPTIONS:
                ink = T.letters(text, 0)[0][T.Y0:T.Y1, :, 0] > 0
                want = np.stack([cv2.cvtColor(screen(n)[T.Y0:T.Y1], cv2.COLOR_BGR2GRAY) for n in range(a, b)]).astype(np.int16)
                for v, path in zip(wrong, (out, old)):
                    v.append(np.abs(T.grey(path, (T.Y0, T.Y1))[a:b] - want)[:, ink].ravel())
            new, before = (np.concatenate(v) for v in wrong)
            self.assertLess((new > 40).mean(), 0.03, (new.mean(), before.mean()))       # (the few rows read of this small page do not show all of it)
            self.assertLess((new > 40).mean(), 0.25 * (before > 40).mean())


if __name__ == '__main__':
    unittest.main()
