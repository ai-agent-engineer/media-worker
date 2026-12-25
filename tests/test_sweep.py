"""engine/sweep.py on drawn videos (no media files, no network): a moving ground, a caption the clean copy does not have, a result that shows some of it."""
import json, os, subprocess, sys, tempfile, unittest
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'engine'))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'worker'))
import media_job, sweep  # noqa: E402

W, H, N = 540, 960, 90
S, C, R = ('https://v3b.fal.media/files/x/%s.mp4' % k for k in ('s', 'c', 'r'))
BOX = (150, 600, 390, 660)      # where the reader «sees» the word on the source


def ground(n):
    x = np.linspace(60, 120, W, dtype=np.float32)[None, :] + np.linspace(0, 30, H, dtype=np.float32)[:, None] + n % 5
    return cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_GRAY2BGR)


def word(f, text='FOUND'):
    return cv2.putText(f, text, (155, 650), cv2.FONT_HERSHEY_SIMPLEX, 2, (250, 250, 250), 7, cv2.LINE_AA)


def video(path, draw):
    p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '30', '-i', '-',
                          '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '12', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
    for n in range(N):
        p.stdin.write(draw(n).tobytes())
    p.stdin.close()
    assert p.wait() == 0


def read(img):
    """A reader that knows where the word is and says so only when letters are really there."""
    y = [i for i in range(img.shape[0]) if (img[i] > 235).sum() > 20]
    return [('FOUND', 0.99, [150, y[0] - 5, 390, y[-1] + 5])] if y else []


class Sweep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.t.cleanup)
        cls.f = {k: os.path.join(cls.t.name, k + '.mp4') for k in ('s', 'c', 'half', 'none', 'ours')}
        video(cls.f['s'], lambda n: word(ground(n)))
        video(cls.f['c'], ground)
        plate = lambda f, y1: cv2.rectangle(f, (60, 560), (480, y1), (255, 255, 255), -1)
        # the new plate covers the word whole, but only its upper half on frames 40-52
        video(cls.f['half'], lambda n: plate(word(ground(n)), 628 if 40 <= n <= 52 else 690))
        video(cls.f['none'], lambda n: plate(word(ground(n)), 690))
        video(cls.f['ours'], lambda n: word(ground(n), 'HOLA'))

    def test_a_word_half_covered_for_13_frames_is_found_with_its_time_and_place(self):
        pic = os.path.join(self.t.name, 'half.jpg')
        r = sweep.sweep(self.f['s'], self.f['c'], self.f['half'], read, pic)
        self.assertEqual((r['ok'], r['n'], r['moments'], len(r['words'])), (True, N, 1, 1))
        w = r['words'][0]
        self.assertEqual((w['text'], round(w['from'] * 30), round(w['to'] * 30)), ('FOUND', 40, 53))
        self.assertTrue(0.3 <= w['seen'] <= 0.8, w)
        self.assertTrue(600 < w['box'][2] < 650 < w['box'][3] < 700, w)
        self.assertEqual(cv2.imread(pic).shape[1], 3 * (W + 8))

    def test_a_word_carries_its_block_when_the_erasers_file_is_there(self):
        f = self.f
        w = sweep.sweep(f['s'], f['c'], f['half'], read, None, f['c'])['words'][0]
        x0, x1, y0, y1 = w['block']
        ink = [v * 1000 / s for v, s in zip((155, 372, 600, 652), (W, W, H, H))]     # the drawn letters
        self.assertTrue(x0 <= ink[0] + 12 and x1 >= ink[1] - 60 and y0 <= ink[2] + 12 and y1 >= ink[3] - 6, (w['block'], ink))
        self.assertTrue(x0 > 200 and x1 < 800 and y0 > 540 and y1 < 760, w['block'])
        # the eraser left the word in: no block, the word is still told
        w = sweep.sweep(f['s'], f['c'], f['half'], read, None, f['s'])['words'][0]
        self.assertEqual((w['text'], 'block' in w), ('FOUND', False))

    def test_an_eraser_file_that_is_gone_stops_nothing(self):
        E = 'https://v3b.fal.media/files/x/e.mp4'
        body = {'sweep': 1, 'source': S, 'clean': C, 'result': R, 'erased': E}
        self.assertEqual((sweep.sources(body), sweep.spare(body)), ([S, C, R], [E]))
        self.assertEqual(sweep.plan(body)['erased'], E)
        got = []
        def fetch(urls, folder, workers=8, tries=3):
            got.append((list(urls), tries))
            if E in urls:
                raise RuntimeError('a source could not be downloaded')
            return {u: self.f[k] for u, k in zip((S, C, R), ('s', 'c', 'half')) if u in urls}
        with tempfile.TemporaryDirectory() as t, mock.patch.object(media_job, 'fetch_all', side_effect=fetch), \
                mock.patch.object(sweep, 'render_safe', side_effect=lambda b, files, base: sweep._answer({'ok': E not in files, 'words': []}, base)):
            res = {}
            media_job.run_batch({'items': [{'k': 'sweep', 'body': body}]}, None, mock.Mock(files=None), t, res)
        self.assertEqual((got, res['outs'][0]['sweep']['ok']), ([([S, C, R], 3), ([E], 1)], True))

    def test_a_covered_word_and_our_own_text_in_its_place_are_no_leftover(self):
        for k in ('none', 'ours', 'c'):
            r = sweep.sweep(self.f['s'], self.f['c'], self.f[k], read)
            self.assertEqual((r['n'], r['words']), (N, []), k)

    def test_a_word_the_clean_copy_has_too_was_never_to_go(self):
        r = sweep.sweep(self.f['s'], self.f['c'], self.f['s'], lambda img: [('FOUND', 0.99, [150, 10, 390, 60])])
        self.assertEqual(r['words'], [])
        self.assertEqual(r['moments'], 2)               # 90 frames are read once in every 45

    def test_the_quick_sums_say_what_the_plain_ones_say(self):
        # edges() works on 16 bits and looks at the result only where something is gone; here the same rule, written out on whole 32-bit frames
        rng = np.random.default_rng(7)
        noise = lambda: cv2.GaussianBlur(rng.integers(0, 256, (240, 180), dtype=np.uint8), (0, 0), 1.2)
        grad = lambda a: (cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3).astype(np.int64), cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3).astype(np.int64))
        s = cv2.normalize(noise(), None, 0, 255, cv2.NORM_MINMAX)
        s[60:120, 40:140] = 255 * (np.indices((60, 100)).sum(0) // 9 % 2)            # hard black and white edges: the largest sums there are
        c = np.where(np.indices(s.shape)[0] < 150, 120, s).astype(np.uint8)          # erased down to row 150
        r = np.where(np.indices(s.shape)[1] < 90, s, noise()).astype(np.uint8)        # the left half of it still there
        (sx, sy), (cx, cy), (rx, ry) = grad(s), grad(c), grad(r)
        a = np.abs(sx) + np.abs(sy)
        gone = (a > 160) & (5 * (np.abs(cx) + np.abs(cy)) < 2 * a)
        along, own = sx * rx + sy * ry, sx * sx + sy * sy
        seen = gone & (along > 0.6 * own) & (along < 1.6 * own)
        self.assertGreaterEqual(a.max(), 1500)
        self.assertGreater(seen.sum(), 500)
        self.assertGreater((gone & ~seen).sum(), 500)
        for x, y in zip(sweep.edges(s, c, r), (gone, seen)):
            np.testing.assert_array_equal(x, y)
        few = sweep.edges(s, s, r)                                                    # nothing erased: nothing to look for
        self.assertEqual((int(few[0].sum()), int(few[1].sum())), (0, 0))

    def test_what_a_sweep_body_may_hold(self):
        good = {'sweep': 1, 'source': S, 'clean': C, 'result': R}
        self.assertEqual(sweep.sources(good), [S, C, R])
        self.assertEqual(media_job.batch_plan({'items': [{'k': 'sweep', 'body': good}]})[0][:2], ('sweep', 'sweep'))
        for b in ({**good, 'sweep': 2}, {**good, 'sweep': True}, {**good, 'clean': 'http://x/a.mp4'}, {**good, 'more': 1}, {**good, 'erased': 'http://x/e.mp4'}, {'sweep': 1, 'source': S}):
            with self.assertRaises(Exception, msg=b):
                media_job.batch_plan({'items': [{'k': 'sweep', 'body': b}]})

    def test_a_sweep_that_fails_is_its_own_answer_and_never_the_end_of_the_batch(self):
        files = {S: self.f['s'], C: self.f['c'], R: self.f['none']}
        with open(os.path.join(self.t.name, 'files.json'), 'w') as f:
            json.dump(files, f)
        items = [{'k': 'gaps', 'body': {'gaps': 1, 'source': R}}, {'k': 'sweep', 'body': {'sweep': 1, 'source': S, 'clean': C, 'result': R}}]
        for err in (subprocess.CalledProcessError(1, 'x'), subprocess.TimeoutExpired('x', 1)):
            res = {}
            with mock.patch.object(sweep, '_packages', side_effect=err):
                media_job.run_batch({'items': items}, None, mock.Mock(files=os.path.join(self.t.name, 'files.json')), self.t.name, res)
            self.assertEqual([(o['k'], o['format']) for o in res['outs']], [('gaps', 'json'), ('sweep', 'json')])
            self.assertEqual(res['outs'][1]['sweep'], {'ok': False, 'why': 'it failed: ' + type(err).__name__})

    def test_the_program_gets_no_secrets(self):
        seen = {}

        def run(cmd, **k):
            seen.update(k['env'])
            with open(cmd[-1] + '.found.json', 'w') as f:
                json.dump({'ok': True, 'n': 1, 'moments': 0, 'read': 0, 'words': []}, f)
        files = {S: self.f['s'], C: self.f['c'], R: self.f['none']}
        with mock.patch.dict(os.environ, {'AIRTABLE_TOKEN': 'x', 'FAL_KEY': 'y'}), mock.patch.object(sweep, '_packages', return_value='/lib'), \
                mock.patch.object(sweep, 'probe', return_value={'dur': 3.0}), mock.patch.object(sweep.subprocess, 'run', side_effect=run):
            r = sweep.render({'sweep': 1, 'source': S, 'clean': C, 'result': R}, files, os.path.join(self.t.name, 'x'))
        self.assertEqual((r['mime'], r['sweep']['words']), ('application/json', []))
        self.assertEqual(sorted(seen), ['LANG', 'PATH', 'PYTHONPATH'])


class Packages(unittest.TestCase):
    def test_a_machine_that_has_the_reader_installs_nothing(self):
        with mock.patch.object(sweep.importlib.util, 'find_spec', return_value=object()), mock.patch.object(sweep.subprocess, 'run', side_effect=AssertionError('pip')):
            self.assertEqual(sweep._packages('/nowhere'), '')


@unittest.skipUnless(os.environ.get('SWEEP_READER'), 'the real reader is installed only where SWEEP_READER is set')
class RealReader(unittest.TestCase):
    def test_the_real_reader_reads_the_word(self):
        with tempfile.TemporaryDirectory() as t:
            f = [os.path.join(t, k + '.mp4') for k in 'scr']
            video(f[0], lambda n: word(ground(n))); video(f[1], ground)
            video(f[2], lambda n: word(ground(n)) if 40 <= n <= 42 else ground(n))
            r = sweep.render({'sweep': 1, 'source': S, 'clean': C, 'result': R}, dict(zip((S, C, R), f)), os.path.join(t, 'x'))
        self.assertEqual([(w['text'], w['from']) for w in r['sweep']['words']], [('FOUND', 1.333)])
        self.assertEqual(r['mime'], 'image/jpeg')


if __name__ == '__main__':
    unittest.main()
