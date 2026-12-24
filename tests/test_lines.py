"""engine/lines.py on a drawn video (no media files, no network): captions on a plate over a moving ground, a line that stays under them."""
import json, os, subprocess, sys, tempfile, unittest
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'engine'))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'worker'))
import lines, media_job  # noqa: E402

W, H, N = 540, 960, 120
S = 'https://v3b.fal.media/files/x/s.mp4'
#        first, last frame, x0, x1 of the letters
PAGES = [(10, 39, 200, 340), (40, 54, 90, 450), (75, 110, 180, 360)]
Y0, Y1, PAD_X, PAD_Y = 640, 668, 14, 10


def frame(n, plate=True):
    x = np.linspace(90, 130, W, dtype=np.float32)[None, :] + np.linspace(0, 30, H, dtype=np.float32)[:, None] + n % 7
    f = cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    bars(f, 100, 440, 700, 722)                                      # a line that is always there
    bars(f, 100, 440, 750, 760)                                      # and fine print
    for a, b, x0, x1 in PAGES:
        if a <= n <= b:
            if plate:
                cv2.rectangle(f, (x0 - PAD_X, Y0 - PAD_Y), (x1 + PAD_X, Y1 + PAD_Y), (20, 20, 20), -1)
            bars(f, x0, x1, Y0, Y1)
    return f


def bars(f, x0, x1, y0, y1):
    """Letters as the finder sees them: upright strokes."""
    for x in range(x0, x1 - 3, 9):
        f[y0:y1, x:x + 4] = 250


def read(img):
    """A reader that knows letters by their colour: every run of rows with strokes is a line."""
    on = (img.min(2) > 235).sum(1) > 8
    out, a = [], None
    for y in range(len(on) + 1):
        if y < len(on) and on[y]:
            a = y if a is None else a
        elif a is not None:
            xs = np.nonzero((img[a:y].min(2) > 235).any(0))[0]
            out.append(('FINE' if y - a < 15 else 'ALWAYS' if y - a < 24 else f'word{xs[-1] - xs[0]}', 0.99, [int(xs[0]), a, int(xs[-1]) + 1, y]))
            a = None
    return out


def find(img):
    return [b for _, _, b in read(img)]


def say(img, box):
    return next((t, c) for t, c, b in read(img) if b == box)


class Lines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.t.cleanup)
        cls.f = {k: os.path.join(cls.t.name, k + '.mp4') for k in ('plate', 'bare')}
        for k, path in cls.f.items():
            p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '30', '-i', '-',
                                  '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '10', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
            for n in range(N):
                p.stdin.write(frame(n, k == 'plate').tobytes())
            p.stdin.close()
            assert p.wait() == 0

    def test_every_caption_is_told_with_its_time_its_place_and_its_plate(self):
        r = lines.lines(self.f['plate'], [[0, 4, 640, 780]], find, say)
        self.assertEqual((r['ok'], r['n'], r['rate']), (True, 24, 6.0))
        always = [x for x in r['lines'] if x[10] == 'ALWAYS']
        caps = [x for x in r['lines'] if x[10] != 'ALWAYS']
        self.assertEqual([len(always), len(caps)], [1, 3], 'the fine print is not told: ' + str(r['lines']))
        self.assertEqual(always[0][:2], [0, 3.92])
        for x, (a, b, x0, x1) in zip(caps, PAGES):
            self.assertLessEqual(abs(x[0] - a / 30), 0.17); self.assertLessEqual(abs(x[1] - b / 30), 0.17)
            for got, want in zip(x[2:6], (x0 * 1000 / W, x1 * 1000 / W, Y0 * 1000 / H, Y1 * 1000 / H)):
                self.assertLessEqual(abs(got - want), 14, x)
            for got, px, size in zip(x[6:10], (PAD_X, PAD_X, PAD_Y, PAD_Y), (W, W, H, H)):
                self.assertIsNotNone(got, x); self.assertLessEqual(abs(got - px * 1000 / size), 14, x)

    def test_a_new_caption_over_a_line_that_stays_is_not_skipped_and_a_calm_page_is_read_once(self):
        seen, said = [], []
        r = lines.lines(self.f['plate'], [[0, 4, 640, 780]], lambda img: seen.append(1) or find(img), lambda img, b: said.append(say(img, b)) or say(img, b))
        self.assertEqual(r['read'], len(seen))
        self.assertLess(r['read'], 12, 'six pages and gaps, 24 looks')
        self.assertLessEqual(len([t for t, _ in said if t == 'ALWAYS']), 2, 'the line that stays keeps its words')
        self.assertNotIn('FINE', [t for t, _ in said])

    def test_captions_without_a_plate_have_no_edge(self):
        r = lines.lines(self.f['bare'], [[0, 4, 640, 700]], find, say)
        self.assertEqual([x[6:10] for x in r['lines']], [[None] * 4] * 3, r['lines'])

    def test_only_the_bands_are_read(self):
        r = lines.lines(self.f['plate'], [[0, 1.2, 100, 300], [1.2, 2, 640, 720]], find, say)
        self.assertEqual((len(r['lines']), r['lines'][0][2:4]), (1, [x for x in r['lines'][0][2:4]]))
        self.assertTrue(1.1 <= r['lines'][0][0] <= 1.5, r['lines'])

    def test_what_a_lines_body_may_hold(self):
        good = {'lines': 1, 'source': S, 'bands': [[0, 3, 400, 600], [3, 9.5, 600, 800]]}
        self.assertEqual(media_job.batch_plan({'items': [{'k': 'lines1', 'body': good}]})[0][:2], ('lines1', 'lines'))
        for b in ({**good, 'lines': 2}, {**good, 'lines': True}, {**good, 'more': 1}, {**good, 'source': 'http://x/a.mp4'}, {**good, 'bands': []}, {**good, 'bands': [[0, 3, 400]]},
                  {**good, 'bands': [[0, 3, 400, 410]]}, {**good, 'bands': [[3, 2, 400, 600]]}, {**good, 'bands': [[0, 3, 400, 600], [2, 5, 400, 600]]},
                  {**good, 'bands': [[0, 3, 400, '600']]}, {**good, 'bands': [[0, 3, 400, 1200]]}, {'lines': 1, 'source': S}):
            with self.assertRaises(Exception, msg=b):
                media_job.batch_plan({'items': [{'k': 'lines1', 'body': b}]})

    def test_a_failure_is_the_items_own_answer_and_the_program_gets_no_secrets(self):
        body, seen = {'lines': 1, 'source': S, 'bands': [[0, 4, 640, 780]]}, {}
        with open(os.path.join(self.t.name, 'files.json'), 'w') as f:
            json.dump({S: self.f['plate']}, f)
        go = lambda: (lambda res: media_job.run_batch({'items': [{'k': 'gaps', 'body': {'gaps': 1, 'source': S}}, {'k': 'lines1', 'body': body}]}, None,
                                                      mock.Mock(files=os.path.join(self.t.name, 'files.json')), self.t.name, res) or res['outs'])({})
        with mock.patch.object(lines, '_packages', side_effect=subprocess.TimeoutExpired('x', 1)):
            out = go()
        self.assertEqual([o['k'] for o in out], ['gaps', 'lines1'])
        self.assertEqual(out[1]['lines'], {'ok': False, 'why': 'it failed: TimeoutExpired'})
        real = subprocess.run

        def run(cmd, **k):
            if os.path.basename(str(cmd[1])) != 'lines.py':
                return real(cmd, **k)
            seen.update(k['env'], bands=json.loads(cmd[3]))
            with open(cmd[-1], 'w') as f:
                json.dump({'ok': True, 'n': 1, 'rate': 6.0, 'read': 1, 'lines': []}, f)
        with mock.patch.dict(os.environ, {'AIRTABLE_TOKEN': 'x', 'FAL_KEY': 'y'}), mock.patch.object(lines, '_packages', return_value='/lib'), \
                mock.patch.object(lines.subprocess, 'run', side_effect=run):
            out = go()
        self.assertEqual((out[1]['lines']['ok'], out[1]['format'], seen.pop('bands')), (True, 'json', [[0.0, 4.0, 640.0, 780.0]]))
        self.assertEqual(sorted(seen), ['LANG', 'PATH', 'PYTHONPATH'])


@unittest.skipUnless(os.environ.get('SWEEP_READER'), 'the real reader is installed only where SWEEP_READER is set')
class RealReader(unittest.TestCase):
    def test_the_real_reader_reads_a_short_word_in_a_tight_band(self):
        with tempfile.TemporaryDirectory() as t:
            path = os.path.join(t, 's.mp4')
            p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '30', '-i', '-',
                                  '-c:v', 'libx264', '-crf', '12', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
            for n in range(60):
                f = np.full((H, W, 3), 110, np.uint8)
                cv2.putText(f, 'FOUND' if n < 30 else 'ANOTHER LINE', (150 if n < 30 else 60, 660), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (250, 250, 250), 5, cv2.LINE_AA)
                p.stdin.write(f.tobytes())
            p.stdin.close()
            assert p.wait() == 0
            r = lines.render({'lines': 1, 'source': S, 'bands': [[0, 2, 620, 720]]}, {S: path}, os.path.join(t, 'x'))
        self.assertEqual([(x[10].replace(' ', ''), x[0], x[1]) for x in r['lines']['lines']], [('FOUND', 0, 0.92), ('ANOTHERLINE', 0.92, 1.92)])


if __name__ == '__main__':
    unittest.main()
