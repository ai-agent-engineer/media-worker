"""engine/grid.py on drawn videos (no media files, no network): which frame, which rows and which grey a cell of a sheet shows.

The engine was checked against Creatomate's own sheets of five real jobs (2026-12-24, README): these tests pin the rules that match came
from, so a later change cannot drift away from it unnoticed."""
import json, os, subprocess, sys, tempfile, types, unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'engine'))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'worker'))
import grid, media_job  # noqa: E402

FPS, W, H, N = 30, 96, 192, 40
A, B = 'https://v3b.fal.media/files/x/source.mp4', 'https://d2h7xmz5gqybh9.cloudfront.net/output/clean.mp4'


def video(path, draw, tag=None, pix='yuv420p'):
    """N frames from draw(n) -> (Y, Cb, Cr) planes as they stand in the file, lossless."""
    raw = path + '.yuv'
    with open(raw, 'wb') as f:
        for n in range(N):
            for p in draw(n):
                f.write(np.asarray(p, np.uint8).tobytes())
    color = ['-colorspace', tag, '-color_primaries', tag, '-color_trc', tag] if tag else []
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', pix, '-s', f'{W}x{H}', '-r', str(FPS), *color, '-i', raw,
                    '-c:v', 'libx264', '-qp', '0', '-bf', '2', '-g', '15', *color, path], check=True)
    os.remove(raw)
    return path


def grey(n):
    return 30 + 4 * n                                        # the brightness (Y) of frame n: which frame a cell shows is readable


def shown(y):
    return (y - 16) * 255 / 219 - 0.6                        # the same brightness on a sheet


NONE = np.full((H // 2, W // 2), 128)
RAMP = np.repeat(np.arange(H)[:, None] + 20, W, 1)           # row r has the brightness r + 20


def read(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=width,height,pix_fmt', '-of', 'csv=p=0', path], capture_output=True, text=True, check=True)
    w, h, pix = r.stdout.strip().split(',')
    px = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', path, '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(px, np.uint8).reshape(int(h), int(w)).astype(np.int16), pix


class Grid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        p = lambda n: os.path.join(cls.tmp, n)
        cls.files = {A: video(p('a.mp4'), lambda n: (np.full((H, W), grey(n)), NONE, NONE)),
                     B: video(p('b.mp4'), lambda n: (RAMP, NONE, NONE))}

    def sheet(self, body, files=None, name='out'):
        path = os.path.join(self.tmp, name + '.png')
        r = grid.render_all([({'grid': 1, 'w': W // 2, 'h': H // 2, 'top': 0, 'ch': 20, 'cols': 4, 'src': [A], **body}, path)], files or self.files)[0]
        px, pix = read(path)
        self.assertEqual((r['width'], r['height'], r['format'], pix), (px.shape[1], px.shape[0], 'png', 'gray'))
        return px

    def test_a_cell_shows_the_first_frame_at_or_after_its_moment(self):
        # 0.1 = frame 3; 0.633 = frame 19 floored to three decimals; 0.65 lies between 19 and 20; the first and the last frame
        px = self.sheet({'t': [0.1, 0.633, 0.65, 0, 1.3], 'cols': 5})
        for j, n in enumerate((3, 19, 20, 0, 39)):
            self.assertAlmostEqual(float(px[5, j * 48 + 24]), shown(grey(n)), delta=1.1, msg=f'cell {j}')
        with self.assertRaises(grid.Refused):
            self.sheet({'t': [1.31]})

    def test_the_sources_stand_side_by_side_and_rows_fill_left_to_right(self):
        px = self.sheet({'src': [A, B], 't': [0, 1, 0.5], 'cols': 4})
        self.assertEqual(px.shape, (40, 192))                # 6 cells, 4 a row
        cell = lambda c: px[c // 4 * 20:c // 4 * 20 + 20, c % 4 * 48:c % 4 * 48 + 48]
        for c, n in ((0, 0), (2, 30), (4, 15)):
            self.assertLess(np.abs(cell(c) - shown(grey(n))).max(), 1.5)
        for c in (1, 3, 5):                                  # the ramp: two rows of the frame a row
            self.assertLess(abs(cell(c)[10, 5] - shown(20 + 20.5)), 1.5)
        self.assertEqual(int(px[20:, 96:].max()), 0)         # no cell there

    def test_a_missing_moment_leaves_black_and_odd_sizes_get_a_pixel(self):
        px = self.sheet({'w': 3, 'h': 6, 'ch': 5, 'cols': 3, 't': [0.5, None, 1, 1]})
        self.assertEqual(px.shape, (10, 10))
        self.assertEqual(int(px[:5, 3:6].max()), 0)
        self.assertGreater(int(px[2, 1]), 80)
        self.assertEqual(int(px[:, 9].max()), 0)

    def test_a_strip_may_start_between_two_rows(self):
        for top in (30, 30.25, 30.4):
            px = self.sheet({'src': [B], 't': [0.2], 'top': top})
            # cell row j covers frame rows 2 (j + top) and the next one: their mean brightness, shares counted
            want = [shown(20 + 2 * (j + top) + 0.5) for j in range(20)]
            self.assertLess(np.abs(px[:, 24] - want).max(), 1.2, top)

    def test_a_strip_may_reach_half_a_row_past_the_frame_but_not_two(self):
        self.assertAlmostEqual(float(self.sheet({'src': [B], 't': [0], 'top': 76.48})[19, 9]), shown(20 + H - 1), delta=2)
        with self.assertRaises(grid.Refused):
            self.sheet({'src': [B], 't': [0], 'top': 78})

    def test_a_tiny_cell_is_the_mean_of_16_rows_not_of_24(self):
        # stripes 4 rows bright, 4 dark inside each 24: rows 0-3 and 20-23 are outside the square of 16 around the centre
        rows = np.where((np.arange(H) % 24 < 4) | (np.arange(H) % 24 >= 20), 235, 16)
        f = {A: video(os.path.join(self.tmp, 'tiny.mp4'), lambda n: (np.repeat(rows[:, None], W, 1), NONE, NONE))}
        px = self.sheet({'w': 4, 'h': 8, 'ch': 8, 't': [0]}, f)
        self.assertEqual(int(px.max()), 0)

    def test_colours_count_in_a_bt709_file_only(self):
        red = lambda n: (np.full((H, W), 100), np.full((H // 2, W // 2), 110), np.full((H // 2, W // 2), 190))
        plain, tagged = ({A: video(os.path.join(self.tmp, f'red{t}.mp4'), red, t)} for t in (None, 'bt709'))
        base = shown(100)
        self.assertAlmostEqual(float(self.sheet({'t': [0]}, plain)[3, 3]), base, delta=1)
        # 0.299 R + 0.587 G + 0.114 B of the BT.709 colours of this Y, Cb, Cr
        y, cb, cr = (100 - 16) * 255 / 219, (110 - 128) * 255 / 224, (190 - 128) * 255 / 224
        rgb = y + 1.5748 * cr, y - 0.1873 * cb - 0.4681 * cr, y + 1.8556 * cb
        want = float(np.dot(rgb, (0.299, 0.587, 0.114)))
        self.assertGreater(want - base, 8)
        self.assertAlmostEqual(float(self.sheet({'t': [0]}, tagged)[3, 3]), want - 0.6, delta=1)

    def test_what_it_refuses(self):
        good = {'grid': 1, 'w': 48, 'h': 96, 'top': 0, 'ch': 20, 'cols': 4, 'src': [A], 't': [0]}
        grid.plan(good)
        for bad in ({'grid': 2}, {'grid': True}, {'extra': 1}, {'src': []}, {'src': ['http://x.test/a.mp4']}, {'src': [A] * 5}, {'t': []}, {'t': [None]},
                    {'t': [0] * 401}, {'t': ['0']}, {'w': 0}, {'w': 10.5}, {'cols': 0}, {'top': -1}, {'ch': 200}, {'w': 4000, 'h': 8000, 'cols': 3, 't': [0] * 3}):
            with self.assertRaises(grid.Refused, msg=str(bad)[:60]):
                grid.plan({**good, **bad})
        with self.assertRaises(grid.Refused):                # a cell larger than its source
            self.sheet({'w': 200, 'h': 400, 't': [0]})

    def test_a_batch_of_grids(self):
        body = lambda t: {'grid': 1, 'w': 48, 'h': 96, 'top': 0, 'ch': 20, 'cols': 2, 'src': [A, B], 't': t}
        job = {'v': 1, 'kind': 'batch', 'items': [{'k': 200, 'body': body([0, 0.5])}, {'k': 201, 'body': body([1])}]}
        res, work = {}, tempfile.mkdtemp()
        with open(os.path.join(work, 'files.json'), 'w') as f:
            json.dump(self.files, f)
        media_job.run_job.LOG = open(os.path.join(work, 'log.txt'), 'a')
        media_job.run_batch(job, None, types.SimpleNamespace(files=os.path.join(work, 'files.json')), work, res)
        self.assertEqual([(o['k'], o['width'], o['height'], o['format']) for o in res['outs']], [(200, 96, 40, 'png'), (201, 96, 20, 'png')])
        self.assertTrue(all(o['bytes'] == os.path.getsize(o['out']) for o in res['outs']))


if __name__ == '__main__':
    unittest.main()
