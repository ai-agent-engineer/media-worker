"""engine/gaps.py on drawn videos (no media files, no network): shots of a caption over a moving ground, with black frames put in."""
import json, os, subprocess, sys, tempfile, unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'engine'))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'worker'))
import gaps, media_job  # noqa: E402

FPS, W, H, N = 30, 180, 320, 90
URL = 'https://v3b.fal.media/files/x/clip.mp4'


def video(path, black=(), ground=150):
    f = np.zeros((N, H, W, 3), np.uint8)
    for n in range(N):
        f[n] = 0 if n in black else ground + (40 if n >= 45 else 0) + n % 7
        f[n, 200:226, 20:160] = 250                 # the caption box is there on a black frame too
        f[n, 0:12, (2 * n) % 160:(2 * n) % 160 + 12] = 255 if n not in black else 0     # says which frame it is
    p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                          '-f', 'lavfi', '-i', f'sine=440:d={N / FPS}', '-c:v', 'libx264', '-crf', '8', '-pix_fmt', 'yuv420p', '-c:a', 'aac', path], stdin=subprocess.PIPE)
    p.communicate(f.tobytes())


def frames(path):
    b = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(-1, H, W).astype(int)


def sound(path):
    return subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-map', '0:a', '-c', 'copy', '-f', 'md5', '-'], capture_output=True).stdout


class Gaps(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.src = os.path.join(self.t.name, 'src.mp4')

    def run_it(self, **k):
        video(self.src, **k)
        return gaps.render_safe({'gaps': 1, 'source': URL}, {URL: self.src}, os.path.join(self.t.name, 'out'))

    def test_a_black_frame_shows_the_next_one_and_nothing_else_moves(self):
        r = self.run_it(black=(20, 44, 45))
        self.assertEqual(r['gaps'], {'ok': True, 'n': N, 'fps': 30.0, 'found': [[20, 1, 0.667], [44, 2, 1.467]]})
        self.assertEqual((r['mime'], r['seconds']), ('video/mp4', 3.0))
        a, b = frames(self.src), frames(r['path'])
        self.assertEqual(len(b), N)
        want = [21 if n == 20 else 46 if n in (44, 45) else n for n in range(N)]
        self.assertLess(max(np.abs(b[n] - a[w]).mean() for n, w in enumerate(want)), 2)
        self.assertEqual(sound(self.src), sound(r['path']))

    def test_a_grainy_file_does_not_grow(self):
        # 2026-12-23: quality alone made a 56 MB file 95 MB; past 100 MB the callers refuse a file
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=0x909090:s=360x640:r=30:d=6', '-vf',
                        "noise=alls=70:allf=t,drawbox=color=black:t=fill:enable='eq(n,40)'", '-c:v', 'libx264', '-preset', 'fast', '-crf', '30',
                        '-pix_fmt', 'yuv420p', self.src], check=True)
        self.assertGreater(os.path.getsize(self.src) * 8 / 6, 5e6)
        r = gaps.render_safe({'gaps': 1, 'source': URL}, {URL: self.src}, os.path.join(self.t.name, 'out'))
        self.assertEqual((r['gaps']['ok'], r['gaps']['found'][0][:2]), (True, [40, 1]))
        self.assertLess(r['bytes'], 1.4 * os.path.getsize(self.src))

    def test_a_cut_to_black_a_dark_start_or_end_and_a_dark_film_stay(self):
        for k in ({'black': (30, 31, 32)}, {'black': (0,)}, {'black': (N - 1,)}, {'black': (30,), 'ground': 18}, {}):
            r = self.run_it(**k)
            self.assertEqual((r['gaps']['ok'], r['gaps']['found'], r['mime']), (True, [], 'application/json'), k)
            with open(r['path']) as f:
                self.assertEqual(json.load(f), r['gaps'])

    def test_a_bad_body_is_refused_and_a_bad_file_is_its_own_answer(self):
        for b in ({'gaps': 2, 'source': URL}, {'gaps': True, 'source': URL}, {'gaps': 1}, {'gaps': 1, 'source': 'http://x/a.mp4'}, {'gaps': 1, 'source': URL, 'more': 1}):
            with self.assertRaises(media_job.audiomix.Refused, msg=str(b)):
                media_job.batch_plan({'items': [{'k': 'gaps', 'body': b}]})
        video(self.src, black=(20,))
        broken, files, u2 = os.path.join(self.t.name, 'broken.mp4'), os.path.join(self.t.name, 'files.json'), URL.replace('clip', 'broken')
        with open(broken, 'wb') as f:
            f.write(b'\0\0\0\x18ftypmp42' + b'\0' * 4000)
        with open(files, 'w') as f:
            json.dump({URL: self.src, u2: broken}, f)
        still = {'output_format': 'jpg', 'width': 72, 'height': 128, 'snapshot_time': 1, 'elements': [{'type': 'video', 'source': URL, 'fit': 'cover', 'time': 0}]}
        res = {}
        media_job.run_batch({'items': [{'k': 'gaps', 'body': {'gaps': 1, 'source': u2}}, {'k': 1, 'body': still}, {'k': 'gaps2', 'body': {'gaps': 1, 'source': URL}}]},
                            None, type('A', (), {'files': files})(), self.t.name, res)
        self.assertEqual([(o['k'], o['format'], (o.get('gaps') or {}).get('ok')) for o in res['outs']], [('gaps', 'json', False), (1, 'jpg', None), ('gaps2', 'mp4', True)])


if __name__ == '__main__':
    unittest.main()
