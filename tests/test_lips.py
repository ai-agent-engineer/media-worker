"""engine/lips.py on a drawn video (no media files, no network): four shots of flat colour, two voices as tones, a square for a mouth."""
import os, subprocess, sys, tempfile, unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'engine'))
import cut, lips  # noqa: E402
from stills import Refused  # noqa: E402

U = 'https://v3b.fal.media/files/x/'
W, H, FPS, SR = 270, 480, 30, 48000
SHOTS = [(0, 40), (40, 90), (90, 120), (120, 180)]           # frames; the caller's scenes are up to 0.3 s off
SCENES = [[0, 1.2, 1], [1.5, 3.1, 1], [3.9, 6, 2]]           # the third shot is a picture without people
LINES = [('A', 0.1, 1.2, 0.1, 1.9, 440), ('B', 1.4, 2.8, 1.95, 0.9, 660), ('A', 4.1, 5.0, 4.1, 0.8, 440), ('B', 5.1, 5.9, 5.1, 0.7, 660)]


def frames(mouth=lambda n: 0):
    f = np.zeros((SHOTS[-1][1], H, W), np.uint8)
    for k, (a, b) in enumerate(SHOTS):
        for n in range(a, b):
            f[n] = 50 + 45 * k
            f[n, 40:80, 20 + n:40 + n] = 220                  # something moves in every shot
            m = mouth(n)
            f[n, 200:200 + 24, 120:160] = 20 + m
    return f


def video(path, f, tone=None):
    snd = []
    if tone is not None:
        tone.astype(np.float32).tofile(path + '.f32')
        snd = ['-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', path + '.f32', '-c:a', 'aac']
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', *snd,
                    '-c:v', 'libx264', '-crf', '8', '-pix_fmt', 'yuv420p', '-f', 'mp4', path], input=f.tobytes(), check=True)


def sine(hz, secs):
    return 0.2 * np.sin(2 * np.pi * hz * np.arange(int(secs * SR)) / SR)


def grey(path):
    b = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(-1, H, W)


def share(x, hz):
    """How much of a sound is one tone."""
    s = np.abs(np.fft.rfft(x)) ** 2
    k = np.fft.rfftfreq(len(x), 1 / SR)
    return s[abs(k - hz) < 15].sum() / max(1e-9, s.sum())


class Lips(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = t.name
        self.files = {U + x: os.path.join(self.d, x) for x in ('clean.mp4', 'src.mp4', 'made.mp4', 'A.wav', 'B.wav')}
        video(self.files[U + 'clean.mp4'], frames())
        video(self.files[U + 'src.mp4'], frames(), sine(300, 6))
        for who, hz in (('A', 440), ('B', 660)):
            cut.wav(np.repeat(sine(hz, 3)[:, None], 2, 1), self.files[U + who + '.wav'])

    def ask(self, **k):
        return {'lips': 'ask', 'source': U + 'clean.mp4', 'speech': U + 'src.mp4', 'fps': FPS, 'width': W, 'height': H, 'scenes': SCENES,
                'lines': [{'from': a, 'to': b, 'at': at, 'secs': s, 'skip': 0, 'who': w, 'source': U + w + '.wav'} for w, a, b, at, s, _ in LINES], **k}

    def back(self, shots, **k):
        return {'lips': 'back', 'source': U + 'clean.mp4', 'fps': FPS, 'width': W, 'height': H, 'parts': [{'made': U + 'made.mp4', 'voice': U + 'A.wav', 'shots': shots}], **k}

    def go(self, body, name='out'):
        return lips.render_safe(body, self.files, os.path.join(self.d, name))

    def test_the_shots_and_whose_voice(self):
        r = self.go(self.ask())
        self.assertEqual(r['lips'].get('shots'), [[0, 40, 'A'], [40, 90, 'B'], [120, 180, 'A+B']], r)
        self.assertEqual((r['lips']['frames'], r['seconds']), (150, 5.0))
        parts = r['lips']['parts']
        self.assertEqual([(q['who'], q['shots'], q['frames']) for q in parts], [('A', [[0, 40]], 40), ('B', [[40, 90]], 50), ('A+B', [[120, 180]], 60)])
        self.assertEqual([(q['who'], name, mime) for q, name, _, mime in r['more']], [(w, *x) for w in ('A', 'B', 'A+B') for x in (('clip', 'video/mp4'), ('voice', 'audio/wav'))])
        clip, voice = ({q['who']: path for q, name, path, _ in r['more'] if name == x} for x in ('clip', 'voice'))
        self.assertEqual([[round(float(g[n, 300:].mean()) / 45 - 50 / 45) for n in (0, len(g) - 1)] for g in (grey(clip[w]) for w in ('A', 'B', 'A+B'))], [[0, 0], [1, 1], [3, 3]])
        v = {w: lips._pcm(x) for w, x in voice.items()}
        self.assertEqual([round(len(x) / SR * FPS) for x in v.values()], [40, 50, 60])
        # A's first line runs on to 2.0 s, over B's face from 1.33 s: not a sound of it there
        self.assertGreater(share(v['A'], 440), 0.9)
        self.assertGreater(share(v['B'], 660), 0.9)
        self.assertGreater(share(v['A+B'][int(0.2 * SR):int(0.8 * SR)], 440), 0.9)
        self.assertGreater(share(v['A+B'][int(1.2 * SR):int(1.7 * SR)], 660), 0.9)
        self.assertGreater(share(lips._pcm(clip['B']), 300), 0.9)            # the clip keeps the original's own sound

    def test_one_face_gets_one_voice(self):
        r = self.go(self.ask(scenes=[[3.9, 6, 1]]))
        self.assertEqual(r['lips']['shots'], [[120, 180, 'A']], r)

    def test_nothing_to_send(self):
        self.assertEqual(self.go(self.ask(scenes=[[3.0, 4.0, 1]]))['lips'], {'ok': False, 'why': 'no shot where a person speaks on camera'})

    def test_a_cut_nobody_named(self):
        d = np.full(179, 1.0)
        d[[39, 89, 119]] = 40
        d[60:66] = 30                                          # a whip: every frame changes
        self.assertEqual(lips.cuts(d, [[0, 3.9, 1]], FPS), [(0, 40, 1), (40, 90, 1), (90, 120, 1)])
        self.assertEqual(lips.cuts(d, [[1.2, 3.1, 2]], FPS), [(40, 90, 2)])

    def made(self, f, name='made'):
        self.files[U + name + '.mp4'] = os.path.join(self.d, name + '.mp4')
        video(self.files[U + name + '.mp4'], f)

    def test_the_mouths_go_back_by_frame(self):
        f, shots = frames(lambda n: 90 if n % 2 else 0), [[40, 90], [120, 180]]
        self.made(np.concatenate([f[40:90], f[120:179]]))       # a frame less than was sent
        r = self.go(self.back(shots))
        self.assertTrue(r['lips']['ok'], r)
        self.assertEqual((r['lips']['shots'], r['lips']['left'], r['lips']['frames']), ([[40, 90], [120, 180]], [], 180))
        self.assertAlmostEqual(r['lips']['moved'] / 45, 1, delta=0.1)       # the voice has 3 s = 90 frames of the clip, every second frame moved
        got = grey(r['path'])[:, 205:220, 130:150].mean((1, 2))
        want = [110 if (40 <= n < 90 or 120 <= n < 179) and n % 2 else 20 for n in range(180)]
        want[179] = want[178]
        self.assertLess(np.abs(got - want).max(), 8)

    def test_each_person_has_a_clip(self):
        f, part = frames(lambda n: 90), lambda name, *shots: {'made': U + name + '.mp4', 'voice': U + 'A.wav', 'shots': [list(x) for x in shots]}
        self.made(np.concatenate([f[0:40], f[120:180]]), 'one')
        self.made(f[40:90], 'two')
        r = self.go(self.back([], parts=[part('one', (0, 40), (120, 180)), part('two', (40, 90))]))
        self.assertEqual((r['lips']['ok'], r['lips'].get('shots'), r['lips'].get('left')), (True, [[0, 40], [40, 90], [120, 180]], []), r)
        got = grey(r['path'])
        self.assertLess(np.abs(got[:, 205:220, 130:150].mean((1, 2)) - [110 if n < 90 or n >= 120 else 20 for n in range(180)]).max(), 8)
        self.assertEqual([round(float(got[n, 300:].mean()) / 45 - 50 / 45) for n in (0, 39, 40, 89, 90, 119, 120, 179)], [0, 0, 1, 1, 2, 2, 3, 3])
        # one of them came back too short: the other one's shots go in
        self.made(f[40:70], 'two')
        r = self.go(self.back([], parts=[part('one', (0, 40), (120, 180)), part('two', (40, 90))]))
        self.assertEqual((r['lips']['ok'], r['lips'].get('shots'), r['lips'].get('left')), (True, [[0, 40], [120, 180]], [[40, 90]]), r)

    def test_another_picture_stays_out(self):
        f = frames(lambda n: 90)
        f[120:180] = 255 - f[120:180]
        self.made(np.concatenate([f[40:90], f[120:180]]))
        r = self.go(self.back([[40, 90], [120, 180]]))
        self.assertEqual((r['lips']['ok'], r['lips'].get('shots'), r['lips'].get('left')), (True, [[40, 90]], [[120, 180]]), r)

    def test_nothing_moved_or_too_short(self):
        self.made(frames()[40:90])
        self.assertEqual(self.go(self.back([[40, 90]]))['lips']['why'], 'no mouth moved')
        self.made(frames()[40:80])
        r = self.go(self.back([[40, 90]]))
        self.assertFalse(r['lips']['ok'])
        self.assertIn('40 frames', r['lips']['why'])

    def test_plan(self):
        good = self.ask()
        lips.plan(good)
        lips.plan(self.back([[0, 5]]))
        bad = [{**good, 'lips': 'both'}, {**good, 'extra': 1}, {**good, 'lines': []}, {**good, 'scenes': [[2, 1, 1]]}, {**good, 'source': 'file:///etc/passwd'}, {**good, 'width': 271},
               {**good, 'lines': [{**good['lines'][0], 'who': ''}]}, self.back([[5, 5]]), self.back([[5, 9], [3, 12]]), self.back([]), self.back([], parts=[]),
               self.back([], parts=self.back([[0, 5]])['parts'] + self.back([[4, 9]])['parts'])]
        for b in bad:
            with self.assertRaises(Refused):
                lips.plan(b)
        self.assertEqual(lips.sources(good), [U + 'clean.mp4', U + 'src.mp4', *(U + w + '.wav' for w in 'ABAB')])

    def test_a_line_starts_after_its_skip(self):
        p, two = os.path.join(self.d, 'two.wav'), np.r_[sine(300, 0.5), sine(900, 0.5)]
        cut.wav(np.repeat(two[:, None], 2, 1), p)
        x = lips._pcm(p, 0.4, 0.5)
        self.assertEqual(len(x), round(0.4 * SR))
        self.assertGreater(share(x, 900), 0.98)


if __name__ == '__main__':
    unittest.main()
