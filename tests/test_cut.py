"""engine/cut.py and engine/tiles.py on a drawn video (no media files, no network): every frame carries its own number, every second its own tone."""
import json, os, subprocess, sys, tempfile, unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'engine'))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'worker'))
import cut, media_job, tiles  # noqa: E402

URL = 'https://v3b.fal.media/files/x/clip.mp4'
W, H, SECS, SR = 180, 320, 6, 48000
TONES = (400, 600, 900, 1300, 1900, 2700)


def video(path, fps=30, sound=True, amp=0.1):
    f = np.full((SECS * fps, H, W), 90, np.uint8)
    for n in range(len(f)):
        for b in range(8):
            f[n, 20:60, 4 + b * 22:22 + b * 22] = 235 if n >> b & 1 else 20       # the frame's number in eight squares
        f[n, 100:300, 20:160] = 60 + n % 50
    t = np.arange(SECS * SR) / SR
    pcm = (amp * np.sin(2 * np.pi * np.take(TONES, t.astype(int)) * t) + amp * np.sin(2 * np.pi * 150 * t)).astype(np.float32)      # 150 Hz = the music under it all
    pcm.tofile(path + '.f32')
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-',
                    *(['-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', path + '.f32', '-c:a', 'aac', '-b:a', '256k'] if sound else []),
                    '-c:v', 'libx264', '-crf', '8', '-pix_fmt', 'yuv420p', path], input=f.tobytes(), check=True)


def numbers(path):
    """The number each frame of a file carries."""
    b = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True).stdout
    f = np.frombuffer(b, np.uint8).reshape(-1, H, W)
    return [sum(1 << b for b in range(8) if x[25:55, 8 + b * 22:18 + b * 22].mean() > 128) for x in f]


def pcm(path):
    b = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-map', '0:a:0', '-af', f'aresample={SR}:async=1:first_pts=0', '-ac', '1', '-f', 'f32le', '-'], capture_output=True).stdout
    return np.frombuffer(b, np.float32)


def loud(x, hz, at, secs=0.05):
    """How much of one tone there is in x around a moment (amplitude)."""
    i = np.arange(int((at - secs / 2) * SR), int((at + secs / 2) * SR))
    w = np.hanning(len(i))
    return 2 * abs(np.sum(x[i] * w * np.exp(-2j * np.pi * hz * i / SR))) / w.sum()


class Cut(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.src, self.out = os.path.join(self.t.name, 'src.mp4'), os.path.join(self.t.name, 'out')

    def body(self, video, audio, **k):
        return {'cut': 1, 'source': URL, 'fps': 30, 'width': W, 'height': H, 'video': video, 'audio': audio, **k}

    def run_it(self, body, **k):
        video(self.src, **k)
        return cut.render_safe(body, {URL: self.src}, self.out)

    def test_the_file_shows_exactly_the_frames_asked_for_and_the_sound_of_the_same_moments(self):
        # 0:00-1:00, then 3:15 on; the last 6 frames before the join are shown twice, one still frame opens the second part
        r = self.run_it(self.body([[0, 24], [24, 12, 6], [94, 4, 1], [95, 35]], [[0, 0, 1.225], [1.175, 3.1083, 1.325]]))
        self.assertEqual((r['cut']['ok'], r['cut']['frames'], r['cut']['joins'], r['cut']['of']), (True, 75, 1, SECS * 30), r['cut'])
        self.assertEqual((r['mime'], r['width'], r['height'], r['seconds']), ('video/mp4', W, H, 2.5))
        want = list(range(24)) + [24 + i // 2 for i in range(12)] + [94] * 4 + list(range(95, 130))
        self.assertEqual(numbers(r['path']), want)
        x = pcm(r['path'])
        self.assertAlmostEqual(len(x) / SR, 2.5, delta=0.05)
        self.assertGreater(loud(x, TONES[0], 0.5), 0.09)
        self.assertGreater(loud(x, TONES[3], 1.5), 0.09)
        self.assertLess(loud(x, TONES[3], 1.1), 0.01)
        self.assertGreater(loud(x, TONES[4], 2.3), 0.09)
        # the music runs through the join: no hole, no bump
        for at in np.arange(1.1, 1.3, 0.01):
            self.assertAlmostEqual(loud(x, 150, at), 0.1, delta=0.045, msg=f'{at:.2f} s')

    def test_another_frame_rate_is_read_on_the_same_grid(self):
        r = self.run_it(self.body([[30, 30], [120, 30]], []), fps=25, sound=False)
        self.assertTrue(r['cut']['ok'], r['cut'])
        grid = lambda n: -(-n * 25 // 30)                         # the first frame of a 25 fps file at or after n / 30
        self.assertEqual(r['cut']['of'], 1 + max(n for n in range(200) if grid(n) < SECS * 25))
        self.assertEqual(numbers(r['path']), [grid(n) for n in [*range(30, 60), *range(120, 150)]])
        self.assertNotIn('audio', subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type', '-of', 'csv=p=0', r['path']], capture_output=True, text=True).stdout)

    def test_a_quiet_cut_comes_out_at_one_loudness(self):
        r = self.run_it(self.body([[0, 60], [90, 60]], [[0, 0, 2.025], [1.975, 2.975, 2.025]], level=1), amp=0.03)
        g = r['cut']['level']
        self.assertTrue(r['cut']['ok'] and g['ok'] and g['changed'], r['cut'])
        self.assertLess(g['from'], -24)
        err = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-nostats', '-i', r['path'], '-af', 'ebur128=peak=true:framelog=quiet', '-f', 'null', '-'], capture_output=True, text=True).stderr
        end = err.split('Summary:')[-1]
        self.assertAlmostEqual(float(end.split('I:')[1].split()[0]), -14, delta=0.7)
        self.assertLessEqual(float(end.split('Peak:')[1].split()[0]), -0.5)
        self.assertEqual(sorted(os.listdir(self.t.name)), ['out.mp4', 'src.mp4', 'src.mp4.f32'])

    def test_a_bad_body_is_refused(self):
        ok = self.body([[0, 30], [60, 30]], [[0, 0, 1], [1, 2, 1]])
        self.assertEqual(media_job.batch_plan({'items': [{'k': 'c', 'body': {**ok, 'level': 1}}]})[0][1], 'cut')
        for k in ({'cut': 2}, {'cut': True}, {'more': 1}, {'level': 2}, {'level': True}, {'fps': 29.97}, {'width': 181}, {'source': 'http://x/a.mp4'}, {'video': []}, {'video': [[0]]},
                  {'video': [[60, 30], [0, 30]]}, {'video': [[0, 30], [29, 0]]}, {'video': [[0, 10, 11]]}, {'audio': [[0, 0, 1], [0.2, 2, 1]]}, {'audio': [[1, 0, 1], [0.5, 2, 1]]},
                  {'audio': [[0, 0, 3]]}, {'audio': [[0, -1, 1]]}, {'audio': [[0, float('nan'), 1]]}):
            with self.assertRaises(media_job.audiomix.Refused, msg=str(k)):
                media_job.batch_plan({'items': [{'k': 'c', 'body': {**ok, **k}}]})

    def test_a_cut_that_cannot_be_made_is_its_own_answer(self):
        r = self.run_it(self.body([[0, 30], [170, 30]], []))
        self.assertEqual((r['cut']['ok'], r['format']), (False, 'json'))
        self.assertIn('past the end', r['cut']['why'])
        with open(r['path']) as f:
            self.assertEqual(json.load(f), r['cut'])
        broken, files, u2 = os.path.join(self.t.name, 'broken.mp4'), os.path.join(self.t.name, 'files.json'), URL.replace('clip', 'broken')
        with open(broken, 'wb') as f:
            f.write(b'\0\0\0\x18ftypmp42' + b'\0' * 4000)
        with open(files, 'w') as f:
            json.dump({URL: self.src, u2: broken}, f)
        sheet = {'tiles': 1, 'source': URL, 'fps': 30, 'w': 18, 'h': 32, 'rows': [[0, 3]]}
        res = {}
        media_job.run_batch({'items': [{'k': 'c1', 'body': {**self.body([[0, 30]], []), 'source': u2}}, {'k': 'c2', 'body': self.body([[0, 30]], [[0, 0, 1]])}, {'k': 't1', 'body': {**sheet, 'source': u2}},
                                       {'k': 't2', 'body': sheet}]}, None, type('A', (), {'files': files})(), self.t.name, res)
        self.assertEqual([(o['k'], o['format'], (o.get('cut') or o.get('tiles'))['ok']) for o in res['outs']],
                         [('c1', 'json', False), ('c2', 'mp4', True), ('t1', 'json', False), ('t2', 'png', True)])


class Tiles(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.src = os.path.join(self.t.name, 'src.mp4')

    def test_every_row_holds_its_frames_in_order_and_black_past_the_end(self):
        video(self.src)
        rows = [[0, 9], [93, 104], [172, 183], [96, 99]]
        r = tiles.render_safe({'tiles': 1, 'source': URL, 'fps': 30, 'w': 45, 'h': 80, 'rows': rows}, {URL: self.src}, os.path.join(self.t.name, 'out'))
        self.assertEqual(r['tiles'], {'ok': True, 'n': 180, 'rows': rows})
        self.assertEqual((r['mime'], r['width'], r['height']), ('image/png', 12 * 45, 4 * 80))
        with open(r['path'], 'rb') as f:
            head = f.read(26)
        self.assertEqual((head[24], head[25]), (8, 0))              # 8 bits, grey: what the caller's reader takes
        b = subprocess.run(['ffmpeg', '-v', 'error', '-i', r['path'], '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True).stdout
        s = np.frombuffer(b, np.uint8).reshape(4 * 80, 12 * 45)
        for y, (a, z) in enumerate(rows):
            for n in range(a, a + 12):
                x = s[y * 80:y * 80 + 80, (n - a) * 45:(n - a) * 45 + 45]
                if n > z or n >= 180:
                    self.assertEqual(int(x.max()), 0, (y, n))
                else:
                    self.assertEqual(sum(1 << b for b in range(8) if x[7:13, round((8 + b * 22) / 4):round((18 + b * 22) / 4)].mean() > 128), n)
                    self.assertLess(abs(float(x[35:65, 10:30].mean()) - (60 + n % 50)), 8)

    def test_how_loud_a_voice_is_on_every_frame(self):
        """Speech (700 Hz) from frame 60 to 90 and from 100 on, music (120 Hz, twice as strong) all the time, the s of its last word (5500 Hz) from 90 to 96; the file ends
        at frame 180"""
        video(self.src, sound=False)
        t = np.arange(6 * SR) / SR
        talk = ((t >= 2) & (t < 3)) | (t >= 100 / 30)
        s = (t >= 3) & (t < 3.2)
        (0.2 * np.sin(2 * np.pi * 120 * t) + 0.1 * talk * np.sin(2 * np.pi * 700 * t) + 0.03 * s * np.sin(2 * np.pi * 5500 * t)).astype(np.float32).tofile(self.src + '.f32')
        both = os.path.join(self.t.name, 'both.mp4')
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', self.src, '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', self.src + '.f32', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', both], check=True)
        body = {'tiles': 1, 'source': URL, 'fps': 30, 'w': 18, 'h': 32, 'rows': [[40, 110], [170, 185]], 'sound': 1, 'hiss': 1}
        r = tiles.render_safe(body, {URL: both}, os.path.join(self.t.name, 'out'))['tiles']
        self.assertEqual((r['ok'], r['n'], [len(x) for x in r['sound']]), (True, 180, [71, 16]))
        level = dict(zip(range(40, 111), r['sound'][0]))
        self.assertTrue(all(isinstance(x, int) for x in r['sound'][0]))
        self.assertTrue(all(level[f] in range(-26, -20) for f in [*range(61, 89), *range(101, 111)]), r['sound'][0])        # a sine of 0.1 = -23 dB
        self.assertTrue(all(level[f] < -34 for f in [*range(40, 59), *range(92, 99)]), r['sound'][0])                       # the music alone
        self.assertEqual(r['sound'][1][-4:], [-99] * 4)                                                                       # past the end
        hiss = dict(zip(range(40, 111), r['hiss'][0]))
        self.assertTrue(all(hiss[f] in range(-37, -31) for f in range(91, 95)), r['hiss'][0])                               # a sine of 0.03 = -33.5 dB, all but gone from the
        self.assertTrue(all(hiss[f] < -50 for f in [*range(40, 59), *range(62, 88), *range(98, 110)]), r['hiss'][0])         # voice's band; neither voice nor music is in this one
        self.assertEqual([len(x) for x in r['hiss']], [71, 16])
        mute = tiles.render_safe(body, {URL: self.src}, os.path.join(self.t.name, 'mute'))['tiles']                           # a video without sound
        self.assertEqual((mute['ok'], mute['sound'], mute['hiss']), (True, None, None))
        del body['hiss']
        self.assertEqual(tiles.render_safe(body, {URL: both}, os.path.join(self.t.name, 'one'))['tiles'], {k: r[k] for k in ('ok', 'n', 'rows', 'sound')})
        del body['sound']
        self.assertEqual(tiles.render_safe(body, {URL: both}, os.path.join(self.t.name, 'old'))['tiles'], {'ok': True, 'n': 180, 'rows': [[40, 110], [170, 185]]})

    def test_a_bad_body_is_refused(self):
        ok = {'tiles': 1, 'source': URL, 'fps': 30, 'w': 45, 'h': 80, 'rows': [[0, 80]]}
        self.assertEqual(media_job.batch_plan({'items': [{'k': 't', 'body': ok}]})[0][1], 'tiles')
        for k in ({'tiles': 2}, {'more': 1}, {'sound': True}, {'sound': 2}, {'hiss': True}, {'hiss': 0}, {'w': 4}, {'rows': []}, {'rows': [[5, 4]]}, {'rows': [[0, 240]]}, {'rows': [[0, 1]] * 61}, {'w': 540, 'h': 960}, {'source': 'file:///etc/passwd'}):
            with self.assertRaises(media_job.audiomix.Refused, msg=str(k)):
                media_job.batch_plan({'items': [{'k': 't', 'body': {**ok, **k}}]})


if __name__ == '__main__':
    unittest.main()
