"""engine/level.py on made-up sound (no media files, no network): tones with loud ticks over a drawn picture."""
import json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'engine'))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'worker'))
import level, media_job  # noqa: E402

URL = 'https://v3b.fal.media/files/x/clip.mp4'
SECS = 6
# a voice-like level that comes and goes, and a short tick far above it once a second: the peak stands well over the loudness
TALK = "aevalsrc='{a}*sin(2*PI*330*t)*(0.55+0.45*sin(2*PI*0.7*t))+{b}*sin(2*PI*1500*t)*lt(mod(t\\,1)\\,0.012)':s=48000:d=%d" % SECS


def video(path, a=0.05, b=0.4, sound=True, late=0.0):
    src = ['-f', 'lavfi', '-i', f'testsrc2=s=180x320:r=30:d={SECS}']
    if sound:
        src += [*(['-itsoffset', str(late)] if late else []), '-f', 'lavfi', '-i', TALK.format(a=a, b=b)]
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', *src, '-map', '0:v', *(['-map', '1:a', '-c:a', 'aac', '-b:a', '192k'] if sound else []),
                    '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', path], check=True)


def loud(path):
    """(LUFS, dBTP) by ffmpeg's other meter, ebur128: the engine measures with loudnorm."""
    err = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-nostats', '-i', path, '-map', '0:a:0', '-af', 'ebur128=peak=true:framelog=quiet', '-f', 'null', '-'],
                         capture_output=True, text=True).stderr.split('Summary:')[-1]
    num = lambda k: float(err.split(k)[1].split()[0])
    return num('I:'), num('Peak:')


def pcm(path):
    import numpy as np
    b = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-map', '0:a:0', '-af', 'aresample=48000:async=1:first_pts=0', '-ac', '1', '-f', 'f32le', '-'], capture_output=True).stdout
    return np.frombuffer(b, np.float32)


class Level(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.src = os.path.join(self.t.name, 'src.mp4')

    def run_it(self, body=None, **k):
        video(self.src, **k)
        return level.render_safe({'level': 1, 'source': URL, **(body or {})}, {URL: self.src}, os.path.join(self.t.name, 'out'))

    def test_a_quiet_video_comes_to_the_target_with_its_picture_and_timing_untouched(self):
        import numpy as np
        r = self.run_it(a=0.06, b=0.12)
        g = r['level']
        self.assertTrue(g['ok'] and g['changed'], g)
        self.assertLess(g['from'], -20)
        i, tp = loud(r['path'])
        self.assertAlmostEqual(i, -14, delta=0.7)
        self.assertLessEqual(tp, -0.5)
        self.assertAlmostEqual(i, g['to'], delta=0.3)
        self.assertAlmostEqual(tp, g['peak'], delta=0.3)
        self.assertEqual(level._picture(self.src), level._picture(r['path']))
        self.assertIsNotNone(level._picture(self.src))
        self.assertEqual((r['mime'], r['width'], r['height']), ('video/mp4', 180, 320))
        a, b = pcm(self.src), pcm(r['path'])
        n = min(len(a), len(b))
        self.assertLess(abs(len(a) - len(b)), 2048)
        lag = np.fft.irfft(np.fft.rfft(b[:n]) * np.conj(np.fft.rfft(a[:n])))
        self.assertIn(int(np.argmax(lag)), (0, 1, n - 1))

    def test_a_file_that_would_need_too_much_limiting_stays_under_the_target(self):
        g = self.run_it(a=0.03, b=0.3)['level']
        self.assertTrue(g['ok'] and g['changed'] and g['limited'], g)
        self.assertLess(g['to'], -17)
        self.assertGreater(g['to'], g['from'])
        self.assertLessEqual(g['peak'], -0.5)
        self.assertLessEqual(g['gain'], level.PEAK - g['fromPeak'] + level.DEEPEST + 0.1)

    def test_a_peak_over_the_limit_goes_although_the_loudness_was_right_already(self):
        g = self.run_it(a=0.45, b=0.7)['level']          # -14.05 LUFS with peaks of +1.5 dBTP: a tenth further from the target afterwards
        self.assertTrue(g['ok'] and g['changed'], g)
        self.assertGreater(g['fromPeak'], 0)
        self.assertLessEqual(g['peak'], level.PEAK + level.OVER)
        self.assertAlmostEqual(g['to'], -14, delta=0.5)

    def test_a_loud_file_comes_down_by_one_gain(self):
        g = self.run_it(a=0.9, b=0.0)['level']
        self.assertEqual((g['changed'], g['limited']), (True, False))
        self.assertLess(g['gain'], -3)
        self.assertAlmostEqual(g['to'], -14, delta=0.4)

    def test_a_levelled_file_is_not_written_again(self):
        r = self.run_it(a=0.06, b=0.12)
        os.replace(r['path'], self.src)
        again = level.render_safe({'level': 1, 'source': URL}, {URL: self.src}, os.path.join(self.t.name, 'out2'))
        self.assertEqual((again['level']['ok'], again['level']['changed'], again['mime']), (True, False, 'application/json'))
        with open(again['path']) as f:
            self.assertEqual(json.load(f), again['level'])

    def test_sound_that_starts_late_keeps_its_place(self):
        import numpy as np
        r = self.run_it(a=0.06, b=0.0, late=1.5)
        self.assertTrue(r['level']['changed'], r['level'])
        first = lambda x: int(np.argmax(np.abs(x) > 0.01)) / 48000
        self.assertAlmostEqual(first(pcm(self.src)), first(pcm(r['path'])), delta=0.03)
        self.assertGreater(first(pcm(r['path'])), 1.4)

    def test_a_file_a_change_would_only_make_worse_is_left_alone(self):
        video(self.src, a=0.06, b=0.12)
        real, level.measure = level.measure, lambda p, f=None: (-20.0, -3.0) if p == self.src else (-30.0, -3.0)
        self.addCleanup(setattr, level, 'measure', real)
        r = level.render_safe({'level': 1, 'source': URL}, {URL: self.src}, os.path.join(self.t.name, 'out'))
        self.assertEqual((r['level']['ok'], r['mime']), (False, 'application/json'))

    def test_no_sound_and_silence_are_left_alone(self):
        self.assertEqual(self.run_it(sound=False)['level'], {'ok': False, 'why': 'no sound track'})
        self.assertEqual(self.run_it(a=0.0, b=0.0)['level'], {'ok': False, 'why': 'silent'})

    def test_a_wav_for_another_engine(self):
        src, dst = os.path.join(self.t.name, 'a.wav'), os.path.join(self.t.name, 'b.wav')
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'lavfi', '-i', TALK.format(a=0.06, b=0.2), '-c:a', 'pcm_s16le', src], check=True)
        g = level.level_file(src, dst)
        self.assertTrue(g['changed'])
        i, tp = loud(dst)
        self.assertAlmostEqual(i, -14, delta=0.5)
        self.assertLessEqual(tp, -0.8)
        self.assertEqual(sorted(os.listdir(self.t.name)), ['a.wav', 'b.wav'])

    def test_a_bad_body_is_refused_and_a_bad_file_is_its_own_answer(self):
        for b in ({'level': 2, 'source': URL}, {'level': True, 'source': URL}, {'level': 1}, {'level': 1, 'source': 'http://x/a.mp4'},
                  {'level': 1, 'source': URL, 'target': 0}, {'level': 1, 'source': URL, 'peak': 3}, {'level': 1, 'source': URL, 'more': 1}):
            with self.assertRaises(media_job.audiomix.Refused, msg=str(b)):
                media_job.batch_plan({'items': [{'k': 'level', 'body': b}]})
        video(self.src, a=0.06, b=0.12)
        broken, files, u2 = os.path.join(self.t.name, 'broken.mp4'), os.path.join(self.t.name, 'files.json'), URL.replace('clip', 'broken')
        with open(broken, 'wb') as f:
            f.write(b'\0\0\0\x18ftypmp42' + b'\0' * 4000)
        with open(files, 'w') as f:
            json.dump({URL: self.src, u2: broken}, f)
        res = {}
        media_job.run_batch({'items': [{'k': 'a', 'body': {'level': 1, 'source': u2}}, {'k': 'b', 'body': {'level': 1, 'source': URL}}]},
                            None, type('A', (), {'files': files})(), self.t.name, res)
        self.assertEqual([(o['k'], o['format'], o['level']['ok']) for o in res['outs']], [('a', 'json', False), ('b', 'mp4', True)])


if __name__ == '__main__':
    unittest.main()
