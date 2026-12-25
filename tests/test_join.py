"""engine/join.py on drawn videos (no media files, no network): every frame carries its own number, every second its own tone."""
import json, os, subprocess, sys, tempfile, unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_cut as tc  # noqa: E402  (puts engine/ and worker/ on the path)
import join, media_job  # noqa: E402

A, B = 'https://v3b.fal.media/files/x/opening.mp4', 'https://v3b.fal.media/files/x/body.mp4'


def loudness(path, a, z):
    err = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-nostats', '-ss', str(a), '-to', str(z), '-i', path, '-af', 'ebur128=framelog=quiet', '-f', 'null', '-'],
                         capture_output=True, text=True).stderr
    return float(err.split('Summary:')[-1].split('I:')[1].split()[0])


class Join(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.a, self.b, self.out = (os.path.join(self.t.name, x) for x in ('a.mp4', 'b.mp4', 'out'))
        self.files = {A: self.a, B: self.b}

    def body(self, a=([[0, 45]], [[0, 0, 1.5]]), b=([[90, 75]], [[0, 3, 2.5]]), **k):
        return {'join': 1, 'fps': 30, 'width': tc.W, 'height': tc.H, 'parts': [{'source': A, 'video': a[0], 'audio': a[1]}, {'source': B, 'video': b[0], 'audio': b[1]}], **k}

    def test_the_opening_then_the_body_frame_for_frame_and_each_with_its_own_sound(self):
        tc.video(self.a); tc.video(self.b)
        r = join.render_safe(self.body(), self.files, self.out)
        j = r['join']
        self.assertEqual((j['ok'], j['frames'], j['parts']), (True, 120, [45, 75]), j)
        self.assertEqual((r['mime'], r['width'], r['height'], r['seconds']), ('video/mp4', tc.W, tc.H, 4.0))
        self.assertEqual(tc.numbers(r['path']), [*range(45), *range(90, 165)])
        x = tc.pcm(r['path'])
        self.assertAlmostEqual(len(x) / tc.SR, 4, delta=0.05)
        self.assertGreater(tc.loud(x, tc.TONES[0], 0.5), 0.09)
        self.assertGreater(tc.loud(x, tc.TONES[1], 1.3), 0.09)          # the opening's second second, up to its end
        self.assertLess(tc.loud(x, tc.TONES[1], 1.6), 0.005)            # and nothing of it under the body
        self.assertGreater(tc.loud(x, tc.TONES[3], 1.6), 0.09)
        self.assertGreater(tc.loud(x, tc.TONES[5], 3.8), 0.09)

    def test_a_stretch_cut_out_and_put_back_is_the_same_video(self):
        for fps in (30, 25):
            tc.video(self.a, fps=fps)
            c = tc.cut.render_safe({'cut': 1, 'source': A, 'fps': 30, 'width': tc.W, 'height': tc.H, 'video': [[60, 45]], 'audio': []}, {A: self.a}, os.path.join(self.t.name, 'piece'))
            self.assertTrue(c['cut']['ok'], c['cut'])
            of, part = c['cut']['of'], lambda u, first, count: {'source': u, 'video': [[first, count]], 'audio': []}
            r = join.render_safe(self.body(parts=[part(A, 0, 60), part(B, 0, 45), part(A, 105, of - 105)]), {A: self.a, B: c['path']}, self.out)
            self.assertTrue(r['join']['ok'], r['join'])
            self.assertEqual(tc.numbers(r['path']), [n if fps == 30 else -(-n * 25 // 30) for n in range(of)])
            self.assertEqual(max(tc.numbers(r['path'])), tc.SECS * fps - 1)         # up to the very last frame

    def test_a_quiet_part_and_a_loud_part_come_out_equally_loud(self):
        tc.video(self.a, amp=0.02); tc.video(self.b, amp=0.3)
        r = join.render_safe(self.body(([[0, 90]], [[0, 0, 3]]), ([[60, 120]], [[0, 2, 4]]), level=1), self.files, self.out)
        g = r['join']['level']
        self.assertTrue(r['join']['ok'], r['join'])
        self.assertGreater(g['parts'][1]['from'] - g['parts'][0]['from'], 15)
        one, two = loudness(r['path'], 0, 2.9), loudness(r['path'], 3.1, 6.9)
        self.assertAlmostEqual(one, two, delta=1.6)
        self.assertAlmostEqual(loudness(r['path'], 0, 7), -14, delta=1.2)
        self.assertEqual(sorted(os.listdir(self.t.name)), ['a.mp4', 'a.mp4.f32', 'b.mp4', 'b.mp4.f32', 'out.mp4'])

    def test_a_part_without_sound_is_silent_in_its_place(self):
        tc.video(self.a, sound=False); tc.video(self.b)
        r = join.render_safe(self.body(level=1), self.files, self.out)
        self.assertTrue(r['join']['ok'], r['join'])
        x = tc.pcm(r['path'])
        self.assertLess(float(np.abs(x[:int(1.4 * tc.SR)]).max()), 0.001)
        self.assertGreater(tc.loud(x, tc.TONES[3], 1.8), 0.05)

    def test_two_frame_rates_stay_on_one_grid(self):
        tc.video(self.a, fps=25); tc.video(self.b)
        r = join.render_safe(self.body(), self.files, self.out)
        self.assertTrue(r['join']['ok'], r['join'])
        self.assertEqual(tc.numbers(r['path']), [*(-(-n * 25 // 30) for n in range(45)), *range(90, 165)])

    def test_an_old_colour_space_is_converted_and_the_file_says_what_it_is(self):
        tc.video(self.a); tc.video(self.b)
        red = os.path.join(self.t.name, 'red.mp4')
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'lavfi', '-i', f'color=c=0xC03020:s={tc.W}x{tc.H}:r=30:d=2', '-vf', 'scale=out_color_matrix=bt601,format=yuv420p',
                        '-colorspace', 'smpte170m', '-color_range', 'tv', '-c:v', 'libx264', '-crf', '4', red], check=True)
        r = join.render_safe(self.body(([[0, 45]], [])), {A: red, B: self.b}, self.out)
        self.assertTrue(r['join']['ok'], r['join'])
        px = subprocess.run(['ffmpeg', '-v', 'error', '-i', r['path'], '-frames:v', '1', '-vf', 'scale=in_color_matrix=bt709,format=rgb24', '-f', 'rawvideo', '-'], capture_output=True).stdout
        for got, want in zip(np.frombuffer(px, np.uint8).reshape(-1, 3).mean(0), (0xC0, 0x30, 0x20)):
            self.assertAlmostEqual(got, want, delta=4)
        self.assertIn('bt709', subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=color_space', '-of', 'csv=p=0', r['path']], capture_output=True, text=True).stdout)

    def test_a_bad_body_is_refused_before_anything_is_downloaded(self):
        ok = self.body()
        self.assertEqual(media_job.batch_plan({'items': [{'k': 'j', 'body': {**ok, 'level': 1}}]})[0][1], 'join')
        p = ok['parts']
        for k in ({'join': 2}, {'join': True}, {'more': 1}, {'level': 2}, {'fps': 0}, {'parts': p[:1]}, {'parts': p * 5}, {'parts': [p[0], {**p[1], 'x': 1}]}, {'parts': [p[0], {**p[1], 'source': 'http://x/a.mp4'}]},
                  {'parts': [p[0], {**p[1], 'video': []}]}, {'parts': [{**p[0], 'audio': [[0, 0, 1.54]]}, p[1]]}, {'parts': [{**p[0], 'video': [[0, 17000]]}, {**p[1], 'video': [[0, 1100]]}]}):
            with self.assertRaises(media_job.audiomix.Refused, msg=str(k)):
                media_job.batch_plan({'items': [{'k': 'j', 'body': {**ok, **k}}]})

    def test_a_batch_downloads_both_and_a_join_that_cannot_be_made_is_its_own_answer(self):
        tc.video(self.a); tc.video(self.b)
        files, res = os.path.join(self.t.name, 'files.json'), {}
        with open(files, 'w') as f:
            json.dump(self.files, f)
        media_job.run_batch({'items': [{'k': 'j1', 'body': self.body()}, {'k': 'j2', 'body': self.body(b=([[150, 75]], []))}]}, None, type('X', (), {'files': files})(), self.t.name, res)
        self.assertEqual([(o['k'], o['format'], o['join']['ok']) for o in res['outs']], [('j1', 'mp4', True), ('j2', 'json', False)])
        self.assertIn('past the end', res['outs'][1]['join']['why'])
        self.assertEqual(join.sources(self.body()), [A, B])


if __name__ == '__main__':
    unittest.main()
