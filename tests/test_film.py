"""engine/film.py on drawn videos (no media files, no network): which frame is seen when, what a mask, a fade, a blur, a box and words do to the picture, what is refused.

The engine itself was checked against 152 finished videos of Creatomate (2026-12-25, the README says how); these tests pin the rules that match came from. They need the
drawing packages and the fonts of the farm's image, elsewhere only the refusal of the whole job is tested:
    pip install -r requirements.txt -r farm/requirements.txt && FILM_FONTS=<folder of the fonts in farm/Dockerfile> python -m unittest tests.test_film"""
import json, os, subprocess, tempfile, unittest
from unittest import mock

import numpy as np

import test_cut as tc  # noqa: E402  (puts engine/ and worker/ on the path)
import film, media_job  # noqa: E402

URL, W, H = tc.URL, tc.W, tc.H
FLAT, MARK = URL.replace('clip', 'flat'), URL.replace('clip.mp4', 'mark.png')
SHAPE = {'type': 'shape', 'path': 'M 0 0 L 100 0 L 100 100 L 0 100 Z', 'fill_color': '#ffffff'}
WORDS = {'type': 'text', 'text': 'HAMBURG', 'font_family': 'Montserrat', 'font_weight': '700', 'fill_color': '#ffffff', 'width': '90%', 'height': '20%', 'font_size_maximum': '12 vmin',
         'x_alignment': '50%', 'y_alignment': '50%'}


def body(elements, secs=1, **k):
    return {'film': 1, 'output_format': 'mp4', 'width': W, 'height': H, 'frame_rate': 30, 'duration': secs, 'elements': elements, **k}


def clip(track, time, duration, trim=0, **k):
    return {'type': 'video', 'track': track, 'time': time, 'duration': duration, 'source': URL, 'trim_start': trim, 'volume': '0%', 'fit': 'cover', **k}


def flat(path, grey, w=W, h=H, secs=2, sides=0):
    """A video of one grey (Y), black at its left and right side."""
    f = np.full((secs * 30, h * 3 // 2, w), 128, np.uint8)
    f[:, :h] = grey
    if sides:
        f[:, :h, :sides] = f[:, :h, -sides:] = 16
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{w}x{h}', '-r', '30', '-i', '-', '-c:v', 'libx264', '-qp', '0', path],
                   input=f.tobytes(), check=True)


class Refusals(unittest.TestCase):
    def test_a_machine_without_the_drawing_packages_takes_no_film(self):
        with mock.patch.object(film, 'skia', None), self.assertRaisesRegex(media_job.audiomix.Refused, 'item v: this machine does not draw films'):
            media_job.batch_plan({'items': [{'k': 'v', 'body': body([clip(1, 0, 1)])}]})


@unittest.skipUnless(film.skia and os.path.isdir(film.FONTS), 'no drawing packages or no fonts here')
class Film(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dir = t.name
        self.src, self.flat, self.out = (os.path.join(t.name, x) for x in ('src.mp4', 'flat.mp4', 'out'))
        self.files = {URL: self.src, FLAT: self.flat, MARK: os.path.join(t.name, 'mark.png')}

    def frames(self, b, *ks):
        """Frames of a film as they are drawn, before any encoding: [(Y, U, V), ...]"""
        p, readers = film.plan(b), film.Readers()
        for u in p['pictures']:
            film.load(u, self.files[u])
        srcs = {x.clip[0]: film.source(self.files, x.clip[0]) for x in p['layers'] if x.clip}
        try:
            return [[x.copy() for x in film.picture(p, srcs, readers, k)] for k in ks]
        finally:
            readers.close()

    def render(self, b, cores=None):
        with mock.patch.object(film.os, 'sched_getaffinity', lambda _: set(range(cores or 4))):
            return film.render_safe(b, self.files, self.out)

    # ── time ──
    def test_the_file_shows_the_frames_of_the_clips_and_the_sound_of_the_body(self):
        tc.video(self.src)
        b = body([clip(1, 0, 2, 1), clip(1, 2, 1, 4), {'type': 'audio', 'track': 9, 'time': 0, 'duration': 3, 'source': URL, 'trim_start': 2}], 3)
        r = self.render(b)
        self.assertEqual((r['film']['ok'], r['film']['frames'], r['film']['parts']), (True, 90, 3), r['film'])
        self.assertEqual((r['mime'], r['format'], r['width'], r['height'], r['seconds'], r['bytes']), ('video/mp4', 'mp4', W, H, 3.0, os.path.getsize(r['path'])))
        self.assertEqual(tc.numbers(r['path']), [*range(30, 90), *range(120, 150)])
        x = tc.pcm(r['path'])
        self.assertAlmostEqual(len(x) / tc.SR, 3, delta=0.05)
        for at, tone in ((0.5, 2), (1.5, 3), (2.5, 4)):
            self.assertGreater(tc.loud(x, tc.TONES[tone], at), 0.08)
        self.assertEqual(sorted(os.listdir(self.dir)), ['out.mp4', 'src.mp4', 'src.mp4.f32'])       # nothing is left lying about
        one = self.render(b, cores=1)                                                                # on one core the same picture
        self.assertEqual((one['film']['parts'], tc.numbers(one['path'])), (1, [*range(30, 90), *range(120, 150)]))
        self.assertLess(max(r['film']['worst'], one['film']['worst']), 2)

    def test_a_clip_is_a_strip_of_the_films_own_rate(self):
        """Read off finished films, whole seconds taken away: a frame of the source stands on the strip from the place nearest to its time on, the first one from the
        beginning. So a clip cut 0.3 or 0.5 of a frame after a frame shows its first one twice."""
        for fps, trim, want in ((30, 1.01, [31, 31, 32, 33, 34]), (30, 1.55, [47, 47, 48, 49, 50]), (30, 1.09, [33, 34, 35, 36, 37]), (30, 1.16, [35, 36, 37, 38, 39]),
                                (24, 0, [0, 1, 1, 2, 3, 4, 5, 5]), (24, 1.23, [30, 30, 31, 32, 33, 33, 34, 35]), (24, 2.51, [61, 61, 62, 63, 63, 64, 65, 66]),
                                (60, 1, [60, 62, 64, 66])):
            tc.video(self.src, fps=fps, sound=False)
            self.assertEqual([number(f) for f in self.frames(body([clip(1, 0, 1, trim)]), *range(len(want)))], want, (fps, trim))

    def test_a_clip_at_another_speed(self):
        """When the page of a quiz changed in two finished films: the frame of the film -> the frame of the recording the new page begins with. At more than 100 % it
        comes two frames late, but the clip never goes slower than the film."""
        recording = {'ts': [i / 30 for i in range(360)]}
        for speed, seen in ((1.25, {15: 17, 33: 39, 38: 45, 54: 65, 57: 69, 65: 79, 68: 83, 127: 156, 129: 159, 130: 160, 146: 180, 165: 204, 169: 209, 179: 222, 183: 226}),
                            (0.93, {18: 17, 41: 39, 48: 45, 69: 65, 74: 69, 84: 79, 89: 83, 105: 98, 109: 102, 137: 128, 142: 133, 167: 156})):
            at = lambda k: film.wanted((URL, 32, 0, speed, 11.9, None), recording, round(32 + k / 30, 3), 30)
            for k, page in seen.items():
                self.assertTrue(at(k - 1) < page <= at(k), (speed, k, page, at(k - 1), at(k)))
        fast = lambda k: film.wanted((URL, 0, 0, 1.25, 11.9, None), recording, round(k / 30, 3), 30)
        self.assertEqual([fast(k) for k in (0, 1, 2, 9, 10, 11, 12, 14, 15)], [0, 1, 2, 9, 10, 12, 13, 15, 17])

    def test_a_film_has_as_many_frames_as_creatomates(self):
        self.assertEqual([film.plan(body([{**SHAPE, 'track': 1}], secs))['n'] for secs in (1, 1.15, 1.149, 48.23)], [30, 35, 34, 1447])      # a half is one more
        b = body([{**SHAPE, 'track': 1, 'time': 0.5, 'duration': 1.5}, {'type': 'audio', 'track': 2, 'time': 0, 'duration': 1, 'source': URL}])
        del b['duration']                                                                             # as long as what is in it
        self.assertEqual(film.plan(b)['total'], 2)

    def test_a_clip_is_heard_at_its_own_volume(self):
        tc.video(self.src)
        r = self.render(body([clip(1, 0, 1, 1, volume='50%'), clip(1, 1, 1, 3, volume='0%')], 2))
        x = tc.pcm(r['path'])
        self.assertAlmostEqual(tc.loud(x, tc.TONES[1], 0.5), 0.05, delta=0.01)
        self.assertLess(tc.loud(x, tc.TONES[3], 1.5), 0.002)
        x = tc.pcm(self.render(body([clip(1, 0, 1, 1, volume='100%', audio_fade_out=0.8)]))['path'])     # a straight line down, as at the joints of two finished cuts
        self.assertAlmostEqual(tc.loud(x, tc.TONES[1], 0.6) / tc.loud(x, tc.TONES[1], 0.1), 0.5, delta=0.04)
        r = self.render(body([clip(1, 0, 1, 1, volume='100%', speed='125%', trim_duration=1.25)]))      # its sound would have to be made faster
        self.assertIn('heard at another speed', r['film']['why'])
        tc.video(self.src, amp=0)
        self.assertTrue(self.render(body([clip(1, 0, 1, 1, volume='100%', speed='125%', trim_duration=1.25)]))['film']['ok'])
        tc.video(self.src, sound=False)                                                               # a clip that has no sound at all
        self.assertTrue(self.render(body([clip(1, 0, 1, 1, volume='100%')]))['film']['ok'])

    def test_a_start_rounded_past_a_frame_begins_with_the_next_one(self):
        """A frame of 14.16667 s is before a trim_start of 14.167: four clips of four began with the one after it. That one stands for two frames then: over the whole clip
        the frames fit so (2.45 to 2.54 grey levels off in three clips) and not one earlier (2.83 to 4.69)."""
        tc.video(self.src, sound=False)
        for trim, want in ((0.667, [21, 21, 27]), (0.666, [20, 21, 27]), (2 / 3, [20, 21, 27]), (0.7, [21, 22, 28])):
            self.assertEqual([number(f) for f in self.frames(body([clip(1, 0, 1, trim)]), 0, 1, 7)], want, trim)
        b = body([clip(1, 0, 1, 1.067, trim_duration=0.999)], 1)
        self.assertEqual([number(f) for f in self.frames(b, 0, 27, 28, 29)], [33, 59, 60, 61])

    def test_a_clip_that_begins_just_before_a_frame_begins_there(self):
        """0.765 s is 0.05 of a frame before frame 23: the clip shows its first frame then, not already the next one (22 clips measured)."""
        tc.video(self.src, sound=False)
        for at in (0.765, 0.766, 0.767):
            self.assertEqual([number(f) for f in self.frames(body([clip(1, at, 1, 2)], 2), 23, 24, 40)], [60, 61, 77], at)

    def test_a_slowed_clip_is_a_strip_of_frames_of_its_own(self):
        """Measured on a clip at 70 % that begins at 1.733 s with trim_start 0.65: frame of the film -> frame of the source. Then on short ones at 52 % in a row, which begin
        between two frames of the film."""
        seen = {52: 20, 53: 20, 54: 21, 55: 22, 56: 22, 57: 23, 58: 24, 59: 24, 60: 25, 61: 26, 62: 26, 63: 27, 64: 28, 65: 29, 70: 32, 71: 33, 72: 33, 73: 34, 80: 39, 81: 40, 82: 40,
                83: 41, 91: 47, 92: 47, 93: 48, 94: 49}
        tc.video(self.src, sound=False)
        b = body([clip(1, 1.733, 1.432, 0.65, trim_duration=1, speed='70%')], 4)
        self.assertEqual([number(f) for f in self.frames(b, *seen)], list(seen.values()))
        self.assertEqual(int(self.frames(b, 95)[0][0].max()), 16)                                    # 3.167 s: it is over
        b = body([clip(1, round(1.2 + n * 0.192, 3), 0.192, 2.1, trim_duration=0.1, speed='52%') for n in range(6)], 3)
        self.assertEqual([number(f) - 63 for f in self.frames(b, *range(36, 71))], [0, 1, 2, 2, 3, 3] * 4 + [0, 1, 2, 2, 3] + [0, 1, 2, 2, 3, 3])
        film.plan(body([clip(1, 0, 1.766, 1, trim_duration=1.37, speed='78%')], 2))                    # a rounded speed: 10 ms short, but no frame is missing
        with self.assertRaisesRegex(film.Refused, 'speed or trim_duration'):
            film.plan(body([clip(1, 0, 1.766, 1, trim_duration=1.33, speed='78%')], 2))

    def test_the_same_clip_twice_at_once_and_a_way_back_in_time(self):
        tc.video(self.src, sound=False)
        left = {'type': 'composition', 'track': 2, 'time': 0, 'duration': 2, 'elements': [clip(1, 0, 2, 4), {**SHAPE, 'track': 2, 'mask_mode': 'alpha', 'width': '50%', 'x': '25%'}]}
        for n, f in zip((0, 20, 40), self.frames(body([clip(1, 0, 1, 1), clip(1, 1, 1, 0), left], 2), 0, 20, 40)):
            under = n + 30 if n < 30 else n - 30
            self.assertEqual(number(f), (n + 120) & 15 | under & 240)                                # four squares of each

    # ── the picture ──
    def test_a_fade_is_slow_fast_slow(self):
        up = {**SHAPE, 'track': 1, 'time': 0, 'duration': 2, 'animations': None}
        del up['animations']
        words = {'type': 'composition', 'track': 1, 'time': 0, 'duration': 2, 'elements': [{**up}],
                 'animations': [{'type': 'fade', 'time': 0, 'duration': 0.5}, {'type': 'fade', 'time': 'end', 'reversed': True, 'duration': 0.5}]}
        got = [float(f[0][100, 90]) for f in self.frames(body([words], 2), 0, 3, 6, 9, 12, 15, 30, 45, 48, 51, 54, 57)]
        k = lambda p: 2 * p * p if p < .5 else 1 - 2 * (1 - p) ** 2
        for v, p in zip(got, [0, .2, .4, .6, .8, 1, 1, 1, .8, .6, .4, .2]):
            self.assertAlmostEqual(v, 16 + 219 * k(p), delta=1.6)

    def test_a_fade_that_begins_fast_and_a_colour_that_changes(self):
        """Creatomate's file of the packshot: 0.6 s, quadratic-out, its strength frame by frame. And six captions that turn from one colour into another."""
        out = {'type': 'composition', 'track': 1, 'time': 0, 'duration': 1, 'elements': [{**SHAPE, 'track': 1}],
               'animations': [{'type': 'fade', 'time': 0, 'duration': 0.6, 'easing': 'quadratic-out'}]}
        for f, p in zip(self.frames(body([out]), 0, 2, 4, 6, 8, 11, 14, 18), (0, 0.211, 0.394, 0.556, 0.692, 0.849, 0.951, 1)):
            self.assertAlmostEqual((float(f[0][100, 90]) - 16) / 219, p, delta=0.006)
        turns = {**SHAPE, 'track': 1, 'fill_color': [{'time': 0, 'value': '#000000'}, {'time': 0.2, 'value': '#000000'}, {'time': 0.6, 'value': '#ffffff'}]}
        k = lambda p: 2 * p * p if p < .5 else 1 - 2 * (1 - p) ** 2
        for f, p in zip(self.frames(body([turns]), 3, 6, 9, 12, 15, 18, 25), (0, 0, .25, .5, .75, 1, 1)):
            self.assertAlmostEqual((float(f[0][100, 90]) - 16) / 219, k(p), delta=0.006)
        with self.assertRaises(film.Refused):
            film.plan(body([{**turns, 'fill_color': [{'time': 0, 'value': '#000000', 'easing': 'linear'}]}]))

    def test_a_group_with_a_place_of_its_own(self):
        """Shares are of the group, a vmin is of the film: the corners of the logo's plate in four films. A group shown larger grows from its anchor."""
        box = {**SHAPE, 'track': 1, 'width': '50%', 'height': '50%'}
        group = {'type': 'composition', 'track': 1, 'time': 0, 'duration': 1, 'x': '50%', 'y': '50%', 'width': '40%', 'height': '50%', 'elements': [box]}
        ink = lambda e: tuple(int(v) for q in np.nonzero(self.frames(body([e]), 0)[0][0][::, ::] > 128)[::-1] for v in (q.min(), q.max()))
        self.assertEqual(ink(group), (72, 107, 120, 199))
        self.assertEqual(ink({**group, 'x_scale': '200%', 'y_scale': '200%'}), (54, 125, 80, 239))
        self.assertEqual(ink({**group, 'x_scale': '200%', 'y_scale': '200%', 'y_anchor': '100%', 'y': '75%'}), (54, 125, 0, 159))
        round_ = {**group, 'elements': [{**box, 'width': '100%', 'height': '100%', 'border_radius': '10 vmin'}]}
        y = self.frames(body([round_]), 0)[0][0]                                                      # 72 x 160 px from (54, 80) on, corners of 18 px, not of 7.2
        self.assertEqual([int(y[80 + d, 54 + d]) for d in (0, 4, 7, 20)], [16, 16, 235, 235])
        with self.assertRaisesRegex(film.Refused, 'round corners'):
            film.plan(body([{**SHAPE, 'track': 1, 'path': 'M 0 0 L 100 50 L 0 100 Z', 'border_radius': 5}]))

    def test_a_clip_in_a_box_of_any_size(self):
        """It covers the box, what goes over is cut off, and a box between two pixels has soft edges."""
        flat(self.flat, 200, 320, 320, sides=60)
        y = self.frames(body([clip(1, 0, 1, source=FLAT, width=81, height=160.5, x=60, y=100)]), 0)[0][0]     # 160.5 x 160.5 behind it: 81 of them are seen, no black side
        rows, cols = y[:, 60] > 128, y[100] > 128
        self.assertEqual((int(rows.sum()), int(cols.sum()), sorted({*map(int, y[100, 21:99])})), (160, 80, [200]))
        self.assertAlmostEqual(int(y[100, 19]), (200 + 16) / 2, delta=2)                              # 19.5: half of a pixel
        tc.video(self.src, sound=False)
        y = self.frames(body([clip(1, 0, 1, 1, width='150%', height='150%')]), 5)[0][0]              # larger than the frame: its middle
        self.assertEqual(y.shape, (H, W))
        small = self.frames(body([clip(1, 0, 1, source=FLAT, width=40, height=40)]), 0)[0][0]         # an eighth of its size is read as small as that: no stripes
        self.assertEqual((int(small[160, 90]), int(small[160, 72]), int(small[100, 90])), (200, 16, 16))

    def test_a_picture_is_drawn_as_large_as_its_box_lets_it(self):
        im = np.zeros((40, 80, 4), np.uint8); im[:, :, 3] = 255; im[:, 40:, :3] = 255; im[:20, :40, 3] = 0      # black | white, its upper left quarter is see-through
        film.cv2.imwrite(self.files[MARK], im)
        flat(self.flat, 126)
        e = {'type': 'image', 'track': 2, 'time': 0, 'duration': 0.5, 'source': MARK, 'fit': 'contain', 'width': 120, 'height': 200, 'x': '50%', 'y': '50%'}
        a, b = self.frames(body([clip(1, 0, 1, source=FLAT), e]), 0, 20)
        y = a[0]                                                                                      # 120 x 60 px from (30, 130) on
        self.assertEqual([int(y[p]) for p in ((140, 60), (180, 60), (160, 120), (125, 90), (195, 90))], [126, 16, 235, 126, 126])
        self.assertEqual(int(b[0][180, 60]), 126)
        self.assertEqual(film.sources(body([e])), [MARK])
        with open(self.files[MARK], 'wb') as f:
            f.write(b'<svg/>')
        self.assertIn('not a png', self.render(body([e]))['film']['why'])

    def test_a_mask_lets_through_what_lies_below_it_in_its_group(self):
        flat(self.flat, 180)
        group = {'type': 'composition', 'track': 2, 'time': 0, 'duration': 1,
                 'elements': [clip(1, 0, 1, source=FLAT), {**SHAPE, 'track': 2, 'width': '50%', 'height': '50%', 'mask_mode': 'alpha'}]}
        y = self.frames(body([{**SHAPE, 'track': 1, 'fill_color': '#000000'}, group]), 5)[0][0]
        self.assertEqual((int(y[160, 90]), int(y[160, 20]), int(y[40, 90])), (180, 16, 16))
        self.assertEqual((int(y[82, 47]), int(y[78, 47]), int(y[82, 42])), (180, 16, 16))
        soft = {**group['elements'][1], 'blur': 12}                                                   # a soft mask: half of it at its own edge
        y = self.frames(body([{**group, 'elements': [group['elements'][0], soft]}]), 5)[0][0]
        self.assertAlmostEqual(int(y[160, 45]), (180 + 16) / 2, delta=4)

    def test_layers_of_a_group_are_put_together_before_its_mask_and_its_fade(self):
        flat(self.flat, 180)
        both = [{**SHAPE, 'track': 1, 'time': 0, 'duration': 1}, clip(2, 0, 1, source=FLAT)]             # white, and a grey clip that hides it
        soft = {**SHAPE, 'track': 3, 'width': '50%', 'height': '50%', 'blur': 12, 'mask_mode': 'alpha'}
        y = self.frames(body([{'type': 'composition', 'track': 1, 'time': 0, 'duration': 1, 'elements': [*both, soft]}]), 5)[0][0]
        self.assertAlmostEqual(int(y[160, 45]), (180 + 16) / 2, delta=4)                              # no white shines through at the soft edge
        self.assertEqual((int(y[160, 90]), int(y[20, 90])), (180, 16))
        inner = {'type': 'composition', 'track': 1, 'time': 0, 'duration': 1, 'elements': both}
        fade = {'type': 'composition', 'track': 1, 'time': 0, 'duration': 1, 'elements': [inner, {**SHAPE, 'track': 2, 'width': '50%', 'mask_mode': 'alpha'}],
                'animations': [{'type': 'fade', 'time': 0, 'duration': 0.4}]}
        a, b = self.frames(body([fade]), 6, 20)                                                       # half way, and there
        self.assertEqual((int(b[0][160, 90]), int(b[0][160, 10])), (180, 16))
        self.assertAlmostEqual(int(a[0][160, 90]), (180 + 16) / 2, delta=1)

    def test_a_mask_that_ends_early_lets_everything_through_afterwards(self):
        flat(self.flat, 180)
        group = {'type': 'composition', 'track': 1, 'time': 0, 'duration': 1,
                 'elements': [clip(1, 0, 1, source=FLAT), {**SHAPE, 'track': 2, 'time': 0, 'duration': 0.5, 'width': '50%', 'mask_mode': 'alpha'}]}
        a, b = self.frames(body([group]), 5, 20)
        self.assertEqual((int(a[0][160, 90]), int(a[0][160, 10]), int(b[0][160, 10])), (180, 16, 180))
        group['elements'][1] = {'type': 'composition', 'track': 2, 'time': 0, 'duration': 1, 'mask_mode': 'alpha', 'elements': [{**SHAPE, 'track': 1, 'time': 0, 'duration': 0.5, 'width': '50%'}]}
        a, b = self.frames(body([group]), 5, 20)                                                      # the mask lasts, but its only shape is gone
        self.assertEqual((int(a[0][160, 90]), int(a[0][160, 10]), int(b[0][160, 90])), (180, 16, 16))

    def test_a_blurred_clip_turns_see_through_at_the_edges(self):
        flat(self.flat, 216)
        y = self.frames(body([clip(1, 0, 1, source=FLAT, blur='10 vmin')]), 0)[0][0]
        self.assertAlmostEqual(int(y[160, 90]), 216, delta=1)
        self.assertAlmostEqual(int(y[160, 0]), (216 + 16) / 2, delta=6)

    def test_a_tint_a_box_and_a_source_of_another_shape(self):
        flat(self.flat, 126)
        y = self.frames(body([clip(1, 0, 1, source=FLAT, color_overlay='rgba(0,0,0,0.5)')]), 0)[0][0]
        self.assertAlmostEqual(int(y[160, 90]), (126 + 16) / 2, delta=1)
        box = clip(1, 0, 1, source=FLAT, fit='fill', width='50%', height='25%', x='50%', y='50%')
        del box['trim_start']
        y = self.frames(body([{**box, 'width': 92, 'height': 80}]), 0)[0][0]
        self.assertEqual((int(y[160, 90]), int(y[160, 42]), int(y[160, 45]), int(y[122, 90]), int(y[118, 90])), (126, 16, 126, 126, 16))
        for w, h, sides, black in ((320, 320, 60, 0), (320, 320, 90, 20), (360, 640, 60, 30)):         # a clip of another shape fills the frame, its sides are cut off
            flat(self.flat, 200, w, h, sides=sides)
            y = self.frames(body([clip(1, 0, 1, source=FLAT)]), 0)[0][0]
            self.assertEqual((y.shape, sorted({*map(int, y[160, :max(0, black - 1)])}), sorted({*map(int, y[160, black + 1:178 - black])})), ((H, W), [16] if black else [], [200]))

    def test_colours_are_the_sources_own_and_a_bt709_source_is_brought_to_bt601(self):
        tc.video(self.src, sound=False)
        same = subprocess.run(['ffmpeg', '-v', 'error', '-i', self.src, '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-'], capture_output=True).stdout
        self.assertEqual(b''.join(x.tobytes() for x in self.frames(body([clip(1, 0, 1)]), 0)[0]), same)
        green = lambda *tag: subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'lavfi', '-i', f'color=0x20C040:s={W}x{H}:r=30:d=2', '-vf',
                                             f'scale=out_color_matrix={"bt709" if tag else "bt601"},format=yuv420p', '-c:v', 'libx264', '-qp', '0', *tag, self.flat], check=True)
        green()
        a = [int(x[60, 60]) for x in self.frames(body([clip(1, 0, 1, source=FLAT)]), 0)[0]]
        green('-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709')
        b = [int(x[60, 60]) for x in self.frames(body([clip(1, 0, 1, source=FLAT)]), 0)[0]]
        self.assertLess(max(abs(x - y) for x, y in zip(a, b)), 3, (a, b))                             # the same green, whatever it was written in
        drawn = [int(x[60, 60]) for x in self.frames(body([{**SHAPE, 'track': 1, 'fill_color': '#20C040'}]), 0)[0]]
        self.assertLess(max(abs(x - y) for x, y in zip(a, drawn)), 3, (a, drawn))

    # ── the old blur (blur_radius, blur_mode box) ──
    def test_the_old_blur_is_klingemanns(self):
        """His code as he wrote it, with the numbers of his table for a radius of 4, against ours: a picture with see-through parts, three rounds."""
        def his(px, r, mul, shift, rounds=3):
            px, (h, w) = px.astype(int), px.shape[:2]
            for _ in range(rounds):
                far, out = px[np.clip(np.arange(-r, h + r), 0, h - 1)][:, np.clip(np.arange(-r, w + r), 0, w - 1)], np.zeros_like(px)
                for y in range(h):
                    for x in range(w):
                        s = far[y:y + 2 * r + 1, x:x + 2 * r + 1].sum((0, 1)) * mul >> shift
                        out[y, x] = [*(min(255, round(v * 255 / s[3])) for v in s[:3]), s[3]] if s[3] else 0
                px = out
            return px
        px = np.random.default_rng(1).integers(0, 256, (26, 34, 4), dtype=np.uint8)
        px[:, :, 3] = 255; px[:, 20:, 3] = 90; px[18:, :, 3] = 0
        blur, want = film.Haze(4, px[:, :, 3]), his(px, 4, 203, 14)
        got = np.dstack([blur.colours(px[:, :, :3]), blur.alpha]).astype(int)
        self.assertLessEqual(int(np.abs(got - want)[want[:, :, 3] > 0].max()), 1)
        self.assertGreater(float((got == want)[want[:, :, 3] > 0].mean()), 0.999)

    def test_what_stands_near_something_see_through_turns_lighter(self):
        """The page of the quiz under the plate of the fine print: the colour is divided by the opacity in every round."""
        alpha = np.full((60, 60), 255, np.uint8); alpha[:, 30:] = 0
        blur = film.Haze(6, alpha)
        grey = blur.colours(np.full((60, 60, 3), 100, np.uint8) * (alpha > 0)[..., None])[30, :, 0].astype(int)
        self.assertEqual(int(blur.alpha[30, 5]), 255)
        self.assertAlmostEqual(int(grey[5]), 100, delta=1)
        self.assertGreater(int(grey[32]), 125)
        self.assertTrue(np.all(np.diff(grey[10:40]) >= 0), grey[10:40])

    def test_the_radius_and_the_place_on_the_canvas_of_a_group(self):
        """Solved from finished films: a group of 469.152 x 926.976 shown three times larger is blurred by 24 where 25 was asked, and stands 1.02 of its pixels higher (33
        films); one of 359.964 x 639.936 does neither (three films); one as large as the film is as it says."""
        e = lambda r, **k: {'type': 'video', 'blur_radius': r, 'blur_mode': 'box', **k}
        size = lambda w, h, k=3: film.Frame(w, h, 30, (0, 0, k, k), (1080, 1920))
        for w, h, asked, got, up in ((469.152, 926.976, 25, 24, 1.024), (469.152, 888.576, 24, 23, None), (359.964, 639.936, 7, 7, 0.064), (1080, 1920, 25, 25, 0)):
            self.assertEqual(film.haze_of(e(asked), size(w, h)), got)
            if up is not None:
                self.assertAlmostEqual(float(film.onto(size(w, h))[1, 2]), 1 - 3 * up, delta=0.001)
        for wrong in (e(2.5), e(500), e(9, blur_mode='stack'), {'type': 'video', 'blur_radius': 9}):
            with self.assertRaisesRegex(film.Refused, 'blur'):
                film.plan(body([clip(1, 0, 1, **{k: v for k, v in wrong.items() if k != 'type'})]))

    def test_a_clip_and_a_drawing_under_the_old_blur(self):
        flat(self.flat, 200, sides=60)
        sharp, soft = (self.frames(body([clip(1, 0, 1, source=FLAT, **k)]), 0)[0][0].astype(float) for k in ({}, {'blur_radius': 8, 'blur_mode': 'box'}))
        want = sharp[160]
        for _ in range(3):
            want = np.convolve(np.pad(want, 8, 'edge'), np.ones(17) / 17, 'valid')
        self.assertLess(float(np.abs(soft[160] - want).max()), 2.5)                                    # up to one and a half grey levels darker: whole numbers, three times
        self.assertLess(float(np.abs(soft[2] - soft[160]).max()), 0.6)                                 # beyond the edge the last pixel goes on
        box = {'type': 'composition', 'track': 1, 'time': 0, 'duration': 1, 'blur_radius': 8, 'blur_mode': 'box',
               'elements': [{**SHAPE, 'track': 1, 'width': 60, 'height': 60}]}
        y = self.frames(body([box]), 0)[0][0].astype(float)
        self.assertAlmostEqual(y[160, 60], (235 + 16) / 2, delta=8)                                    # half of it at its own edge
        self.assertGreater(y[160, 90], 225)
        self.assertRaisesRegex(film.Refused, 'more than drawings', film.plan, body([{**box, 'elements': [clip(1, 0, 1)]}]))

    def test_colours_under_the_old_blur_are_ffmpegs(self):
        """It is given red, green and blue by ffmpeg's fast way, which cuts each part down to a whole number: bit for bit the same."""
        rng, w, h = np.random.default_rng(2), 64, 48
        y, u, v = rng.integers(16, 236, (h, w), np.uint8), *(rng.integers(80, 176, (h // 2, w // 2), np.uint8) for _ in range(2))
        r = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{w}x{h}', '-i', '-', '-vf', 'format=rgb24', '-f', 'rawvideo', '-'],
                           input=b''.join(x.tobytes() for x in (y, u, v)), capture_output=True, check=True).stdout
        self.assertTrue(np.array_equal(film.red_green_blue([y, u, v]), np.frombuffer(r, np.uint8).reshape(h, w, 3)))

    # ── shadows ──
    def test_a_shadow_is_a_gaussian_of_055_of_its_blur(self):
        """One width for boxes and letters, with an outline or without (63 texts and 8 plates of finished films)."""
        cast = {**SHAPE, 'fill_color': '#000000', 'shadow_color': '#ffffff', 'shadow_blur': 20, 'width': 100, 'height': 200, 'track': 1}
        row = (self.frames(body([cast]), 0)[0][0][160].astype(float) - 16) / 219                       # outside the box: 1 - Phi(d / 11)
        for d, want in ((2, 0.428), (6, 0.293), (11, 0.159), (18, 0.051)):
            self.assertAlmostEqual((row[139 + d] + row[140 + d]) / 2, want, delta=0.02)

    def test_what_casts_a_shadow_is_a_picture_of_its_own_between_the_pixels(self):
        """It begins 1.5 blurs left of the shape and above it, moved by the shadow, on no whole pixel of the film: its edges are softer by just that part."""
        box = {**SHAPE, 'width': 100, 'height': 200, 'track': 1}
        row = lambda **k: (self.frames(body([{**box, **k}]), 0)[0][0][160].astype(float) - 16) / 219
        self.assertEqual([round(float(v), 2) for v in row()[38:42]], [0, 0, 1, 1])
        none = {'shadow_color': 'rgba(255,255,255,0)', 'shadow_blur': 10}
        self.assertEqual([round(float(v), 2) for v in row(**none)[38:42]], [0, 0, 1, 1])               # 40 - 15: on a pixel
        for x in (0.25, 0.5):
            got = row(**none, shadow_x=x)[38:42]
            for v, want in zip(got, (0, x * (1 - x), 1 - x * (1 - x), 1)):
                self.assertAlmostEqual(float(v), want, delta=0.02)
        words = {**WORDS, 'track': 1, 'font_size': '12 vmin'}
        a, b = (self.frames(body([{**words, **k}]), 0)[0][0].astype(float) - 16 for k in ({}, none))
        self.assertAlmostEqual(float(b.sum() / a.sum()), 1, delta=0.01)                                # as much ink, in the same place, softer
        for axis in (0, 1):
            middle = lambda z: float((z.sum(axis) * np.arange(z.shape[1 - axis])).sum() / z.sum())
            self.assertAlmostEqual(middle(a), middle(b), delta=0.15)
        self.assertLess(float((b ** 2).sum()), float((a ** 2).sum()) * 0.97)

    def test_the_plate_of_a_text_casts_its_shadow_and_the_letters_on_it_none(self):
        """A headline of a finished film. The picture of its own begins at the plate then: where that is a whole pixel, nothing gets softer."""
        on = {**WORDS, 'track': 1, 'font_size': '12 vmin', 'background_color': '#808080'}
        _, rows, _, _, up, *_ = film.stand(on, film.Frame(W, H))
        far = 1.5 * 10 + 21.6 / 4 + 0.05 * 1.8                                                         # the blur, the room a text's box has round its letters
        pad = {'background_x_padding': (rows[0][1] - far) % 1 + 8, 'background_y_padding': (rows[0][3] - up - far) % 1 + 8}
        draw = lambda **k: self.frames(body([{**on, **pad, **k}]), 0)[0][0].astype(int)
        plain, none, cast = draw(), draw(shadow_color='rgba(255,255,255,0)', shadow_blur=10), draw(shadow_color='#ffffff', shadow_blur=10)
        self.assertLessEqual(abs(plain - none).max(), 1)
        half = draw(shadow_color='rgba(255,255,255,0)', shadow_blur=10, background_x_padding=pad['background_x_padding'] + 0.5)
        self.assertGreater(abs(plain - half)[150:170, 45:135].max(), 20)
        ys, xs = np.where(plain > 60)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        self.assertLessEqual(abs(plain - cast)[y0 + 1:y1, x0 + 1:x1].max(), 1)                          # on the plate no halo round the letters
        for y, x in ((160, x0 - 4), (160, x1 + 4), (y0 - 4, 90), (y1 + 4, 90)):
            self.assertEqual(plain[y, x], 16)
            self.assertGreater(cast[y, x], 60)

    # ── words ──
    def ink(self, *elements, k=0):
        """Where a frame is not black: (left, right, top, bottom), None = nowhere."""
        y = self.frames(body([{**e, 'track': i + 1} for i, e in enumerate(elements)]), k)[0][0] > 60
        c, r = np.flatnonzero(y.any(0)), np.flatnonzero(y.any(1))
        return (int(c[0]), int(c[-1]), int(r[0]), int(r[-1])) if len(c) else None

    def test_a_line_is_centred_and_as_wide_as_its_letters(self):
        x0, x1, y0, y1 = self.ink({**WORDS, 'font_size': '12 vmin'})
        size, face = 21.6, film.face(film.FONTS, 'Montserrat', '700', False)
        wide = face.shape('HAMBURG')[1] * size
        self.assertAlmostEqual((x0 + x1 + 1) / 2, 90, delta=1)
        self.assertAlmostEqual(x1 - x0 + 1, wide, delta=4)                                            # less the room beside H and G
        self.assertAlmostEqual(y1 - y0 + 1, 0.7 * size, delta=2)                                      # a capital of this face is 0.7 high
        left = self.ink({**WORDS, 'font_size': '12 vmin', 'x_alignment': '0%'})
        self.assertAlmostEqual(left[0], 9, delta=3)

    def test_a_quote_stands_without_kerning_in_the_font_of_the_subtitles(self):
        """Creatomate's file of Plus Jakarta Sans has no pairs for it, ours has: L'appli and d'Amazon stood 1.9 px off."""
        def given(family, pair):
            wide = film.face(film.FONTS, family, '700', False).shape
            return round(1000 * (wide(pair)[1] - sum(wide(c)[1] for c in pair)))
        self.assertEqual([given('Plus Jakarta Sans', p) for p in ("L'", "'A", 'r.', '\u00bfY')], [0, 0, -40, -127])
        self.assertEqual([given('Montserrat', p) for p in ("'A", "D'")], [-42, -17])

    def test_the_largest_size_whose_lines_fit_is_taken(self):
        e = {**WORDS, 'text': 'ONE TWO THREE FOUR', 'font_size_maximum': '40 vmin', 'track': 1}
        B = film.Frame(W, H)
        for w, h in ((90, 20), (60, 20), (90, 5), (30, 40)):
            e.update(width=f'{w}%', height=f'{h}%')
            size, lines, L, bw, bh = film.layout(film.words_of(film.runs(e['text'], e)), e, B)
            self.assertTrue(all(film.width(x) * size <= bw + 0.02 for x in lines) and len(lines) * L <= bh + 0.3 * size, (w, h, size))
            bigger, *_ = film.layout(film.words_of(film.runs(e['text'], e)), {**e, 'width': f'{w * 1.1}%', 'height': f'{h * 1.1}%'}, B)
            self.assertGreater(bigger, size * 1.05)
        self.assertEqual(film.layout(film.words_of(film.runs('ONE', e)), {**e, 'width': '90%', 'height': '90%'}, B)[0] <= 72, True)

    def test_a_line_less_is_taken_unless_it_costs_a_tenth_of_the_size(self):
        """How 20 texts stood in finished files whose box takes them in n lines and, a little larger, in n + 1."""
        e, B = {**WORDS, 'text': 'ONE TWO THREE FOUR', 'line_height': '112%'}, film.Frame(W, H)
        words = film.words_of(film.runs(e['text'], e))
        wide, tall = film.width(words[0]), 1.12 + 0.968 + 0.251                                        # the whole text as one line, two lines of it
        for one, two, most, size, n in ((8, 8.6, 30, 8, 1), (8, 8.8, 30, 8, 1), (8, 9, 30, 9, 2), (8, 10, 30, 10, 2), (8, 10, 8.2, 8.2, 2), (8, 7, 30, 8, 1)):
            box = {'width': f'{one * wide / W * 100}%', 'height': f'{two * tall / H * 100}%', 'font_size_minimum': '1 vmin', 'font_size_maximum': f'{most / 1.8} vmin'}
            got, lines, *_ = film.layout(words, {**e, **box}, B)
            self.assertEqual(len(lines), n, (one, two, most, got))
            self.assertAlmostEqual(got, size, delta=0.02)
        for over, n in ((0.004, 1), (0.0105, 2)):                                                      # a word a little over the edge: it stays, and the text is that much smaller
            box = {'width': f'{8 / (1 + over) * wide / W * 100}%', 'height': '50%', 'font_size_minimum': '1 vmin', 'font_size_maximum': f'{8 / 1.8} vmin'}
            got, lines, *_ = film.layout(words, {**e, **box}, B)
            self.assertEqual((len(lines), round(got, 2)), (n, round(8 / (1 + over), 2) if n == 1 else 8), over)

    def test_a_plate_has_steps_where_the_lines_differ_much(self):
        covers = lambda rows, *pts: [film.plate(rows, 4, 10).contains(x, y) for x, y in pts]
        below = [(0, 0, 100, 20), (40, 16, 60, 40)]                                                   # the wide line's plate ends where it ends by itself: at 20, not at 16
        self.assertEqual(covers(below, (20, 18), (20, 22), (50, 30), (80, 18), (80, 22)), [True, False, True, True, False])
        self.assertEqual(covers(below, (0.5, 0.5), (0.5, 10), (39.5, 20.5), (36, 24), (40.5, 39.5)), [False, True, True, False, False])      # the corners are round, inside too
        above = [(40, 0, 60, 20), (0, 16, 100, 40)]
        self.assertEqual(covers(above, (20, 18), (20, 14), (50, 5)), [True, False, True])
        self.assertEqual(covers([(0, 0, 100, 20), (5, 16, 95, 40), (12, 36, 88, 60)], (2, 30), (2, 50), (98, 50)), [True] * 3)                # nearly as wide: one edge
        e = {**WORDS, 'text': 'HAMBURG\nI\nHAMBUR', 'height': '40%', 'font_size': '12 vmin', 'line_height': '112%', 'fill_color': '#000000', 'background_color': '#ffffff',
             'background_x_padding': '30%', 'background_y_padding': '15%', 'background_border_radius': '10%', 'track': 1}
        y = self.frames(body([e]), 0)[0][0] > 128
        rows = [np.flatnonzero(y[160 + d]) for d in (-24, 0, 24)]                                      # a row through the middle of each line
        wide = [r[-1] - r[0] for r in rows]
        self.assertTrue(wide[0] > 4 * wide[1] and wide[2] > 4 * wide[1] and wide[0] > wide[2], wide)

    def test_marks_a_plate_an_outline_and_a_shadow(self):
        plain = self.ink(WORDS)
        self.assertIsNone(self.ink({**WORDS, 'text': '[color #000000]HAMBURG[/color]'}))
        half = self.ink({**WORDS, 'text': 'HAM[color #000000]BURG[/color]'})
        self.assertEqual(half[0], plain[0])
        self.assertLess(half[1], 95)
        self.assertNotEqual(self.ink({**WORDS, 'text': '[style italic]HAMBURG[/style]'}), plain)
        self.assertEqual(self.ink({**WORDS, 'text': 'hamburg', 'text_transform': 'uppercase'}), plain)
        plate = self.ink({**WORDS, 'fill_color': '#000000', 'background_color': '#ffffff', 'background_x_padding': '25%', 'background_y_padding': '10%'})
        self.assertTrue(plate[0] < plain[0] - 3 and plate[1] > plain[1] + 3 and plate[2] < plain[2] and plate[3] > plain[3], (plain, plate))
        self.plate_in_its_box()
        edge = self.ink({**WORDS, 'fill_color': '#000000', 'stroke_color': '#ffffff', 'stroke_width': 4})
        self.assertTrue(all(abs(abs(a - b) - 2) <= 1 for a, b in zip(edge, plain)), (plain, edge))     # half of the outline lies outside the letters
        cast = self.ink({**WORDS, 'fill_color': '#000000', 'shadow_color': '#ffffff', 'shadow_y': 30})
        self.assertAlmostEqual(cast[3] - plain[3], 30, delta=1)

    def plate_in_its_box(self):
        """The padding of a plate lies inside the text's box: measured on six plates of two finished videos, letters and edges within 0.03 px."""
        size, high = 21.6, 0.968 + 0.251                                                               # what this face takes above and below its baseline
        e = {**WORDS, 'font_size': '12 vmin', 'x_alignment': '0%', 'line_height': '100%', 'fill_color': '#000000', 'background_color': '#ffffff'}
        x0, _, y0, y1 = self.ink({**e, 'background_x_padding': '50%', 'background_y_padding': '10%', 'background_border_radius': 0})
        self.assertAlmostEqual(x0, 9, delta=1)                                                        # the box begins at 9, the plate too
        self.assertAlmostEqual(y1 - y0 + 1, (high + 0.2) * size, delta=1.5)
        letters = self.ink({**e, 'fill_color': '#ffffff', 'background_color': '#000000', 'background_x_padding': '50%', 'background_y_padding': '10%'})
        self.assertAlmostEqual(letters[0] - self.ink({**e, 'fill_color': '#ffffff', 'background_color': None})[0], size / 2, delta=1)
        tight = {**WORDS, 'width': '50%', 'height': '30%', 'font_size_maximum': '40 vmin', 'track': 1, 'background_color': '#ffffff', 'background_x_padding': '30%', 'background_y_padding': '15%'}
        for w, h in ((50, 30), (90, 5)):
            e = {**tight, 'width': f'{w}%', 'height': f'{h}%'}
            got, lines, _, bw, bh = film.layout(film.words_of(film.runs(e['text'], e)), e, film.Frame(W, H))
            wide, tall = film.width(lines[0]) * got + 0.6 * got, (high + 0.3) * got
            self.assertTrue(wide <= bw + 0.02 and tall <= bh + 0.02 and (wide > bw - 0.1 or tall > bh - 0.1), (w, h, got, wide, bw, tall, bh))

    def test_a_transcript_is_shown_page_by_page(self):
        said = [{'value': v, 'time': t, 'duration': 0.1, 'sentence': s} for v, t, s in (('one', 0.1, 0), ('two', 0.2, 0), ('three', 0.3, 0), ('four.', 0.4, 0), ('Five', 0.6, 1))]
        e = {**WORDS, 'transcript_source': said, 'transcript_effect': 'color', 'transcript_color': '#ffffff', 'transcript_maximum_length': 7}
        del e['text']
        self.assertEqual(film.pages(e, 1), [(0.1, 0.3, 'one two'), (0.3, 0.6, 'three four.'), (0.6, 0.7, 'Five')])
        self.assertEqual([bool(self.ink({**e, 'time': 0, 'duration': 1}, k=k)) for k in (0, 2, 3, 20, 21, 25)], [False, False, True, True, False, False])
        said = [{'value': v, 'time': n, 'duration': 1, 'sentence': 0} for n, v in enumerate(('la', 'petite', 'maison', '?'))]
        paged = lambda most: [x[2] for x in film.pages({**e, 'transcript_source': said, 'transcript_maximum_length': most}, 4)]        # as in 4,245 sentences of finished files
        self.assertEqual([paged(n) for n in (17, 16, 10, 9)], [['la petite maison ?'], ['la petite maison', '?'], ['la petite maison', '?'], ['la petite', 'maison ?']])

    def test_words_that_jump(self):
        e = {**WORDS, 'x': [{'time': 0, 'value': '40%'}, {'time': 0.499, 'value': '40%'}, {'time': 0.5, 'value': '60%'}]}
        self.assertAlmostEqual(self.ink(e, k=20)[0] - self.ink(e, k=10)[0], 36, delta=1)
        with self.assertRaisesRegex(film.Refused, 'it moves'):
            film.plan(body([{**e, 'track': 1, 'x': [{'time': 0, 'value': '40%'}, {'time': 0.5, 'value': '60%'}]}]))

    # ── what is not drawn ──
    def test_what_is_not_known_is_refused_before_anything_is_downloaded(self):
        ok, words, shape = clip(1, 0, 1), {**WORDS, 'track': 2}, {**SHAPE, 'track': 3}
        plan = lambda b: media_job.batch_plan({'items': [{'k': 'v', 'body': b}]})
        self.assertEqual(plan(body([ok, words, shape]))[0][1], 'film')
        nothing = {'id': 'x', 'visible': True, 'dynamic': ['source'], 'animations': []}       # words that change nothing
        same = [film.plan(body([{**ok, **k}, words, shape])) for k in ({}, nothing)]
        self.assertEqual(*([(x.t0, x.t1, x.clip) for x in p['layers']] for p in same))
        self.assertEqual(len(film.plan(body([ok, {**words, 'visible': False}, shape]))['layers']), 2)
        self.assertEqual(film.sources(body([ok, {'type': 'audio', 'track': 9, 'source': FLAT, 'time': 0, 'duration': 1}], against=URL.replace('clip', 'theirs'))),
                         [URL, FLAT, URL.replace('clip', 'theirs')])
        wrong = [body([ok], film=2), body([ok], film=True), body([ok], output_format='gif'), body([ok], width=181), body([ok], frame_rate=29.97), body([ok], more=1), body([]), body([ok], 0), body([ok], 301),
                 body([ok], against='http://x/a.mp4'), body([{**ok, 'type': 'image'}]), body([{'type': 'image', 'track': 1, 'source': MARK}]), body([None]), body('x'), body([{**words, 'animations': 5}]), body([{**shape, 'path': None}]),
                 body([{k: v for k, v in ok.items() if k != 'track'}]), body([{k: v for k, v in ok.items() if k != 'duration'}]), body([ok, {k: v for k, v in ok.items() if k != 'time'}])]
        for k in ({'volume': 'loud'}, {'visible': 'no'}, {'fit': 'contain'}, {'source': 'file:///etc/passwd'}, {'speed': '5%'}, {'trim_duration': 0.5}, {'x': '10%', 'blur': 5}, {'width': 91, 'height': 80, 'fit': 'fill'},
                  {'blur': 'soft'}, {'color_overlay': 'red'}, {'mask_mode': 'alpha'}, {'animations': [{'type': 'fade', 'time': 0, 'duration': 1, 'easing': 'bounce-out'}]}, {'time': float('nan')}, {'time': -1}):
            wrong.append(body([{**ok, **k}]))
        for k in ({'font_family': 'Papyrus'}, {'font_family': '../..'}, {'font_weight': '650'}, {'text': 'ひと'}, {'text': '[size 20]a[/size]'}, {'fill_color': 'white'}, {'letter_spacing': '5%'},
                  {'transcript_effect': 'karaoke', 'transcript_source': []}, {'animations': [{'type': 'scale', 'time': 0, 'duration': 1}]}, {'animations': [{'type': 'fade', 'time': 0.5, 'duration': 1}]},
                  {'text': None}, {'width': '2 em'}, {'font_size': 0}, {'background_color': 'rgba(0,0,0,0.6)', 'shadow_color': '#000000'}):
            wrong.append(body([ok, {**words, **k}]))
        for k in ({'path': 'M 0 0 Q 1 1 2 2'}, {'path': 'M 0'}, {'fill_mode': 'radial'}, {'mask_mode': 'luma'}, {'rotation': 5}):
            wrong.append(body([ok, {**shape, **k}]))
        wrong += [body([{'type': 'composition', 'track': 1, 'elements': [{**ok, 'volume': '100%'}]}]),          # a clip that is heard in a group
                  body([{**shape, 'mask_mode': 'alpha', 'track': 1}, words]),                          # a layer over a mask
                  body([{'type': 'composition', 'track': 1, 'elements': [{**words, 'mask_mode': 'alpha'}, ok]}]),
                  body([ok, {'type': 'audio', 'track': 9, 'source': URL, 'time': 0, 'duration': 1, 'audio_fade_in': 'x'}])]
        for b in wrong:
            with self.assertRaises(media_job.audiomix.Refused, msg=str(b)[:300]):
                plan(b)

    def test_a_film_that_cannot_be_made_is_its_own_answer(self):
        tc.video(self.src, sound=False)
        r = self.render(body([clip(1, 0, 1, 5.5)]))
        self.assertEqual((r['film']['ok'], r['format'], 'past the end' in r['film']['why']), (False, 'json', True), r['film'])
        with open(r['path']) as f:
            self.assertEqual(json.load(f), r['film'])
        whole = film.decode                                                                          # a file whose frames are not the ones that were drawn
        with mock.patch.object(film, 'decode', lambda *a: iter(list(whole(*a))[::-1])):
            r = self.render(body([clip(1, 0, 1, 0), {**SHAPE, 'track': 2, 'time': 0.5, 'duration': 0.5}]))
        self.assertIn('not what was drawn', r['film']['why'])
        self.assertEqual(sorted(os.listdir(self.dir)), ['out.json', 'out.mp4', 'src.mp4', 'src.mp4.f32'])

    def test_a_batch_draws_it_and_says_how_close_it_is_to_a_finished_file(self):
        tc.video(self.src)
        b = body([clip(1, 0, 2, 1), {**WORDS, 'track': 2, 'time': 0.5, 'duration': 1}], 2)
        theirs, other = URL.replace('clip', 'theirs'), URL.replace('clip', 'other')
        for u, x in ((theirs, b), (other, body([clip(1, 0, 2, 2)], 2))):
            self.files[u] = os.path.join(self.dir, u[-9:-4])
            os.rename(self.render(x)['path'], self.files[u])
        files, res = os.path.join(self.dir, 'files.json'), {}
        with open(files, 'w') as f:
            json.dump(self.files, f)
        media_job.run_batch({'items': [{'k': k, 'body': {**b, 'against': u}} for k, u in (('a', theirs), ('b', other))]}, None, type('A', (), {'files': files})(), self.dir, res)
        a, z = (o['film']['like'] for o in res['outs'])
        self.assertEqual((a['ok'], a['frames'], a['low']), (True, [60, 60], 0), a)
        self.assertGreater(a['mean'], 0.999)
        self.assertTrue(z['ok'] and z['mean'] < 0.97 and z['low'] > 30, z)


def number(f):
    """The number a frame of test_cut.video() carries."""
    return sum(1 << b for b in range(8) if f[0][25:55, 8 + b * 22:18 + b * 22].mean() > 128)


if __name__ == '__main__':
    unittest.main()
