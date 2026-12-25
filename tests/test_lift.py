"""engine/lift.py on a drawn video (no media files, no network): white captions on a black plate that lets a fifth of a moving picture through."""
import json, os, subprocess, sys, tempfile, unittest
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'engine'))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'worker'))
import lift, media_job, stills  # noqa: E402

W, H, N = 1080, 1920, 130
S = 'https://v3b.fal.media/files/x/s.mp4'
Y0, Y1, PAD, ROUND, SHARE = 1200, 1262, (24, 30), 30, 0.2
#        first frame, frame after the last, words, share of the picture its plate lets through
PAGES = [(4, 36, 'every morning', SHARE), (36, 70, 'and now', SHARE), (74, 98, 'solid', 0.0), (98, 126, 'I love it', SHARE)]
LOW = {'I love it': 50}     # this plate reaches the print under it
CUTS = 72, 98               # another picture from these frames on
SPLIT = 1226, 1240          # rows of the line in a split screen
FONT, SIZE, THICK = cv2.FONT_HERSHEY_DUPLEX, 2.7, 7


def ground():
    """A soft picture larger than the frame, light and dark, in colour"""
    r = np.random.default_rng(3)
    f = sum(cv2.resize(r.normal(0, a, (H // z + 8, W // z + 60, 3)).astype(np.float32), (W + 500, H + 60), interpolation=cv2.INTER_CUBIC) for z, a in ((240, 55), (60, 22), (16, 9)))
    return np.clip(135 + f, 20, 235).astype(np.uint8)


GROUND = ground()


def words(text):
    (w, _), _ = cv2.getTextSize(text, FONT, SIZE, THICK)
    return (W - w) // 2, (W + w) // 2


def box(text):
    x0, x1 = words(text)
    return x0 - PAD[0], x1 + PAD[0], Y0 - PAD[1], Y1 + PAD[1] + LOW.get(text, 0)


def cover(text):
    """The plate's share of every pixel, its corners round"""
    x0, x1, y0, y1 = box(text)
    m = np.zeros((H, W), np.uint8)
    cv2.rectangle(m, (x0 + ROUND, y0), (x1 - ROUND - 1, y1 - 1), 255, -1)
    cv2.rectangle(m, (x0, y0 + ROUND), (x1 - 1, y1 - ROUND - 1), 255, -1)
    for x in (x0 + ROUND, x1 - ROUND - 1):
        for y in (y0 + ROUND, y1 - ROUND - 1):
            cv2.circle(m, (x, y), ROUND, 255, -1, cv2.LINE_AA)
    return m[..., None].astype(np.float32) / 255


def letters(text, edge):
    """The words' own share of every pixel, and with a dark edge round them the share of both"""
    m = np.zeros((H, W), np.uint8)
    cv2.putText(m, text, (words(text)[0], Y1), FONT, SIZE, 255, THICK, cv2.LINE_AA)
    both = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge + 1,) * 2)) if edge else m
    return [v[..., None].astype(np.float32) / 255 for v in (m, both)]


def bare(n, split=False):
    f = GROUND[n // 4:n // 4 + H, 3 * n:3 * n + W]
    f = f.copy() if n < CUTS[0] else np.maximum(f[::-1, ::-1] // 12, 1) + 226 if n < CUTS[1] else f[::-1, ::-1].copy()          # (a street, a light screen, a street)
    if split:                                   # the white line between two halves of the screen: under the plates, behind the letters
        f[SPLIT[0]:SPLIT[1]] = 250
    return printed(f)


def printed(f):
    """A legal line over everything, a plate too"""
    for thick, grey in ((6, 10), (2, 250)):
        cv2.putText(f, 'Actor portrayal, not a real customer', (230, 1350), cv2.FONT_HERSHEY_SIMPLEX, 1, (grey,) * 3, thick, cv2.LINE_AA)
    return f


def video(path, captions, split=False, edge={}):
    p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '30', '-i', '-',
                          '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '8', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
    m, ink = {p[2]: cover(p[2]) for p in captions}, {p[2]: letters(p[2], edge.get(p[2], 0)) for p in captions}
    for n in range(N):
        f = bare(n, split)
        for a, b, text, share in captions:
            if a <= n < b:
                f = (f * (1 - m[text] * (1 - share))).round().astype(np.uint8)
                f = printed(f)
                own, both = ink[text]
                f = (f * (1 - both) + 255 * own).round().astype(np.uint8)
        p.stdin.write(f.tobytes())
    p.stdin.close()
    assert p.wait() == 0


def read(captions):
    """What lines.py answers about them"""
    X, Y = 1000 / W, 1000 / H
    return [[round(a / 30, 2), round(b / 30, 2), round(words(t)[0] * X, 1), round(words(t)[1] * X, 1), round(Y0 * Y, 1), round(Y1 * Y, 1), None, None, None, None, t] for a, b, t, _ in captions]


def grey(path, rows):
    c, out = cv2.VideoCapture(path), []
    while True:
        ok, f = c.read()
        if not ok:
            return np.stack(out)
        out.append(cv2.cvtColor(f[rows[0]:rows[1]], cv2.COLOR_BGR2GRAY))


class Lift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.t.cleanup)
        cls.src, cls.out = (os.path.join(cls.t.name, k) for k in ('s.mp4', 'o.mp4'))
        video(cls.src, PAGES)
        cls.r = lift.lift(cls.src, 'mov', read(PAGES), cls.out)

    def test_every_see_through_caption_is_found_with_its_box_and_its_frames(self):
        r, clear = self.r, [p for p in PAGES if p[3]]
        self.assertEqual((r['ok'], r['pages'], r['opaque'], r['unclear'], len(r['done'])), (True, 4, 1, 0, 3), r)
        self.assertEqual([p['through'] for p in r['plates'] if p['pages']], [SHARE])
        for d, (a, b, text, _) in zip(r['done'], clear):
            self.assertEqual((d[0], d[1], d[6], d[7]), (round(a / 30, 2), round(b / 30, 2), b - a, 0), d)
            for got, want, z, most in zip(d[2:6], box(text), (W, W, H, H), (1.5, 1.5, 1.5, 5 if text in LOW else 1.5)):        # (letters over a side blur it)
                self.assertLessEqual(abs(got * z / 1000 - want), most, (d, text))

    def test_the_picture_comes_back_and_nothing_else_changes(self):
        rows = Y0 - 80, Y1 + 160
        a, s = grey(self.out, rows), grey(self.src, rows)
        self.assertEqual(a.shape[0], N)
        want = np.stack([cv2.cvtColor(bare(n)[rows[0]:rows[1]], cv2.COLOR_BGR2GRAY) for n in range(N)])
        off = np.abs(a.astype(np.int16) - want)
        for f, l, text, share in PAGES:
            x0, x1, y0, y1 = box(text)
            here = off[f:l, y0 - rows[0]:y1 - LOW.get(text, 0) - rows[0], x0:x1]
            if share:
                self.assertLess(here.mean(), 4, text)
                self.assertLess((here > 40).mean(), 0.003, text)
            else:
                same = np.abs(a.astype(np.int16) - s)[f:l, y0 - rows[0]:y1 - rows[0], x0:x1]
                self.assertLess(same.mean(), 2, 'a plate nothing shows through stays as it is')
        self.assertLess(np.abs(a.astype(np.int16) - s)[:98, Y1 + 60 - rows[0]:].mean(), 2, 'the print under it')

    def test_print_that_a_plate_reaches_stays_whole(self):
        rows = 1320, 1356
        a, want = grey(self.out, rows)[98:126], np.stack([cv2.cvtColor(bare(n)[rows[0]:rows[1]], cv2.COLOR_BGR2GRAY) for n in range(98, 126)])
        self.assertGreater(box('I love it')[3], rows[0] + 18, 'its plate ends in the middle of the letters')
        self.assertGreater((a[want > 225] > 190).mean(), 0.97)
        self.assertLess(np.abs(a.astype(np.int16) - want).mean(), 8)

    def test_the_kept_seconds_stay_as_they_are(self):
        out, rows = os.path.join(self.t.name, 'kept.mp4'), (Y0 - 80, Y1 + 160)
        r = lift.lift(self.src, 'mov', read(PAGES), out, keep=[[10 / 30, 20 / 30], [50 / 30, 80 / 30]])
        self.assertEqual([(round(d[0] * 30), round(d[1] * 30), d[6], d[7]) for d in r['done']], [(4, 10, 6, 0), (20, 36, 16, 0), (36, 50, 14, 0), (98, 126, 28, 0)], 'a caption with a kept shot in it has two parts')
        a, s = (grey(p, rows).astype(np.int16) for p in (out, self.src))
        same = np.abs(a - s).mean((1, 2))
        self.assertLess(max(*same[10:20], *same[50:80]), 2)
        for f, l, text, share in PAGES:
            x0, x1, y0, y1 = box(text)
            for n in [n for n in range(f, l) if share and not (10 <= n < 20 or 50 <= n < 80)]:
                want = cv2.cvtColor(bare(n)[y0:y1 - LOW.get(text, 0), x0:x1], cv2.COLOR_BGR2GRAY)
                self.assertLess(np.abs(a[n, y0 - rows[0]:y1 - LOW.get(text, 0) - rows[0], x0:x1] - want).mean(), 6, n)
        r = lift.lift(self.src, 'mov', read(PAGES), out + '.none.mp4', keep=[[0, 5]])
        self.assertEqual((r['ok'], r['why'], os.path.exists(out + '.none.mp4')), (False, 'such captions stand on kept shots only', False))

    def test_where_nobody_read_a_caption_a_solid_plate_is_told_from_a_see_through_one(self):
        V, rows, kind = lift.info(self.src, 'mov'), (Y0 - 160, Y1 + 240), (SHARE, (12.8, 102.4, 102.4))
        F = [lift.planes(b, W, rows[1] - rows[0]) for b in lift.frames(self.src, 'mov', V, rows)]
        know = {'mid': W / 2, 'off': 4, 'pad': [25] * 2, 'rows': [[Y0 - PAD[1] - rows[0], Y1 + PAD[1] - rows[0]]]}
        hits = {n: c['box'] for c, n, *_ in lift.unread(F, V, [], [], [kind], [know], 1)}
        self.assertFalse([n for n in hits if not any(a <= n < b for a, b, *_ in PAGES)], 'no plate on that frame')
        sure, sides, at = lift.place([F[20]], hits[20], kind, 1, know)
        self.assertGreater(min(sides), lift.SURE, sides)
        self.assertLess(max(abs(p - q) for p, q in zip(at[:2], box('every morning')[:2])), 3, at)
        self.assertLess(lift.place([F[80]], hits[80], kind, 1, know)[0], 0, 'a fifth of the light screen would show through')

    def test_letters_with_a_dark_outline_over_the_line_of_a_split_screen(self):
        path, out = os.path.join(self.t.name, 'split.mp4'), os.path.join(self.t.name, 'whole.mp4')
        pages = [p for p in PAGES if p[3]]
        video(path, pages, split=True, edge={p[2]: 6 for p in pages})
        r = lift.lift(path, 'mov', read(pages), out)
        self.assertEqual((r['ok'], len(r['done']), [d[7] for d in r['done']]), (True, 3, [0] * 3), r)
        rows = Y0 - PAD[1], Y1 + PAD[1]
        off = np.stack([v - cv2.cvtColor(bare(n, True)[rows[0]:rows[1]], cv2.COLOR_BGR2GRAY) for n, v in enumerate(grey(out, rows).astype(np.int16))])
        on, past = (slice(q - rows[0], z - rows[0]) for q, z in ((SPLIT[0] + 2, SPLIT[1] - 2), (SPLIT[1] + 10, rows[1])))
        for f, l, text, _ in pages:
            here = off[f:l, :, slice(*box(text)[:2])]
            self.assertLess((here[:, past] < -40).mean(), 0.004, (text, 'the outline goes with the letters'))
            self.assertLess((here[:, on] < -170).mean(), 0.04, (text, 'their pieces on the white line are no print: they do not stay with the plate round them'))

    def test_letters_that_hide_most_of_their_plates_stay(self):
        path, out, rows = os.path.join(self.t.name, 'thick.mp4'), os.path.join(self.t.name, 'thin.mp4'), (Y0 - PAD[1], Y1 + PAD[1])
        thick = [(2, 16, 'every morning', SHARE), (16, 30, 'and now', SHARE), (30, 44, 'every morning', SHARE), (44, 58, 'and now', SHARE)]
        thin = [(58, 71, 'solid', 0.45), (100, 113, 'I love it', 0.45), (113, 126, 'solid', 0.45)]
        video(path, thick + thin, edge={p[2]: 16 for p in thick})
        r = lift.lift(path, 'mov', read(thick + thin), out)
        self.assertEqual((r['ok'], r['dense'], [p['pages'] for p in r['plates'] if p['through'] == SHARE]), (True, 4, [0]), r)
        same = np.abs(grey(out, rows).astype(np.int16) - grey(path, rows)).mean((1, 2))
        self.assertLess(same[:58].max(), 2)
        self.assertTrue(r['done'])
        for d in r['done']:
            self.assertGreater(same[round(d[0] * 30):round(d[1] * 30)].min(), 5, 'the thin letters beside them go')
        r = lift.lift(path, 'mov', read(thick), out + '.none.mp4')
        self.assertEqual((r['ok'], r['why'], r['dense'], os.path.exists(out + '.none.mp4')), (False, 'the letters hide most of their plates', 4, False), r)

    def test_without_such_a_plate_there_is_no_video(self):
        path, out = os.path.join(self.t.name, 'solid.mp4'), os.path.join(self.t.name, 'none.mp4')
        pages = [(4, 60, 'every morning', 0.0), (60, 120, 'solid', 0.0)]
        video(path, pages)
        r = lift.lift(path, 'mov', read(pages), out)
        self.assertEqual((r['ok'], r['why'], r['opaque'], os.path.exists(out)), (False, 'no see-through plate', 2, False), r)
        r = lift.lift(path, 'mov', [], out)
        self.assertEqual((r['ok'], r['why']), (False, 'no lines in the bands'))

    def test_what_a_lift_body_may_hold(self):
        good = {'lift': 1, 'source': S, 'bands': [[0, 3, 400, 600], [3, 9.5, 600, 800]]}
        for b in good, {**good, 'keep': []}, {**good, 'keep': [[2.05, 3.5], [4, 5]]}:
            self.assertEqual(media_job.batch_plan({'items': [{'k': 'lift1', 'body': b}]})[0][:2], ('lift1', 'lift'))
        for b in ({**good, 'lift': 2}, {**good, 'lift': True}, {**good, 'more': 1}, {**good, 'lines': 1}, {**good, 'source': 'http://x/a.mp4'}, {**good, 'bands': []},
                  {**good, 'bands': [[0, 3, 400, 410]]}, {**good, 'bands': [[0, 3, 400, '600']]}, {'lift': 1, 'source': S},
                  *({**good, 'keep': q} for q in ('2-3', [2, 3], [[2]], [[3, 2]], [[2, '3']], [[-1, 3]], [[0, True]], [[0, 1]] * 201))):
            with self.assertRaises(Exception, msg=b):
                media_job.batch_plan({'items': [{'k': 'lift1', 'body': b}]})

    def test_in_a_batch_the_answer_has_the_lines_too_and_a_failure_is_the_items_own(self):
        body, seen = {'lift': 1, 'source': S, 'bands': [[0, 4, 600, 700]], 'keep': [[1, 2]]}, {}
        with open(os.path.join(self.t.name, 'files.json'), 'w') as f:
            json.dump({S: self.src}, f)
        go = lambda: (lambda res: media_job.run_batch({'items': [{'k': 'gaps', 'body': {'gaps': 1, 'source': S}}, {'k': 'lift1', 'body': body}]}, None,
                                                      mock.Mock(files=os.path.join(self.t.name, 'files.json')), self.t.name, res) or res['outs'])({})
        with mock.patch.object(lift, '_packages', side_effect=subprocess.TimeoutExpired('x', 1)):
            out = go()
        self.assertEqual([(o['k'], o['format']) for o in out][1], ('lift1', 'json'))
        self.assertEqual(out[1]['lift'], {'ok': False, 'why': 'it failed: TimeoutExpired'})
        real, answer = subprocess.run, {'lift': {'ok': True, 'pages': 1, 'done': [], 'of': 120, 'rate': 30.0}, 'lines': {'ok': True, 'n': 1, 'rate': 6.0, 'read': 1, 'lines': []}}

        def run(cmd, **k):
            if os.path.basename(str(cmd[1])) != 'lift.py':
                return real(cmd, **k)
            seen.update(k['env'], asked=[json.loads(c) for c in cmd[3:-2]])
            with open(cmd[-1], 'w') as f:
                json.dump(answer, f)
            if 'of' in answer['lift']:
                real(['cp', self.out, cmd[-2]], check=True)
        with mock.patch.dict(os.environ, {'AIRTABLE_TOKEN': 'x', 'FAL_KEY': 'y'}), mock.patch.object(lift, '_packages', return_value='/lib'), \
                mock.patch.object(lift.subprocess, 'run', side_effect=run):
            out = go()
            self.assertEqual((out[1]['lift']['ok'], out[1]['lines']['ok'], out[1]['format'], out[1]['width'], seen.pop('asked')), (True, True, 'mp4', W, [[[0.0, 4.0, 600.0, 700.0]], [[1.0, 2.0]], [], []]))
            self.assertEqual(sorted(seen), ['LANG', 'PATH', 'PYTHONPATH'])
            answer['lift'] = {'ok': False, 'why': 'no see-through plate'}
            out = go()
            self.assertEqual((out[1]['lift']['ok'], out[1]['lines']['ok'], out[1]['format']), (False, True, 'json'))
            answer['lift'] = {'ok': False, 'why': 'no bands', 'print': {'lines': [{'rows': [700, 720]}], 'asked': [{'ok': True}]}, 'of': 120, 'rate': 30.0}
            body.update(bands=[], print=[{'rows': [700, 720], 'times': [[0, 4]], 'text': 'Prices may vary'}])
            out = go()
            self.assertEqual((out[1]['lift']['print']['asked'], out[1]['format'], seen.pop('asked')), ([{'ok': True}], 'mp4', [[], [[1.0, 2.0]], [{'rows': [700.0, 720.0], 'times': [[0.0, 4.0]], 'text': 'Prices may vary'}], []]), 'fine print alone is reason enough for a file')
            del body['print']
            body['title'] = [{'rows': [160, 230], 'times': [[0, 4]], 'shot': [0, 4.5], 'text': 'Take the quiz'}]
            for ok, fmt in ((True, 'mp4'), (False, 'json')):
                answer['lift'] = {'ok': False, 'why': 'no bands', **({'of': 120, 'rate': 30.0} if ok else {}), 'title': {'asked': [{'ok': False}, {'ok': ok}]}}
                out = go()
                self.assertEqual((out[1]['lift']['title']['asked'][1]['ok'], out[1]['format'], seen.pop('asked')),
                                 (ok, fmt, [[], [[1.0, 2.0]], [], [{'rows': [160.0, 230.0], 'times': [[0.0, 4.0]], 'shot': [0.0, 4.5], 'text': 'Take the quiz'}]]), 'and so is a title that went')


class Parts(unittest.TestCase):
    class Said:
        """A plate that answers from a table: what its rim says (None = nothing) and how surely its letters stand there"""
        def __init__(self, a, b, says):
            self.a, self.b, self.says, self.bx = a, b, says, [0, 10, 0, 10]
        share, words, astray = lambda p, y: p.says(y)[0], lambda p, F: p.says(F[0])[1], lambda p, looks: False

    def test_a_frame_belongs_to_the_caption_whose_rim_it_shows(self):
        # over the next caption's letters the first one's seem to stand as well, and its rim cannot tell; in the dark the second one's rim once says less comes through than its plate lets
        first = self.Said(0, 1, lambda n: (1.0, 0.95) if n < 30 else (None, 0.6))
        second = self.Said(1, 2, lambda n: (0.0, 0.0) if n < 30 else (-1.0, 0.98) if 40 <= n < 47 else (1.0, 0.99))
        lift.stand([(n,) for n in range(60)], {'fps': 30}, [first, second])
        self.assertEqual((first.on, second.on), (list(range(30)), list(range(30, 60))))

    def test_a_caption_that_was_read_twice_is_one(self):
        F, V, every = [(n,) for n in range(60)], {'fps': 30}, list(range(60))
        one = self.Said(0, 2, lambda n: (1.0, 0.95 + n % 2 / 50))
        twin = self.Said(0, 2, lambda n: (1.0, 0.96))               # the same words once more, joined with an app's: a better match on every other frame
        lift.stand(F, V, [one, twin])
        self.assertEqual(sorted((one.on, twin.on)), [[], every], 'no change to and fro')
        one = self.Said(0, 2, lambda n: (1.0, 0.8 if n == 25 else 0.97))
        twin = self.Said(0, 2, lambda n: (1.0, 0.88))
        lift.stand(F, V, [one, twin])
        self.assertEqual((one.on, twin.on), ([n for n in every if n != 25], [25]))
        plates, on, full, wrong = lift.settle(F, V, [one, twin])
        self.assertEqual((plates, one.on, full, wrong), ([one], every, {one: every}, 0), 'the frame the other one took and does not keep')

    def test_a_plate_goes_on_while_its_whole_rim_stands_and_no_other_is_there(self):
        F, V = [(n,) for n in range(90)], {'fps': 30}
        frames = lambda plates: [sorted(n for n in p.on) for p in lift.settle(F, V, plates)[0]]
        there = lambda a, b, words=1e9: lambda n: ((1.0, 0.97 if n <= words else 0.0) if a <= n <= b else (0.0, 0.0))
        # found on a frame before anybody read it, then read: the first of the two ends in front of the caption's last frame
        self.assertEqual(frames([self.Said(0.15, 0.2, there(4, 18)), self.Said(0.2, 0.65, there(4, 18))]), [list(range(4, 19))])
        # an empty plate for 0.6 s after its words
        self.assertEqual(frames([self.Said(1, 1.3, there(30, 58, words=39))]), [list(range(30, 59))])
        # past the time round its words (10 frames) only what is wholly there goes on: not a fade, and nothing where its rim cannot tell
        fades = lambda n: (0.0, 0.0) if n < 30 or n > 60 else (1.0, 0.97) if n < 45 else (0.5, 0.0)
        self.assertEqual(frames([self.Said(1, 1.3, fades)]), [list(range(30, 51))])
        dark = lambda n: (None, 0.97 if 30 <= n < 40 else 0.0)
        self.assertEqual(frames([self.Said(1, 1.3, dark)]), [list(range(30, 40))])
        # the next caption stands in the same place, the first one's rim would fit it too
        self.assertEqual(frames([self.Said(1, 1.3, there(30, 80, words=39)), self.Said(1.35, 1.9, lambda n: (1.0, 0.99) if 40 <= n <= 60 else (0.0, 0.0))]),
                         [list(range(30, 40)), list(range(40, 61))])

    def test_print_is_a_line_that_stands_on_the_plate(self):
        def found(*bits):
            """What Print keeps of these bright boxes (x, y, w, h), which stand still while the picture under them changes; the plate is x 60-340, y 60-140"""
            F = [(cv2.resize(np.random.default_rng(n // 10).integers(20, 150, (10, 20), np.uint8), (400, 200)),) for n in range(120)]
            for f in F:
                for x, y, w, h in bits:
                    f[0][y:y + h, x:x + w] = 235
            cover = np.zeros((102, 302), np.uint8)
            cover[11:91, 11:291] = 1
            plate = self.Said(1.3, 1.7, None)
            plate.bx, plate.on, plate.lim, plate.deep = (50, 350, 50, 150), list(range(40, 50)), ((0, 160),), cv2.distanceTransform(cover, cv2.DIST_L2, 5)[1:-1, 1:-1]
            m = lift.Print(F, [{plate: 1} if n in plate.on else {} for n in range(120)], [], 30, 1, cv2).of(plate)
            return None if m is None else [bool(m[y - 50 + h // 2, x - 50 + w // 2]) for x, y, w, h in bits]
        line = [(80 + 12 * n, 132, 6, 14) for n in range(10)]       # a legal line the plate's lower edge crosses
        beside = [(52, 90, 6, 9), (342, 80, 6, 9), (200, 52, 9, 6)]
        self.assertEqual(found(*line), [True] * 10)
        self.assertEqual(found(*line, (220, 142, 6, 6), *beside), [True] * 11 + [False] * 3, 'a dot of the line under the plate is the line, a bright spot beside the plate is not')
        self.assertIsNone(found(*beside, *[(52, 62 + 12 * n, 6, 9) for n in range(2)]))

    def test_lines_of_one_time_and_place_are_one_caption(self):
        l = lambda a, b, x0, x1, y0, y1: [a, b, x0, x1, y0, y1, None, None, None, None, '']
        c = lift.captions([l(0, 2, 300, 700, 600, 630), l(0, 2, 350, 650, 640, 670), l(1, 3, 100, 200, 900, 920), l(5, 5.04, 1, 2, 3, 4)])
        self.assertEqual([(p['a'], p['b'], p['box']) for p in c], [(0, 2, [300, 700, 600, 670]), (1, 3, [100, 200, 900, 920])])

    def test_a_side_is_proven_by_what_stands_on_both_sides_of_it(self):
        kind = 0.2, (13, 102, 102)
        out = np.array([[[200.], [150.], [90.], [18.]], [[128.]] * 4, [[128.]] * 4], np.float32)
        plate = kind[0] * out + np.array(kind[1], np.float32)[:, None, None]
        self.assertGreater(lift.proof(out, plate, kind)[0], 0.9)
        self.assertLess(lift.proof(out, out, kind)[0], -0.9)
        dark = np.array([[[17.]] * 4, [[128.]] * 4, [[128.]] * 4], np.float32)
        self.assertLess(abs(lift.proof(dark, dark, kind)[0]), 0.1, 'over a black coat nothing can tell')


if __name__ == '__main__':
    unittest.main()
