"""engine/title.py on a drawn picture (no media files, no network): a title over things laid out on a blurred ground.

What it takes was checked by eye on 101 titles of 73 real 9:16 videos (2026-12-25): 55 went clean, the others stand on people, streets and patterns and are
left alone. These tests pin what that rests on: only the letters change, a thing beside them or reaching in from outside stays, and a ground that is not calm is refused."""
import os, sys, tempfile, time, unittest
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_fineprint as FP  # noqa: E402  (its reader for the whole way; it sets the paths of engine and worker)
import lift, media_job, title  # noqa: E402

W, H, WORDS = 1080, 1920, 'BEFORE YOUR LAST ORDER'
V = {'w': W, 'h': H, 'fps': 30}
RNG = np.random.default_rng(7)
BLUR = cv2.resize(cv2.GaussianBlur(RNG.integers(20, 130, (40, 24, 3)).astype(np.float32), (0, 0), 1.5), (W, H), interpolation=cv2.INTER_CUBIC).clip(0, 255).astype(np.uint8)
AT, SCALE = (90, 400), 2.0                      # the title's first baseline
THING = (400, 470, 470, 600)                    # something laid out right under it: x0, y0, x1, y1


def ink_of(text, at):
    m = cv2.putText(np.zeros((H, W), np.uint8), text, at, cv2.FONT_HERSHEY_DUPLEX, SCALE, 255, 6, cv2.LINE_AA)
    return m, cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))


def words(f, text=WORDS, at=AT, ink=(255,) * 3, rim=(0,) * 3, s=1.0):
    g = f.astype(np.float32)
    for m, colour in zip(reversed(ink_of(text, at)), (rim, ink)):
        if colour is not None:
            m = m[..., None] / np.float32(255) * s
            g = g * (1 - m) + np.array(colour, np.float32) * m
    return (g + 0.5).astype(np.uint8)


def box(text=WORDS, at=AT):
    y, x = np.nonzero(ink_of(text, at)[0])
    return x.min(), x.max() + 1, y.min(), y.max() + 1


def thing(f):
    x0, y0, x1, y1 = THING
    f = f.copy()
    cv2.rectangle(f, (x0, y0), (x1, y1), (40, 30, 200), -1)
    return f


def planes(f):
    return [p.copy() for p in lift.planes(cv2.cvtColor(f, cv2.COLOR_BGR2YUV_I420).tobytes(), W, H)]


def line(a, b, bx, text):
    """What the reader tells of words that stand in the pixels bx"""
    return [a, b, *(round(v * 1000 / W) for v in bx[:2]), *(round(v * 1000 / H) for v in bx[2:]), None, None, None, None, text]


def learn(draw, lines, text=WORDS, shot=(0, 3), read=None, count=90, rows=(170, 215)):
    ask = {'rows': list(rows), 'times': [list(shot)], 'shot': list(shot), 'text': text}

    def some(ns, see):
        got = {n: planes(draw(n)) for n in range(max(ns) + 1)}
        for n, P in got.items():
            see(n, P)
        return {n: got[n] for n in ns}
    return title.learn([ask], lines, V, count, some, read)


def off(f, want, bx, room=40):
    """How far the light of f is off the wanted picture, round the box"""
    x0, x1, y0, y1 = bx
    at = slice(max(0, y0 - room), y1 + room), slice(max(0, x0 - room), x1 + room)
    return np.abs(f[0][at].astype(np.int16) - planes(want)[0][at])


class Letters(unittest.TestCase):
    def gone(self, ground, text=WORDS, lines=None, **ink):
        (t,), told = learn(lambda n: words(ground, text, **ink), lines or [line(0, 3, box(text), text)], text)
        self.assertTrue(told[0]['ok'], told)
        P = planes(words(ground, text, **ink))
        t.off(30, P)
        return P

    def test_the_letters_go_and_the_thing_right_under_them_keeps_its_bytes(self):
        ground = thing(BLUR)
        P = self.gone(ground)
        d = off(P, ground, box())
        self.assertLess(np.percentile(d, 99), 8)
        self.assertLess(d.max(), 30)
        x0, y0, x1, y1 = THING
        for p, q, k in zip(P, planes(ground), (1, 2, 2)):
            np.testing.assert_array_equal(p[y0 // k:y1 // k, x0 // k:x1 // k], q[y0 // k:y1 // k, x0 // k:x1 // k])

    def test_dark_letters_on_paper_and_coloured_ones_go_too(self):
        paper = np.full((H, W, 3), (225, 240, 250), np.uint8)
        for ink in (20, 20, 20), (140, 40, 200):
            self.assertLess(off(self.gone(paper, ink=ink, rim=None), paper, box()).max(), 8, ink)

    def test_letters_as_light_as_the_wall_go_with_their_outline(self):
        wall = np.full((H, W, 3), 215, np.uint8)
        self.assertLess(off(self.gone(wall, ink=(238,) * 3), wall, box()).max(), 8)

    def test_a_plate_goes_with_its_words(self):
        x0, x1, y0, y1 = box()
        plate = cv2.rectangle(BLUR.copy(), (x0 - 14, y0 - 14), (x1 + 14, y1 + 14), (255,) * 3, -1)
        (t,), told = learn(lambda n: words(plate, ink=(10,) * 3, rim=None), [line(0, 3, box(), WORDS)])
        P = planes(words(plate, ink=(10,) * 3, rim=None))
        t.off(30, P)
        self.assertLess(np.percentile(off(P, BLUR, box()), 99), 12)

    def test_other_words_beside_it_are_no_ground(self):
        two = words(BLUR, 'JOIN THE CAPSULE', (90, 490))
        P = self.gone(two, lines=[line(0, 3, box(), WORDS), line(0, 3, box('JOIN THE CAPSULE', (90, 490)), 'JOIN THE CAPSULE')])
        self.assertLess(np.percentile(off(P, two, box(), 0), 99), 10, 'their light is not smeared into its place')

    def test_letters_that_fill_the_picture_from_side_to_side_have_ground_round_them(self):
        """A button on an end card, 155 pixels tall: its place was larger than the part that was looked at, no ground was left and a grey box stood there"""
        dark, text, at = np.full((H, W, 3), 22, np.uint8), 'QUIZ', (60, 700)
        f = cv2.putText(dark.copy(), text, at, cv2.FONT_HERSHEY_DUPLEX, 8.6, (255,) * 3, 30, cv2.LINE_AA)
        y, x = np.nonzero(f[:, :, 0] > 60)
        bx = x.min(), x.max() + 1, y.min(), y.max() + 1
        (t,), told = learn(lambda n: f, [line(0, 3, bx, text)], text, rows=(260, 370))
        P = planes(f)
        t.off(30, P)
        self.assertLess(off(P, dark, bx).max(), 8, told)

    def test_letters_that_grow_to_the_last_frame_leave_no_tips_behind(self):
        """The words of an end card grow all the time: on its last frames they reach further than on any look at them, and the tips of the T and the Z stayed as sparks"""
        dark, text = np.full((H, W, 3), 22, np.uint8), 'TAKE QUIZ'
        whole = cv2.putText(dark.copy(), text, (130, 640), cv2.FONT_HERSHEY_DUPLEX, 5.2, (255,) * 3, 34, cv2.LINE_AA)
        grown = lambda n: cv2.warpAffine(whole, cv2.getRotationMatrix2D((540, 580), 0, 0.8 + 0.2 * n / 89), (W, H), borderValue=(22,) * 3)

        def bx(n):
            y, x = np.nonzero(grown(n)[:, :, 0] > 60)
            return x.min(), x.max() + 1, y.min(), y.max() + 1
        (t,), told = learn(grown, [line(k / 2, k / 2 + 0.5, bx(15 * k + 7), text) for k in range(6)], text, rows=(270, 340))
        for n in (0, 45, 82, 86, 89):
            P = planes(grown(n))
            t.off(n, P)
            self.assertLess(off(P, dark, bx(n)).max(), 8, (n, told))

    def test_a_head_that_looks_in_from_below_stays(self):
        x0, x1, y0, y1 = box()
        head = cv2.circle(BLUR.copy(), (820, y1 + 160), 145, (90, 120, 160), -1)
        P = self.gone(head)
        at = slice(y1 + 16, y1 + 60), slice(700, 940)
        self.assertLess(np.abs(P[0][at].astype(np.int16) - planes(head)[0][at]).max(), 4)

    def test_a_bottle_cap_that_comes_up_under_the_letters_keeps_its_top(self):
        """It is as close to them as the edge of a letter that grew, but it goes on outside their place"""
        with mock.patch(f'{__name__}.SCALE', 2.8):
            text = 'ORDER NOW'
            x0, _, _, y1 = box(text)
            cap = cv2.rectangle(BLUR.copy(), (x0 + 100, y1 + 14), (x0 + 160, y1 + 140), (225, 225, 225), -1)
            ground = lambda n: cap if 68 <= n <= 76 else BLUR          # no look at the title falls there
            (t,), told = learn(lambda n: words(ground(n), text), [line(0, 3, box(text), text)], text)
            P = planes(words(cap, text))
        t.off(72, P)
        at = slice(y1 + 23, y1 + 60), slice(x0 + 105, x0 + 155)
        self.assertLess(np.abs(P[0][at].astype(np.int16) - planes(cap)[0][at]).max(), 4, told)


class Judged(unittest.TestCase):
    def test_a_ground_that_is_not_calm_is_left_alone(self):
        street = cv2.resize(RNG.integers(0, 255, (120, 68, 3)).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        gone, told = learn(lambda n: words(street), [line(0, 3, box(), WORDS)])
        self.assertEqual((gone, told[0]['ok'], told[0]['why']), ([], False, 'no calm ground'), told)

    def test_what_nobody_read_and_what_can_still_be_read_stay(self):
        gone, told = learn(lambda n: BLUR, [line(0, 3, box(), 'something else entirely')])
        self.assertEqual((gone, told[0]['why']), ([], 'nobody read it'))
        gone, told = learn(lambda n: words(BLUR), [line(0, 3, box(), WORDS)], read=lambda light: ['BEFORE YOUR'])
        self.assertEqual((gone, told[0]['why'], told[0]['left']), ([], 'it can still be read', 10))

    def test_whose_words_a_line_is(self):
        for l, yes in (('BEFORE YOUR', True), ('BEFQRE YOUR LA5T', True), ('LAST ORDER.', True), ('OR', False), ('NOWN', False), ('$9.99', False), ('ORDINARY THINGS', False)):
            self.assertEqual(title.says(l, WORDS), yes, l)
        self.assertTrue(title.says('$5', '$5'))

    def test_a_price_tag_that_says_the_same_price_is_not_the_title(self):
        text, tag = 'ALL OF THIS WAS $49', (150, 520)
        draw = lambda n: words(words(BLUR, text), '$49', tag)
        lines = [line(0, 3, box(text), text), line(0, 3, box('$49', tag), '$49')]
        (t,), told = learn(draw, lines, text)
        self.assertTrue(told[0]['ok'], told)
        P = planes(draw(30))
        t.off(30, P)
        for bx, want in (box(text), BLUR), (box('$49', tag), draw(30)):
            self.assertLess(np.percentile(off(P, want, bx, 8), 99), 8)

    def test_it_fades_only_while_what_stands_there_is_shaped_like_it(self):
        share = lambda n: min(1, n / 9) if n < 80 else 0
        draw = lambda n: words(BLUR, s=share(n)) if n < 80 else words(BLUR, 'OTHER', (240, 400))
        (t,), told = learn(draw, [line(0.27, 2.67, box(), WORDS)])
        for n in (4, 6, 40):
            P = planes(draw(n))
            t.off(n, P)
            self.assertLess(np.percentile(off(P, BLUR, box()), 99), 8, n)
        for n in (82, 88):
            P = planes(draw(n))
            t.off(n, P)
            np.testing.assert_array_equal(P[0], planes(draw(n))[0], 'other words that come after it stay')
        self.assertEqual((told[0]['shown'][0] < 0.17, told[0]['shown'][1]), (True, 2.667), told)

    def test_a_flash_of_light_hides_it_for_a_frame_or_two_and_it_still_goes(self):
        """A light leak over the cut: the reader finds the title half a second later, and on two frames before that its letters are hardly lighter than the ground"""
        glow = lambda n: {3: 0.93, 4: 1.0, 5: 0.93, 6: 0.6, 7: 0.4, 8: 0.2}.get(n, 0)
        lit = lambda im, n: cv2.addWeighted(im, 1 - glow(n), np.full_like(im, (190, 170, 235)), glow(n), 0)
        other = BLUR[::-1, ::-1]
        draw = lambda n: lit(words(BLUR), n) if n >= 2 else other
        (t,), told = learn(draw, [line(0.4, 3, box(), WORDS)])
        self.assertEqual(told[0]['shown'], [0.067, 3.0])
        for n in range(2, 12):
            P = planes(draw(n))
            t.off(n, P)
            self.assertLess(np.percentile(off(P, lit(BLUR, n), box()), 99), 8, n)
        P = planes(draw(1))
        t.off(1, P)
        np.testing.assert_array_equal(P[0], planes(draw(1))[0], 'the shot before keeps its picture')

    def test_a_whip_carries_it_past_the_cut_but_the_next_shot_keeps_its_own(self):
        after, lines = BLUR[::-1, ::-1], [line(0, 3.2, box(), WORDS)]
        for stands, last in (96, 96), (180, 93):         # it stands 6 frames past the cut at 3 s, or for good
            draw = lambda n: words(BLUR) if n < stands else after
            (t,), told = learn(draw, lines, count=180)
            self.assertEqual((t.last + 1, told[0]['shown']), (last, [0.0, round(last / 30, 3)]))
            for n in 95, 97:
                P = planes(draw(n))
                t.off(n, P)
                self.assertLess(np.percentile(off(P, BLUR if n < min(stands, last) else draw(n), box()), 99), 8, (stands, n))

    def test_the_next_shot_keeps_its_picture_when_the_cut_is_told_a_frame_late(self):
        after = BLUR[::-1, ::-1] // 2 + 110
        (t,), told = learn(lambda n: words(BLUR) if n < 88 else after, [line(0, 3, box(), WORDS)])
        self.assertEqual((told[0]['ok'], t.last), (True, 87))
        P = planes(after)
        t.off(88, P)
        np.testing.assert_array_equal(P[0], planes(after)[0])

    def test_a_letter_that_a_thing_comes_to_touch_goes_and_the_thing_stays(self):
        """A flower drifts in and touches the last letter: by its colours the letter is a part of a small one, and a big one a part of the letters"""
        paper, look = cv2.addWeighted(BLUR, 0.1, np.full_like(BLUR, 230), 0.9, 0), lambda f: words(f, ink=(30, 30, 30), rim=None)
        x, y = box()[1], (box()[2] + box()[3]) // 2
        for beside, size in (26, (28, 14)), (48, (50, 50)):
            flower = cv2.ellipse(paper.copy(), (x + beside, y), size, 0, 0, 360, (40, 60, 210), -1, cv2.LINE_AA)
            ground = lambda n: flower if n >= 80 else paper
            (t,), told = learn(lambda n: look(ground(n)), [line(0, 3, box(), WORDS)])
            self.assertTrue(told[0]['ok'], told)
            for n in 30, 80, 89:
                P = planes(look(ground(n)))
                t.off(n, P)
                self.assertLess(np.percentile(off(P, ground(n), box()), 98), 12, (size, n))

    def test_a_line_of_the_shot_before_does_not_count(self):
        gone, told = learn(lambda n: words(BLUR), [line(0, 3.08, box(), WORDS)], shot=(3, 6), count=180)
        self.assertEqual(told[0]['why'], 'nobody read it')

    def test_where_the_reader_looks(self):
        q = lambda a, b, s, e, y0, y1: {'rows': [y0, y1], 'times': [[a, b]], 'shot': [s, e], 'text': 'x'}
        self.assertEqual(title.bands([q(0, 3, 0, 3.4, 200, 240), q(1, 3, 0, 3.4, 260, 270)]), [[0, 0.5, 70, 370], [0.5, 3.4, 70, 400]])
        self.assertEqual(title.bands([q(5, 6, 4, 9, 20, 990)]), [[4.5, 6.5, 0, 1000]])


class WholeWay(FP.Read):
    def test_a_title_alone_is_reason_enough_for_a_file(self):
        """Read by the real reader, taken off, written; the shot after it keeps its picture"""
        ground, after = thing(BLUR), thing(BLUR[::-1, ::-1])
        with tempfile.TemporaryDirectory() as d:
            src, out = os.path.join(d, 's.mp4'), os.path.join(d, 'o.mp4')
            FP.write(src, lambda n: words(ground) if n < 45 else after, 60)
            ask = {'rows': [150, 200], 'times': [[0, 1.5]], 'shot': [0, 1.5], 'text': WORDS}
            r = lift.lift(src, 'mov', [], out, titles=[ask, {**ask, 'text': 'TAKE THE QUIZ'}])
            self.assertEqual([(q['ok'], q.get('why')) for q in r['title']['asked']], [(True, None), (False, 'nobody read it')], r)
            info = lift.info(out, 'mov')
            F = [lift.planes(b, W, H) for b in lift.frames(out, 'mov', info)]
        self.assertEqual((r['ok'], len(F)), (False, 60))
        for n in (0, 20, 44):
            self.assertLess(np.percentile(off(F[n], ground, box()), 99), 12, n)
        self.assertLess(np.percentile(off(F[46], after, box()), 99), 12)

    def test_the_words_of_an_end_card_go_in_a_second_file_only(self):
        """The first file shows the card as it was filmed; a caller lays the second one behind its own words"""
        card, text, at = BLUR[::-1, ::-1], 'TAKE THE QUIZ', (150, 900)
        with tempfile.TemporaryDirectory() as d:
            src, out = os.path.join(d, 's.mp4'), os.path.join(d, 'o.mp4')
            FP.write(src, lambda n: words(BLUR) if n < 30 else words(card, text, at), 60)
            asks = [{'rows': [150, 200], 'times': [[0, 1]], 'shot': [0, 1], 'text': WORDS}, {'rows': [430, 480], 'times': [[1, 2]], 'shot': [1, 2], 'text': text, 'card': 1}]
            r = lift.lift(src, 'mov', [], out, titles=asks)
            self.assertEqual(([q['ok'] for q in r['title']['asked']], r['cards'], r['of'], r['rate']), ([True, True], 1, 60, 30), r)
            first, second = ([lift.planes(b, W, H) for b in lift.frames(o, 'mov', lift.info(o, 'mov'))] for o in (out, lift.other_file(out)))
            alone = lift.lift(src, 'mov', [], os.path.join(d, 'none.mp4'), titles=asks[1:])
            self.assertEqual((alone['title']['asked'][0]['ok'], 'of' in alone), (True, False), 'words on a card alone make no file: nothing else is off this video')
            self.assertFalse(os.path.exists(os.path.join(d, 'none.mp4')))
        self.assertEqual((len(first), len(second)), (60, 60))
        for F in first, second:
            self.assertLess(np.percentile(off(F[20], BLUR, box()), 99), 12, 'the title is off both')
        self.assertLess(np.percentile(off(second[45], card, box(text, at)), 99), 12)
        self.assertLess(np.percentile(off(first[45], words(card, text, at), box(text, at)), 99), 12)

    def test_without_one_that_goes_there_is_no_file(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = os.path.join(d, 's.mp4'), os.path.join(d, 'o.mp4')
            FP.write(src, lambda n: BLUR, 20)
            r = lift.lift(src, 'mov', [], out, titles=[{'rows': [150, 200], 'times': [[0, 0.6]], 'shot': [0, 0.6], 'text': WORDS}])
            self.assertEqual((r['ok'], r['title']['asked'][0]['ok'], os.path.exists(out)), (False, False, False))


class Asked(unittest.TestCase):
    def test_what_goes_wrong_with_a_title_costs_nothing_else(self):
        F, was = [None] * 100, title.bands
        told = lambda until: lift._titles('x.mp4', 'mp4', {'fps': 30}, [{}], F, 0, until)
        self.assertEqual(told(time.time() + 20), ([], {'title': {'asked': [], 'why': 'no time left for it'}}))
        try:
            title.bands = lambda *a: 1 / 0
            gone, r = told(time.time() + 1000)
            self.assertEqual((gone, r['title']['asked'], r['title']['why'][:9]), ([], [], 'it failed'))
        finally:
            title.bands = was

    def test_what_an_ask_may_hold(self):
        good = {'lift': 1, 'source': FP.T.S, 'bands': [], 'title': [{'rows': [160, 230], 'times': [[0, 3.4]], 'shot': [0, 3.4], 'text': WORDS}]}
        ask = lambda **k: {**good, 'title': [{**good['title'][0], **k}]}
        for b in good, {**good, 'bands': [[0, 3, 400, 600]]}, {**good, 'title': good['title'] * 40}, {**good, 'print': []}, ask(card=1):
            self.assertEqual(media_job.batch_plan({'items': [{'k': 'lift1', 'body': b}]})[0][:2], ('lift1', 'lift'))
        for b in ({**good, 'title': []}, {**good, 'title': good['title'] * 41}, {**good, 'title': WORDS}, ask(rows=[230, 160]), ask(shot=[3, 3]), ask(shot=None), ask(times=[]), ask(text=5),
                  ask(text='x' * 1501), ask(more=1), ask(card=0), ask(card=True)):
            with self.assertRaises(Exception, msg=b):
                media_job.batch_plan({'items': [{'k': 'lift1', 'body': b}]})


if __name__ == '__main__':
    unittest.main()
