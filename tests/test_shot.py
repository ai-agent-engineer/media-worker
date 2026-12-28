"""Tests for worker/shot_job.py: which record gets a picture, which picture, and what the three steps know. The records are dicts, the browser and the hosting stand-ins.

    python -m unittest discover -s tests"""
import contextlib, io, json, os, subprocess, sys, tempfile, unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'worker'))
import shot_job

A, B, C = ('rec' + x * 14 for x in 'ABC')
JPG = b'\xff\xd8\xff\xe0 a picture'
link = lambda f: f'https://drive.google.com/file/d/{f}/view?usp=drivesdk'
row = lambda f, *pics, **more: {'Status': 'Done', 'Drive URL': link(f), 'Creo ID': 7, 'Auto · Play URL': 'https://play.example/?id=1', 'Preview': [{'filename': p} for p in pics], **more}


class Shot(unittest.TestCase):
    def setUp(self):
        self.table, self.wrote, self.log = {}, [], io.StringIO()
        self.page = lambda url: b'<!doctype html><html>'
        self.drawn = {}                           # number -> what the browser leaves for it; nothing said = a picture
        self.meanwhile, self.hangs = lambda: None, False

    def http(self, method, url, body=None, headers=None):
        self.assertEqual(headers, {'Authorization': 'Bearer t'})
        if method == 'POST':
            return {'records': [{'id': i, 'fields': json.loads(json.dumps(f))} for i, f in self.table.items() if i in body['filterByFormula']]}
        self.wrote.append((url.rsplit('/', 1)[1], body['fields']))
        return {}

    def browser(self, args, env=None, **_):
        self.assertFalse({'AIRTABLE_TOKEN', 'FAL_KEY', 'GITHUB_TOKEN', 'SOME_LATER_KEY'} & set(env), 'a playable’s own code runs beside no key'); self.assertIn('PATH', env)
        for html, jpg in zip(args[2::2], args[3::2]):
            what = self.drawn.get(int(os.path.basename(jpg)[:-4]), JPG)
            if what is not None:
                with open(jpg, 'wb') as f: f.write(what)
        self.meanwhile()
        if self.hangs: raise subprocess.TimeoutExpired(args, 480)
        return mock.Mock(returncode=0)

    def go(self, *ids):
        """The whole job, step by step as the workflow runs it -> the exit code of the last step."""
        code = 0
        with tempfile.TemporaryDirectory() as work, mock.patch.dict(os.environ, {'AIRTABLE_TOKEN': 't', 'FAL_KEY': 'k', 'GITHUB_TOKEN': 'g', 'SOME_LATER_KEY': 'x'}), contextlib.redirect_stdout(self.log), \
                mock.patch.object(shot_job, 'http', self.http), mock.patch.object(shot_job, 'host', lambda path, name, mime: f'https://files.example/{name}'), \
                mock.patch.object(shot_job, 'page', lambda url: self.page(url)), mock.patch.object(shot_job.subprocess, 'run', self.browser):
            for name in ('read', 'draw', 'write'):
                with mock.patch.object(sys, 'argv', ['shot_job.py', '--jobs', ','.join(ids), '--base', 'app' + 'B' * 14, '--table', 'tbl' + 'T' * 14, '--work', work, '--step', name]):
                    with self.assertRaises(SystemExit) as end: shot_job.main()
                code = end.exception.code
                if name != 'write': self.assertEqual(code, 0)
        return code

    def test_an_empty_preview_and_the_picture_of_an_earlier_file_get_a_new_one(self):
        self.table = {A: row('one'), B: row('two', '7_drv_old.jpg')}
        self.assertEqual(self.go(A, B), 0)
        self.assertEqual(self.wrote, [(i, {'Preview': [{'url': f'https://files.example/7_drv_{f}.jpg', 'filename': f'7_drv_{f}.jpg'}]}) for i, f in ((A, 'one'), (B, 'two'))])

    def test_what_is_right_a_persons_own_or_not_finished_stays(self):
        self.table = {A: row('one', '7_drv_one.jpg'), B: row('two', 'mine.png'), C: row('three', Status='Review')}
        self.assertEqual((self.go(A, B, C), self.wrote), (0, []))

    def test_a_record_that_moved_on_while_the_browser_worked_is_left_alone(self):
        for change in ({'Drive URL': link('newer')}, {'Status': 'In Progress'}, {'Preview': [{'filename': 'mine.png'}]}):
            self.table = {A: row('one')}
            self.meanwhile = lambda: self.table[A].update(change)
            self.assertEqual((self.go(A), self.wrote), (0, []), change)

    def test_one_that_gives_no_picture_holds_up_no_other_and_the_run_is_red(self):
        def page(url):
            if 'bad' in url: raise RuntimeError('not an html page')
            return b'<html>'
        self.page, self.drawn = page, {1: None, 2: b'<html>'}
        self.table = {A: row('one', **{'Auto · Play URL': 'https://bad.example/?id=1'}), B: row('two'), C: row('three')}
        self.assertEqual((self.go(A, B, C), self.wrote), (1, []))
        self.drawn = {}
        self.assertEqual((self.go(A, B, C), [i for i, _ in self.wrote]), (1, [B, C]))

    def test_a_page_that_hangs_the_browser_costs_the_others_nothing(self):
        self.table, self.drawn, self.hangs = {A: row('one'), B: row('two')}, {1: None}, True
        self.assertEqual((self.go(A, B), [i for i, _ in self.wrote]), (1, [A]))

    def test_the_public_log_names_nothing(self):
        self.table = {A: row('secretFile')}
        self.go(A)
        for word in ('secretFile', 'example', A, 'http'): self.assertNotIn(word, self.log.getvalue())

    def test_only_ids_are_taken(self):
        for jobs in ('', 'rec1', A + ',', A + ' ' + B, ','.join([A] * 41), A + "')"):
            with mock.patch.object(sys, 'argv', ['x', '--jobs', jobs, '--base', 'app' + 'B' * 14, '--table', 'tbl' + 'T' * 14, '--work', '/nowhere']), self.assertRaises(SystemExit) as end:
                shot_job.main()
            self.assertEqual(end.exception.code, 'bad --jobs')

    def test_the_file_comes_over_https_and_is_a_page(self):
        with self.assertRaises(RuntimeError): shot_job.page('file:///etc/passwd')
        asked = []

        def answer(body):
            def urlopen(req, timeout): asked.append(req.full_url); return contextlib.nullcontext(io.BytesIO(body))
            return mock.patch.object(shot_job.urllib.request, 'urlopen', urlopen)
        with answer(b'<!DOCTYPE html>\n<HTML lang="en">'): self.assertIn(b'HTML', shot_job.page('https://play.example/p?id=1'))
        with answer(b'%PDF-1.7'), self.assertRaises(RuntimeError): shot_job.page('https://play.example/p')
        self.assertEqual(asked, ['https://play.example/p?id=1&raw=1', 'https://play.example/p?raw=1'])


if __name__ == '__main__':
    unittest.main()
