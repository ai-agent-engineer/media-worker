"""Tests for the record side of worker/endcard_job.py and worker/static_job.py: which answer goes into which job.
The record is a dict here and the engines are stubs: no media files, no network.

    python -m unittest discover -s tests"""
import contextlib, io, json, os, sys, tempfile, unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'engine'))
sys.path.insert(0, os.path.join(ROOT, 'worker'))
import endcard_job
import static_job

IDS = {'job': 'rec' + 'J' * 14, 'base': 'app' + 'B' * 14, 'table': 'tbl' + 'T' * 14, 'field': 'fld' + 'F' * 14}
VIDEO = {'v': 1, 'state': 'sent', 'src': 'https://files.example/one.mp4', 'card': 'https://files.example/card.mp4', 'md5': 'm1', 'tries': 1}
STILL = {'v': 1, 'kind': 'static', 'state': 'sent', 'src': 'https://files.example/one.png', 'md5': 'm1', 'tries': 1,
         'want': {'cta': 'GO', 'prices': 'keep'}, 'read': {'model': 'm', 'prompt': 'p'}, 'edit': {'model': 'e'}}


class Record:
    """One field of one record; down = that many of the next reads fail."""
    def __init__(self, job): self.job, self.patches, self.down = job, 0, 0

    def http(self, method, url, body=None, headers=None):
        if method == 'GET':
            if self.down: self.down -= 1; raise RuntimeError('GET … HTTP 503')
            return {'fields': {IDS['field']: json.dumps(self.job)}}
        self.patches += 1
        self.job = json.loads(body['fields'][IDS['field']])
        return {}


def run(module, record, meanwhile=lambda: None, error=None):
    """One run of the job on the record; `meanwhile` happens in the middle of the work. -> (exit code, what was printed)."""
    def work(*_):
        meanwhile()
        if error: raise RuntimeError(error)
        return {'kind': 'none', 'why': 'no card'} if module is endcard_job else {'cta': None, 'price_tags': []}
    probe = {'w': 1, 'h': 1, 'fps': 30.0, 'dur': 9.0, 'audio': True}
    out, code = io.StringIO(), 0
    with contextlib.ExitStack() as x:
        for target, name, stub in [
            (endcard_job, 'http', record.http), (endcard_job, 'fetch', lambda src, path: path),
            (endcard_job.endcard, 'probe', lambda path: probe), (endcard_job.endcard, 'find_cut', work),
            (static_job, 'download', lambda src, path: path), (static_job, 'load', lambda path: (mock.Mock(shape=(9, 9, 3)), None)),
            (static_job, 'read', work), (static_job.sf, 'plan', lambda *_: [])]:
            x.enter_context(mock.patch.object(target, name, stub))
        argv = ['job'] + [a for k, v in IDS.items() for a in ('--' + k, v)] + ['--work', x.enter_context(tempfile.TemporaryDirectory())]
        x.enter_context(mock.patch.object(sys, 'argv', argv))
        x.enter_context(mock.patch.dict(os.environ, {'AIRTABLE_TOKEN': 'none', 'GITHUB_RUN_ID': '7'}))
        x.enter_context(contextlib.redirect_stdout(out))
        try: module.main()
        except SystemExit as e: code = e.code
        finally: module.run_job.LOG.close()
    return code, out.getvalue()


def each():
    """Both jobs, each on a record of its own: (module, record, its job, the answer the stubs lead to)."""
    return [(module, Record(dict(job)), job, answer) for module, job, answer in ((endcard_job, VIDEO, 'none'), (static_job, STILL, 'current'))]


class WhoseAnswer(unittest.TestCase):
    def test_the_answer_joins_the_job_and_the_callers_keys_stay(self):
        for module, r, job, answer in each():
            r.job.update(state='running', run='6', out='https://files.example/old', error='old')
            self.assertEqual(run(module, r)[0], 0)
            self.assertEqual((r.job['state'], r.job['run']), (answer, '7'))
            self.assertEqual({k: r.job[k] for k in job if k != 'state'}, {k: job[k] for k in job if k != 'state'})
            self.assertNotIn('out', r.job)
            self.assertNotIn('error', r.job)

    def test_a_newer_job_in_the_field_is_not_touched_by_the_old_answer_or_the_old_failure(self):
        for error in (None, 'the engine stopped'):
            for module, r, job, _ in each():
                newer = {**job, 'src': 'https://files.example/two', 'md5': 'm2'}
                code, said = run(module, r, lambda: setattr(r, 'job', dict(newer)), error)
                self.assertEqual((r.job, r.patches, code), (newer, 1, 0))
                self.assertIn('another job by now', said)
                self.assertNotIn('files.example', said)

    def test_other_wishes_for_the_same_file_are_a_newer_job(self):
        for module, r, job, _ in each():
            newer = {**job, **({'card': 'https://files.example/card-2.mp4'} if module is endcard_job else {'want': {'cta': 'GO', 'prices': 'remove'}})}
            run(module, r, lambda: setattr(r, 'job', dict(newer)))
            self.assertEqual(r.job, newer)

    def test_the_same_job_sent_again_takes_the_answer(self):
        for module, r, job, answer in each():
            run(module, r, lambda: setattr(r, 'job', {**job, 'tries': 2, 'sentAt': 'later'}))
            self.assertEqual((r.job['state'], r.job['tries'], r.job['sentAt']), (answer, 2, 'later'))

    def test_a_state_of_the_callers_own_stays(self):
        for state in ('skip', 'writing', 'swapped', 'trashed'):
            for module, r, _, _ in each():
                code, _ = run(module, r, lambda: r.job.update(state=state))
                self.assertEqual((r.job['state'], code), (state, 0))

    def test_a_job_that_has_its_answer_is_left_alone_and_a_failed_one_is_tried_again(self):
        for state in ('done', 'current', 'none', 'refused', 'review', 'writing', 'swapped', 'skip'):
            for module, r, _, _ in each():
                r.job['state'] = state
                code, said = run(module, r)
                self.assertEqual((r.job['state'], r.patches, code), (state, 0, 0))
                self.assertNotIn('download', said)
        for module, r, _, answer in each():
            r.job['state'] = 'failed'
            run(module, r)
            self.assertEqual(r.job['state'], answer)

    def test_a_failure_is_written_into_its_own_job(self):
        for module, r, _, _ in each():
            code, _ = run(module, r, error='the engine stopped')
            self.assertEqual((r.job['state'], r.job['error'], code), ('failed', 'the engine stopped', 1))

    def test_a_job_nobody_could_read_stays_sent(self):
        for module, r, job, _ in each():
            r.down = 1
            self.assertEqual((run(module, r)[0], r.job, r.patches), (1, job, 0))


if __name__ == '__main__':
    unittest.main()
