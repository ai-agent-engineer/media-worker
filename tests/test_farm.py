"""Tests for the farm (farm/app.py): which job a call starts, how it is run, and that it is the same job as in the GitHub lane. No network, no account.

    pip install -r requirements.txt -r farm/test-requirements.txt && python -m unittest discover -s tests"""
import importlib.util, json, os, pathlib, re, sys, tempfile, time, unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
HERE = all(importlib.util.find_spec(m) for m in ('modal', 'fastapi', 'httpx'))
if HERE:
    from fastapi.testclient import TestClient
    from modal._serialization import serialize_data_format
    from modal.client import _Client
    from modal_proto import api_pb2
    sys.path.insert(0, str(ROOT / 'farm'))
    import app as farm

IDS = {'job': 'rec' + 'J' * 14, 'jobs': 'rec' + 'J' * 14 + ',rec' + 'K' * 14, 'base': 'app' + 'B' * 14, 'table': 'tbl' + 'T' * 14, 'field': 'fld' + 'F' * 14, 'key': 'mix'}
text = lambda path: (ROOT / path).read_text(encoding='utf-8')


@unittest.skipUnless(HERE, 'modal, fastapi or httpx is not installed')
class Farm(unittest.TestCase):
    def door(self, file, body):
        """What the door answers -> (status, the jobs it started)."""
        started = []

        def stand_in(lane):
            async def spawn(sent, ids): started.append((lane, abs(time.time() - sent) < 5, ids))
            return mock.Mock(spawn=mock.Mock(aio=spawn))
        with mock.patch.dict(farm.START, {lane: stand_in(lane) for lane in farm.START}):
            r = TestClient(farm.door.local()).post(f'/repos/someone/media-worker/actions/workflows/{file}/dispatches', json=body)
        return r.status_code, started

    def test_the_call_that_starts_a_job_on_github_starts_the_same_one_here(self):
        for lane, names in farm.JOBS.items():
            ids = {k: IDS[k] for k in names}
            self.assertEqual(self.door(f'{lane}.yml', {'ref': 'main', 'inputs': ids}), (204, [(lane, True, ids)]))

    def test_what_is_no_job_starts_nothing(self):
        whole = {k: IDS[k] for k in farm.JOBS['media']}
        self.assertEqual(self.door('erase.yml', {'ref': 'main', 'inputs': whole}), (404, []))
        for inputs in ({k: v for k, v in whole.items() if k != 'key'}, {**whole, 'job': 'rec1; rm'}, {**whole, 'key': '--files'}, {**whole, 'body': 'x'}, {}, None, 'x'):
            self.assertEqual(self.door('media.yml', {'ref': 'main', 'inputs': inputs}), (422, []), inputs)

    def test_both_lanes_have_the_same_jobs_inputs_and_time_limits(self):
        for lane, names in farm.JOBS.items():
            flow = text(f'.github/workflows/{lane}.yml')
            self.assertEqual(tuple(re.findall(r'^      (\w+):\n        description:', flow, re.M)), names)
            minutes = int(re.search(r'^    timeout-minutes: (\d+)', flow, re.M)[1])
            self.assertIn(f'@app.function(**machine, timeout={minutes} * 60)\ndef {lane}(', text('farm/app.py'))
            self.assertIn(f'worker/{lane}_job.py', flow)
        others = {f.stem for f in (ROOT / '.github/workflows').iterdir()} - set(farm.JOBS)
        self.assertEqual(others, {'test', 'farm', 'deploy'})          # a new lane on GitHub needs its twin here

    def test_the_machine_holds_what_the_jobs_install_by_themselves_elsewhere(self):
        sys.path.insert(0, str(ROOT / 'engine'))
        import sweep
        held = [x for f in ('requirements.txt', 'farm/requirements.txt') for x in text(f).split('\n') if x and not x.startswith('#')]
        drawing = [x for x in held if x.split('==')[0] in ('skia-python', 'uharfbuzz')]                                                # engine/film.py runs here only
        self.assertEqual((sorted(sweep.READER), len(drawing)), (sorted(set(held) - set(drawing)), 2))
        browser = re.findall(r'playwright(?::v|@)([\d.]+)', text('farm/Dockerfile') + text('.github/workflows/loc.yml') + text('.github/workflows/shot.yml'))
        self.assertEqual((len(browser), len(set(browser))), (4, 1))

    def run_here(self, lane, script, sent=None):
        """work() with a stand-in for the worker's script -> what it was given."""
        with tempfile.TemporaryDirectory() as root:
            (pathlib.Path(root) / 'worker').mkdir()
            (pathlib.Path(root) / 'worker' / f'{lane}_job.py').write_text(
                'import json, os, sys\n'
                'said = {"argv": sys.argv[1:], "run": os.environ["GITHUB_RUN_ID"], "key": os.environ["FAL_KEY"], "cores": len(os.sched_getaffinity(0)), "empty": os.listdir(sys.argv[-1]) == []}\n'
                'with open("said.json", "w") as f: json.dump(said, f)\n' + script)
            cores = os.sched_getaffinity(0)
            try:
                with mock.patch.dict(os.environ, {'FAL_KEY': 'k'}), mock.patch.object(farm.modal, 'current_function_call_id', lambda: 'fc-1'):
                    farm.work(lane, sent or time.time(), {k: IDS[k] for k in farm.JOBS[lane]}, root)
            finally:
                os.sched_setaffinity(0, cores)
            said = pathlib.Path(root) / 'said.json'
            return json.loads(said.read_text()) if said.exists() else None

    def test_a_job_gets_its_ids_its_keys_a_new_folder_and_its_share_of_the_cores(self):
        with mock.patch.object(farm, 'CORES', 1):
            for lane, names in farm.JOBS.items():
                got = self.run_here(lane, '')
                self.assertEqual(got.pop('argv')[:-2], [x for k in names for x in (f'--{k}', IDS[k])])
                self.assertEqual(got, {'run': 'fc-1', 'key': 'k', 'cores': 1, 'empty': True})

    def test_a_job_of_no_record_is_taken_and_its_answer_fetched_by_its_number(self):
        job, asked = {'v': 1, 'kind': 'batch', 'items': [{'k': 1, 'body': {}}]}, []

        async def spawn(sent, given):
            asked.append((abs(time.time() - sent) < 5, given))
            return mock.Mock(object_id='fc-0123456789abcdef')

        def fetched(status=None, unfinished=0, gives=None):
            """What GET /jobs/… answers when Modal's server says this of the call. The client between the two is the real one: which error it makes of what is its own affair."""
            async def outputs(request, **_):
                self.assertEqual((request.function_call_id, request.timeout), ('fc-0123456789abcdef', 0))
                data = {'data': serialize_data_format(gives, api_pb2.DATA_FORMAT_CBOR)} if status == 'SUCCESS' else {'exception': 'x'}
                item = [api_pb2.FunctionGetOutputsItem(result=api_pb2.GenericResult(status=f'GENERIC_STATUS_{status or "UNSPECIFIED"}', **data), data_format=api_pb2.DATA_FORMAT_CBOR)]
                return api_pb2.FunctionGetOutputsResponse(outputs=item if status else [], num_unfinished_inputs=unfinished)
            client = object.__new__(_Client)
            client.__dict__.update(_closed=False, _control_plane_stub=mock.Mock(FunctionGetOutputs=outputs))
            with mock.patch.object(_Client, '_client_from_env', client):
                r = web.get('/jobs/fc-0123456789abcdef')
            return r.status_code, r.json().get('state'), r.json().get('step')
        with mock.patch.object(farm, 'alone', mock.Mock(spawn=mock.Mock(aio=spawn))):
            web = TestClient(farm.door.local())
            r = web.post('/jobs', json=job)
            self.assertEqual((r.status_code, r.json(), asked), (202, {'id': 'fc-0123456789abcdef'}, [(True, job)]))
            for wrong in ({}, {'kind': 'batch', 'items': []}, {'v': 1, 'kind': 'batch'}, {'v': 1, 'kind': 'mix', 'items': []}, {'v': 1, 'kind': 'loc', 'body': {}}, [job], 'x'):
                self.assertEqual((web.post('/jobs', json=wrong).status_code, len(asked)), (422, 1), wrong)
        self.assertEqual(fetched(unfinished=1), (202, 'running', None))
        self.assertEqual(fetched('SUCCESS', gives={'state': 'done', 'outs': []}), (200, 'done', None))
        self.assertEqual(fetched('SUCCESS', gives={'state': 'failed', 'step': 'download 1 sources'}), (200, 'failed', 'download 1 sources'))
        self.assertEqual([fetched(x) for x in ('TIMEOUT', 'FAILURE', 'TERMINATED', 'INTERNAL_FAILURE')], [(200, 'failed', 'time')] + [(200, 'failed', 'machine')] * 3)
        self.assertEqual([fetched(), fetched('SUCCESS')], [(404, None, None)] * 2)          # kept no longer; the call of a record's job, which gives nothing back
        self.assertEqual([web.get(f'/jobs/{x}').status_code for x in ('fc-1', 'ap-0123456789abcdef', 'fc-0123456789abcde%0a')], [404] * 3)

    def test_the_answer_of_a_job_of_no_record_comes_back_a_failed_one_too(self):
        job = {'v': 1, 'kind': 'batch', 'items': []}
        script = """import json, os, sys
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
said = {'state': 'failed', 'job': json.load(open(a['--body'])), 'keys': [k for k in ('FAL_KEY', 'AIRTABLE_TOKEN') if k in os.environ], 'run': os.environ['GITHUB_RUN_ID']}
json.dump(said, open(a['--answer'], 'w'))
sys.exit(1)"""
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, {'FAL_KEY': 'k', 'AIRTABLE_TOKEN': 't'}), \
                mock.patch.object(farm.modal, 'current_function_call_id', lambda: 'fc-1'), mock.patch.object(farm.os, 'sched_setaffinity'):
            (pathlib.Path(root) / 'worker').mkdir()
            (pathlib.Path(root) / 'worker/media_job.py').write_text(script)
            self.assertEqual(farm.answer(time.time(), job, root), {'state': 'failed', 'job': job, 'keys': ['FAL_KEY'], 'run': 'fc-1'})
            self.assertEqual(farm.answer(time.time() - farm.LATE - 1, job, root)['step'], 'start')
            (pathlib.Path(root) / 'worker/media_job.py').write_text('raise SystemExit(1)')
            with self.assertRaises(FileNotFoundError):
                farm.answer(time.time(), job, root)

    def test_a_failed_job_turns_the_call_red_and_an_old_one_is_not_started(self):
        with self.assertRaises(farm.subprocess.CalledProcessError):
            self.run_here('media', 'sys.exit(1)')
        self.assertIsNone(self.run_here('media', '', sent=time.time() - farm.LATE - 1))


if __name__ == '__main__':
    unittest.main()
