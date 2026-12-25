"""Tests for the farm (farm/app.py): which job a call starts, how it is run, and that it is the same job as in the GitHub lane. No network, no account.

    pip install -r requirements.txt -r farm/test-requirements.txt && python -m unittest discover -s tests"""
import importlib.util, json, os, pathlib, re, sys, tempfile, time, unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
HERE = all(importlib.util.find_spec(m) for m in ('modal', 'fastapi', 'httpx'))
if HERE:
    from fastapi.testclient import TestClient
    sys.path.insert(0, str(ROOT / 'farm'))
    import app as farm

IDS = {'job': 'rec' + 'J' * 14, 'base': 'app' + 'B' * 14, 'table': 'tbl' + 'T' * 14, 'field': 'fld' + 'F' * 14, 'key': 'mix'}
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
        browser = re.findall(r'playwright(?::v|@)([\d.]+)', text('farm/Dockerfile') + text('.github/workflows/loc.yml'))
        self.assertEqual((len(browser), len(set(browser))), (3, 1))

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

    def test_a_failed_job_turns_the_call_red_and_an_old_one_is_not_started(self):
        with self.assertRaises(farm.subprocess.CalledProcessError):
            self.run_here('media', 'sys.exit(1)')
        self.assertIsNone(self.run_here('media', '', sent=time.time() - farm.LATE - 1))


if __name__ == '__main__':
    unittest.main()
