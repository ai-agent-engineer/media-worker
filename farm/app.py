"""The farm: the jobs of .github/workflows/ on Modal, each on a machine of its own that is there only while the job works. Why, first deploy, way back: README.md.

The first door has the address and the body GitHub has for «start this workflow». So a caller changes the host and the key, nothing else:

    POST https://<workspace>--media-worker.modal.run/repos/<owner>/<repo>/actions/workflows/media.yml/dispatches
         Authorization: Bearer <id>.<secret>        (a Modal proxy auth token; without one Modal answers 401 itself)
         {"ref": "main", "inputs": {"job": "rec…", "base": "app…", "table": "tbl…", "field": "fld…", "key": "mix"}}
    204  the job is on its way; its answer comes into the record, as always
    404  no such job here          422  an input is missing or is no id

The second door is for a media job that stands in no record. It comes with the call, as large as it is, and its answer is fetched by the number the call got:

    POST …/jobs          {"v": 1, "kind": "batch", "items": [...]}, the object a record would hold (worker/media_job.py)
    202  {"id": "fc-…"}            422  no media job
    GET  …/jobs/fc-…
    200  the job's answer: {"state": "done" | "refused" | "failed", …}, the keys a record would get. It is kept for 7 days
    202  {"state": "running"}      404  no such job, or its answer is gone

Modal may take a machine away in the middle of a job and starts the same job again from the beginning on another one. Every job can stand that: it reads its
input anew, works in a new folder and knows its own run by GITHUB_RUN_ID (here the id of Modal's call), so it goes on where the record says «running»."""
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

import modal

ID = {'job': r'rec[A-Za-z0-9]{14}', 'jobs': r'rec[A-Za-z0-9]{14}(?:,rec[A-Za-z0-9]{14}){0,39}', 'base': r'app[A-Za-z0-9]{14}', 'table': r'tbl[A-Za-z0-9]{14}',
      'field': r'fld[A-Za-z0-9]{14}', 'key': r'[A-Za-z][A-Za-z0-9]{0,30}'}
JOBS = {'media': ('job', 'base', 'table', 'field', 'key'), 'endcard': ('job', 'base', 'table', 'field'), 'static': ('job', 'base', 'table', 'field'),
        'loc': ('job', 'base', 'table'), 'shot': ('jobs', 'base', 'table')}
CORES = 4
LATE = 3600        # s after the start nobody waits for the job any more. A machine that dies each time (memory) is started again without end otherwise

FARM = pathlib.Path(__file__).resolve().parent
app = modal.App('media-worker')
machine = {
    'image': modal.Image.from_dockerfile(FARM / 'Dockerfile', context_dir=FARM.parent, ignore=['**/__pycache__', '.git', 'tests']),
    'secrets': [modal.Secret.from_name('media-worker', required_keys=['AIRTABLE_TOKEN', 'FAL_KEY'])],
    'cpu': (2.0, CORES), 'memory': (4096, 16384),      # kept for it, at most; paid is what it uses, but not less than what is kept. GitHub's machine: 4 threads, 16 GB
    'max_containers': 20,
    'single_use_containers': True,                     # nothing of one job is there for the next
    'restrict_modal_access': True, 'allow_pickle': False,
}


def asked(file, body):
    """The job a call asks for -> (lane, its ids). KeyError = no such lane, ValueError = the inputs."""
    lane = file.removesuffix('.yml')
    names = JOBS[lane]
    given = body.get('inputs') if isinstance(body, dict) else None
    ids = {k: str(v) for k, v in given.items()} if isinstance(given, dict) else {}
    bad = [k for k in names if not re.fullmatch(ID[k], ids.get(k, ''))]
    if bad or set(ids) - set(names):
        raise ValueError(f'inputs: {", ".join(bad or sorted(set(ids) - set(names)))}')
    return lane, ids


def run(lane, args, folder, root, check, env):
    """The script of a job, the way its workflow runs it."""
    if hasattr(os, 'sched_setaffinity'):               # ffmpeg, numpy and OpenCV count the cores of the whole host, not the job's share
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:CORES])
    subprocess.run([sys.executable, f'worker/{lane}_job.py', *args, '--work', folder], cwd=root, check=check,
                   env={**env, 'GITHUB_RUN_ID': modal.current_function_call_id() or 'local'})


def late(sent):
    if time.time() - sent > LATE:
        return f'started {round(time.time() - sent)} s ago: nobody waits for it any more'


def work(lane, sent, ids, root='/app'):
    """One job of a record. When it failed it has written so into the record; here it only turns the call red."""
    if late(sent):
        return print(late(sent))
    with tempfile.TemporaryDirectory() as folder:
        run(lane, [x for k in JOBS[lane] for x in (f'--{k}', ids[k])], folder, root, True, os.environ)


def answer(sent, job, root='/app'):
    """One media job of no record -> its answer, a failure too. The key to the records stays out of it."""
    if late(sent):
        return {'state': 'failed', 'step': 'start', 'error': late(sent)}
    with tempfile.TemporaryDirectory() as folder:
        asks, says = (os.path.join(folder, f) for f in ('job.json', 'answer.json'))
        with open(asks, 'w') as f:
            json.dump(job, f)
        run('media', ['--body', asks, '--answer', says], os.path.join(folder, 'work'), root, False, {k: v for k, v in os.environ.items() if k != 'AIRTABLE_TOKEN'})
        with open(says) as f:                          # not there: the script itself died, and the call is red
            return json.load(f)


# the time limits are those of the workflows
@app.function(**machine, timeout=12 * 60)
def media(sent: float, ids: dict):
    work('media', sent, ids)


@app.function(**machine, timeout=20 * 60)
def endcard(sent: float, ids: dict):
    work('endcard', sent, ids)


@app.function(**machine, timeout=25 * 60)
def static(sent: float, ids: dict):
    work('static', sent, ids)


@app.function(**machine, timeout=30 * 60)
def loc(sent: float, ids: dict):
    work('loc', sent, ids)


@app.function(**machine, timeout=12 * 60)
def shot(sent: float, ids: dict):
    work('shot', sent, ids)


@app.function(**machine, timeout=12 * 60)
def alone(sent: float, job: dict):
    return answer(sent, job)


START = {'media': media, 'endcard': endcard, 'static': static, 'loc': loc, 'shot': shot}


@app.function(image=modal.Image.debian_slim('3.13').pip_install('fastapi==0.168.4'), max_containers=2)
@modal.concurrent(max_inputs=50)
@modal.asgi_app(label='media-worker', requires_proxy_auth=True)
def door():
    import fastapi

    web = fastapi.FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @web.post('/repos/{owner}/{repo}/actions/workflows/{file}/dispatches', status_code=204)
    async def start(owner: str, repo: str, file: str, body: dict):
        try:
            lane, ids = asked(file, body)
        except KeyError:
            raise fastapi.HTTPException(404, 'no such job here') from None
        except ValueError as e:
            raise fastapi.HTTPException(422, str(e)) from None
        await START[lane].spawn.aio(time.time(), ids)

    @web.post('/jobs', status_code=202)
    async def take(job: dict):
        if job.get('v') != 1 or not (job.get('kind') == 'mix' and isinstance(job.get('body'), dict) or job.get('kind') == 'batch' and isinstance(job.get('items'), list)):
            raise fastapi.HTTPException(422, 'no media job: {v: 1, kind: "mix", body} or {v: 1, kind: "batch", items}')
        return {'id': (await alone.spawn.aio(time.time(), job)).object_id}

    @web.get('/jobs/{call}')
    async def tell(call: str, response: fastapi.Response):
        gone = fastapi.HTTPException(404, 'no such job, or its answer is gone (it is kept for 7 days)')
        if not re.fullmatch(r'fc-[A-Za-z0-9]{8,64}', call):
            raise gone
        try:
            said = await modal.FunctionCall.from_id(call).get.aio(timeout=0)
        except TimeoutError:                           # Python's own means «not over yet»; Modal's kinds of it below are no kinds of that one
            response.status_code = 202
            return {'state': 'running'}
        except (modal.exception.OutputExpiredError, modal.exception.NotFoundError, modal.exception.InvalidError):
            raise gone from None
        except modal.exception.FunctionTimeoutError:
            return {'state': 'failed', 'step': 'time', 'error': 'a job has 12 minutes'}
        except (modal.exception.RemoteError, modal.exception.InternalFailure):
            return {'state': 'failed', 'step': 'machine', 'error': 'the job ended without an answer'}
        if not isinstance(said, dict):                 # the call of a record's job: its answer is in the record
            raise gone
        return said

    return web
