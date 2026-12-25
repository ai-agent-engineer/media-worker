"""The farm: the jobs of .github/workflows/ on Modal, each on a machine of its own that is there only while the job works. Why, first deploy, way back: README.md.

One door, with the address and the body GitHub has for «start this workflow». So a caller changes the host and the key, nothing else:

    POST https://<workspace>--media-worker.modal.run/repos/<owner>/<repo>/actions/workflows/media.yml/dispatches
         Authorization: Bearer <id>.<secret>        (a Modal proxy auth token; without one Modal answers 401 itself)
         {"ref": "main", "inputs": {"job": "rec…", "base": "app…", "table": "tbl…", "field": "fld…", "key": "mix"}}
    204  the job is on its way; its answer comes into the record, as always
    404  no such job here          422  an input is missing or is no id

Modal may take a machine away in the middle of a job and starts the same job again from the beginning on another one. Every job can stand that: it reads its
input anew, works in a new folder and knows its own run by GITHUB_RUN_ID (here the id of Modal's call), so it goes on where the record says «running»."""
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

import modal

ID = {'job': 'rec', 'base': 'app', 'table': 'tbl', 'field': 'fld'}                 # + 14 letters and digits; the key is a word
JOBS = {'media': ('job', 'base', 'table', 'field', 'key'), 'endcard': ('job', 'base', 'table', 'field'), 'static': ('job', 'base', 'table', 'field'),
        'loc': ('job', 'base', 'table')}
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
    bad = [k for k in names if not re.fullmatch(ID[k] + r'[A-Za-z0-9]{14}' if k in ID else r'[A-Za-z][A-Za-z0-9]{0,30}', ids.get(k, ''))]
    if bad or set(ids) - set(names):
        raise ValueError(f'inputs: {", ".join(bad or sorted(set(ids) - set(names)))}')
    return lane, ids


def work(lane, sent, ids, root='/app'):
    """One job, the way its workflow runs it. A job that failed has written so into its record; here it only turns the call red."""
    if time.time() - sent > LATE:
        return print(f'started {round(time.time() - sent)} s ago: nobody waits for it any more')
    if hasattr(os, 'sched_setaffinity'):               # ffmpeg, numpy and OpenCV count the cores of the whole host, not the job's share
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:CORES])
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run([sys.executable, f'worker/{lane}_job.py', *(x for k in JOBS[lane] for x in (f'--{k}', ids[k])), '--work', folder], cwd=root, check=True,
                       env={**os.environ, 'GITHUB_RUN_ID': modal.current_function_call_id() or 'local'})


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


START = {'media': media, 'endcard': endcard, 'static': static, 'loc': loc}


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

    return web
