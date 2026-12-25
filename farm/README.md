# farm: the same jobs, on Modal instead of GitHub Actions

**State (2026-12-25): built and tested, not deployed.** Until there is a farm the GitHub lane does everything and nothing here runs.

Why: a job starts sooner and always on the same machine: ffmpeg, the packages, the fonts and the browser are there, a job on GitHub installs them each time. And
the Actions of this repository are left with what they are for, its tests.

| File | What |
|---|---|
| `Dockerfile`, `requirements.txt` | the machine of every job: Ubuntu 24.04 with its ffmpeg 6.1 as in GitHub's lane, the packages, the text reader, the fonts, the browser; and what `engine/film.py` draws with, which GitHub's lane does not have |
| `app.py` | the four jobs of `.github/workflows/` with the same scripts, inputs and time limits, the door that starts them, and the door for a job without a record |
| `../.github/workflows/deploy.yml` | every push to main whose tests are green goes live here by itself |
| `../tests/test_farm.py` | the doors (the second against Modal's own client), the start of a job, both lanes the same |
| `../.github/workflows/farm.yml` | a change of the machine, an engine, the worker or a test: the machine can be built, and all tests pass on it (those of `engine/film.py` only here); the deploy waits for it |

## How a job goes
1. The caller writes the job into its record, as always.
2. It calls the door: the address and the body of GitHub's «start this workflow», another host and key.
3. The farm answers 204 and starts a machine for this one job. The script is the same, so is its answer in the record.
4. No 204 → the caller asks GitHub, as always; for a film, which only this machine can draw, it renders in Creatomate.

## A job without a record
`POST /jobs` takes the very object a record would hold (`../worker/media_job.py`): `{"v": 1, "kind": "batch", "items": […]}` → 202 `{"id": "fc-…"}`. `GET /jobs/fc-…` → 202
`{"state": "running"}`, then 200 with the answer the record would get: `{"state": "done", "outs": […]}`, or `refused` / `failed` with the reason. It is kept for 7 days.

- For a caller that has no record to write into, or a job longer than a field holds. Nothing waits in a mailbox, and no two jobs meet on one field.
- Ask every 5–10 s. 404 = no such job, or its answer is gone. 5xx = ask again, the job goes on.
- A call that got no answer may be sent again: two equal jobs do no harm and cost cents.
- GitHub has no such door. No 202 → the caller goes its other way (for a film Creatomate, which draws the same body).

## What it needs
| Where | What |
|---|---|
| secrets of this repository | `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` for the deploy. The jobs' own keys (`AIRTABLE_TOKEN`, `FAL_KEY`) go along with each deploy from here |
| the caller | a Modal proxy auth token, sent as `Authorization: Bearer <token id>.<token secret>`; without one Modal itself answers 401 |

**Way back:** the caller asks GitHub again. Nothing here has to be undone.

## Good to know
- **A machine may be taken away in the middle** (Modal calls it preemption); the job then starts again from the beginning on another one. So a job reads its input anew,
  works in a new folder, and knows its own run by `GITHUB_RUN_ID`, here the id of Modal's call: a media job goes on where the record says «running» with its own id, and
  leaves alone what belongs to another run or to a newer job (`tests/test_jobs.py`).
- A machine that dies each time, for want of memory, would be started again without end: an hour after its call a job is not started any more (`app.py` › `LATE`).
- Programs count the cores of the whole host. `app.py` shows them only the job's own four; without that ffmpeg starts dozens of threads.
- Regions and machines that are never taken away cost a multiple: both stay off.
- The logs are private there, the code is the one of GitHub's lane: still nothing from the record is printed.
- Fonts come from the machine, not from the net. A job that draws letters with fonts of its own takes them from the same place, or a headline moves by a pixel between two jobs.
- `modal deploy` speaks gRPC, which not every network lets through: deploy by a push to main.

## To look at on the first day
Nothing here has run on Modal yet. A job through `POST /jobs` with a body over 8 KB: Modal hands larger ones over by its own store. One real job of each kind on both lanes: the same file? Seconds from the call to «running» (`at` in the job)? How many cores does a job see?
