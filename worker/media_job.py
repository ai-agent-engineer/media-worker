#!/usr/bin/env python3
"""Run one media job of the caller's recipe off Creatomate's queue (engine/audiomix.py, engine/stills.py) or one it cannot do
at all (engine/heal.py, engine/gaps.py, engine/sweep.py, engine/lines.py, engine/lift.py, engine/level.py, engine/tiles.py, engine/cut.py, engine/join.py, engine/lips.py),
or a finished video in Creatomate's place (engine/film.py, on the farm only), hosted files back on the record.

Job-record mode (GitHub Actions, .github/workflows/media.yml):
    media_job.py --job recXXXXXXXXXXXXXX --base appXXXXXXXXXXXXXX --table tblXXXXXXXXXXXXXX --field fldXXXXXXXXXXXXXX --key mix
    env AIRTABLE_TOKEN (read + write that one field of the record), FAL_KEY (hosting)
Without a record (the farm's second door, farm/README.md): the job comes in one file, the same answer goes into another
    media_job.py --body JOB.json --answer ANSWER.json --work DIR          env FAL_KEY (hosting)
Local mode (no record, no upload):
    media_job.py --body BODY.json [--files URL_TO_PATH.json] --work DIR [--out MIX.wav]     (a batch writes its files in --work)

The job is one key of a long-text JSON field (the caller's Lab Requests › Options › mix), written by the caller before the run:
    {"v": 1, "kind": "mix", "body": {…a Creatomate audio body, see engine/audiomix.py…}, "state": "sent", "nonce": "…",
     …the caller's own keys}
    {"v": 1, "kind": "batch", "items": [{"k": 1, "body": {…}}, …], …}   (2026-11-27) up to MAX_ITEMS bodies in one run, each
     a Creatomate audio body (→ WAV, engine/audiomix.py), still body (output_format jpg / png → that image, engine/stills.py)
     or heal body ({heal: 1, …} → a strip of the video without its fine-print line, engine/heal.py, 2026-12-23)
     or gaps body ({gaps: 1, source} → the video without its single black frames, engine/gaps.py, 2026-12-23)
     or sweep body ({sweep: 1, source, clean, result, erased?} → which words of the source still show, engine/sweep.py, 2026-12-23)
     or lines body ({lines: 1, source, bands} → the text lines in those rows, when and where, engine/lines.py, 2026-12-24)
     or lift body ({lift: 1, source, bands, keep, print, title} → the video without its captions on a see-through plate, its fine print and its titles on a calm
     ground, engine/lift.py, 2026-12-24)
     or level body ({level: 1, source} → the video at -14 LUFS, its picture copied, engine/level.py, 2026-12-24)
     or tiles body ({tiles: 1, source, fps, w, h, rows, sound?} → those frames of the video, very small, in one picture, engine/tiles.py, 2026-12-24)
     or grid body ({grid: 1, src, t, …} → a sheet of small grey cells, a png, engine/grid.py, 2026-12-24: all grids of a batch are
     drawn from one pass over each video)
     or cut body ({cut: 1, source, fps, width, height, video, audio, level?} → the video cut shorter, engine/cut.py, 2026-12-24)
     or join body ({join: 1, fps, width, height, parts, level?} → parts of several videos as one, engine/join.py, 2026-12-25)
     or lips body ({lips: ask, …} → the shots where somebody speaks, joined, and one voice for each; {lips: back, …} → the shots a lip-sync service made put into the
     video, engine/lips.py, 2026-12-28)
     or film body ({film: 1, …a Creatomate video body…, against?} → that video, engine/film.py, 2026-12-25: refused on a machine without its drawing packages);
     k = the caller's own id of the item (a number or a short word, unique in the batch); the sources are downloaded once.
     Any body may come as {packed: base64 of the raw deflate of its JSON} (2026-12-25): the field holds 100k and every look at the job reads it whole.
     A key beside packed is added to it.
The worker answers in the same object (the other keys of the field and of the job stay):
    state  running -> one of
           done     mix: out = hosted WAV (48 kHz stereo), seconds, bytes, peakDb, rmsDb, gainDb
                    batch: outs = [{k, out, format, bytes, …}] in the items' order, renders = how many; a still adds sha (its bytes' SHA-1, 16 signs:
                    the caller knows an unchanged picture without loading it);
                    a heal item adds heal: {ok: true, where and when the strip goes} or {ok: false, why} (its out is then that JSON)
                    a gaps item adds gaps: {ok, n, fps, found}; its out is a video only when something was found and mended
                    a sweep item adds sweep: {ok, n, moments, read, words}; its out is a picture only when words were found
                    a lines item adds lines: {ok, n, rate, read, lines}; its out is that JSON
                    a lift item adds lift: {ok, pages, frames, plates, done, print?, title?, …} and lines as above; its out is a video only when lift.ok,
                    lift.print.lines has some or a title of lift.title.asked is ok
                    a level item adds level: {ok, changed, from, to, peak, gain}; its out is a video only when changed is true
                    a lips item adds lips: ask {ok, shots, frames, parts: [{who, shots, frames, clip, voice}], both files}, back {ok, shots, speech, moved, left}
                    a tiles item adds tiles: {ok, n, rows, sound?}, a cut item cut: {ok, frames, joins, worst, of, level?}, a join item join: {ok, frames,
                    parts, worst, level?}, a film item film: {ok, frames, worst, parts, secs, like?}: ok false → its out is that JSON
           refused  a body asks for something the engines do not do as Creatomate does: why (the caller renders it there);
                    a batch is refused whole, before anything is downloaded
           failed   an error: step, error
    ran = the nonce the run started from (the caller takes a result only when ran is its own nonce), run, at, secs
    The answer drops the job's bodies (body; items keep only their k): they are the field's bulk, and the field holds 100k.
A job whose state is not «sent» is left alone (a second start of the same job, or one the caller has already taken back), but for the run's own: a machine of the
farm (farm/README.md) may be taken away in the middle, and the same run then starts again from the beginning on another one.
An answer goes only into the job it was made from: when the caller has written another job under the key meanwhile (another nonce), nothing is written.
One job at a time per record field: the field is read and written whole, so two jobs on one field at once would race.

The repository is public, and so are its Actions logs: nothing from the record (URLs, names, field values) is printed;
stdout gets step names, counts and timings only."""
import argparse, base64, concurrent.futures, hashlib, json, os, re, subprocess, sys, time, traceback, urllib.parse, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'engine'))
sys.path.insert(0, HERE)
import audiomix                                   # noqa: E402
import cut                                        # noqa: E402
import film                                       # noqa: E402
import gaps                                       # noqa: E402
import grid                                       # noqa: E402
import sweep                                      # noqa: E402
import heal                                       # noqa: E402
import join                                       # noqa: E402
import level                                      # noqa: E402
import lift                                       # noqa: E402
import lines                                      # noqa: E402
import lips                                       # noqa: E402
import stills                                     # noqa: E402
import tiles                                      # noqa: E402
import run_job                                    # noqa: E402
from run_job import say, step, http, host         # noqa: E402
from endcard_job import Replaced                  # noqa: E402

ID = {'job': r'rec[A-Za-z0-9]{14}', 'base': r'app[A-Za-z0-9]{14}', 'table': r'tbl[A-Za-z0-9]{14}', 'field': r'fld[A-Za-z0-9]{14}',
      'key': r'[A-Za-z][A-Za-z0-9]{0,30}'}
RUN_KEYS = ('state', 'run', 'at', 'secs', 'step', 'error', 'why', 'out', 'ran', 'seconds', 'expected', 'elements', 'sources',
            'peakDb', 'rmsDb', 'gainDb', 'bytes', 'dlSecs', 'outs', 'renders')
KINDS = ('mix', 'batch')
MAX_ITEMS = 120  # 40 until 2026-12-23, 60 until 2026-12-24: 40 stills take 33-57 s of the caller's 8 min, the 55 grids of a 70 s video about as long
# sources come from the caller's own providers only (fal storage, Creatomate's output bucket, WaveSpeed's media CDN, where the
# recipe's clean copies live, Foreplay's store of ads, HeyGen's results): a job record somebody edited by hand cannot make the runner fetch anything else
HOSTS = re.compile(r'(?:[a-z0-9-]+\.)*(?:fal\.media|fal\.ai|backblazeb2\.com)|d2h7xmz5gqybh9\.cloudfront\.net|r2\.foreplay\.co|(?:files|resource)\d*\.heygen\.(?:ai|com)')
MAX_FILE = 200 << 20
MAX_BODY = 4 << 20                    # characters of a packed body
CLEAN = {k: v for k, v in os.environ.items() if k not in ('AIRTABLE_TOKEN', 'FAL_KEY', 'GITHUB_TOKEN')}


class Job:
    """One key of one record's long-text JSON field, addressed by field id (survives a field rename)."""
    def __init__(self, base, table, rec, field, key):
        self.url = f'https://api.airtable.com/v0/{base}/{table}/{rec}'
        self.h = {'Authorization': 'Bearer ' + os.environ['AIRTABLE_TOKEN']}
        self.field, self.key = field, key
        self.nonce = None                 # of the job this run took

    def _all(self):
        f = http('GET', self.url + '?returnFieldsByFieldId=true', headers=self.h).get('fields', {})
        try:
            o = json.loads(f.get(self.field) or '{}')
        except ValueError:
            raise RuntimeError('the job field is not JSON') from None
        if not isinstance(o, dict):
            raise RuntimeError('the job field is not a JSON object')
        return o

    def take(self):
        """The job as it is -> (job, whether this run may do it)."""
        j = self._all().get(self.key)
        j = j if isinstance(j, dict) else {}
        self.nonce, run = j.get('nonce'), os.environ.get('GITHUB_RUN_ID')
        return j, j.get('state') == 'sent' or (j.get('state') == 'running' and bool(run) and j.get('run') == run)

    def write(self, upd, fresh=False, drop=False):
        o = self._all()                   # read again right before the write: the caller may have written other keys
        j = o.get(self.key) if isinstance(o.get(self.key), dict) else {}
        if self.nonce and j.get('nonce') != self.nonce:
            raise Replaced
        if fresh:
            j = {k: v for k, v in j.items() if k not in RUN_KEYS}
        if drop:                          # the answer: the bodies go (the field's bulk), a batch keeps its items' k
            j.pop('body', None)
            if isinstance(j.get('items'), list):
                j['items'] = [{'k': i.get('k')} for i in j['items'] if isinstance(i, dict)]
        j.update(upd)
        o[self.key] = j
        text = json.dumps(o, ensure_ascii=False, separators=(',', ':'))   # compact, like the caller writes it
        if len(text) > 99000:
            raise RuntimeError('the job field would pass Airtable\'s 100k limit')
        http('PATCH', self.url, {'fields': {self.field: text}}, headers=self.h)
        return j


class Alone:
    """A job without a record: it comes in one file, what a record would get goes into another. No such file at the end = this program died."""
    def __init__(self, asks, says):
        self.asks, self.says, self.said = asks, says, {}

    def take(self):
        with open(self.asks) as f:
            return json.load(f), True

    def write(self, upd, fresh=False, drop=False):
        self.said.update(upd)
        if drop:                          # the answer
            with open(self.says, 'w') as f:
                json.dump(self.said, f)


def fetch_all(urls, folder, workers=8, tries=3):
    """https sources -> local files, in parallel."""
    os.makedirs(folder, exist_ok=True)

    def one(u):
        host_ = urllib.parse.urlsplit(u).hostname or ''
        if not HOSTS.fullmatch(host_):
            raise audiomix.Refused('a source is on a host this worker does not fetch from')
        p = os.path.join(folder, hashlib.sha1(u.encode()).hexdigest()[:16])
        for k in range(tries):
            r = subprocess.run(['curl', '-sSf', '--location', '--proto', '=https', '--proto-redir', '=https', '--max-redirs', '3',
                                '--max-filesize', str(MAX_FILE), '--connect-timeout', '20', '--max-time', '180',
                                '-o', p, u], stdout=run_job.LOG, stderr=run_job.LOG, env=CLEAN)
            if r.returncode == 0 and os.path.getsize(p) > 0:
                return u, p
            time.sleep(3 * (k + 1))
        raise RuntimeError('a source could not be downloaded')

    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, urls))


REFUSED = (audiomix.Refused, stills.Refused)


def unpacked(body, n):
    """An item's body, which may come small: {"packed": base64 of the raw deflate of its JSON, and keys beside it}. A finished video's 75,000 characters are 9,000 then."""
    if not isinstance(body, dict) or 'packed' not in body:
        return body
    try:
        z = zlib.decompressobj(-15)
        inside = json.loads(z.decompress(base64.b64decode(body['packed'], validate=True), MAX_BODY))
        if not z.eof or not isinstance(inside, dict):
            raise ValueError
    except (ValueError, TypeError, RecursionError, zlib.error):
        raise audiomix.Refused(f'item {n}: packed is not a body') from None
    return {**inside, **{k: v for k, v in body.items() if k != 'packed'}}


def batch_plan(job):
    """Check every item of a batch job before anything is downloaded: [(k, 'still' | 'heal' | 'gaps' | 'sweep' | 'lines' | 'lift' | 'lips' | 'cut' | 'join' | 'film' | 'tiles' | 'level' | 'grid' | 'mix', body)]. Raises Refused."""
    items = job.get('items')
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_ITEMS:
        raise audiomix.Refused(f'a batch needs 1-{MAX_ITEMS} items')
    seen, out = set(), []
    for n, it in enumerate(items):
        if not isinstance(it, dict) or not isinstance(it.get('body'), dict):
            raise audiomix.Refused(f'item {n}: no body')
        k = it.get('k', n)
        if isinstance(k, bool) or not isinstance(k, (int, str)) or not re.fullmatch(r'-?[A-Za-z0-9_]{1,24}', str(k)):
            raise audiomix.Refused(f'item {n}: k must be a number or a short word')
        if str(k) in seen:
            raise audiomix.Refused(f'item {n}: k {k} is used twice')
        seen.add(str(k))
        body = unpacked(it['body'], n)
        try:
            if heal.is_heal(body):
                heal.plan(body)
                out.append((k, 'heal', body))
            elif gaps.is_gaps(body):
                gaps.plan(body)
                out.append((k, 'gaps', body))
            elif sweep.is_sweep(body):
                sweep.plan(body)
                out.append((k, 'sweep', body))
            elif lift.is_lift(body):
                lift.plan(body)
                out.append((k, 'lift', body))
            elif lips.is_lips(body):             # before lines: an «ask» has its own `lines`
                lips.plan(body)
                out.append((k, 'lips', body))
            elif lines.is_lines(body):
                lines.plan(body)
                out.append((k, 'lines', body))
            elif cut.is_cut(body):               # before level: a cut may ask for its sound at one loudness
                cut.plan(body)
                out.append((k, 'cut', body))
            elif join.is_join(body):
                join.plan(body)
                out.append((k, 'join', body))
            elif film.is_film(body):
                film.plan(body)
                out.append((k, 'film', body))
            elif tiles.is_tiles(body):
                tiles.plan(body)
                out.append((k, 'tiles', body))
            elif grid.is_grid(body):
                grid.plan(body)
                out.append((k, 'grid', body))
            elif level.is_level(body):
                level.plan(body)
                out.append((k, 'level', body))
            elif stills.is_still(body):
                stills.plan(body)
                out.append((k, 'still', body))
            else:
                audiomix.plan(body)
                out.append((k, 'mix', body))
        except REFUSED as e:
            raise audiomix.Refused(f'item {k}: {e}') from None
    return out


def run_batch(job, rec, a, W, res):
    plans = batch_plan(job)               # refuse before downloading anything
    links = lambda kind, b: ([b['source']] if kind in ('heal', 'gaps', 'lines', 'lift', 'cut', 'tiles', 'level') else sweep.sources(b) if kind == 'sweep' else lips.sources(b) if kind == 'lips'
                             else join.sources(b) if kind == 'join' else film.sources(b) if kind == 'film' else b['src'] if kind == 'grid' else [e['source'] for e in b['elements']])
    srcs = list(dict.fromkeys(u for _, kind, b in plans for u in links(kind, b)))
    step(f'download {len(srcs)} sources')
    t1 = time.time()
    files = json.load(open(a.files)) if a.files and not rec else fetch_all(srcs, os.path.join(W, 'src'))
    for u in dict.fromkeys(u for _, kind, x in plans if kind == 'sweep' for u in sweep.spare(x) if u not in files):
        try:
            files.update(fetch_all([u], os.path.join(W, 'src'), tries=1))
        except (audiomix.Refused, RuntimeError):
            say('a spare source is gone, the sweep goes on without it')
    res['dlSecs'] = round(time.time() - t1, 1)
    step(f'render {len(plans)} items')
    info, made = {}, []
    # a sweep (three whole videos), a lines item and a lift item (one) are programs of their own: they run beside the other items, not after them
    aside, own = concurrent.futures.ThreadPoolExecutor(1), {'sweep': sweep, 'lines': lines, 'lift': lift}
    waits = {n: aside.submit(own[kind].render_safe, body, files, os.path.join(W, f'item{n}')) for n, (_, kind, body) in enumerate(plans) if kind in own}
    grids = {n: os.path.join(W, f'item{n}.png') for n, (_, kind, _) in enumerate(plans) if kind == 'grid'}
    if grids:                             # together: every sheet is filled from the same pass over its videos
        t2 = time.time()
        drawn = dict(zip(grids, grid.render_all([(plans[n][2], path) for n, path in grids.items()], files)))
        say(f'{len(grids)} grids, {sum(r["elements"] for r in drawn.values())} cells, {time.time() - t2:.0f} s')
    for n, (k, kind, body) in enumerate(plans):
        if kind == 'grid':
            path, mime, r = grids[n], 'image/png', drawn[n]
        elif kind == 'still':
            path = os.path.join(W, f'item{n}.{body["output_format"]}')
            r = stills.render(body, files, path, info)
            mime = 'image/png' if body['output_format'] == 'png' else 'image/jpeg'
            r['sha'] = hashlib.sha1(open(path, 'rb').read()).hexdigest()[:16]     # the same picture = the same word, whatever its address
        elif kind == 'heal':
            t2 = time.time()
            base = os.path.join(W, f'item{n}')
            r = heal.render_safe(body, files, base)
            path, mime = r['path'], r['mime']
            say(f'heal {"ok" if r["heal"]["ok"] else "left alone"}, {time.time() - t2:.0f} s')
        elif kind == 'gaps':
            t2 = time.time()
            r = gaps.render_safe(body, files, os.path.join(W, f'item{n}'))
            path, mime = r['path'], r['mime']
            say(f'gaps {"ok" if r["gaps"]["ok"] else "not read or not mended"}, {len(r["gaps"].get("found") or [])} found, {time.time() - t2:.0f} s')
        elif kind == 'sweep':
            t2 = time.time()
            r = waits[n].result()
            path, mime = r['path'], r['mime']
            say(f'sweep {"ok" if r["sweep"]["ok"] else "not read"}, {len(r["sweep"].get("words") or [])} found, waited {time.time() - t2:.0f} s')
        elif kind == 'lines':
            t2 = time.time()
            r = waits[n].result()
            path, mime = r['path'], r['mime']
            say(f'lines {"ok" if r["lines"]["ok"] else "not read"}, {r["lines"].get("read") or 0} looks read, waited {time.time() - t2:.0f} s')
        elif kind == 'lift':
            t2 = time.time()
            r = waits[n].result()
            path, mime = r['path'], r['mime']
            say(f'lift {"ok" if r["lift"]["ok"] else "left alone"}, {len(r["lift"].get("done") or [])} captions, '
                f'{len(r["lift"].get("print", {}).get("lines") or [])} lines of fine print and {sum(q["ok"] for q in r["lift"].get("title", {}).get("asked", []))} titles off, waited {time.time() - t2:.0f} s')
        elif kind == 'cut':
            t2 = time.time()
            r = cut.render_safe(body, files, os.path.join(W, f'item{n}'))
            path, mime = r['path'], r['mime']
            say(f'cut {"ok" if r["cut"]["ok"] else "not made"}, {r["cut"].get("frames") or 0} frames, {time.time() - t2:.0f} s')
        elif kind == 'lips':
            t2 = time.time()
            r = lips.render_safe(body, files, os.path.join(W, f'item{n}'))
            path, mime = r['path'], r['mime']
            say(f'lips {"ok" if r["lips"]["ok"] else "not made"}, {len(r["lips"].get("shots") or [])} shots, {time.time() - t2:.0f} s')
        elif kind == 'join':
            t2 = time.time()
            r = join.render_safe(body, files, os.path.join(W, f'item{n}'))
            path, mime = r['path'], r['mime']
            say(f'join {"ok" if r["join"]["ok"] else "not made"}, {r["join"].get("frames") or 0} frames, {time.time() - t2:.0f} s')
        elif kind == 'film':
            t2 = time.time()
            r = film.render_safe(body, files, os.path.join(W, f'item{n}'))
            path, mime = r['path'], r['mime']
            say(f'film {"ok" if r["film"]["ok"] else "not made"}, {r["film"].get("frames") or 0} frames, {time.time() - t2:.0f} s')
        elif kind == 'tiles':
            t2 = time.time()
            r = tiles.render_safe(body, files, os.path.join(W, f'item{n}'))
            path, mime = r['path'], r['mime']
            say(f'tiles {"ok" if r["tiles"]["ok"] else "not read"}, {time.time() - t2:.0f} s')
        elif kind == 'level':
            t2 = time.time()
            r = level.render_safe(body, files, os.path.join(W, f'item{n}'))
            path, mime = r['path'], r['mime']
            say(f'level {("written" if r["level"]["changed"] else "fine as it is") if r["level"]["ok"] else "left alone"}, {time.time() - t2:.0f} s')
        else:
            wd = os.path.join(W, f'item{n}')
            os.makedirs(wd, exist_ok=True)
            path = os.path.join(wd, 'mix.wav')
            r = audiomix.mix(body, files, path, wd)
            mime = 'audio/wav'
        made.append((k, path, mime, r))
    say(f'{len(made)} items, {sum(m[3]["bytes"] for m in made) >> 20} MiB')
    if rec:
        step(f'host {len(made)} files')
        run = os.environ.get('GITHUB_RUN_ID', 'local')

        def up(m):
            k, path, mime, *more = m
            return host(path, f'{a.job}-{a.key}-{str(k).replace("-", "m")}{"" if more else "-cards"}-{run}{os.path.splitext(path)[1]}', mime)
    else:
        def up(m):
            return m[1]
    # a second file, its link in the item's own numbers: `cards` of a lift when words on an end card went; more than one: `clip` and `voice` of every part of lips
    two = [(r['lift'], 'cards', (k, r['cards'], mime)) for k, _, mime, r in made if r.get('cards')]
    two += [(q, name, (f'{k}{name}{j}', path, m, 'more')) for k, _, _, r in made for j, (q, name, path, m) in enumerate(r.get('more') or [])]
    both = [x for *_, x in two]
    with concurrent.futures.ThreadPoolExecutor(6) as ex:
        urls = list(ex.map(up, [*made, *both]))
    for (says, name, _), u in zip(two, urls[len(made):]):
        says[name] = u
    keep = ('format', 'width', 'height', 'seconds', 'bytes', 'sha', 'heal', 'gaps', 'sweep', 'lines', 'lift', 'cut', 'join', 'film', 'tiles', 'level', 'lips')
    res['outs'] = [{'k': k, 'out': u, **{x: r[x] for x in keep if x in r}} for (k, _, _, r), u in zip(made, urls)]
    res['renders'] = len(made)


def run_mix(job, rec, a, W, res):
    body = job['body']
    audiomix.plan(body)                   # refuse before downloading anything
    srcs = list(dict.fromkeys(e['source'] for e in body['elements']))
    step(f'download {len(srcs)} sources')
    t1 = time.time()
    files = json.load(open(a.files)) if a.files and not rec else fetch_all(srcs, os.path.join(W, 'src'))
    res['dlSecs'] = round(time.time() - t1, 1)
    step(f'mix {len(body["elements"])} elements')
    out = a.out or os.path.join(W, 'mix.wav')
    res.update(audiomix.mix(body, files, out, W))
    say(f'{res["seconds"]:.2f} s, peak {res["peakDb"]} dB, gain {res["gainDb"]} dB, {res["bytes"] >> 20} MiB')
    if rec:
        step('host')
        res['out'] = host(out, f'{a.job}-{a.key}-{os.environ.get("GITHUB_RUN_ID", "local")}.wav', 'audio/wav')
    else:
        res['out'] = out


def main():
    ap = argparse.ArgumentParser()
    for k in ID:
        ap.add_argument('--' + k)
    ap.add_argument('--body', help='local mode: a JSON file with the body (or a whole job {kind, body} / {kind: batch, items})')
    ap.add_argument('--answer', help='with --body: a job without a record, its files are hosted and its answer goes into this file')
    ap.add_argument('--files', help='local mode: a JSON map source URL -> local file (no downloads)')
    ap.add_argument('--out', help='local mode: where to write the WAV of a mix')
    ap.add_argument('--work', default=os.environ.get('RUNNER_TEMP', '/tmp') + '/media')
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    W = a.work
    run_job.LOG = open(os.path.join(W, 'log.txt'), 'a')
    rec = None
    if not a.body:
        for k, rx in ID.items():
            if not re.fullmatch(rx, getattr(a, k) or ''):
                sys.exit(f'bad --{k}')
        rec = Job(a.base, a.table, a.job, a.field, a.key)
    elif a.answer:
        rec, a.job, a.key = Alone(a.body, a.answer), 'job', 'alone'
    t0 = time.time()
    res = {}
    try:
        step('read job')
        if rec:
            job, mine = rec.take()
            if not mine:
                say(f'job state is «{job.get("state") or "none"}», not «sent»: nothing to do')
                return
            res['ran'] = job.get('nonce')       # every answer of this run, a refusal too, names the job it answers
            rec.write({'state': 'running', 'ran': res['ran'], 'run': os.environ.get('GITHUB_RUN_ID'),
                       'at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, fresh=True)
        else:
            job = json.load(open(a.body))
            if 'body' not in job and 'items' not in job:
                job = {'v': 1, 'kind': 'mix', 'body': job}
            job.setdefault('v', 1)
        if job.get('v') != 1 or job.get('kind') not in KINDS:
            raise audiomix.Refused(f'job v1 with kind in {KINDS} expected')
        if job['kind'] == 'batch':
            run_batch(job, rec, a, W, res)
        elif isinstance(job.get('body'), dict):
            run_mix(job, rec, a, W, res)
        else:
            raise audiomix.Refused('a mix job needs a body')
        res['state'] = 'done'
    except Replaced as e:
        return say(f'{e}')
    except REFUSED as e:
        res.update({'state': 'refused', 'why': str(e)[:500]})
        say('refused')
    except Exception as e:
        run_job.LOG.write(traceback.format_exc()); run_job.LOG.flush()
        res.update({'state': 'failed', 'step': run_job.STEP['name'], 'error': str(e)[:1500]})
        say(f'failed at «{run_job.STEP["name"]}»')
    res['secs'] = round(time.time() - t0, 1)
    if rec:
        try:
            rec.write(res, drop=True)
        except Replaced as e:
            return say(f'{e}')
        except Exception:
            say('could not write the answer to the record')
            sys.exit(1)
    else:
        print(json.dumps(res, indent=1))
    step(f'end: {res["state"]}')
    if res['state'] == 'failed':
        sys.exit(1)


if __name__ == '__main__':
    main()
