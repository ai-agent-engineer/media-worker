#!/usr/bin/env python3
"""Give playables a picture: the first screen of each record's html file, taken in a browser (playable/shot.js) and written into the record.

    shot_job.py --jobs recXXXXXXXXXXXXXX,recYYYYYYYYYYYYYY --base appXXXXXXXXXXXXXX --table tblXXXXXXXXXXXXXX --work DIR [--step read|draw|write]
    env AIRTABLE_TOKEN (steps read and write), FAL_KEY (step write: hosting)

Three steps, one process each in GitHub's lane (.github/workflows/shot.yml), so that the one which runs a playable's own code has no key around it:
    read    the records as they are -> the html of each one that wants a picture, into WORK
    draw    the browser, without the keys in its environment and without a network -> WORK/<n>.jpg
    write   the record is read once more: still finished, still the same file, still no picture of it -> the picture, and nothing else, goes in
No --step = all three in a row (the farm, one machine).

A record wants a picture when its Status is Done and Preview is empty or holds a picture of an earlier file. The picture's name says which file it shows:
«<Creo ID>_drv_<file id>.jpg». A picture without that mark was put there by a person or another job and is never replaced.
The html comes from the link in the record's own field (PLAY); a link that is not https, or an answer that is no html page, gives no picture.
Exit 1 = a record that wanted a picture has none now; the caller starts the job again.

The repository is public, and so are its Actions logs: nothing from a record is printed, only counts and timings."""
import argparse, json, os, re, subprocess, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_job                                    # noqa: E402
from run_job import say, step, http, host         # noqa: E402

ID = {'jobs': r'rec[A-Za-z0-9]{14}(?:,rec[A-Za-z0-9]{14}){0,39}', 'base': r'app[A-Za-z0-9]{14}', 'table': r'tbl[A-Za-z0-9]{14}'}
STATUS, FILE, PICTURE, NUMBER, PLAY = FIELDS = ('Status', 'Drive URL', 'Preview', 'Creo ID', 'Auto · Play URL')
MAX_HTML = 20 << 20
BROWSER = 480                     # seconds; 40 playables take about half a minute
SHOT = os.path.join(os.path.dirname(HERE), 'playable', 'shot.js')


def file_id(url):
    m = re.search(r'/d/([\w-]+)|[?&]id=([\w-]+)', str(url or ''))
    return (m[1] or m[2]) if m else ''


def wants(fields):
    """The id of the file this record wants a picture of, '' = none wanted."""
    fid, pics = file_id(fields.get(FILE)), fields.get(PICTURE) or []
    mark = re.search(r'_drv_([\w-]+)\.', str((pics[0] or {}).get('filename') or '')) if pics else None
    return fid if fields.get(STATUS) == 'Done' and (not pics or (mark and mark[1] != fid)) else ''


def is_jpeg(path):
    if not os.path.exists(path):
        return False
    with open(path, 'rb') as f:
        return f.read(3) == b'\xff\xd8\xff'


def records(a):
    """{record id: its fields} of the records that are there."""
    ids = a.jobs.split(',')
    body = {'filterByFormula': 'OR(' + ','.join(f"RECORD_ID()='{i}'" for i in ids) + ')', 'fields': list(FIELDS), 'pageSize': 100}
    got = http('POST', f'https://api.airtable.com/v0/{a.base}/{a.table}/listRecords', body, headers={'Authorization': 'Bearer ' + os.environ['AIRTABLE_TOKEN']})
    return {r['id']: r.get('fields') or {} for r in got.get('records') or []}


def page(url):
    """The html file behind a record's play link."""
    if not str(url or '').startswith('https://'):
        raise RuntimeError('no play link')
    with urllib.request.urlopen(urllib.request.Request(url + ('&' if '?' in url else '?') + 'raw=1', headers={'User-Agent': 'media-worker/1'}), timeout=90) as r:
        html = r.read(MAX_HTML + 1)
    if len(html) > MAX_HTML or b'<html' not in html[:4096].lower():
        raise RuntimeError('not an html page')
    return html


def read(a):
    step('read')
    todo = []
    for rec, fields in records(a).items():
        fid = wants(fields)
        if not fid:
            continue
        n = len(todo)
        todo.append({'id': rec, 'file': fid})
        try:
            html = page(fields.get(PLAY))
        except Exception as e:                    # the picture is missing in the end, and the step «write» says so
            say(f'{n}: no file ({type(e).__name__})')
            continue
        with open(f'{a.work}/{n}.html', 'wb') as f:
            f.write(html)
    with open(f'{a.work}/todo.json', 'w') as f:
        json.dump(todo, f)
    say(f'{len(todo)} of {len(a.jobs.split(","))} records want a picture')


def draw(a):
    step('draw')
    pairs = [x for f in sorted(os.listdir(a.work)) if re.fullmatch(r'\d+\.html', f) for x in (f'{a.work}/{f}', f'{a.work}/{f[:-5]}.jpg')]
    if not pairs:
        return
    env = {k: v for k, v in os.environ.items() if k in ('PATH', 'HOME', 'TMPDIR', 'SHOT_CHANNEL', 'NODE_PATH') or k.startswith('PLAYWRIGHT_')}
    try:                                          # its output may hold a page's own words: only how it ended is said
        r = subprocess.run(['node', SHOT, *pairs], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=BROWSER)
        say(f'the browser ended with {r.returncode}')
    except subprocess.TimeoutExpired:             # one page that hangs does not cost the others their pictures
        say(f'the browser was stopped after {BROWSER} s')


def write(a):
    step('write')
    with open(f'{a.work}/todo.json') as f:
        todo = json.load(f)
    now, done, missing, left = records(a) if todo else {}, 0, 0, 0
    for n, t in enumerate(todo):
        fields, pic = now.get(t['id']) or {}, f'{a.work}/{n}.jpg'
        if wants(fields) != t['file']:            # moved on meanwhile: another file, another state, a picture by hand
            left += 1
            continue
        if not is_jpeg(pic):
            missing += 1
            continue
        name = f'{fields.get(NUMBER)}_drv_{t["file"]}.jpg'
        http('PATCH', f'https://api.airtable.com/v0/{a.base}/{a.table}/{t["id"]}', {'fields': {PICTURE: [{'url': host(pic, name, 'image/jpeg'), 'filename': name}]}},
             headers={'Authorization': 'Bearer ' + os.environ['AIRTABLE_TOKEN']})
        done += 1
    say(f'{done} written, {missing} without a picture, {left} left alone')
    return 1 if missing else 0


def main():
    p = argparse.ArgumentParser()
    for k in ID: p.add_argument('--' + k, required=True)
    p.add_argument('--work', required=True)
    p.add_argument('--step', choices=('read', 'draw', 'write'))
    a = p.parse_args()
    for k, shape in ID.items():
        if not re.fullmatch(shape, getattr(a, k)):
            sys.exit(f'bad --{k}')
    os.makedirs(a.work, exist_ok=True)
    code = 0
    for name in [a.step] if a.step else ['read', 'draw', 'write']:
        try:
            code = {'read': read, 'draw': draw, 'write': write}[name](a) or 0
        except Exception as e:                    # the reason may hold a link: its kind only
            say(f'failed at {run_job.STEP["name"]}: {type(e).__name__}')
            sys.exit(1)
    sys.exit(code)


if __name__ == '__main__':
    main()
