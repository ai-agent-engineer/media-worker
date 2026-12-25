"""Tests for run_job.host: a small file goes to fal's storage in one PUT, a big one in parts (2026-12-25: a 132 s lifted copy of
109 MiB came back «HTTP 413: File too large, use multipart solution»). The storage is a server on this machine.

    python -m unittest discover -s tests"""
import http.server, json, os, sys, tempfile, threading, unittest, urllib.parse
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'worker'))
import run_job


class Storage(http.server.BaseHTTPRequestHandler):
    """The five calls of fal's storage; `seen` keeps them, `etag` says where a part's etag comes back."""
    seen, parts, etag, busy = [], {}, 'body', 0

    def log_message(self, *a): pass

    def answer(self, code, body=None, **head):
        raw = json.dumps(body).encode() if body is not None else b''
        self.send_response(code)
        for k, v in head.items(): self.send_header(k, v)
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def take(self):
        u, body = urllib.parse.urlsplit(self.path), self.rfile.read(int(self.headers.get('Content-Length') or 0))
        Storage.seen.append((self.command, u.path, u.query, self.headers.get('Content-Type'), self.headers.get('Authorization')))
        return u, body

    def do_POST(self):
        u, body = self.take()
        here, o = f'http://127.0.0.1:{self.server.server_port}', json.loads(body)
        if 'initiate' in u.path: return self.answer(200, {'upload_url': f'{here}/up/{o["file_name"]}?sig=a%2Fb', 'file_url': f'{here}/files/{o["file_name"]}'})
        Storage.parts['complete'] = o['parts']
        self.answer(200)

    def do_PUT(self):
        u, body = self.take()
        if Storage.busy: Storage.busy -= 1; return self.answer(503)
        leaf = u.path.rsplit('/', 1)[1]
        Storage.parts[leaf] = body
        if not leaf.isdigit(): return self.answer(200)
        tag = f'"{leaf}-{len(body)}"'
        if Storage.etag == 'body': return self.answer(200, {'partNumber': int(leaf), 'etag': tag})
        self.answer(200, None, **({'ETag': tag} if Storage.etag == 'header' else {}))


class Host(unittest.TestCase):
    def setUp(self):
        Storage.seen, Storage.parts, Storage.etag, Storage.busy = [], {}, 'body', 0
        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Storage)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close); self.addCleanup(self.server.shutdown)
        for name, v in (('STORAGE', f'http://127.0.0.1:{self.server.server_port}/storage/upload/'), ('ONE_PUT', 100), ('PART', 40)):
            p = mock.patch.object(run_job, name, v); p.start(); self.addCleanup(p.stop)
        for p in (mock.patch.dict(os.environ, {'FAL_KEY': 'none', 'no_proxy': '127.0.0.1'}), mock.patch.object(run_job.time, 'sleep')):
            p.start(); self.addCleanup(p.stop)

    def host(self, size):
        data = bytes(k % 251 for k in range(size))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'a.mp4')
            with open(path, 'wb') as f: f.write(data)
            return data, run_job.host(path, 'a.mp4')

    def test_a_small_file_goes_in_one_put(self):
        data, url = self.host(100)
        self.assertTrue(url.endswith('/files/a.mp4'))
        self.assertEqual([(m, p, q) for m, p, q, *_ in Storage.seen],
                         [('POST', '/storage/upload/initiate', 'storage_type=fal-cdn-v3'), ('PUT', '/up/a.mp4', 'sig=a%2Fb')])
        self.assertEqual(Storage.parts, {'a.mp4': data})
        self.assertEqual(Storage.seen[1][3], 'video/mp4')

    def test_a_big_file_goes_in_parts(self):
        data, url = self.host(101)
        self.assertTrue(url.endswith('/files/a.mp4'))
        self.assertEqual(Storage.seen[0][:3], ('POST', '/storage/upload/initiate-multipart', 'storage_type=fal-cdn-v3'))
        self.assertEqual(sorted(x[:3] for x in Storage.seen[1:-1]), [('PUT', f'/up/a.mp4/{n}', 'sig=a%2Fb') for n in (1, 2, 3)])
        self.assertEqual(Storage.seen[-1][:3], ('POST', '/up/a.mp4/complete', 'sig=a%2Fb'))
        self.assertEqual(b''.join(Storage.parts[str(n)] for n in (1, 2, 3)), data)
        self.assertEqual(Storage.parts['complete'], [{'partNumber': n, 'etag': f'"{n}-{size}"'} for n, size in ((1, 40), (2, 40), (3, 21))])
        self.assertEqual({x[4] for x in Storage.seen[1:]}, {None}, 'the account key goes to the storage\'s own address only')

    def test_the_etag_may_come_in_the_header_alone(self):
        Storage.etag = 'header'
        self.host(101)
        self.assertEqual(Storage.parts['complete'][2], {'partNumber': 3, 'etag': '"3-21"'})

    def test_a_part_without_an_etag_is_an_error(self):
        Storage.etag = 'none'
        with self.assertRaisesRegex(RuntimeError, 'without its etag'): self.host(101)
        self.assertNotIn('complete', Storage.parts)

    def test_a_busy_storage_is_asked_again(self):
        Storage.busy = 2
        data, _ = self.host(120)
        self.assertEqual(b''.join(Storage.parts[str(n)] for n in (1, 2, 3)), data)


if __name__ == '__main__':
    unittest.main()
