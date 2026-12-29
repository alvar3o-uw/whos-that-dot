import subprocess
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from threading import Thread
from urllib.request import Request

import pytest

from whos_that_dot import download as downloader

ZIP = Path("data/raw/archive.zip")
PART = ZIP.with_suffix(".zip.part")


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ZIP.parent.mkdir(parents=True)
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            offset = self.headers.get("Range")
            requests.append((self.path, offset))
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/archive.zip")
                self.end_headers()
                return
            body = b"abc"
            if offset and self.path != "/ignore":
                self.send_response(206)
                self.send_header("Content-Range", "bytes 1-2/3")
                body = b"bc"
            else:
                self.send_response(200)
                if self.path == "/bad":
                    body = b"xyz"
                if self.path == "/stop":
                    body = b"a"
            self.send_header("Content-Length", 3 if self.path == "/stop" else len(body))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as http:
        thread = Thread(target=http.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield requests, f"http://127.0.0.1:{http.server_port}"
        finally:
            http.shutdown()
            thread.join()


def download(url, error=None):
    Path("settings.toml").write_text(
        f'[download]\nurl = "{url}"\nsize = 3\n'
        'sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"\n'
    )
    result = subprocess.run(
        ["whos-that-dot", "download"], check=False, capture_output=True, text=True
    )
    assert result.returncode == (1 if error else 0), result.stderr
    if error:
        assert len(result.stderr.splitlines()) == 1
        assert error in result.stderr.lower()


@pytest.mark.parametrize(
    "path,partial,expected",
    [
        ("/archive.zip", b"", [("/archive.zip", None)]),
        ("/archive.zip", b"a", [("/archive.zip", "bytes=1-")]),
        ("/redirect", b"a", [("/redirect", "bytes=1-"), ("/archive.zip", "bytes=1-")]),
        ("/ignore", b"a", [("/ignore", "bytes=1-")]),
        ("/archive.zip", b"abc", []),
    ],
)
def test_download(server, path, partial, expected):
    requests, base = server
    if partial:
        PART.write_bytes(partial)
    download(base + path)
    assert ZIP.read_bytes() == b"abc"
    assert not PART.exists()
    from whos_that_dot import stamp

    stamp.check(ZIP.parent, "download")
    download(base + path)
    assert requests == expected
    ZIP.write_bytes(b"xyz")
    with pytest.raises(ValueError, match="whos-that-dot download"):
        stamp.check(ZIP.parent, "download")


def test_corrupt(server):
    requests, base = server
    download(base + "/bad", "sha-256")
    assert not PART.exists()
    assert not ZIP.exists()
    download(base + "/archive.zip")
    assert requests[-1] == ("/archive.zip", None)


def test_wrong_range(server):
    PART.write_bytes(b"ab")
    download(server[1] + "/archive.zip", "content-range")
    assert PART.read_bytes() == b"ab"
    assert not ZIP.exists()


def test_interrupted(server):
    download(server[1] + "/stop", "whos-that-dot download")
    assert PART.read_bytes() == b"a"
    assert not ZIP.exists()


def test_http(server):
    download("http://localhost/archive.zip", "https")
    assert not server[0]


@pytest.mark.parametrize(
    "origin", ["https://example.org", "https://127.0.0.1", "http://example.org"]
)
def test_redirect_to_local_http(origin):
    with pytest.raises(ValueError, match="HTTPS"):
        downloader.Redirect().redirect_request(
            Request(origin), None, 302, "", {}, "http://127.0.0.1/archive.zip"
        )


@pytest.mark.parametrize("status,partial", [(200, b""), (206, b"a"), (200, b"a")])
def test_oversized(tmp_path, monkeypatch, status, partial):
    monkeypatch.chdir(tmp_path)
    Path("settings.toml").write_text(
        '[download]\nurl = "https://example.org"\nsize = 3\nsha256 = "unused"'
    )
    ZIP.parent.mkdir(parents=True)
    if partial:
        PART.write_bytes(partial)
    response = BytesIO(b"x" * 100)
    response.status = status
    response.headers = {"Content-Range": "bytes 1-99/100"}
    monkeypatch.setattr(
        "urllib.request.OpenerDirector.open",
        lambda *args, **kwargs: nullcontext(response),
    )
    with pytest.raises(ValueError, match="size"):
        downloader.run()
    assert response.tell() == (3 if status == 206 else 4)
    assert not PART.exists()
    assert not ZIP.exists()
    assert not (ZIP.parent / "stamp.json").exists()
