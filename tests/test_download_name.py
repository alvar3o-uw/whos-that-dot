import subprocess
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread


def test_download_name_on_redirect(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    names = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            name = self.headers.get("User-Agent", "")
            names.append(name)
            if name.startswith("Python-urllib"):
                self.send_error(403)
                return
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/archive.zip")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"abc")

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        (tmp_path / "settings.toml").write_text(
            f'[download]\nurl = "http://127.0.0.1:{server.server_port}/redirect"\nsize = 3\n'
            'sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"\n'
        )
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            result = subprocess.run(
                ["whos-that-dot", "download"],
                check=False,
                capture_output=True,
                text=True,
            )
        finally:
            server.shutdown()
            thread.join()

    assert result.returncode == 0, result.stderr
    assert names == ["archive-downloader/1.0", "archive-downloader/1.0"]
