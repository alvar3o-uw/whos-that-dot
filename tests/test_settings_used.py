import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest
from test_download import download

from whos_that_dot import stamp


def test_download_settings_changed_during_request(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            settings = Path("settings.toml")
            settings.write_text(settings.read_text().replace("size = 3", "size = 4"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"abc")

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            download(f"http://127.0.0.1:{server.server_port}/archive.zip")
        finally:
            server.shutdown()
            thread.join()

    with pytest.raises(
        stamp.Stale,
        match=r"download\.size missing or changed. Run whos-that-dot download",
    ):
        stamp.check(Path("data/raw"), "download")


def test_write_used(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("settings.toml").write_text("[download]\nsize = 3")
    snapshot = stamp.start("download", [])
    Path("settings.toml").write_text("[download]\nsize = 4")
    stamp.write(tmp_path, snapshot, [])
    assert json.loads((tmp_path / "stamp.json").read_text())["settings"] == {"size": 3}
