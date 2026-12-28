import ssl
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread


def test_download_has_public_roots_without_system_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing.pem"))
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path / "missing"))
    monkeypatch.setenv("NO_PROXY", "*")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import ssl
from pathlib import Path
from unittest.mock import patch
from urllib.request import HTTPSHandler

from whos_that_dot.download import fetch

def inspect(handler, request):
    context = handler._context
    assert context.cert_store_stats()["x509_ca"] > 0, "No trusted CA certificates"
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname
    raise EOFError

with patch.object(HTTPSHandler, "https_open", inspect):
    try:
        fetch("https://example.invalid", Path("archive.zip.part"))
    except EOFError:
        pass
    else:
        raise AssertionError("HTTPS handler was never called")
""",
        ],
        cwd=tmp_path,
        check=True,
    )


def test_download_refuses_self_signed_certificate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            "key.pem",
            "-out",
            "cert.pem",
            "-days",
            "1",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ],
        check=True,
        capture_output=True,
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain("cert.pem", "key.pem")
    with HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as server:
        server.socket = context.wrap_socket(server.socket, server_side=True)
        (tmp_path / "settings.toml").write_text(
            f'[download]\nurl = "https://127.0.0.1:{server.server_port}/archive.zip"\n'
            'size = 3\nsha256 = "unused"\n'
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
    assert result.returncode == 1
    assert "CERTIFICATE_VERIFY_FAILED" in result.stderr
    assert not list((tmp_path / "data/raw").iterdir())
