import re
import ssl
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

import certifi

from . import stamp


def validate_url(url, *, allow_local=True):
    site = urlsplit(url)
    if allow_local and site.scheme == "http" and site.hostname == "127.0.0.1":
        return
    if site.scheme != "https" or not site.hostname:
        raise ValueError("Download URL must use HTTPS")


class Redirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        source = urlsplit(req.full_url)
        local = source.scheme == "http" and source.hostname == "127.0.0.1"
        validate_url(newurl, allow_local=local)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url, part, size=None):
    offset = part.stat().st_size if part.exists() else 0
    request = Request(url, headers={"User-Agent": "archive-downloader/1.0"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    try:
        context = ssl.create_default_context(cafile=certifi.where())
        opener = build_opener(Redirect, HTTPSHandler(context=context))
        with opener.open(request, timeout=60) as response:
            if response.status == 206:
                interval = response.headers.get("Content-Range", "")
                if not re.fullmatch(rf"bytes {offset}-\d+/(\d+|\*)", interval):
                    raise ValueError("Unexpected Content-Range for partial download")
                mode = "ab"
            elif response.status == 200:
                offset = 0
                mode = "wb"
            else:
                raise ValueError(f"Unexpected HTTP status {response.status}")
            if size is None:
                size = stamp.settings("download")["size"]
            remaining = size - offset
            with part.open(mode) as file:
                while chunk := response.read(min(1024 * 1024, remaining + 1)):
                    remaining -= len(chunk)
                    if remaining < 0:
                        break
                    file.write(chunk)
            if remaining < 0:
                part.unlink()
                raise ValueError(
                    "Archive exceeds expected size. Run whos-that-dot download"
                )
    except (HTTPException, OSError) as error:
        raise ValueError(
            f"Download stopped ({error}). Run whos-that-dot download"
        ) from None


def run():
    snapshot = stamp.start("download", [Path(__file__), Path(stamp.__file__)])
    config = snapshot["settings"]
    url = config["url"]
    validate_url(url)
    size = config["size"]
    digest = config["sha256"]
    folder = Path("data/raw")
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "archive.zip"
    part = folder / "archive.zip.part"
    if archive.exists() and (
        archive.stat().st_size != size or stamp.fingerprint(archive) != digest
    ):
        archive.unlink()
    if not archive.exists():
        if not part.exists() or part.stat().st_size < size:
            fetch(url, part, size)
        if part.stat().st_size < size:
            raise ValueError("Download stopped early. Run whos-that-dot download")
        if part.stat().st_size != size or stamp.fingerprint(part) != digest:
            part.unlink()
            raise ValueError(
                "Archive size or SHA-256 fingerprint mismatch. Bad file removed."
            )
        part.replace(archive)
    stamp.write(folder, snapshot, [archive])
