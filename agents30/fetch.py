"""Small, recorded downloads: single files, rows from the Hugging Face rows API, and byte ranges.

Every file saved for a chapter is listed in that chapter's manifest with its URL, size, sha256, license and
the UTC time it was fetched, so a later run can prove it used the same snapshot. Nothing is fetched twice.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import httpx

from . import config

UA = {"User-Agent": "course-notebook/1.0 (dataset sample fetch)"}
_MANIFEST_LOCK = threading.Lock()   # threads that fetch files share one manifest per chapter
ROWS_API = "https://datasets-server.huggingface.co"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def chapter_dir(chapter: str) -> Path:
    d = config.SAMPLES / chapter
    d.mkdir(parents=True, exist_ok=True)
    return d


def _manifest_path(chapter: str) -> Path:
    return chapter_dir(chapter) / "manifest.json"


def manifest(chapter: str) -> dict:
    p = _manifest_path(chapter)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"files": {}}


def save_manifest(chapter: str, m: dict) -> None:
    """Write a manifest that a caller extended with its own section (for example, files fetched but not kept)."""
    _manifest_path(chapter).write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")


def note_file(chapter: str, path: Path, *, url: str, license: str, note: str = "") -> dict:
    """Add (or refresh) one file's entry in the chapter manifest. A lock keeps two threads from writing it at once."""
    rel = path.relative_to(chapter_dir(chapter)).as_posix()
    entry = {"url": url, "bytes": path.stat().st_size, "sha256": sha256_file(path), "license": license,
             "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "note": note}
    with _MANIFEST_LOCK:
        m = manifest(chapter)
        m["files"][rel] = entry
        _manifest_path(chapter).write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8",
                                           newline="\n")
    return entry


def _http_get(url: str, *, params: dict | None = None, headers: dict | None = None, tries: int = 5,
              timeout: float = 120.0) -> httpx.Response:
    last = None
    for attempt in range(tries):
        try:
            r = httpx.get(url, params=params, headers={**UA, **(headers or {})}, timeout=timeout,
                          follow_redirects=True)
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code}"
                time.sleep(min(60, 3 * 2 ** attempt))
                continue
            r.raise_for_status()
            return r
        except httpx.HTTPError as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError(f"GET {url} failed after {tries} tries: {last}")


def get_file(chapter: str, url: str, name: str, *, license: str, note: str = "", headers: dict | None = None) -> Path:
    """Download one file into the chapter's sample folder, once, and record it in the manifest."""
    dest = chapter_dir(chapter) / name
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, headers={**UA, **(headers or {})}, timeout=300, follow_redirects=True) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes(1 << 16):
                f.write(chunk)
    tmp.replace(dest)
    note_file(chapter, dest, url=url, license=license, note=note)
    return dest


def get_range(url: str, start: int, end: int) -> bytes:
    """Bytes start..end (inclusive) of a remote file, with an HTTP Range request."""
    r = _http_get(url, headers={"Range": f"bytes={start}-{end}"})
    if r.status_code != 206:
        raise RuntimeError(f"the server ignored the Range request (HTTP {r.status_code})")
    return r.content


class RangeFile(io.RawIOBase):
    """A remote file read through HTTP Range requests, so `zipfile` can list a large archive and extract one member
    without downloading the rest. Wrap it in `io.BufferedReader` so small reads share one request."""

    def __init__(self, url: str):
        r = httpx.head(url, headers=UA, timeout=60, follow_redirects=True)
        r.raise_for_status()
        self.url, self.size, self.pos, self.requests = url, int(r.headers["content-length"]), 0, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        data = get_range(self.url, self.pos, self.pos + n - 1)
        self.requests += 1
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def zip_members(url: str) -> tuple[zipfile.ZipFile, RangeFile]:
    """A remote zip archive opened for listing and single-member reads."""
    raw = RangeFile(url)
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=1 << 20)), raw


def get_zip_member(chapter: str, url: str, member: str, name: str, *, license: str, note: str = "") -> Path:
    """One member of a remote zip archive saved into the chapter's sample folder, once, read with Range requests."""
    return get_zip_members(chapter, url, {member: name}, license=license, note=note)[name]


def get_zip_members(chapter: str, url: str, wanted: dict, *, license: str, note: str = "") -> dict:
    """Several members of one remote zip archive ({member: name in the sample folder}), each saved once. The
    archive's directory is read once, and each member costs about one Range request."""
    out, zf = {}, None
    for member, name in wanted.items():
        dest = chapter_dir(chapter) / name
        if not (dest.exists() and dest.stat().st_size > 0):
            zf = zf or zip_members(url)[0]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(member))
            note_file(chapter, dest, url=f"{url}#{member}", license=license, note=note)
        out[name] = dest
    return out


def hf_splits(dataset: str) -> list[dict]:
    return _http_get(f"{ROWS_API}/splits", params={"dataset": dataset}).json()["splits"]


def hf_rows(dataset: str, config_name: str, split: str, offset: int, length: int) -> list[dict]:
    """Rows offset .. offset+length-1 from the rows API (at most 100 per request, so this pages)."""
    out = []
    while length > 0:
        n = min(100, length)
        data = _http_get(f"{ROWS_API}/rows", params={"dataset": dataset, "config": config_name, "split": split,
                                                     "offset": offset, "length": n}).json()
        rows = [r["row"] for r in data.get("rows", [])]
        out.extend(rows)
        if len(rows) < n:
            break
        offset, length = offset + n, length - n
    return out


def hf_size(dataset: str, config_name: str, split: str) -> int:
    data = _http_get(f"{ROWS_API}/size", params={"dataset": dataset}).json()
    for s in data["size"]["splits"]:
        if s["config"] == config_name and s["split"] == split:
            return int(s["num_rows"])
    raise KeyError(f"{dataset}/{config_name}/{split} not found")


def hf_resolve(repo: str, path: str, revision: str = "main", repo_type: str = "dataset") -> str:
    """The direct URL of one file in a Hugging Face repository at a pinned revision."""
    base = "https://huggingface.co/datasets" if repo_type == "dataset" else "https://huggingface.co"
    return f"{base}/{repo}/resolve/{revision}/{path}"


def save_json(chapter: str, name: str, obj, *, source: str, license: str, note: str = "") -> Path:
    """Write a sample we built from fetched rows, and record where its rows came from."""
    dest = chapter_dir(chapter) / name
    dest.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    note_file(chapter, dest, url=source, license=license, note=note)
    return dest


def load_json(chapter: str, name: str):
    return json.loads((chapter_dir(chapter) / name).read_text(encoding="utf-8"))
