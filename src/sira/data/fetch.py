"""Fetch the source collections named in data/manifests/sources.json.

The upstream licence forbids redistribution, so nothing is vendored into this
repository. This module downloads each file into ``data/raw/`` and writes a
lockfile of sha256 digests so a later run can tell whether upstream changed
under us without re-reading every byte of every file.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from sira.paths import MANIFEST_PATH, RAW_DIR

GITHUB_API = "https://api.github.com"
LOCKFILE = "fetch.lock.json"


@dataclass(frozen=True)
class FetchItem:
    """One file to obtain. ``repo`` is empty when ``remote_path`` is a direct URL."""

    source_id: str
    repo: str
    ref: str
    remote_path: str
    local_path: Path

    @property
    def is_url(self) -> bool:
        return not self.repo


def _request(url: str, accept: str) -> bytes:
    headers = {"Accept": accept, "User-Agent": "sira-data-fetch"}
    if url.startswith(GITHUB_API):
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - fixed api host
        return resp.read()


def _contents_url(repo: str, path: str, ref: str) -> str:
    quoted = urllib.parse.quote(path)
    return f"{GITHUB_API}/repos/{repo}/contents/{quoted}?ref={ref}"


def list_tree(repo: str, ref: str, prefix: str) -> list[str]:
    """Paths of every blob under ``prefix`` in a repository tree."""
    url = f"{GITHUB_API}/repos/{repo}/git/trees/{ref}?recursive=1"
    tree = json.loads(_request(url, "application/vnd.github+json"))["tree"]
    return sorted(e["path"] for e in tree if e["type"] == "blob" and e["path"].startswith(prefix))


def plan(manifest_path: Path = MANIFEST_PATH, raw_dir: Path = RAW_DIR) -> list[FetchItem]:
    """Expand the manifest into the concrete list of files to download."""
    manifest = json.loads(manifest_path.read_text())
    items: list[FetchItem] = []
    for src in manifest["sources"]:
        for f in src.get("urls", []):
            items.append(FetchItem(src["source_id"], "", "", f["url"], raw_dir / f["local"]))
        if "repo" not in src:
            continue
        repo, ref = src["repo"], src["ref"]
        for f in src.get("files", []):
            items.append(FetchItem(src["source_id"], repo, ref, f["path"], raw_dir / f["local"]))
        prefix = src.get("tree_prefix")
        if prefix:
            local_dir = raw_dir / src["local_dir"]
            for path in list_tree(repo, ref, prefix):
                items.append(
                    FetchItem(src["source_id"], repo, ref, path, local_dir / Path(path).name)
                )
    return items


def fetch_all(
    manifest_path: Path = MANIFEST_PATH, raw_dir: Path = RAW_DIR, force: bool = False
) -> dict[str, dict[str, str]]:
    """Download every manifest file and return the digest lock, writing it to disk."""
    lock_path = raw_dir / LOCKFILE
    previous: dict[str, dict[str, str]] = {}
    if lock_path.exists():
        previous = json.loads(lock_path.read_text())

    lock: dict[str, dict[str, str]] = {}
    for item in plan(manifest_path, raw_dir):
        key = str(item.local_path.relative_to(raw_dir))
        if item.local_path.exists() and not force:
            digest = hashlib.sha256(item.local_path.read_bytes()).hexdigest()
        else:
            url = (
                item.remote_path
                if item.is_url
                else _contents_url(item.repo, item.remote_path, item.ref)
            )
            blob = _request(url, "*/*" if item.is_url else "application/vnd.github.raw")
            item.local_path.parent.mkdir(parents=True, exist_ok=True)
            item.local_path.write_bytes(blob)
            digest = hashlib.sha256(blob).hexdigest()
        entry = {"source_id": item.source_id, "remote": item.remote_path, "sha256": digest}
        was = previous.get(key, {}).get("sha256")
        if was and was != digest:
            entry["changed_from"] = was
        lock[key] = entry

    raw_dir.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    return lock


def changed_files(lock: dict[str, dict[str, str]]) -> list[str]:
    """Files whose upstream content differs from the previously recorded digest."""
    return sorted(k for k, v in lock.items() if "changed_from" in v)
