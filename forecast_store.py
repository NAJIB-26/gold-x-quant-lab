"""Persist the forecast registry in the private archive repository (GitHub), fail closed.

Reading uses the archive read token; writing uses the archive write token and one atomic
commit for all registry files. Nothing here calls a market-data provider.
"""

from __future__ import annotations

from pathlib import Path

import audit_store

REMOTE_ROOT = "forecast-registry"
FILES = ("issued.jsonl", "resolved.jsonl", "accuracy_ledger.csv", "accuracy_summary.json", "latest.json")


def pull_registry(destination: str | Path) -> list[str]:
    """Download whatever registry files exist remotely; returns the names fetched."""
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    fetched = []
    for name in FILES:
        content = audit_store._get_file(f"{REMOTE_ROOT}/{name}", archive=True)
        if content is not None:
            (directory / name).write_bytes(content)
            fetched.append(name)
    return fetched


def push_registry(source: str | Path, message: str) -> list[str]:
    """Commit the local registry files atomically to the archive repository."""
    directory = Path(source)
    files = {f"{REMOTE_ROOT}/{name}": (directory / name).read_bytes() for name in FILES if (directory / name).exists()}
    if not files:
        raise FileNotFoundError("no registry files to publish")
    audit_store._commit_files(files, message)
    return sorted(files)
