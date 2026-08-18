#!/usr/bin/env python3
from __future__ import annotations

import gzip
import re
import subprocess
import tarfile
import zipfile
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[4]
ROOT_NAMES = ("data", "home", "workspace", "opt", "scratch", "mnt", "tmp", "gpfs", "lustre")
PATTERN = re.compile(
    rb"(?<![A-Za-z0-9_.-])/" +
    rb"(?:" + b"|".join(name.encode() for name in ROOT_NAMES) + rb")/"
)


def blobs(path: Path):
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as archive:
            for member in archive.getmembers():
                if member.isfile():
                    handle = archive.extractfile(member)
                    if handle is not None:
                        yield handle.read()
    elif path.suffix == ".gz":
        with gzip.open(path, "rb") as handle:
            yield handle.read()
    elif path.suffix == ".npz":
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                yield archive.read(name)
    else:
        yield path.read_bytes()


def main() -> None:
    raw = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=REPOSITORY,
    )
    failures = []
    for value in raw.split(b"\0"):
        if not value:
            continue
        relative = Path(value.decode())
        path = REPOSITORY / relative
        if path.is_symlink() or not path.is_file():
            continue
        try:
            if any(PATTERN.search(blob) for blob in blobs(path)):
                failures.append(relative.as_posix())
        except (OSError, tarfile.TarError, zipfile.BadZipFile):
            continue
    if failures:
        raise SystemExit("Machine-absolute paths found in:\n" + "\n".join(failures))
    print("Portable-path audit passed")


if __name__ == "__main__":
    main()
