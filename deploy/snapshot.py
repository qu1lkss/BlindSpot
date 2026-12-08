"""Снимок остановленного хранилища BlindSpot и проверка его манифеста."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3


def files(folder):
    for source in sorted(folder.rglob("*")):
        if source.is_symlink():
            raise ValueError("Символьная ссылка в хранилище.")
        if source.is_file():
            yield source


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def backup(source, target):
    if not (source / "blindspot.sqlite3").is_file() or target.is_relative_to(source):
        raise ValueError("Нужны каталог базы BlindSpot и новый каталог вне него.")
    target.mkdir(mode=0o700)
    data = target / "studies"
    data.mkdir()
    manifest = {}
    for path in files(source):
        if path.name.endswith((".sqlite3-wal", ".sqlite3-shm", ".sqlite3-journal")):
            continue
        relative = path.relative_to(source)
        dest = data / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".sqlite3":
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as original:
                with closing(sqlite3.connect(dest)) as copy:
                    original.backup(copy)
                    copy.execute("PRAGMA journal_mode=DELETE")
                    if copy.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                        raise ValueError("Ошибка целостности SQLite.")
        else:
            shutil.copyfile(path, dest)
        manifest[str(relative)] = checksum(dest)
    for path in source.rglob("*"):
        if path.is_dir():
            (data / path.relative_to(source)).mkdir(exist_ok=True, parents=True)
    (target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))


def verify(target):
    data = target / "studies"
    expected = json.loads((target / "manifest.json").read_text())
    actual = {str(path.relative_to(data)): checksum(path) for path in files(data)}
    if actual != expected or "blindspot.sqlite3" not in actual:
        raise ValueError("Файлы снимка расходятся с манифестом.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["backup", "verify"])
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--source", default=Path("/srv/blindspot/studies"), type=Path)
    args = parser.parse_args()
    snapshot = args.snapshot.resolve()
    if args.action == "backup":
        backup(args.source.resolve(), snapshot)
    verify(snapshot)
    print("Снимок проверен.")
