"""Регистрация материалов версии и атомарная публикация разбиения."""

import json
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, time
from uuid import uuid4

from .storage import StudyError, digest
from .time_budget import remaining


def install_schema(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS artifact (
            research_id TEXT NOT NULL REFERENCES research(id), id TEXT NOT NULL,
            kind TEXT NOT NULL, path TEXT NOT NULL, sha256 TEXT NOT NULL,
            access TEXT NOT NULL, author TEXT, source TEXT, received_at TEXT, source_version TEXT,
            ready INTEGER NOT NULL CHECK(ready IN (0,1)), PRIMARY KEY(research_id,id),
            UNIQUE(research_id,path)
        );
        CREATE TABLE IF NOT EXISTS preparation (
            research_id TEXT PRIMARY KEY REFERENCES research(id), summary TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS study_repeat (
            research_id TEXT PRIMARY KEY REFERENCES research(id),
            source_id TEXT NOT NULL REFERENCES research(id),
            original_id TEXT NOT NULL REFERENCES research(id)
        );
    """)
    # У черновиков предыдущей версии хеши сохранились в команде загрузки.
    db.execute("""
        INSERT OR IGNORE INTO artifact (research_id,id,kind,path,sha256,access,ready)
        SELECT r.id, j.key, 'input', 'inputs/' || j.key, j.value, 'controller', 1
        FROM command c JOIN research r ON r.id=json_extract(c.response,'$.id'),
             json_each(c.request) j
        WHERE c.scope='create'
    """)


def register_inputs(db, study_id, hashes):
    db.executemany("""
        INSERT INTO artifact (research_id,id,kind,path,sha256,access,ready)
        VALUES (?,?,'input',?,?,'controller',1)
    """, [(study_id, name, 'inputs/' + name, checksum) for name, checksum in hashes.items()])


def verified(root, records):
    for row in records:
        path = root / row["path"]
        if not path.is_file() or digest(path) != row["sha256"]:
            raise StudyError(409, "integrity_error",
                             "Файл отсутствует или его контрольная сумма изменилась.", row["path"])


def input_records(db, study_id):
    records = db.execute("SELECT path,sha256 FROM artifact WHERE research_id=? AND kind='input' AND ready=1",
                         (study_id,)).fetchall()
    if len(records) != 5:
        raise StudyError(409, "missing_inputs", "Версия не содержит комплект из пяти зарегистрированных входов.")
    return records


def can_repeat(db, study, policy):
    if study["stage"] in {"итоги", "остановлена", "отказ"}:
        return True
    if study["stage"] not in {"поиск", "план зафиксирован"}:
        return False
    return remaining(db, study["id"], policy["seconds"], time()).total <= 0


def repeat_study(store, source, revision, key, *, profiles=None, budget_profile="", confirmation_limit=None):
    """Новый расчёт на прежнем разбиении. Смена лимитов затрагивает только копию."""
    from .baseline import enqueue
    from .search_queue import require_idle

    scope = f"{source}/repeat"
    request = f"{revision}/{budget_profile}" if budget_profile else str(revision)
    if confirmation_limit is not None:
        request = json.dumps([revision, budget_profile, confirmation_limit])
    policy_changed = bool(budget_profile) or confirmation_limit is not None
    original = store.versions / source
    study = str(uuid4())

    def check(db, policy):
        row = store.row(db, source)
        store.check_state(row, revision, {"итоги", "остановлена", "отказ", "поиск", "план зафиксирован"})
        require_idle(db, source)
        if not can_repeat(db, row, policy):
            raise StudyError(409, "active_study", "Сначала завершите текущее исследование.")

    with store.connection() as db:
        cached = store.previous(db, scope, key, request)
        if cached is not None:
            return cached
        store.row(db, source)
        if not db.execute("SELECT 1 FROM preparation WHERE research_id=?", (source,)).fetchone():
            raise StudyError(409, "missing_split", "Нет сохранённого разбиения для повтора.")
        records = db.execute("""SELECT path,sha256 FROM artifact WHERE research_id=? AND ready=1
                                AND kind IN ('input','prepared')""", (source,)).fetchall()
        verified(original, [r for r in records if r["path"] == "inputs/policy.json"])
        policy = json.loads((original / "inputs/policy.json").read_text(encoding="utf-8-sig"))
        check(db, policy)
    paths = {r["path"] for r in records}
    required = {"inputs/" + p for p in ("policy.json", "passport.json", "model.onnx", "methods.json")}
    required.update("prepared/" + p for p in ("search/model.onnx", "search/passport.json", "search/methods.json",
                    "search/f1.parquet", "confirmation/f2.parquet", "split.json", "validation.json", "manifest.json"))
    if paths - required not in ({"inputs/data.csv"}, {"inputs/data.parquet"}) or not required <= paths:
        raise StudyError(409, "missing_inputs", "Не удалось собрать полный комплект файлов для повтора.")

    with TemporaryDirectory(dir=store.versions, prefix=".repeat-") as temporary:
        copy = Path(temporary) / "version"
        for path in sorted(paths):
            target = copy / path
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(original / path, target)
        verified(copy, records)
        policy_path = copy / "inputs/policy.json"
        if budget_profile:
            from .agent_models import apply_profile
            apply_profile(policy_path, profiles, budget_profile, repeat=True)
        if confirmation_limit is not None:
            from .agent_models import set_confirmation_limit
            set_confirmation_limit(policy_path, confirmation_limit)
        policy = json.loads(policy_path.read_text(encoding="utf-8-sig"))
        (copy / "search-work").mkdir()
        manifest = copy / "prepared/manifest.json"
        data = json.loads(manifest.read_text())
        data.update(research_id=study, revision=0, repeat_of=source)
        if policy_changed:
            policy_hash = digest(policy_path)
            for entry in data["artifacts"]:
                if entry["path"] == "inputs/policy.json":
                    entry["sha256"] = policy_hash
        manifest.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

        with store.connection(write=True) as db:
            cached = store.previous(db, scope, key, request)
            if cached is not None:
                return cached
            check(db, policy)
            db.execute("INSERT INTO research VALUES (?,?, 'подготовлена',0)",
                       (study, datetime.now(timezone.utc).isoformat()))
            db.execute("""INSERT INTO study_repeat VALUES (?, ?, COALESCE(
                       (SELECT original_id FROM study_repeat WHERE research_id=?), ?))""",
                       (study, source, source, source))
            db.execute("INSERT INTO study_owner SELECT ?,username FROM study_owner WHERE research_id=?", (study, source))
            db.execute("INSERT INTO preparation SELECT ?,summary FROM preparation WHERE research_id=?", (study, source))
            db.execute("INSERT INTO validation SELECT ?,report FROM validation WHERE research_id=?", (study, source))
            db.execute("""INSERT INTO artifact(research_id,id,kind,path,sha256,access,author,source,received_at,source_version,ready)
                       SELECT ?,id,kind,path,sha256,access,author,source,received_at,source_version,ready
                       FROM artifact WHERE research_id=? AND kind IN ('input','prepared') AND ready=1""", (study, source))
            db.execute("UPDATE artifact SET sha256=? WHERE research_id=? AND path='prepared/manifest.json'",
                       (digest(manifest), study))
            if policy_changed:
                db.execute("UPDATE artifact SET sha256=? WHERE research_id=? AND path='inputs/policy.json'",
                           (policy_hash, study))
            result = enqueue(db, study, policy)
            store.remember(db, scope, key, request, result)
            copy.rename(store.versions / study)
            return result


def prepare_version(store, study_id, revision, key):
    scope = f"{study_id}/prepare"
    request = str(revision)
    with store.connection() as db:
        cached = store.previous(db, scope, key, request)
        if cached is not None:
            return cached
        store.check_state(store.row(db, study_id), revision, {"проверена"})
        records = input_records(db, study_id)
        report = json.loads(db.execute("SELECT report FROM validation WHERE research_id=?", (study_id,)).fetchone()[0])

    root = store.versions / study_id
    inputs = root / "inputs"
    started = monotonic()
    verified(root, records)
    policy = json.loads((inputs / "policy.json").read_text(encoding="utf-8-sig"))
    deadline = started + policy["seconds"]["preparation"]
    with TemporaryDirectory(dir=root, prefix=".preparing-") as temporary:
        temp = Path(temporary)
        output = temp / "files"
        output.mkdir()
        try:
            job = subprocess.run(
                [sys.executable, "-m", "blindspot.preparation", str(inputs), str(output),
                 str(policy["memory_mb"] * 1024**2)],
                capture_output=True, check=True, timeout=max(0, deadline - monotonic()),
            )
            summary = json.loads(job.stdout)
        except subprocess.TimeoutExpired:
            raise StudyError(409, "prepare_timeout", "Истёк срок подготовки версии.") from None
        except (subprocess.CalledProcessError, ValueError):
            raise StudyError(503, "prepare_failed", "Не удалось подготовить файлы разбиения.") from None
        if "field" in summary:
            raise StudyError(422, "invalid_split", summary["message"], summary["field"])
        (output / "validation.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        entries = []
        for file in sorted(output.rglob("*")):
            if file.is_file():
                relative = file.relative_to(output).as_posix()
                access = relative.partition("/")[0] if "/" in relative else "controller"
                entries.append({"path": f"prepared/{relative}", "sha256": digest(file), "access": access})
        manifest = {
            "research_id": study_id, "revision": revision + 1, "split": summary,
            "artifacts": [dict(row) for row in records] + entries,
        }
        manifest_path = output / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        entries.append({"path": "prepared/manifest.json", "sha256": digest(manifest_path), "access": "controller"})
        total_bytes = sum((root / row["path"]).stat().st_size for row in records)
        total_bytes += sum(file.stat().st_size for file in output.rglob("*") if file.is_file())
        if total_bytes > policy["disk_mb"] * 1024**2:
            raise StudyError(422, "disk_quota", "Размер комплекта с разбиением превышает квоту.", "policy.disk_mb")

        sources = json.loads((inputs / "passport.json").read_text(encoding="utf-8-sig"))["provenance"]
        with store.connection(write=True) as db:
            cached = store.previous(db, scope, key, request)
            if cached is not None:
                return cached
            store.check_state(store.row(db, study_id), revision, {"проверена"})
            verified(root, records)
            from .confirmation import verify_fresh_rows
            split = json.loads((output / 'split.json').read_text())
            verify_fresh_rows(db, sources['data'], split['f1_ids'] + split['f2_ids'])
            if monotonic() >= deadline:
                raise StudyError(409, "prepare_timeout", "Истёк срок подготовки версии.")
            published = root / "prepared"
            if published.exists():
                # Предыдущая попытка могла остановиться между rename и COMMIT.
                published.rename(temp / "unregistered")
            output.rename(published)
            (root / "search-work").mkdir(exist_ok=True)
            for row in records:
                source = sources[Path(row["path"]).stem]
                db.execute("""
                    UPDATE artifact SET author=?,source=?,received_at=?,source_version=?
                    WHERE research_id=? AND path=?
                """, (source["author"], source["source"], source["received_at"], source["version"], study_id, row["path"]))
            for entry in entries:
                db.execute("""
                    INSERT INTO artifact (research_id,id,kind,path,sha256,access,ready)
                    VALUES (?,?,'prepared',?,?,?,1)
                """, (study_id, str(uuid4()), entry["path"], entry["sha256"], entry["access"]))
            db.execute("INSERT INTO preparation VALUES (?,?)", (study_id, json.dumps(summary)))
            db.execute("UPDATE research SET stage='подготовлена', revision=revision+1 WHERE id=?", (study_id,))
            result = {**store.row(db, study_id), "preparation": summary}
            store.remember(db, scope, key, request, result)
            return result
