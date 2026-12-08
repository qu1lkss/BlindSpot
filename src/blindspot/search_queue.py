"""Очередь явно запрошенных пользователем поисковых раундов."""
import json
from time import time
from uuid import uuid4

from .storage import StudyError


def install(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS search_job (
            id TEXT PRIMARY KEY, research_id TEXT NOT NULL REFERENCES research(id),
            status TEXT NOT NULL, created REAL NOT NULL, deadline REAL NOT NULL,
            method TEXT NOT NULL, parent TEXT, reason TEXT
        );
        CREATE UNIQUE INDEX IF NOT EXISTS active_search_job ON search_job(research_id)
            WHERE status IN ('очередь','выполняется');
    """)


def latest(db, study):
    row = db.execute("""SELECT id,status,reason,deadline FROM search_job WHERE research_id=?
                        ORDER BY rowid DESC LIMIT 1""", (study,)).fetchone()
    return dict(row) if row else None


def require_idle(db, study):
    job = latest(db, study)
    if job and job["status"] in ("очередь", "выполняется"):
        raise StudyError(409, "active_search", "Дождитесь завершения текущего поискового раунда.")


def enqueue(store, study, revision, key):
    scope = f"{study}/search"
    with store.connection(write=True) as db:
        cached = store.previous(db, scope, key, str(revision))
        if cached:
            return cached
        store.check_state(store.row(db, study), revision, {"поиск"})
        require_idle(db, study)
        root = store.versions / study / "inputs"
        policy = json.loads((root / "policy.json").read_text(encoding="utf-8-sig"))
        if not policy.get("language") or not policy["language"].get("model_uri"):
            raise StudyError(409, "cloud_policy", "Для нового поиска нужен облачный регламент.")
        base = db.execute("""SELECT started, finished FROM experiment WHERE research_id=?
                             AND kind='baseline' AND status='сохранён'""", (study,)).fetchone()
        if not base:
            raise StudyError(409, "baseline_required", "Сначала сохраните базовый расчёт.")
        seconds = policy["seconds"]
        deadline = min(base["started"] + seconds["total"], base["finished"] + seconds["search"])
        if deadline <= time():
            raise StudyError(409, "deadline", "Истёк срок поиска.")
        from .search_results import snapshot
        records = snapshot(db, study)
        last = next((r for r in reversed(records) if r["status"] == "completed"
                     or (r["status"] == "rejected" and r.get("critique", {}).get("decision") == "refine")), None)
        methods = json.loads((root / "methods.json").read_text(encoding="utf-8-sig"))["methods"]
        method = last["proposal"]["method"] if last else methods[0]["id"]
        operation = str(uuid4())
        db.execute("""INSERT INTO search_job(id,research_id,status,created,deadline,method,parent)
                      VALUES (?,?,'очередь',?,?,?,?)""",
                   (operation, study, time(), deadline, method, last["decision_id"] if last else None))
        db.execute("UPDATE research SET revision=revision+1 WHERE id=?", (study,))
        result = {**store.row(db, study), "operation_id": operation}
        store.remember(db, scope, key, str(revision), result)
        return result


def stop(store, study, revision, key):
    scope = f"{study}/stop"
    with store.connection(write=True) as db:
        cached = store.previous(db, scope, key, str(revision))
        if cached:
            return cached
        store.check_state(store.row(db, study), revision, {"поиск", "базовый расчёт"})
        reason = "Исследование остановлено пользователем."
        db.execute("""UPDATE search_job SET status='остановлена',reason=? WHERE research_id=?
                      AND status IN ('очередь','выполняется')""", (reason, study))
        db.execute("""UPDATE experiment SET status='остановлен',reason=?,finished=? WHERE research_id=?
                      AND status IN ('очередь','выполняется')""", (reason, time(), study))
        db.execute("UPDATE research SET stage='остановлена',revision=revision+1 WHERE id=?", (study,))
        result = {**store.row(db, study), "operation_id": str(uuid4())}
        store.remember(db, scope, key, str(revision), result)
        return result


def expire(db):
    db.execute("""UPDATE search_job SET status='ошибка',reason='Истёк срок поиска.'
                  WHERE status IN ('очередь','выполняется') AND deadline<=?""", (time(),))


def claim(store):
    with store.connection(write=True) as db:
        expire(db)
        row = db.execute("SELECT * FROM search_job WHERE status='очередь' ORDER BY rowid LIMIT 1").fetchone()
        if row:
            db.execute("UPDATE search_job SET status='выполняется' WHERE id=?", (row["id"],))
            return {**dict(row), "kind": "search"}


def active(store, study, task):
    with store.connection() as db:
        return bool(db.execute("""
            SELECT 1 FROM search_job WHERE research_id=? AND id=? AND status='выполняется' AND deadline>?
            UNION ALL
            SELECT 1 FROM experiment WHERE research_id=? AND id=? AND status='выполняется' AND deadline>?
        """, (study, task, time(), study, task, time())).fetchone())


def finish(store, study, task, status, reason):
    if status not in ("завершена", "ошибка"):
        raise ValueError("Неизвестный исход поиска.")
    with store.connection(write=True) as db:
        expire(db)
        db.execute("""UPDATE search_job SET status=?,reason=? WHERE research_id=? AND id=?
                      AND status='выполняется'""", (status, reason, study, task))
