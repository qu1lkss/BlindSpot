from contextlib import closing, contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from uuid import uuid4


class StudyError(Exception):
    def __init__(self, status, code, message, field=None):
        super().__init__(message)
        self.status = status
        self.body = {"code": code, "message": message}
        if field:
            self.body["field"] = field


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class StudyStore:
    def __init__(self, directory: Path):
        self.directory = directory
        self.database = directory / "blindspot.sqlite3"
        self.versions = directory / "versions"

    @contextmanager
    def connection(self, *, write=False):
        with closing(sqlite3.connect(self.database, timeout=15)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db

    def initialize(self):
        self.versions.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS research (
                    id TEXT PRIMARY KEY NOT NULL,
                    created_at TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    revision INTEGER NOT NULL DEFAULT 0 CHECK (revision >= 0)
                );
                CREATE TABLE IF NOT EXISTS study_owner (
                    research_id TEXT PRIMARY KEY REFERENCES research(id), username TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS studies_by_owner ON study_owner(username);
                CREATE TABLE IF NOT EXISTS command (
                    scope TEXT NOT NULL, key TEXT NOT NULL,
                    request TEXT NOT NULL, response TEXT NOT NULL,
                    PRIMARY KEY (scope, key)
                );
                CREATE TABLE IF NOT EXISTS validation (
                    research_id TEXT PRIMARY KEY REFERENCES research(id),
                    report TEXT NOT NULL
                );
            """)

            from .versions import install_schema
            install_schema(db)
            from .baseline import install
            install(db)
            from .search_results import install as install_search
            install_search(db)
            from .model_budget import install as install_model_budget
            install_model_budget(db)
            from .search_queue import install as install_queue
            install_queue(db)
            from .confirmation import install as install_confirmation
            install_confirmation(db)

    def list_studies(self, owner=None):
        with self.connection() as db:
            return [{k: v for k, v in dict(r).items() if v is not None} for r in db.execute(
                """SELECT r.id, r.created_at, r.stage, r.revision, p.source_id AS repeat_of FROM research r
                   LEFT JOIN study_owner o ON o.research_id = r.id
                   LEFT JOIN study_repeat p ON p.research_id = r.id
                   WHERE o.username IS ? ORDER BY r.created_at DESC, r.id""", (owner,)
            )]

    @staticmethod
    def row(db, study_id):
        row = db.execute("SELECT * FROM research WHERE id=?", (study_id,)).fetchone()
        if row is None:
            raise StudyError(404, "unknown_study", "Исследование не найдено.")
        return dict(row)

    def detail(self, study_id):
        with self.connection() as db:
            study = self.row(db, study_id)
            entry = db.execute("SELECT report FROM validation WHERE research_id=?", (study_id,)).fetchone()
            study["validation"] = json.loads(entry["report"]) if entry else None
            prep = db.execute("SELECT summary FROM preparation WHERE research_id=?", (study_id,)).fetchone()
            study["preparation"] = json.loads(prep[0]) if prep else None
            source = db.execute("SELECT source_id FROM study_repeat WHERE research_id=?", (study_id,)).fetchone()
            if source:
                study["repeat_of"] = source[0]
            from .baseline import snapshot
            study["baseline"] = snapshot(db,study_id)
            from .search_results import snapshot as search_snapshot
            study["search"] = search_snapshot(db,study_id)
            from .search_queue import latest
            study["search_job"] = latest(db, study_id)
            from .model_budget import totals
            study["model_budget"] = totals(db, study_id)
            from .candidates import for_plan
            from .confirmation import reassess, view as confirmation_view
            study["confirmation"] = confirmation_view(db, study_id)
            policy_file = self.versions / study_id / 'inputs/policy.json'
            if study['preparation'] is not None:
                policy = json.loads(policy_file.read_text(encoding='utf-8-sig'))
                from .versions import can_repeat
                study['can_repeat'] = can_repeat(db, study, policy)
                study['confirmation_limit'] = min(policy['max_candidates'], policy['confirmation_experiments'])
                if study['confirmation'] is not None:
                    study['candidates'] = [item['id'] for item in study['confirmation']['plan']['candidates']]
                else:
                    selected = for_plan(db, policy_file.parent.parent, study_id, study['search'], policy)
                    study['candidates'] = [r['experiment_id'] for r in selected]
                uri = (policy.get('language') or {}).get('model_uri')
                if uri:
                    study['agent_model'] = {'model': uri.split('/', 3)[-1], 'money_limit': policy['money_limit'],
                                            'max_calls': policy['language'].get('max_calls', 40)}
        if study["stage"] == "итоги" and study["confirmation"]:
            review = reassess(study["confirmation"])
            if review:
                study["confirmation"]["reassessment"] = review
        return study

    @staticmethod
    def previous(db, scope, key, request):
        # Ключ команды и ревизию читаем из одного снимка. Иначе между
        # двумя SELECT другой запрос может успеть опубликовать эту команду.
        if not db.in_transaction:
            db.execute("BEGIN")
        entry = db.execute("SELECT request,response FROM command WHERE scope=? AND key=?",
                           (scope, key)).fetchone()
        if entry is None:
            return None
        if entry["request"] != request:
            raise StudyError(409, "key_conflict", "Этот ключ уже принадлежит другой команде.")
        return json.loads(entry["response"])

    @staticmethod
    def remember(db, scope, key, request, result):
        db.execute("INSERT INTO command VALUES (?,?,?,?)",
                   (scope, key, request, json.dumps(result, ensure_ascii=False)))

    @staticmethod
    def check_state(study, revision, allowed):
        if study["revision"] != revision:
            raise StudyError(409, "stale_revision", "Исследование изменилось. Обновите его состояние.")
        if study["stage"] not in allowed:
            raise StudyError(409, "invalid_stage", "Команда недоступна на текущем этапе.")

    def create(self, inputs, hashes, key, owner=None):
        scope = f"create/{owner}" if owner else "create"
        request = json.dumps(hashes, sort_keys=True)
        with self.connection(write=True) as db:
            cached = self.previous(db, scope, key, request)
            if cached is not None:
                if owner is None and db.execute("SELECT 1 FROM study_owner WHERE research_id=?",
                                                (cached["id"],)).fetchone():
                    raise StudyError(409, "key_conflict", "Команда недоступна этому пользователю.")
                return cached
            study_id = str(uuid4())
            root = self.versions / study_id
            root.mkdir()
            inputs.rename(root / "inputs")
            db.execute("INSERT INTO research VALUES (?,?,?,0)",
                       (study_id, datetime.now(timezone.utc).isoformat(), "черновик"))
            if owner is not None:
                db.execute("INSERT INTO study_owner VALUES (?,?)", (study_id, owner))
            from .versions import register_inputs
            register_inputs(db, study_id, hashes)
            result = self.row(db, study_id)
            self.remember(db, scope, key, request, result)
            return result

    def validate(self, study_id, revision, key, inspect):
        scope = f"{study_id}/validate"
        request = str(revision)
        with self.connection() as db:
            cached = self.previous(db, scope, key, request)
            if cached is not None:
                return cached
            self.check_state(self.row(db, study_id), revision, {"черновик", "проверена"})

            from .versions import input_records, verified
            verified(self.versions / study_id, input_records(db, study_id))

        report = inspect(self.versions / study_id / "inputs")
        with self.connection(write=True) as db:
            cached = self.previous(db, scope, key, request)
            if cached is not None:
                return cached
            self.check_state(self.row(db, study_id), revision, {"черновик", "проверена"})
            stage = "проверена" if report["valid"] else "черновик"
            db.execute("UPDATE research SET stage=?, revision=revision+1 WHERE id=?", (stage, study_id))
            db.execute("INSERT OR REPLACE INTO validation VALUES (?,?)",
                       (study_id, json.dumps(report, ensure_ascii=False)))
            result = {**self.row(db, study_id), **report}
            self.remember(db, scope, key, request, result)
            return result
