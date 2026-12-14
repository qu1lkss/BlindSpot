"""Одно задание поиска охватывает все раунды на F1 до остановки или исчерпания бюджета."""
import json
from time import time
from uuid import uuid4

from .storage import StudyError
from .segment_reviews import ADAPTIVE, GUIDED
from .time_budget import remaining


_OLD_INCOMPLETE = "Модель не завершила ответ или отклонила запрос."


def _exhausted_review(call):
    # В старом журнале нет finish_reason. Для уже измеренного опыта не покупаем
    # повторную оценку, если предыдущая израсходовала весь лимит ответа.
    return (call.get("role") == "result_critic" and call.get("status") == "error"
            and call.get("billing") == "usage" and call.get("reason") == _OLD_INCOMPLETE
            and call.get("output_tokens", 0) > 0 and call["output_tokens"] == call.get("max_output_tokens"))


def install(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS search_job (
            id TEXT PRIMARY KEY, research_id TEXT NOT NULL REFERENCES research(id),
            status TEXT NOT NULL, created REAL NOT NULL, deadline REAL NOT NULL,
            method TEXT NOT NULL, parent TEXT, reason TEXT, finished REAL
        );
        CREATE UNIQUE INDEX IF NOT EXISTS active_search_job ON search_job(research_id)
            WHERE status IN ('очередь','выполняется');
        CREATE TABLE IF NOT EXISTS search_strategy (
            research_id TEXT PRIMARY KEY REFERENCES research(id), version TEXT NOT NULL
        );
    """)
    if "finished" not in {row[1] for row in db.execute("PRAGMA table_info(search_job)")}:
        db.execute("ALTER TABLE search_job ADD COLUMN finished REAL")


def latest(db, study):
    row = db.execute("""SELECT id,status,reason,deadline,finished FROM search_job WHERE research_id=?
                        ORDER BY rowid DESC LIMIT 1""", (study,)).fetchone()
    if not row:
        return None
    job = dict(row)
    if job["status"] == "очередь":
        job["deadline"] = None
    if job["status"] == "ошибка" and (job["reason"] or "").endswith(_OLD_INCOMPLETE):
        last = db.execute("""SELECT record FROM model_call WHERE research_id=?
                             ORDER BY rowid DESC LIMIT 1""", (study,)).fetchone()
        call = json.loads(last[0]) if last else {}
        if call.get("task_id") == job["id"] and _exhausted_review(call):
            job["reason"] = "Критик исчерпал лимит длины ответа. Результат проверки сохранён."
    return job


def require_idle(db, study):
    job = latest(db, study)
    if job and job["status"] in ("очередь", "выполняется"):
        raise StudyError(409, "active_search", "Дождитесь завершения поиска.")


def _review(db, study, decision):
    """Решение Критика относится к одному опыту. Проверяем журнал контроллера."""
    experiment = decision.get("experiment_id")
    if not experiment:
        return None
    calls = db.execute("""SELECT record FROM model_call WHERE research_id=? AND experiment_id=?
                          ORDER BY rowid DESC""", (study, experiment))
    for row in calls:
        call = json.loads(row[0])
        if (call["role"] == "result_critic"
                and call["prompt"]["task"].get("parent") == decision["decision_id"]):
            if call["status"] == "ok":
                return call["response"]["decision"]
            if _exhausted_review(call):
                return "unavailable"


def _parent(db, study, last, calls_left):
    # Одно уточнение на ветку. Последние два вызова оставляем на новую гипотезу.
    if not last or last["proposal"].get("parent"):
        return None
    if last["status"] == "completed":
        review = _review(db, study, last)
        if review in ("stop", "unavailable") or (review is None and calls_left < 3):
            return None
    elif last["status"] != "rejected" or last["critique"]["decision"] != "refine":
        return None
    return last["decision_id"]


def strategy_for(db, study):
    row = db.execute('SELECT version FROM search_strategy WHERE research_id=?', (study,)).fetchone()
    return row[0] if row else 'segments-v6'


def enqueue(store, study, revision, key, *, strategy=GUIDED):
    scope = f"{study}/search"
    with store.connection(write=True) as db:
        cached = store.previous(db, scope, key, str(revision))
        if cached:
            return cached
        store.check_state(store.row(db, study), revision, {"поиск"})
        require_idle(db, study)
        # Продолжения, в том числе старых исследований, остаются на исходном алгоритме.
        if strategy not in ('segments-v6', *ADAPTIVE):
            raise ValueError('Неизвестная версия поиска.')
        if not latest(db, study):
            db.execute('INSERT INTO search_strategy VALUES (?,?)', (study, strategy))
        root = store.versions / study / "inputs"
        policy = json.loads((root / "policy.json").read_text(encoding="utf-8-sig"))
        if not policy.get("language") or not policy["language"].get("model_uri"):
            raise StudyError(409, "cloud_policy", "Для нового поиска нужен облачный регламент.")
        base = db.execute("""SELECT 1 FROM experiment WHERE research_id=?
                             AND kind='baseline' AND status='сохранён'""", (study,)).fetchone()
        if not base:
            raise StudyError(409, "baseline_required", "Сначала сохраните базовый расчёт.")
        now = time()
        deadline = now + min(remaining(db, study, policy["seconds"], now))
        if deadline <= now:
            raise StudyError(409, "deadline", "Истёк срок поиска.")
        from .search_results import snapshot
        records = snapshot(db, study)
        last = records[-1] if records else None
        methods = json.loads((root / "methods.json").read_text(encoding="utf-8-sig"))["methods"]
        method = last["proposal"]["method"] if last else methods[0]["id"]
        parent = _parent(db, study, last, policy["language"].get("max_calls", 40))
        operation = str(uuid4())
        db.execute("""INSERT INTO search_job(id,research_id,status,created,deadline,method,parent)
                      VALUES (?,?,'очередь',?,?,?,?)""",
                   (operation, study, now, deadline, method, parent))
        db.execute("UPDATE research SET revision=revision+1 WHERE id=?", (study,))
        result = {**store.row(db, study), "operation_id": operation}
        store.remember(db, scope, key, str(revision), result)
        return result


def _interrupted_features(db, study, method):
    # После обрыва между предложением и решением Критика не покупаем
    # то же предложение повторно. До отправки запроса списания нет.
    rows = db.execute("""
        SELECT DISTINCT json_extract(record, '$.prompt.context.feature')
        FROM model_call WHERE research_id=? AND decision_id IS NULL
          AND json_extract(record, '$.prompt.context.method')=?
          AND json_extract(record, '$.billing') IN ('usage','upper_bound')
          AND (json_extract(record, '$.status') IN ('error','reserved')
               OR json_extract(record, '$.role')='researcher')
    """, (study, method))
    return {row[0] for row in rows if row[0]}


def _invalid_streak(db, study, task):
    # Между двумя ответами модели могло пройти несколько локальных опытов.
    # Серия относится только к текущему нажатию «Запустить» или «Продолжить».
    last = db.execute("""SELECT json_extract(record,'$.error_code') FROM model_call
                         WHERE research_id=? AND json_extract(record,'$.task_id')=?
                         ORDER BY rowid DESC LIMIT 2""", (study, task)).fetchall()
    return len(last) == 2 and all(row[0] in ('invalid_reply', 'output_limit') for row in last)


def _segment_step(folder, passport, records, closed, policy, slots, db, study, left):
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    from .segment_search import next_segment, refinement_options, planning_minimum, STRATEGY
    from .versions import verified
    columns = {c['name']: c for c in passport['columns'] if c['role'] == 'feature'}
    with pq.ParquetFile(folder / 'f1.parquet') as source:
        data = source.read(columns=passport['features'])
    minimum = planning_minimum(policy.min_group, policy.search_fraction, len(data))

    root = folder.parent.parent
    base = db.execute("SELECT path,sha256 FROM artifact WHERE research_id=? AND kind='predictions' AND ready=1",
                      (study,)).fetchone()
    if not base:
        raise StudyError(409, 'baseline_required', 'Не найдены прогнозы базового опыта.')
    verified(root, [base])
    with pq.ParquetFile(root / base['path']) as source:
        output = source.read(columns=['truth', 'prediction'])
    errors = pc.not_equal(output['truth'], output['prediction'])

    def refine(record):
        name = record['proposal']['feature']
        if name in closed or record['proposal']['rule'].get('op') not in ('eq', 'le', 'ge'):
            return None
        parent = _parent(db, study, record, left)
        if parent:
            options = refinement_options(data[name], columns[name], minimum, record, errors, policy.min_group)
            if options is not None:
                return {'feature': name, 'parent': parent, 'segment_ids': [], **options}

    if records and records[-1]['status'] == 'rejected':
        correction = refine(records[-1])
        if correction:
            return correction
    step = next_segment(data, columns, records, closed, minimum, slots, errors=errors,
                        min_group=policy.min_group, threshold=policy.threshold,
                        strategy=GUIDED if strategy_for(db, study) == GUIDED else STRATEGY)
    if step and not step.pop('spare_pair', False):
        return step
    # После широкого поиска можно вернуться к одиночным опытам с падением точности.
    children = {r['proposal']['parent'] for r in records}
    eligible = [r for r in records if r['status'] == 'completed'
                and r['decision_id'] not in children
                and (r['result']['effect'] or 0) > 0]
    for record in sorted(eligible, key=lambda r: -r['result']['effect']):
        refinement = refine(record)
        if refinement:
            return refinement
    return step


def next_round(store, study, task, closed_features):
    """Следующий шаг определяют опубликованные решения, а не вывод рабочего контейнера."""
    from .isolation import verified_search
    from .model_budget import _policy, search_capacity
    from .search_features import search_materials, starting_feature
    from .search_results import snapshot

    inactive = {"status": "ошибка", "reason": "Поиск остановлен или истёк срок поиска."}
    root = store.versions / study
    with store.connection() as db:
        job = db.execute("""SELECT method FROM search_job WHERE research_id=? AND id=?
                            AND status='выполняется' AND deadline>?""", (study, task, time())).fetchone()
        if not job or store.row(db, study)["stage"] != "поиск":
            return inactive
        if strategy_for(db, study) == GUIDED and _invalid_streak(db, study, task):
            return {"status": "ошибка", "reason": "Модель дважды подряд вернула некорректный ответ."}
        left, reason = search_capacity(store, db, study)
        if reason:
            return {"status": "завершена", "reason": reason}
        method = job["method"]
        closed_features = _interrupted_features(db, study, method).union(closed_features)
        records = [r for r in snapshot(db, study) if r["proposal"]["method"] == method]
        last = records[-1] if records else None
        parent = _parent(db, study, last, left)
        if parent and last["proposal"]["feature"] in closed_features:
            parent = None
        verified_search(db, root, study)
        folder = root / "prepared/search"
        passport, catalog = search_materials(folder)
        policy = _policy(store, db, study)
        slots = min(policy.language.max_calls // 2, policy.search_experiments - 1, policy.max_experiments - 1)
        adaptive = strategy_for(db, study) in ADAPTIVE
        broad = (adaptive or slots >= 6) and any(m['id'] == method and m['kind'] == 'segment' for m in catalog['methods'])
        if broad:
            step = _segment_step(folder, passport, records, closed_features, policy, slots, db, study, left)
        elif parent:
            step = {'feature': last["proposal"]["feature"], 'parent': parent}
        else:
            tried = {r["proposal"]["feature"] for r in records if r["status"] in ("completed", "rejected")}
            tried.update(closed_features)
            passport["features"] = [name for name in passport["features"] if name not in tried]
            step = {'feature': starting_feature(folder, passport, catalog, method)}
    if not step or not step['feature']:
        return {"status": "завершена", "reason": "Подходящих непроверенных признаков на F1 больше нет."}
    feature, parent = step['feature'], step.get('parent')
    context = {"method": method, "query": "Ограничения признака и качество на F1", **step}
    # Пока читали Parquet, пользователь мог остановить исследование.
    progress = ("Разбор гипотезы по признаку " if parent else "Новая гипотеза по признаку ") + feature + "."
    with store.connection(write=True) as db:
        updated = db.execute("""UPDATE search_job SET reason=?,parent=? WHERE research_id=? AND id=?
                                AND status='выполняется' AND deadline>?""",
                             (progress, parent, study, task, time()))
        if not updated.rowcount:
            return inactive
    # С теми же исходными признаками можно предложить другое пересечение после публикации.
    return {"context": context, **({'progress':len(records)} if adaptive and broad else {})}


def stop(store, study, revision, key):
    scope = f"{study}/stop"
    with store.connection(write=True) as db:
        cached = store.previous(db, scope, key, str(revision))
        if cached:
            return cached
        store.check_state(store.row(db, study), revision, {"поиск", "базовый расчёт"})
        reason = "Исследование остановлено пользователем."
        db.execute("""UPDATE search_job SET status='остановлена',reason=?,
                      finished=CASE WHEN status='очередь' THEN created ELSE MIN(?,deadline) END
                      WHERE research_id=? AND status IN ('очередь','выполняется')""", (reason, time(), study))
        db.execute("""UPDATE experiment SET status='остановлен',reason=?,
                      finished=CASE WHEN status='очередь' THEN started ELSE ? END WHERE research_id=?
                      AND status IN ('очередь','выполняется')""", (reason, time(), study))
        db.execute("UPDATE research SET stage='остановлена',revision=revision+1 WHERE id=?", (study,))
        result = {**store.row(db, study), "operation_id": str(uuid4())}
        store.remember(db, scope, key, str(revision), result)
        return result


def interrupt(db, reason):
    db.execute("""UPDATE search_job SET status='ошибка',reason=?,finished=MIN(?,deadline)
                  WHERE status='выполняется'""", (reason, time()))


def expire(db):
    db.execute("""UPDATE search_job SET status='ошибка',reason='Истёк срок поиска.',finished=deadline
                  WHERE status='выполняется' AND deadline<=?""", (time(),))


def claim(store, *, exclude_study=None):
    with store.connection(write=True) as db:
        expire(db)
        row = db.execute("""SELECT * FROM search_job WHERE status='очередь'
                            AND research_id IS NOT ? ORDER BY rowid LIMIT 1""", (exclude_study,)).fetchone()
        if row:
            # В очереди хранится остаток бюджета на момент enqueue. Переносим весь
            # интервал на фактическое начало, не обнуляя время предыдущих попыток.
            start = time()
            deadline = start + (row['deadline'] - row['created'])
            db.execute("""UPDATE search_job SET status='выполняется',created=?,deadline=?
                          WHERE id=?""", (start,deadline,row["id"]))
            return {**dict(row), "kind":"search", "status":"выполняется", "created":start, "deadline":deadline}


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
        db.execute("""UPDATE search_job SET status=?,reason=?,finished=MIN(?,deadline)
                      WHERE research_id=? AND id=? AND status='выполняется'""", (status, reason, time(), study, task))
