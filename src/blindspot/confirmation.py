"""Зафиксированный план и одно независимое подтверждение на F2."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import time

from .candidates import ranked
from .knowledge import _json
from .search_results import snapshot
from .storage import StudyError
from .versions import input_records, verified


def install(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS confirmation (
            research_id TEXT PRIMARY KEY REFERENCES research(id),
            plan TEXT NOT NULL, sha256 TEXT NOT NULL, opened REAL, results TEXT
        );
        CREATE TABLE IF NOT EXISTS disclosed_row (
            origin TEXT, row_id TEXT, research_id TEXT REFERENCES research(id),
            PRIMARY KEY(origin,row_id)
        );
    """)


def load_policy(root):
    return json.loads((root / 'inputs/policy.json').read_text(encoding='utf-8-sig'))


def origin_key(data):
    return _json({key: data[key] for key in ('author', 'source')})


def verify_fresh_rows(db, source, ids):
    exposed = {row[0] for row in db.execute('SELECT row_id FROM disclosed_row WHERE origin=?',
                                           (origin_key(source),))}
    if any(_json(row_id) in exposed for row_id in ids):
        raise StudyError(409, 'disclosed_data', 'Часть строк этого источника уже раскрывалась в F2.')


def view(db, study):
    row = db.execute('SELECT plan,sha256,opened,results FROM confirmation WHERE research_id=?',
                     (study,)).fetchone()
    if row is None:
        return None
    return {'plan': json.loads(row['plan']), 'sha256': row['sha256'], 'opened': row['opened'],
            'results': json.loads(row['results']) if row['results'] else None}


@contextmanager
def search_idle(root):
    with (root / 'search-work/search.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StudyError(409, 'active_search', 'Дождитесь завершения поискового опыта.') from None
        yield


def freeze(store, study, revision, key):
    scope = f'{study}/freeze'
    root = store.versions / study
    with store.connection() as db:
        cached = store.previous(db, scope, key, str(revision))
        if cached is not None:
            return cached
        store.check_state(store.row(db, study), revision, {'поиск'})
    with search_idle(root), store.connection(write=True) as db:
        cached = store.previous(db, scope, key, str(revision))
        if cached is not None:
            return cached
        store.check_state(store.row(db, study), revision, {'поиск'})
        from .search_queue import require_idle
        require_idle(db, study)
        verified(root, input_records(db, study))
        policy = load_policy(root)
        selected = ranked(snapshot(db, study), policy['max_candidates'])
        plan = {'candidates': [{'id': record['experiment_id'], 'spec': record['parameters']}
                               for record in selected],
                'm': len(selected), 'method': 'hoeffding-bonferroni', 'metric': 'accuracy',
                'threshold': policy['threshold'], 'alpha': policy['alpha'], 'min_group': policy['min_group']}
        raw = _json(plan)
        db.execute('INSERT INTO confirmation VALUES (?,?,?,NULL,NULL)',
                   (study, raw, hashlib.sha256(raw.encode()).hexdigest()))
        db.execute("UPDATE research SET stage='план зафиксирован',revision=revision+1 WHERE id=?", (study,))
        result = view(db, study)
        store.remember(db, scope, key, str(revision), result)
        return result


def decision(plan, kind, measurements, dependence):
    n, k, effect = (measurements[key] for key in ('selected', 'reference', 'effect'))
    if dependence != 'independent':
        return {'status': 'недостаточно данных', 'reason': 'Не выполнена предпосылка независимости.', 'lower': None}
    if effect is None or min(n, k) < plan['min_group']:
        return {'status': 'недостаточно данных', 'reason': 'Недостаточный размер сравниваемой группы.', 'lower': None}
    log_term = math.log(plan['m'] / plan['alpha'])
    margin = math.sqrt((1 / n + 1 / k) * log_term / 2 if kind == 'segment' else 2 * log_term / n)
    lower = effect - margin
    passed = lower > plan['threshold']
    return {'status': 'подтверждено' if passed else 'не подтверждено', 'lower': lower,
            'reason': 'Нижняя граница строго выше порога.' if passed else 'Нижняя граница не превышает порог.'}


def stopped(candidate, status, reason):
    return {'candidate_id': candidate['id'], 'status': status, 'reason': reason, 'lower': None}


def save_results(db, study, results):
    db.execute('UPDATE confirmation SET results=? WHERE research_id=?', (_json(results), study))
    db.execute("UPDATE research SET stage='итоги',revision=revision+1 WHERE id=?", (study,))


def interrupt(db):
    for row in db.execute("SELECT id FROM research WHERE stage='подтверждение'").fetchall():
        study = row['id']
        report = view(db, study)
        partial = report['results'] or []
        remaining = report['plan']['candidates'][len(partial):]
        save_results(db, study, partial + [stopped(candidate, 'техническая ошибка',
                                                   'Подтверждение прервано перезапуском.') for candidate in remaining])


def confirm(store, study, revision, key):
    from uuid import uuid4

    from .experiment_compute import compute_experiment

    scope = f'{study}/confirm'
    request = str(revision)
    root = store.versions / study
    f2 = root / 'prepared/confirmation/f2.parquet'
    results = []
    with store.connection(write=True) as db:
        cached = store.previous(db, scope, key, request)
        if cached is not None:
            return view(db, study)
        store.check_state(store.row(db, study), revision, {'план зафиксирован'})
        report = view(db, study)
        plan = report['plan']
        if hashlib.sha256(_json(plan).encode()).hexdigest() != report['sha256']:
            raise StudyError(409, 'changed_plan', 'Контрольная сумма плана изменилась.')
        if not plan['m']:
            save_results(db, study, [])
            store.remember(db, scope, key, request, view(db, study))
            return view(db, study)
        verified(root, input_records(db, study))
        verified(root, db.execute("SELECT path,sha256 FROM artifact WHERE research_id=? AND ready=1 AND "
                                  "(access='search' OR path IN ('prepared/confirmation/f2.parquet','prepared/split.json'))",
                                  (study,)).fetchall())
        policy = load_policy(root)
        folder = root / 'prepared/search'
        passport = json.loads((root / 'inputs/passport.json').read_text(encoding='utf-8-sig'))
        started = time.time()
        totals = db.execute('SELECT COUNT(*),MIN(started) FROM experiment WHERE research_id=?', (study,)).fetchone()
        quota = min(policy['confirmation_experiments'], policy['max_experiments'] - totals[0])
        deadline = min(started + policy['seconds']['confirmation'], totals[1] + policy['seconds']['total'])
        if quota <= 0 or started >= deadline:
            results = [stopped(candidate, 'не проверено по бюджету', 'Исчерпан бюджет подтверждения.')
                       for candidate in plan['candidates']]
            save_results(db, study, results)
            store.remember(db, scope, key, request, view(db, study))
            return view(db, study)
        split = json.loads((root / 'prepared/split.json').read_text())
        origin = origin_key(passport['provenance']['data'])
        for row_id in split['f2_ids']:
            cursor = db.execute('INSERT OR IGNORE INTO disclosed_row VALUES (?,?,?)',
                                (origin, _json(row_id), study))
            if not cursor.rowcount:
                raise StudyError(409, 'disclosed_data', 'Часть строк F2 уже раскрывалась для этого источника.')
        db.execute('UPDATE confirmation SET opened=? WHERE research_id=?', (started, study))
        db.execute("UPDATE research SET stage='подтверждение',revision=revision+1 WHERE id=?", (study,))
        store.remember(db, scope, key, request, report)
    output = root / 'confirmation'
    output.mkdir(exist_ok=True)
    for index, candidate in enumerate(plan['candidates']):
        if index >= quota or time.time() >= deadline:
            result = stopped(candidate, 'не проверено по бюджету', 'Исчерпан бюджет подтверждения.')
        else:
            spec = {**candidate['spec'], 'experiment_id': str(uuid4()), 'deadline': deadline}
            try:
                measurements = compute_experiment(folder, output, spec, data_path=f2)
            except Exception as exc:
                result = stopped(candidate, 'техническая ошибка', f'{type(exc).__name__}: {exc}')
            else:
                result = {'candidate_id': candidate['id'], 'spec': spec, 'measurements': measurements,
                          **decision(plan, spec['kind'], measurements, passport['dependence'])}
        results.append(result)
        with store.connection(write=True) as db:
            db.execute('UPDATE confirmation SET results=? WHERE research_id=?', (_json(results), study))
    with store.connection(write=True) as db:
        save_results(db, study, results)
        return view(db, study)
