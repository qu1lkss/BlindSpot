"""Разовое восстановление плана после пропуска всей F2 по старому таймеру."""
import hashlib
import json
from time import time

from blindspot import confirmation
from blindspot.knowledge import _json
from blindspot.search_queue import require_idle
from blindspot.storage import StudyError
from blindspot.versions import input_records, verified


def restore(store, study, revision, expected_sha):
    root = store.versions / study
    with store.connection(write=True) as db:
        store.check_state(store.row(db, study), revision, {'итоги'})
        require_idle(db, study)
        report = confirmation.view(db, study)
        if not report or report['opened'] is not None or (root / 'confirmation').exists() or db.execute(
                'SELECT 1 FROM disclosed_row WHERE research_id=?', (study,)).fetchone():
            raise StudyError(409, 'unsafe_recovery', 'Нельзя исключить открытие F2.')
        plan = report['plan']
        frozen = db.execute('SELECT response FROM command WHERE scope=?', (f'{study}/freeze',)).fetchone()
        if (report['sha256'] != expected_sha or hashlib.sha256(_json(plan).encode()).hexdigest() != expected_sha
                or not frozen or json.loads(frozen[0]) != {**report, 'results': None}):
            raise StudyError(409, 'changed_plan', 'Нет совпадения с исходным планом.')
        skipped = [confirmation.stopped(c, 'не проверено по бюджету', 'Исчерпан бюджет подтверждения.')
                   for c in plan['candidates']]
        if not skipped or len(skipped) != plan['m'] or report['results'] != skipped:
            raise StudyError(409, 'unsafe_recovery', 'В плане есть другие результаты.')
        verified(root, input_records(db, study))
        files = db.execute("""SELECT path,sha256 FROM artifact WHERE research_id=? AND ready=1
                              AND kind='prepared'""", (study,)).fetchall()
        if not {'prepared/confirmation/f2.parquet', 'prepared/split.json'} <= {r['path'] for r in files}:
            raise StudyError(409, 'missing_split', 'Нет сохранённого разбиения.')
        verified(root, files)
        policy = confirmation.load_policy(root)
        quota, available = confirmation.capacity(db, study, policy, time())
        if quota < plan['m'] or available <= 0:
            raise StudyError(409, 'budget', 'Бюджета на проверку плана недостаточно.')
        source = json.loads((root / 'inputs/passport.json').read_text(encoding='utf-8-sig'))['provenance']['data']
        split = json.loads((root / 'prepared/split.json').read_text())
        repeat = db.execute('SELECT original_id,source_id FROM study_repeat WHERE research_id=?', (study,)).fetchone()
        if repeat and (plan.get('mode') != 'exploratory' or plan.get('repeat_of') != repeat['source_id']):
            raise StudyError(409, 'changed_plan', 'План не соответствует повторному исследованию.')
        confirmation.verify_fresh_rows(db, source, split['f2_ids'], repeat_root=repeat['original_id'] if repeat else None)
        store.remember(db, f'{study}/restore-unopened', expected_sha, str(revision), report)
        db.execute('UPDATE confirmation SET results=NULL WHERE research_id=? AND opened IS NULL', (study,))
        db.execute("UPDATE research SET stage='план зафиксирован',revision=revision+1 WHERE id=?", (study,))
