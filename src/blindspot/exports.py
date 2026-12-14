"""Журнал решений O2 и архив сохранённого опыта O3."""
from contextlib import closing
import hashlib
import io
import json
from pathlib import Path
import shutil
import sqlite3
import time
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from .conclusion import conclusion_html
from .knowledge import _json
from .model_budget import events as billed_calls, local_actions
from .storage import StudyError, digest
from .versions import verified


def read_records(path, table):
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        if not db.execute('SELECT 1 FROM sqlite_master WHERE name=?', (table,)).fetchone():
            return []
        # Имена передаются только из кода экспорта.
        return [json.loads(row[0]) for row in db.execute(f'SELECT record FROM {table} ORDER BY rowid')]


def journal(store, study):
    detail = store.detail(study)
    work = store.versions / study / 'search-work'
    worker_calls = read_records(work / 'search.sqlite3', 'call')
    with store.connection() as db:
        paid_calls = billed_calls(db, study)
        local = local_actions(db, study)
    # Preserve archived local-study evidence. Cloud prompts, answers and charges belong
    # to the controller. An interrupted relay can leave a paid call with no worker record.
    by_id = {call['id']: call for call in paid_calls}
    calls = []
    for event in worker_calls:
        if event.get('local'):
            continue
        trusted = by_id.pop(event['id'], None)
        if trusted is None:
            calls.append(event)
        else:
            calls.append({**trusted, 'attempt': event.get('attempt'),
                          'worker_status': event.get('status')})
    calls.extend(by_id.values())
    return {'study': study, 'revision': detail['revision'],
            **({'local_actions': local} if local else {}),
            **({'repeat_of': detail['repeat_of'], 'mode': 'exploratory'} if detail.get('repeat_of') else {}),
            'retrievals': read_records(work / 'knowledge.sqlite3', 'retrieval_log'),
            'model_calls': calls, 'model_budget': {
                'calls_used': len(paid_calls),
                'accounted_microrub': sum(call['accounted_microrub'] for call in paid_calls)},
            'admission': read_records(work / 'search.sqlite3', 'admission'),
            'published': detail['search'], 'baseline': detail['baseline'],
            'confirmation': detail['confirmation']}


def package(store, study):
    detail = store.detail(study)
    if detail['stage'] != 'итоги':
        raise StudyError(409, 'conclusion_pending', 'Пакет доступен после подтверждения.')
    html = conclusion_html(detail)
    root = store.versions / study
    with store.connection() as db:
        rows = db.execute("SELECT id,path,sha256,kind,access FROM artifact WHERE research_id=? AND ready=1",
                          (study,)).fetchall()
        verified(root, rows)
    included = [row for row in rows if row['access'] == 'search' or row['kind'] == 'search_predictions']
    # F2 inspects are retained separately; a search replay only needs F1.
    book = journal(store, study)
    evidence = [record for record in book['published'] if record['status'] == 'completed']
    output = io.BytesIO()
    with ZipFile(output, 'w', compression=ZIP_DEFLATED) as archive:
        hashes = {}
        for row in included:
            path = row['path']
            archive.write(root / path, path)
            hashes[path] = row['sha256']
        for name, value in [('o1.html', html), ('o2.json', _json(book)), ('experiments.json', _json(evidence))]:
            data = value.encode()
            archive.writestr(name, data)
            hashes[name] = hashlib.sha256(data).hexdigest()
        archive.writestr('manifest.json', _json({'format': 1, 'study': study, 'files': hashes}))
    return output.getvalue()


def replay(archive_path, work, experiment_id):
    from .experiment_compute import compute_experiment

    with ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        if manifest['format'] != 1:
            raise ValueError('Неизвестная версия архива.')
        entries = manifest['files']
        if len(archive.namelist()) != len(entries) + 1 or set(archive.namelist()) != {*entries, 'manifest.json'}:
            raise ValueError('Неверный состав архива.')
        if sum(info.file_size for info in archive.infolist()) > 2 * 1024**3:
            raise ValueError('Архив превышает предел 2 ГиБ.')
        for name, expected in entries.items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                    raise ValueError(f'Контрольная сумма расходится: {name}')
        records = json.loads(archive.read('experiments.json'))
        saved = next((record for record in records if record['experiment_id'] == experiment_id), None)
        if saved is None:
            raise ValueError('Опыт отсутствует в архиве.')
        folder = work / 'inputs'
        folder.mkdir()
        for name in ('model.onnx', 'passport.json', 'f1.parquet'):
            with archive.open('prepared/search/' + name) as source, (folder / name).open('wb') as target:
                shutil.copyfileobj(source, target)
    replay_id = str(uuid4())
    spec = {**saved['parameters'], 'experiment_id': replay_id, 'deadline': time.time() + 300}
    result = compute_experiment(folder, work, spec)
    original = saved['result']
    delta = abs(result['effect'] - original['effect']) if result['effect'] is not None and original['effect'] is not None else None
    same_effect = (result['effect'] is None and original['effect'] is None) or (delta is not None and delta <= 1e-6)
    if not same_effect or result['rows'] != original['rows'] or digest(work / result['file']) != original['sha256']:
        raise ValueError('Результат повтора отличается от сохранённого опыта.')
    report = {'original_id': experiment_id, 'replay_id': replay_id, 'study': manifest['study'],
              'effect_difference': delta, 'model_calls': 0, 'result': result}
    (work / 'replay.json').write_text(_json(report))
    return report


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('experiment')
    args = parser.parse_args()
    args.output.mkdir()
    print(_json(replay(args.archive, args.output, args.experiment)))
