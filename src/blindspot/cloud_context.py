"""Разрешённые источники запроса строятся контроллером из опубликованных материалов F1."""
import json
import os
from pathlib import Path
import sys

from .input_schema import Column, Method
from .knowledge import _json, _source_fragments, _history_fragments
from .search_features import search_materials, segment_options, starting_feature
from .search_agents import review_task


def allowed_sources(folder, study, history, method, feature, links=()):
    selected = {}
    docs = _source_fragments(folder)
    docs += _history_fragments(history, study, {d['method'] for d in docs},
                               {d['feature'] for d in docs})
    if links:
        allowed = {'method:' + method, *('passport:' + link['feature'] for link in links),
                   *(link['source'] for link in links)}
    for doc in docs:
        kind = doc['kind']
        if links:
            if doc['id'] not in allowed:
                continue
        elif kind != 'baseline' and (doc['method'] not in (method, None)
                                   or doc['feature'] not in (feature, None)):
            continue
        data = json.loads(doc['text'])
        if kind in ('baseline', 'experiment'):
            # Не копируем произвольные поля, параметры эксперимента, метки или строки.
            summary = {k: data[k] for k in ('rows', 'selected', 'reference', 'effect', 'accuracy', 'macro_f1')
                       if k in data}
            for m in data.get('measurements', []):
                if m['metric'] in ('accuracy', 'macro_f1'):
                    summary[m['metric']] = m['value']
            if any(v is not None and type(v) not in (int, float) for v in summary.values()):
                raise ValueError('Некорректное агрегированное измерение F1.')
            data = summary
        elif kind == 'passport':
            data = Column.model_validate(data).model_dump(exclude_none=True)
        else:
            data = Method.model_validate(data).model_dump()
        selected[doc['id']] = {'id': doc['id'], 'version': doc['version'], 'kind': kind,
                               'origin': doc['origin'], 'text': _json(data)}
    return selected


def prepare(store, study, task):
    import pyarrow.parquet as pq
    from .isolation import search_spec
    job = search_spec(store, study)
    folder = store.versions / study / 'prepared/search'
    passport, catalog = search_materials(folder)
    method, feature = task['method'], task.get('feature')
    parent_id = task.get('parent')
    parent = None
    if parent_id:
        with store.connection() as db:
            row = db.execute('SELECT record FROM search_receipt WHERE research_id=? AND id=?',
                             (study, parent_id)).fetchone()
        if row is None:
            raise ValueError('Исходное решение не опубликовано.')
        parent = json.loads(row[0])
        if (method != parent['proposal']['method']
                or feature not in (None, parent['proposal']['feature'])):
            raise ValueError('Уточнение относится к другой методике или признаку.')
        feature = parent['proposal']['feature']
    if feature is None:
        feature = starting_feature(folder, passport, catalog, method, job['history'])
    if feature is None:
        return None
    descriptor = next((c for c in passport['columns'] if c['role'] == 'feature' and c['name'] == feature), None)
    if descriptor is None or not any(m['id'] == method for m in catalog['methods']):
        raise ValueError('Неизвестный признак или методика.')
    if 'segment_ids' in task:
        from .segment_search import segment_task
        payload = segment_task(folder, {**job, 'focus': task.get('focus')}, method, feature,
                               task['segment_ids'], passport, catalog, parent)
        if not payload['choices']:
            return None
        review = review_task(parent, payload) if parent and parent['status'] == 'completed' else None
        sources = allowed_sources(folder, study, job['history'], method, feature, payload.get('links'))
        return {'method': method, 'feature': feature, 'payload': payload, 'review': review, 'sources': sources}
    column = pq.read_table(folder / 'f1.parquet', columns=[feature])[feature]
    operators, candidates = segment_options(column, descriptor)
    payload = {'parent': parent_id, 'critic_message': None, 'candidates': candidates, 'operators': operators}
    review = None
    if parent:
        if parent['status'] == 'completed':
            review = review_task(parent)
            payload['required_source'] = review['required_source']
            if 'rule' in review:
                rule = review['rule']
                payload.update(previous_rule=rule, candidates=[v for v in candidates if v != rule['value']],
                               operators=[rule['op']])
            else:
                payload['previous_proposal'] = parent['proposal']
        elif parent['status'] == 'rejected' and parent['critique']['decision'] == 'refine':
            # Публикация сверяет оба ответа с журналом доверенного диспетчера.
            payload.update(previous_proposal=parent['proposal'], feedback=parent['critique']['feedback'],
                           critic_message=parent['critic_call_id'])
        else:
            raise ValueError('Решение не допускает уточнения.')
    return {'method': method, 'feature': feature, 'payload': payload, 'review': review,
            'sources': allowed_sources(folder, study, job['history'], method, feature)}


if __name__ == '__main__':
    from .storage import StudyStore
    print(_json(prepare(StudyStore(Path(os.environ['BLINDSPOT_DATA'])), sys.argv[1], json.load(sys.stdin))))
