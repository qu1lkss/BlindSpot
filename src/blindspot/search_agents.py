"""Подготовка одной гипотезы и замечания Критика в поисковом контуре."""
import fcntl
import json
from pathlib import Path
import time

from .input_schema import LanguagePolicy
from .isolation import check_search_input
from .knowledge import retrieve
from .language import Ledger, LocalModel
from .search_features import search_materials, segment_options, starting_feature
from .search_round import run_round
from .experiment_compute import compute_experiment


def run_agents(job):
    work, folder = Path('/index'), Path('/input')
    if job['policy'].get('language') is None:
        raise ValueError('В регламенте не включена языковая модель.')
    if not job['overall_deadline'] or not job['history']:
        raise ValueError('Сначала сохраните базовый опыт F1.')
    policy = LanguagePolicy.model_validate(job['policy']['language'])
    # Один оркестратор A22 на версию: индекс и журнал не расходятся.
    with (work / 'search.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = Ledger(work, job['id'], policy,
                        min(job['overall_deadline'], time.time() + job['seconds']))
        check_search_input(job)
        if time.time() >= ledger.deadline:
            raise ValueError('Исчерпан срок поиска.')
        passport, catalog = search_materials(folder)
        feature = job.get('feature')
        parent = None
        if job.get('parent'):
            with ledger.connect() as db:
                row = db.execute('SELECT record FROM admission WHERE id=?', (job['parent'],)).fetchone()
            if row is None:
                raise ValueError('Предыдущая гипотеза не найдена.')
            parent = json.loads(row[0])
            if parent['status'] != 'completed' or not parent.get('critic_call_id'):
                raise ValueError('Для уточнения нужен сохранённый опыт с решением Критика.')
            original = parent['proposal']
            if original['method'] != job['method'] or (feature is not None and original['feature'] != feature):
                raise ValueError('Признак или методика отличаются от исходной гипотезы.')
            feature = original['feature']
        elif feature is None:
            feature = starting_feature(folder, passport, catalog, job['method'])
            if feature is None:
                return {'status': 'stopped', 'reason': 'На F1 нет подходящего признака для этой методики.',
                        'parent': None, 'critic_message': None, 'calls_used': ledger.used()}
        context = retrieve(folder, work, job['id'], job['method'], feature, job['query'], job['history'],
                           previous_experiment=parent['experiment_id'] if parent else None)
        import pyarrow.parquet as pq
        column = pq.read_table(folder / 'f1.parquet', columns=[feature])[feature]
        descriptor = next(c for c in passport['columns'] if c['name'] == feature)
        operators, candidates = segment_options(column, descriptor)
        model = LocalModel()
        payload = {'candidates': candidates, 'operators': operators,
                   'parent': job.get('parent'), 'critic_message': parent['critic_call_id'] if parent else None}
        if parent:
            rule = parent['parameters']['rule']
            if parent['parameters']['kind'] != 'segment':
                raise ValueError('Этот цикл уточняет условия сегмента.')
            payload.update(previous_rule=rule, feedback=parent['critique']['feedback'],
                           required_source='experiment:' + parent['experiment_id'])
            payload['operators'] = [rule['op']]
            payload['candidates'] = [value for value in candidates if value != rule['value']]
        if not payload['candidates'] and any(
                method['id'] == job['method'] and method['kind'] == 'segment' for method in catalog['methods']):
            return {'status': 'stopped', 'reason': 'Нет другого порога или категории.', 'calls_used': ledger.used()}
        return run_round(context, payload, passport, catalog, policy, ledger, model,
                         lambda spec: compute_experiment(folder, work, spec),
                         baseline_used=job['experiments_used'], seed=job['policy']['seed'],
                         max_experiments=min(job['policy']['search_experiments'], job['policy']['max_experiments']))
