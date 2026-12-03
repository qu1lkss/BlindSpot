"""Подготовка одной гипотезы и замечания Критика в поисковом контуре."""
import fcntl
import json
from pathlib import Path
import time

from .input_schema import LanguagePolicy
from .isolation import check_search_input
from .knowledge import retrieve
from .language import Ledger, LocalModel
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
        parent = None
        if job.get('parent'):
            with ledger.connect() as db:
                row = db.execute('SELECT record FROM admission WHERE id=?', (job['parent'],)).fetchone()
            if row is None:
                raise ValueError('Предыдущая гипотеза не найдена.')
            parent = json.loads(row[0])
            if parent['status'] != 'completed' or not parent.get('critic_call_id'):
                raise ValueError('Для уточнения нужен сохранённый опыт с решением Критика.')
        context = retrieve(folder, work, job['id'], job['method'], job['feature'], job['query'], job['history'],
                           previous_experiment=parent['experiment_id'] if parent else None)
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        column = pq.read_table(folder / 'f1.parquet', columns=[job['feature']])[job['feature']]
        passport = json.loads((folder / 'passport.json').read_text())
        descriptor = next(c for c in passport['columns'] if c['name'] == job['feature'])
        candidates = descriptor.get('categories')
        if descriptor['type'] == 'boolean':
            candidates = [False, True]
        if candidates is None:
            candidates = pc.quantile(column, q=[.25, .5, .75]).to_pylist()
        model = LocalModel()
        catalog = json.loads((folder / 'methods.json').read_text(encoding='utf-8-sig'))
        candidates = list(dict.fromkeys(value for value in candidates if value is not None))
        payload = {'candidates': candidates,
                   'operators': ['le', 'ge', 'eq'] if descriptor['type'] in ('number', 'integer') and not descriptor.get('categories') else ['eq'],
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
