"""Подготовка одной гипотезы и замечания Критика в поисковом контуре."""
import fcntl
import json
from pathlib import Path
import time

from .input_schema import LanguagePolicy
from .isolation import check_search_input
from .knowledge import retrieve
from .language import Ledger, LocalModel, ask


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
        context = retrieve(folder, work, job['id'], job['method'], job['feature'], job['query'], job['history'])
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
        try:
            proposal = ask('researcher', context, {'candidates': candidates,
                           'operators': ['le', 'ge', 'eq'] if descriptor['type'] in ('number', 'integer') and not descriptor.get('categories') else ['eq'],
                           'parent': job.get('parent'), 'critic_message': job.get('critic_message')}, policy, ledger, model)
            critique = ask('critic', context, {'proposal': proposal, 'measurements': job['history']}, policy, ledger, model)
            return {'status': 'reviewed', 'context': context, 'proposal': proposal, 'critique': critique,
                    'calls_used': ledger.used(), 'deadline': ledger.deadline}
        except ValueError as exc:
            return {'status': 'error', 'reason': str(exc), 'context': context, 'calls_used': ledger.used()}
