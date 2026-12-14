"""Подготовка одной гипотезы и замечания Критика в поисковом контуре."""
import fcntl
import json
from pathlib import Path
import time

from .input_schema import LanguagePolicy
from .isolation import check_search_input
from .knowledge import retrieve
from .language import Ledger, DispatcherModel, ask
from .search_features import search_materials, segment_options, starting_feature
from .search_round import run_round
from .segment_reviews import ADAPTIVE, GUIDED
from .experiment_compute import compute_experiment


def review_task(parent, menu=None):
    if parent['status'] != 'completed':
        raise ValueError('Для оценки Критика нужен завершённый опыт F1.')
    result = parent['result']
    accuracy = next((m['value'] for m in result['measurements'] if m['metric'] == 'accuracy'), None)
    reference_accuracy = None if accuracy is None or result['effect'] is None else accuracy + result['effect']
    spec = parent['parameters']
    conditions = {'rule': spec['rule']} if spec['kind'] == 'segment' else {
        'kind': spec['kind'], 'parameters': spec['parameters']}
    if menu and menu.get('strategy') in ADAPTIVE:
        conditions.update(strategy=menu['strategy'], selected=result['selected'], reference=result['reference'],
                          effect=result['effect'], threshold=menu['threshold'], min_group=menu['min_group'],
                          alternatives=[{k:c[k] for k in ('rule','selected','reference','outside_previous','nearest')
                                         if k in c} for c in menu['choices']])
    return {'parent': parent['decision_id'], 'required_source': 'experiment:' + parent['experiment_id'],
            **conditions, 'selected_accuracy': accuracy, 'reference_accuracy': result.get('reference_accuracy', reference_accuracy)}


def continuation(parent, context, policy, ledger, model, menu=None):
    base = {'parent': parent['decision_id']}
    if parent['status'] == 'rejected' and parent['critique']['decision'] == 'refine':
        return {**base, 'critic_message': parent['critic_call_id'],
                'previous_proposal': parent['proposal'], 'feedback': parent['critique']['feedback']}
    payload = review_task(parent, menu)
    # Повтор команды использует уже записанное решение по этому опыту.
    review = next((event for event in ledger.events() if event['role'] == 'result_critic'
                   and event['status'] == 'ok' and event['prompt']['task'].get('parent') == base['parent']), None)
    if review is None:
        ask('result_critic', context, payload, policy, ledger, model)
        review = ledger.events()[-1]
    feedback = review['response']['feedback']
    if review['response']['decision'] == 'stop':
        return {'status': 'stopped', 'reason': feedback, 'critic_message': review['id'],
                'parent': base['parent'], 'calls_used': ledger.used()}
    previous = {'previous_rule': payload['rule']} if 'rule' in payload else {'previous_proposal': parent['proposal']}
    if payload.get('strategy') == GUIDED:
        if review['prompt']['task'] != payload:
            raise ValueError('Изменились варианты уточнения после оценки Критика.')
        previous['refine_choice'] = review['response']['refine_choice']
    return {**base, **previous, 'critic_message': review['id'], 'feedback': feedback,
            'required_source': payload['required_source']}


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
        scheduled = job.get('task_id') is not None and job['task_id'] == job.get('active_search_task')
        ledger = Ledger(work, job['id'], policy,
                        min(job['overall_deadline'], job['search_deadline'], time.time() + job['seconds']),
                        scheduled=scheduled)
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
            original = parent['proposal']
            if original['method'] != job['method'] or (feature is not None and original['feature'] != feature):
                raise ValueError('Признак или методика отличаются от исходной гипотезы.')
            feature = original['feature']
        elif feature is None:
            feature = starting_feature(folder, passport, catalog, job['method'], job['history'])
            if feature is None:
                return {'status': 'stopped', 'reason': 'На F1 не осталось подходящих непроверенных признаков для этой методики.',
                        'parent': None, 'critic_message': None, 'calls_used': ledger.used()}
        if 'segment_ids' in job:
            from .segment_search import segment_task
            payload = segment_task(folder, job, job['method'], feature, job['segment_ids'], passport, catalog, parent)
            if not payload['choices']:
                return dict(status='stopped', reason='Нет новой группы на F1.', parent=job.get('parent'),
                            critic_message=None, calls_used=ledger.used())
        else:
            import pyarrow.parquet as pq
            column = pq.read_table(folder / 'f1.parquet', columns=[feature])[feature]
            descriptor = next(c for c in passport['columns'] if c['name'] == feature)
            operators, candidates = segment_options(column, descriptor)
            payload = {'candidates': candidates, 'operators': operators, 'parent': job.get('parent'),
                       'critic_message': parent['critic_call_id'] if parent else None}
        context = retrieve(folder, work, job['id'], job['method'], feature, job['query'], job['history'],
                           previous_experiment=parent['experiment_id'] if parent else None,
                           links=payload.get('links', ()))
        model = DispatcherModel()
        if parent and ('choices' not in payload or parent['status'] == 'completed'):
            try:
                followup = continuation(parent, context, policy, ledger, model, payload)
            except ValueError as exc:
                return {'status': 'error', 'reason': str(exc), 'calls_used': ledger.used()}
            if followup.get('status') == 'stopped':
                return followup
            payload.update(followup)
            if 'previous_rule' in followup and 'candidates' in payload:
                rule = followup['previous_rule']
                payload['operators'] = [rule['op']]
                payload['candidates'] = [value for value in candidates if value != rule['value']]
        if 'candidates' in payload and not payload['candidates'] and any(
                method['id'] == job['method'] and method['kind'] == 'segment' for method in catalog['methods']):
            return {'status': 'stopped', 'reason': 'Нет другого порога или категории.',
                    'critic_message': payload['critic_message'], 'parent': payload['parent'], 'calls_used': ledger.used()}
        return run_round(context, payload, passport, catalog, policy, ledger, model,
                         lambda spec: compute_experiment(folder, work, spec),
                         baseline_used=job['experiments_used'], seed=job['policy']['seed'],
                         max_experiments=min(job['policy']['search_experiments'], job['policy']['max_experiments']))
