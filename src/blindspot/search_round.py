"""Один шаг поиска: два агента, допуск и только затем опыт."""
from .admission import execute
from .language import ask
from .segment_reviews import ADAPTIVE, GUIDED


def critic_task(proposal, payload):
    task = {'proposal': proposal, 'required_source': payload.get('required_source')}
    if 'choices' in payload:
        chosen = next(c for c in payload['choices'] if c['rule'] == proposal['rule'])
        task['support'] = {k: chosen[k] for k in ('selected', 'reference')}
        if 'outside_previous' in chosen:
            task['outside_previous'] = chosen['outside_previous']
        task['minimum_per_group'] = payload['minimum_per_group']
        task['choice'] = chosen['choice']
        task['f1_thresholds'] = {}
        rule = chosen['rule']
        for term in rule.get('args', [rule]):
            name, value = term['feature'], term['value']
            quartiles = payload['f1_quartiles'][name]
            if quartiles is None:
                evidence = {'observed_category': value}
            else:
                matches = [key for key, boundary in quartiles.items() if boundary == value]
                if not matches:
                    raise ValueError('Порог отсутствует среди рассчитанных квартилей F1.')
                evidence = {'quartiles': quartiles, 'matches': matches}
            task['f1_thresholds'][name] = evidence
        if 'error_direction' in payload:
            task['error_direction'] = payload['error_direction']
        task['strategy'] = payload['strategy']
        if task['strategy'] in ADAPTIVE:
            nearest = chosen.get('nearest')
            risks = []
            if nearest:
                task['nearest'] = nearest
                if nearest['changed_rows'] < payload['min_group'] or nearest['similarity'] >= .8:
                    risks.append('near_duplicate')
                elif nearest['added'] == 0 and nearest['effect'] is not None and nearest['effect'] <= 0:
                    risks.append('weak_parent')
            alternatives = [c for c in payload['choices'] if c is not chosen]
            # При уточнении можно поменять только границу той же стороны или категорию.
            task['alternatives'] = sum(c['rule']['op'] == rule['op'] for c in alternatives)
            task['min_group'] = payload['min_group']
            if alternatives:
                task['best_alternative_coverage'] = max(c.get('outside_previous',0) for c in alternatives)
                # Для пересечения вложенность ожидаема. Проверки почти полного
                # повтора и слабой родительской группы остаются.
                localizing = task['strategy'] == GUIDED and rule['op'] == 'and'
                if (not localizing and chosen.get('outside_previous') == 0
                        and task['best_alternative_coverage'] >= payload['minimum_per_group']):
                    risks.append('coverage_tradeoff')
            task['risks'] = risks
    elif proposal['kind'] == 'segment':
        # Критик сверяет предложение с теми же квартилями и категориями F1.
        task['allowed_f1_values'] = payload['candidates']
    return task


def run_round(context, payload, passport, catalog, policy, ledger, model, experimenter, *,
              baseline_used, max_experiments, seed):
    before = len(ledger.events())
    try:
        proposal = ask('researcher', context, payload, policy, ledger, model)
        critique = ask('critic', context, critic_task(proposal, payload), policy, ledger, model)
    except ValueError as exc:
        return {'status': 'error', 'reason': str(exc), 'context': context, 'calls_used': ledger.used()}
    events = ledger.events()[before:]
    result = execute(ledger.path.parent, proposal, critique, context, passport, catalog,
                     deadline=ledger.deadline, baseline_used=baseline_used, max_experiments=max_experiments,
                     seed=seed, experimenter=experimenter, call_ids=[event['id'] for event in events],
                     critic_call_id=next(event['id'] for event in reversed(events)
                                         if event['role']=='critic' and event['status']=='ok'))
    result['calls_used'] = ledger.used()
    return result
