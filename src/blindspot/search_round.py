"""Один шаг поиска: два агента, допуск и только затем опыт."""
from .admission import execute
from .language import ask


def run_round(context, payload, passport, catalog, policy, ledger, model, experimenter, *,
              baseline_used, max_experiments, seed):
    before = ledger.used()
    try:
        proposal = ask('researcher', context, payload, policy, ledger, model)
        critique = ask('critic', context, {'proposal': proposal, 'required_source': payload.get('required_source')},
                       policy, ledger, model)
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
