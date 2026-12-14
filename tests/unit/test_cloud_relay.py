"""Граница IPC диспетчера и разрешённые источники модели."""
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from cloud_dispatcher import CloudRound


class CloudRelayTest(unittest.TestCase):
    def test_worker_cannot_request_another_paid_round_with_a_fake_skip(self):
        relay = CloudRound(None, None, None, str(uuid4()))
        with self.assertRaises(ValueError):
            relay.outcome({'status': 'invalid_reply'})
        forged = {'status': 'error', 'reason': 'Ответ ссылается на неизвестный источник.'}
        self.assertEqual(relay.outcome(forged), forged)

    def test_rejects_unrecognized_fields_sources_and_phases_before_reservation(self):
        plan = {'feature': 'x', 'method': 'm', 'payload': {'critic_message': None}, 'review': None,
                'sources': {i: {'id': i, 'text': '{}', 'version': '1', 'kind': k, 'origin': 'test'}
                            for i, k in [('passport:x','passport'), ('method:m','method'), ('experiment:e','baseline')]}}
        event = {'type': 'model_request', 'id': str(uuid4()), 'role': 'researcher', 'deadline': time.time()+5,
                 'sources': list(plan['sources']), 'critic_message': None}
        for override in ({'prompt': {}}, {'schema': {}}, {'max_output_tokens': 8192}, {'sources': ['method:m']},
                         {'sources': [*event['sources'], 'other']}, {'role': 'critic'}, {'deadline': float('nan')}):
            with self.subTest(override=override):
                api, budget = Mock(), Mock()
                relay = CloudRound(plan, api, budget, str(uuid4()))
                with self.assertRaises(ValueError):
                    relay.generate({**event, **override}, time.time()+5)
                budget.assert_not_called()
                api.generate.assert_not_called()

    def test_an_impact_experiment_can_be_reviewed_from_aggregates(self):
        from blindspot.search_agents import review_task
        parent = {'status': 'completed', 'decision_id': 'decision', 'experiment_id': 'experiment',
                  'parameters': {'kind': 'noise', 'parameters': {'amplitude': .01}},
                  'result': {'measurements': [{'metric': 'accuracy', 'value': .5}], 'effect': .25}}
        task = review_task(parent)
        self.assertEqual(task['parameters'], {'amplitude': .01})
        self.assertEqual((task['selected_accuracy'], task['reference_accuracy']), (.5, .75))
        self.assertEqual(task['required_source'], 'experiment:experiment')
