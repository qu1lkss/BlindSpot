import json
from pathlib import Path
import tempfile
import time
import unittest


class SearchRoundTest(unittest.TestCase):
    def test_invalid_model_outputs_never_reach_experimenter(self):
        from blindspot.search_round import run_round
        from blindspot.language import Ledger
        from blindspot.input_schema import LanguagePolicy
        for answer in ('{}', '{broken', TimeoutError('deadline'), json.dumps({
            'method':'segment','kind':'segment','feature':'x','rule':{},'parameters':{},
            'sources':['unknown'],'reason':'test','label_condition':'','parent':None,'critic_message':None})):
            with self.subTest(answer=answer), tempfile.TemporaryDirectory() as tmp:
                settings = LanguagePolicy(model_uri='gpt://fixture/yandexgpt-5.1', model_version='fixture-1',
                                        input_rub_per_1k=1.0, output_rub_per_1k=1.0, retries=0)
                ledger = Ledger(Path(tmp), 's', settings, time.time()+10)
                def model(*args):
                    if isinstance(answer, Exception):
                        raise answer
                    return answer
                result = run_round({'fragments': [], 'query_id': 'q'}, {}, {}, {}, settings, ledger, model,
                                   lambda spec: self.fail('Недопустимый опыт вызван'),
                                   baseline_used=1, max_experiments=3, seed=42)
                self.assertEqual(result['status'], 'error')
                self.assertEqual(ledger.used(), 1)

    def test_published_measurements_drive_review_and_repeat_reuses_it(self):
        from blindspot.input_schema import LanguagePolicy
        from blindspot.language import Ledger
        from blindspot.search_agents import continuation
        for effect, decision in [(0.2, 'refine'), (0.0, 'stop')]:
            with self.subTest(effect=effect), tempfile.TemporaryDirectory() as tmp:
                policy = LanguagePolicy(model_uri='gpt://fixture/yandexgpt-5.1', model_version='fixture-1',
                                        input_rub_per_1k=1.0, output_rub_per_1k=1.0, retries=0)
                ledger = Ledger(tmp, 'version', policy, time.time()+30)
                metrics = {'rows': 100, 'selected': 25, 'reference': 75, 'effect': effect}
                parent = {'decision_id': 'd', 'experiment_id': 'e', 'status': 'completed',
                          'parameters': {'kind': 'segment', 'rule': {'feature': 'x', 'op': 'le', 'value': 2}},
                          'result': {**metrics, 'measurements': [{'metric': 'accuracy', 'value': .7}]}}
                context = {'fragments': [{'id': 'experiment:e', 'text': json.dumps(metrics)}]}
                def model(prompt, schema, deadline):
                    observed = json.loads(prompt['context']['fragments'][0]['text'])
                    self.assertEqual(observed, metrics)
                    self.assertAlmostEqual(prompt['task']['reference_accuracy'], .7 + effect)
                    verdict = 'refine' if observed['effect'] > .05 else 'stop'
                    return json.dumps({'decision': verdict, 'feedback': 'Оценка измерения F1'})
                result = continuation(parent, context, policy, ledger, model)
                self.assertEqual(result.get('status') == 'stopped', decision == 'stop')
                self.assertEqual(result['critic_message'], ledger.events()[0]['id'])
                self.assertEqual(result, continuation(parent, context, policy, ledger, model))
                self.assertEqual(ledger.used(), 1)
