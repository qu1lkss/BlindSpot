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
                settings = LanguagePolicy(model='test', model_key='test', sha256='0'*64, runtime='test', retries=0)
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
