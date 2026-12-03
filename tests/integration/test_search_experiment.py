import json
from pathlib import Path
import shutil
import tempfile
import time
import unittest

import pyarrow.csv as csv
import pyarrow.parquet as pq

from blindspot.experiment_compute import compute_experiment


class SearchExperimentTest(unittest.TestCase):
    def test_saved_predictions_agree_with_segment_effect(self):
        examples = Path(__file__).resolve().parents[2] / 'examples/binary'
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ('model.onnx','passport.json'):
                shutil.copyfile(examples / name, folder / name)
            table = csv.read_csv(examples / 'data.csv').slice(0, 600)
            pq.write_table(table, folder / 'f1.parquet')
            spec = {'experiment_id':'test', 'deadline':time.time()+30, 'seed':42, 'kind':'segment',
                    'feature':'x0', 'parameters':{}, 'rule':{'op':'le','feature':'x0','value':0}}
            result = compute_experiment(folder, folder, spec)
            saved = pq.read_table(folder / result['file']).to_pylist()
            left = [r for r in saved if r['selected']]
            right = [r for r in saved if not r['selected']]
            expected = sum(r['baseline']==r['truth'] for r in right)/len(right) - sum(r['prediction']==r['truth'] for r in left)/len(left)
            self.assertEqual(result['effect'], expected)
            self.assertEqual((result['selected'], result['reference']), (len(left), len(right)))

    def test_empty_segment_has_explicit_undefined_metrics(self):
        examples = Path(__file__).resolve().parents[2] / 'examples/binary'
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ('model.onnx','passport.json'):
                shutil.copyfile(examples / name, folder / name)
            pq.write_table(csv.read_csv(examples / 'data.csv').slice(0, 50), folder / 'f1.parquet')
            spec = {'experiment_id':'empty', 'deadline':time.time()+30, 'seed':42, 'kind':'segment',
                    'feature':'x0', 'parameters':{}, 'rule':{'op':'le','feature':'x0','value':-10}}
            result = compute_experiment(folder, folder, spec)
            self.assertIsNone(result['effect'])
            self.assertTrue(result['reason'])
            self.assertTrue(all(m['value'] is None and m['reason'] for m in result['measurements']))
