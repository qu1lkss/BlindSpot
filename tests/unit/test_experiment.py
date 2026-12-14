import importlib.util
import unittest


class ExperimentTest(unittest.TestCase):
    def test_f2_counts_discordant_pairs_by_row(self):
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        import pyarrow as pa
        import pyarrow.parquet as pq
        from blindspot.experiment_compute import compute_experiment
        from blindspot.confirmation import decision
        from blindspot.f2_statistics import METHOD

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            columns = [dict(name=name, role=role) for name,role in
                       [('id','id'),('x','feature'),('y','target')]]
            (folder / 'passport.json').write_text(json.dumps(dict(columns=columns, classes=[0,1])))
            data = folder / 'sample.parquet'
            pq.write_table(pa.table(dict(id=list(range(100)), x=[1]*100, y=[0]*100)), data)
            spec = dict(experiment_id='test', kind='missing', feature='x', parameters={'fraction':.5},
                        seed=13,deadline=float('inf'))
            before = [0]*90 + [1]*10
            after = [1]*12 + [0]*80 + [1]*8
            with patch('blindspot.experiment_compute.open_model'), patch(
                    'blindspot.experiment_compute.predict', side_effect=[before,after]):
                measured = compute_experiment(folder,folder,spec,data_path=data)
            self.assertEqual((measured['lost'],measured['gained']), (12,2))
            self.assertAlmostEqual(measured['effect'],.1)
            plan = dict(method=METHOD, m=1,alpha=.05,threshold=.05,min_group=50)
            result = decision(plan,'missing',measured,'independent')
            self.assertEqual(result['signal_test'],'mcnemar')
            self.assertAlmostEqual(result['adjusted_p'],(1+14+91)/2**14)
            self.assertEqual(result['status'],'обнаружен сигнал')

    def test_executor_available(self):
        self.assertIsNotNone(importlib.util.find_spec('blindspot.experiment_compute'))

    def test_noise_is_repeatable_bounded_and_does_not_change_labels(self):
        from blindspot.experiment_compute import transform
        rows = [{'id': i, 'x': 9.95, 'y': 1} for i in range(100)]
        column = {'name':'x', 'min':-10, 'max':10, 'precision':2}
        params = {'kind':'noise', 'feature':'x', 'parameters':{'amplitude':.1}, 'seed':42}
        first = transform(rows, column, params)
        self.assertEqual(first, transform(rows, column, params))
        self.assertNotEqual(first, rows)
        self.assertTrue(all(abs(r['x']-9.95) <= .1 and r['x'] <= 10 and r['y']==1 for r in first))
        self.assertTrue(all(r['x']==9.95 for r in rows))

    def test_missing_mask_and_rule_do_not_execute_text(self):
        from blindspot.experiment_compute import transform, matches
        rows = [{'x': float(i), 'target': 0} for i in range(100)]
        params = {'kind':'missing','feature':'x','parameters':{'fraction':.5},'seed':42}
        changed = transform(rows, {'name':'x'}, params)
        self.assertEqual(changed, transform(rows, {'name':'x'}, params))
        self.assertTrue(20 < sum(r['x'] is None for r in changed) < 80)
        self.assertFalse(matches({'op':'le','feature':'x','value':5}, {'x':None}))
        with self.assertRaises(ValueError):
            matches({'op':'exec', 'value':'exit()'}, {})
