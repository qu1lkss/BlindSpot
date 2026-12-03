import importlib.util
import unittest


class ExperimentTest(unittest.TestCase):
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
