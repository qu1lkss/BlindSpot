import math
import unittest

from blindspot.confirmation import decision


class ConfirmationTest(unittest.TestCase):
    def test_independent_segment_and_paired_bounds(self):
        plan = {'alpha': .05, 'm': 2, 'threshold': .05, 'min_group': 50}
        measured = {'effect': .4, 'selected': 100, 'reference': 100}
        segment = decision(plan, 'segment', measured, 'independent')
        paired = decision(plan, 'noise', measured, 'independent')
        self.assertAlmostEqual(segment['lower'], .4 - math.sqrt(math.log(40) / 100))
        self.assertAlmostEqual(paired['lower'], .4 - math.sqrt(2 * math.log(40) / 100))
        self.assertEqual(segment['status'], 'подтверждено')
        plan['threshold'] = segment['lower']
        self.assertEqual(decision(plan, 'segment', measured, 'independent')['status'], 'не подтверждено')

    def test_refuses_small_groups_and_dependent_rows(self):
        plan = {'alpha': .05, 'm': 1, 'threshold': .05, 'min_group': 50}
        measured = {'effect': 1, 'selected': 49, 'reference': 50}
        self.assertIsNone(decision(plan, 'segment', measured, 'independent')['lower'])
        measured['selected'] = 50
        self.assertEqual(decision(plan, 'segment', measured, 'independent')['status'], 'подтверждено')
        self.assertIsNone(decision(plan, 'segment', measured, 'grouped')['lower'])
