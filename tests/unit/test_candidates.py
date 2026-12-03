import unittest

from blindspot.candidates import ranked


class CandidatesTest(unittest.TestCase):
    def test_caps_candidates_and_prefers_more_objects_on_ties(self):
        records = [
            {'status': 'completed', 'experiment_id': index,
             'parameters': {'kind': 'segment', 'feature': 'x', 'rule': {'value': index}, 'parameters': {}},
             'result': {'effect': .1, 'selected': index, 'reference': 100}}
            for index in range(30)
        ]
        self.assertEqual([r['experiment_id'] for r in ranked(records, 25)], list(range(29, 9, -1)))
        self.assertEqual(ranked(records, 0), [])
