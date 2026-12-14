"""Statistical contract for the frozen F2 plan and read-only legacy comparisons."""
import copy
import hashlib
import unittest

from blindspot.confirmation import decision
from blindspot.knowledge import _json

METHOD = "clopper-pearson-bonferroni-v2"
PLAN = dict(method=METHOD, m=10, threshold=.05, alpha=.05, min_group=50)


def segment(errors, n, outside, k):
    return dict(selected=n, reference=k, effect=errors/n-outside/k, reference_accuracy=1-outside/k,
                measurements=[dict(metric='accuracy', value=1-errors/n)])


class SignalTest(unittest.TestCase):
    def test_three_outcomes_and_exploratory_labels(self):
        strongest = decision(PLAN, "segment", segment(35,333,40,1534), "independent")
        self.assertAlmostEqual(strongest['lower'], .023691072151881945, places=11)
        self.assertAlmostEqual(strongest['adjusted_p'], 3.851393785913854e-8, places=15)
        self.assertEqual(strongest['status'], 'обнаружен сигнал')
        self.assertEqual(decision(PLAN, 'segment', segment(28,656,47,1211), 'independent')['status'],
                         'не подтверждено')
        for mode, status in [('independent', 'подтверждено'), ('exploratory', 'порог пройден')]:
            result = decision(dict(PLAN,mode=mode), 'segment', segment(100,100,0,100), 'independent')
            self.assertEqual(result['status'], status)
            self.assertAlmostEqual(result['lower'], 2*.0025**.01-1, places=12)
        self.assertEqual(decision(PLAN, 'segment', segment(0,100,100,100), 'independent')['lower'], -1.)

    def test_saved_letter_measurements(self):
        counts = [(28,283),(8,95),(35,333),(44,555),(31,354),(48,655),(54,929),(42,577),(69,1234),(16,322)]
        results = [decision(PLAN,'segment',segment(a,n,75-a,1867-n),'independent') for a,n in counts]
        self.assertEqual([i for i,r in enumerate(results,1) if r['status']=='обнаружен сигнал'],[1,3,4,5,6])
        self.assertEqual(sum(r['status']=='не подтверждено' for r in results),5)

    def test_signal_needs_both_corrected_evidence_and_strict_effect(self):
        self.assertEqual(decision(PLAN, 'segment', segment(10,200,0,200),'independent')['status'], 'не подтверждено')
        weak = segment(6,100,0,100)
        self.assertEqual(decision(PLAN, 'segment', weak, 'independent')['status'], 'не подтверждено')
        self.assertEqual(decision(dict(PLAN,m=1), 'segment', weak, 'independent')['status'], 'обнаружен сигнал')
        good = segment(50,100,0,100)
        exact = decision(PLAN, 'segment', good, 'independent')
        self.assertEqual(decision(dict(PLAN, threshold=exact['lower']), 'segment', good, 'independent')['status'],
                         'обнаружен сигнал')
        self.assertIsNone(decision(PLAN, 'segment', segment(49,49,0,100),'independent')['lower'])
        self.assertIsNone(decision(PLAN, 'segment', good,'grouped')['lower'])

    def test_paired_counts_change_the_decision_at_equal_effect(self):
        # The two groups of discordant pairs have probability difference equal to the measured loss.
        for kind in ('noise', 'missing'):
            paired = dict(selected=100,reference=100,effect=.1)
            good = decision(PLAN,kind,dict(paired,lost=10,gained=0),'independent')
            mixed = decision(PLAN,kind,dict(paired,lost=55,gained=45),'independent')
            self.assertEqual(good['status'], 'обнаружен сигнал')
            self.assertAlmostEqual(good['adjusted_p'], 10/1024)
            self.assertEqual(mixed['status'],'не подтверждено')
            self.assertIsNone(decision(PLAN,kind,paired,'independent')['lower'])
            same = decision(PLAN,kind,dict(paired,lost=0,gained=0,effect=0),'independent')
            self.assertEqual(same['adjusted_p'],1.)

    def test_legacy_review_does_not_change_frozen_results_or_count_skips(self):
        from blindspot.confirmation import reassess
        plan = dict(PLAN,method='hoeffding-bonferroni',m=3,
                    candidates=[dict(id=str(i),spec={'kind':'segment'}) for i in range(3)])
        results = [dict(candidate_id='0',status='не подтверждено',measurements=segment(35,333,40,1534),lower=-.01),
                   dict(candidate_id='1',status='не проверено по бюджету',lower=None),
                   dict(candidate_id='2',status='недостаточно данных',measurements=segment(30,49,0,70),lower=None)]
        report = dict(plan=plan,results=results,opened=1,sha256=hashlib.sha256(_json(plan).encode()).hexdigest())
        original = copy.deepcopy(report)
        new = reassess(report)
        self.assertEqual(report, original)
        self.assertEqual(new['mode'],'exploratory')
        self.assertEqual(new['method'],METHOD)
        self.assertEqual(new['results'][0]['status'],'обнаружен сигнал')
        self.assertAlmostEqual(new['results'][0]['adjusted_p'], 3*3.851393785913854e-9,places=15)
        self.assertEqual([r['status'] for r in new['results'][1:]], [r['status'] for r in results[1:]])
        self.assertIsNone(reassess(dict(report,opened=None)))
        self.assertIsNone(reassess(dict(report,sha256='bad')))
        self.assertIsNone(reassess(dict(report,results=results[:1])))
