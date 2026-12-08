import copy
import importlib.util
from pathlib import Path
import tempfile
import time
import unittest


class AdmissionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.feature = {'name': 'x', 'role': 'feature', 'type': 'number', 'min': -10, 'max': 10,
                        'nullable': True, 'mutable': True, 'label_condition': 'Погрешность до 0.1',
                        'mutation': {'noise_abs_max': .1, 'missing_probability_max': .05}}
        self.passport = {'columns': [self.feature]}
        self.catalog = {'methods': [
            {'id': 'noise', 'kind': 'noise', 'parameters': {'amplitude': .1}, 'ranges': {'amplitude': [0, .1]}},
            {'id': 'segment', 'kind': 'segment', 'parameters': {}, 'ranges': {}},
            {'id': 'missing', 'kind': 'missing', 'parameters': {'fraction': .05}, 'ranges': {'fraction': [0, .05]}}]}
        self.context = {'query_id': 'q', 'fragments': [{'id': 'passport:x'}, {'id': 'method:noise'},
                                                     {'id': 'method:segment'}, {'id': 'method:missing'}]}
        self.proposal = {'method': 'noise', 'kind': 'noise', 'feature': 'x', 'rule': {},
                         'parameters': {'amplitude': .1}, 'sources': ['passport:x', 'method:noise'],
                         'reason': 'Проверить погрешность', 'label_condition': 'Погрешность до 0.1',
                         'parent': None, 'critic_message': None}
        self.critique = {'decision': 'accept', 'sources': ['passport:x'], 'reason': 'Допустимо', 'feedback': 'Запуск'}
        self.calls = []

    def execute(self, budget=3, **kwargs):
        from blindspot.admission import execute
        return execute(self.path, self.proposal, self.critique, self.context, self.passport, self.catalog,
                       deadline=kwargs.get('deadline', time.time()+10), max_experiments=budget, baseline_used=1,
                       seed=42, experimenter=lambda admitted: self.calls.append(admitted) or {'rows': 100})

    def test_admission_available(self):
        self.assertIsNotNone(importlib.util.find_spec('blindspot.admission'))

    def test_critic_accepts_forbidden_change_but_experimenter_is_not_called(self):
        self.feature.pop('mutable')
        result = self.execute()
        self.assertEqual(result['status'], 'rejected')
        self.assertIn('разреш', result['reason'])
        self.assertEqual(self.calls, [])
        self.assertTrue(result['decision_id'])

    def test_valid_once_duplicate_even_under_other_method_is_blocked(self):
        first = self.execute()
        self.assertEqual(first['status'], 'completed')
        self.catalog['methods'].append({**self.catalog['methods'][0], 'id': 'same-noise'})
        self.context['fragments'].append({'id': 'method:same-noise'})
        self.proposal['method'] = 'same-noise'
        self.proposal['sources'].append('method:same-noise')
        self.assertEqual(self.execute()['status'], 'rejected')
        self.assertEqual(len(self.calls), 1)

    def test_limits_bad_schema_unknown_sources_and_critic_refusal(self):
        original = copy.deepcopy(self.proposal)
        for patch in ({'parameters': {'amplitude': .2}}, {'sources': ['absent']},
                      {'label_condition': 'Другой смысл'}, {'rule': {'exec': 'bad'}},
                      {'kind': 'missing'}, {'parent': 'absent', 'critic_message': 'absent'}):
            with self.subTest(patch=patch):
                self.proposal = {**original, **patch}
                self.assertEqual(self.execute()['status'], 'rejected')
        self.proposal = original
        self.critique['decision'] = 'refine'
        self.assertEqual(self.execute()['status'], 'rejected')
        self.assertEqual(self.calls, [])

    def test_budget_and_deadline_precede_execution(self):
        self.assertEqual(self.execute(budget=1)['status'], 'rejected')
        self.assertEqual(self.execute(deadline=time.time()-1)['status'], 'rejected')
        self.assertEqual(self.calls, [])

    def test_segment_uses_restricted_tree_and_canonical_order(self):
        self.proposal.update(method='segment', kind='segment', parameters={}, label_condition='',
                             sources=['passport:x', 'method:segment'],
                             rule={'op':'and', 'args':[{'op':'ge', 'feature':'x', 'value':-1},
                                                      {'op':'le', 'feature':'x', 'value':1}]})
        self.assertEqual(self.execute()['status'], 'completed')
        self.proposal['rule']['args'].reverse()
        self.assertEqual(self.execute()['status'], 'rejected')
        self.assertEqual(len(self.calls), 1)

    def test_missing_requires_nullable_and_machine_readable_label_limits(self):
        self.proposal.update(method='missing', kind='missing', parameters={'fraction': .05},
                             sources=['passport:x','method:missing'])
        self.feature['nullable'] = False
        self.assertEqual(self.execute()['status'], 'rejected')
        self.feature['nullable'] = True
        self.feature.pop('mutation')
        self.assertEqual(self.execute()['status'], 'rejected')
        self.assertEqual(self.calls, [])

    def test_interrupted_experiment_keeps_budget_and_duplicate_reservation(self):
        from blindspot.admission import execute
        def broken(spec):
            raise RuntimeError('Оборван расчёт')
        first=execute(self.path,self.proposal,self.critique,self.context,self.passport,self.catalog,
                      deadline=time.time()+10,max_experiments=2,baseline_used=1,seed=42,experimenter=broken)
        self.assertEqual(first['status'],'error')
        self.proposal['parameters']['amplitude']=.05
        second=self.execute(budget=2)
        self.assertEqual(second['status'],'rejected')
        self.assertIn('бюджет',second['reason'])
        self.assertEqual(self.calls,[])

    def test_mutation_limits_are_accepted_by_passport_schema(self):
        from blindspot.input_schema import Column
        column=Column.model_validate({**self.feature,'description':'Измерение','unit':'мм','precision':2})
        self.assertEqual(column.mutation.noise_abs_max,.1)

    def test_refinement_cannot_cite_researcher_instead_of_critic(self):
        from blindspot.admission import execute
        first=execute(self.path,self.proposal,self.critique,self.context,self.passport,self.catalog,
                      deadline=time.time()+10,max_experiments=3,baseline_used=1,seed=42,
                      experimenter=lambda spec:{'rows':100},call_ids=('researcher-call','critic-call'))
        self.proposal.update(parent=first['decision_id'],critic_message='researcher-call')
        self.proposal['parameters']['amplitude']=.05
        self.assertEqual(self.execute()['status'],'rejected')
        self.assertEqual(self.calls,[])

    def test_revised_proposal_can_run_without_a_previous_experiment(self):
        from blindspot.admission import execute
        from blindspot.search_agents import continuation
        first = execute(self.path, self.proposal, {**self.critique, 'decision': 'refine'}, self.context,
                        self.passport, self.catalog, deadline=time.time()+10, max_experiments=2,
                        baseline_used=1, seed=42, experimenter=lambda _: self.fail(), critic_call_id='review')
        feedback = continuation(first, self.context, None, None, None)
        self.assertEqual(feedback['previous_proposal'], self.proposal)
        self.proposal.update(parent=feedback['parent'], critic_message=feedback['critic_message'])
        self.proposal['parameters']['amplitude'] = .05
        self.assertEqual(self.execute(budget=2)['status'], 'completed')
        self.assertEqual(len(self.calls), 1)
