"""Выбор облачного профиля при создании исследования."""
import json
from pathlib import Path
import tempfile
import unittest

from blindspot.agent_models import apply_profile, available_profiles, repeat_budget
from blindspot.storage import StudyError


class ProfileTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.catalog = self.root / 'yandex.d'
        self.catalog.mkdir()
        self.profile = self.catalog / 'qwen.json'
        self.settings = {
            'paid': True, 'money_limit': 500,
            'language': {'transport': 'yandex_ai_studio', 'api': 'chat', 'prompt_version': '3',
                         'model_uri': 'gpt://folder/qwen3.6-35b-a3b', 'model_version': 'qwen3.6-35b-a3b',
                         'max_calls': 10, 'max_tokens': 4096, 'context_tokens': 262144, 'retries': 0,
                         'call_seconds': 90, 'temperature': 0., 'input_rub_per_1k': 1., 'output_rub_per_1k': 2.},
        }
        self.profile.write_text(json.dumps(self.settings))
        self.policy = self.root / 'policy.json'
        self.original = json.loads((Path(__file__).parents[2] / 'examples/binary/policy.json').read_bytes())
        self.original['seed'] = 2**63 - 1
        self.policy.write_text(json.dumps(self.original))

    def test_selection_freezes_policy_and_respects_lower_limit(self):
        self.policy.write_text(json.dumps({**self.original, 'money_limit': 350}))
        (self.catalog / 'bad.json').write_text('invalid')
        [item] = available_profiles(self.catalog)
        self.assertEqual(item['model'], 'qwen3.6-35b-a3b')
        self.assertEqual(item['money_limit'], 500)
        apply_profile(self.policy, self.catalog, item['id'])
        expected = {**self.original, **self.settings, 'money_limit': 350}
        self.assertEqual(json.loads(self.policy.read_bytes()), expected)

    def test_changed_or_unknown_profile_requires_new_selection(self):
        [item] = available_profiles(self.catalog)
        self.profile.write_text(json.dumps({**self.settings, 'money_limit': 600}))
        for choice in (item['id'], '../qwen.json'):
            with self.assertRaises(StudyError):
                apply_profile(self.policy, self.catalog, choice)
        self.assertEqual(json.loads(self.policy.read_bytes()), self.original)

    def test_profile_can_cover_all_call_pairs_while_preserving_confirmation_and_lower_money_cap(self):
        self.settings['language']['max_calls'] = 50
        self.profile.write_text(json.dumps(self.settings))
        [item] = available_profiles(self.catalog)
        self.assertEqual(item.get('search_trials'), 25)
        self.policy.write_text(json.dumps({**self.original, 'max_experiments': 16, 'search_experiments': 11,
                                           'confirmation_experiments': 5, 'max_candidates': 5, 'money_limit': 110}))
        apply_profile(self.policy, self.catalog, item['id'], expand_search=True)
        result = json.loads(self.policy.read_bytes())
        self.assertEqual((result['search_experiments'], result['max_experiments']), (26, 31))
        self.assertEqual((result['money_limit'], result['max_candidates']), (110, 5))

    def test_duplicate_json_fields_are_rejected_before_rewrite(self):
        [item] = available_profiles(self.catalog)
        self.policy.write_text('{"seed": 123, "seed": 456}')
        with self.assertRaises(StudyError):
            apply_profile(self.policy, self.catalog, item['id'])

    def test_repeat_can_raise_only_the_reply_limit(self):
        old = {**self.original, **self.settings, 'money_limit': 350,
               'search_experiments': 3, 'max_experiments': 8}
        self.policy.write_text(json.dumps(old))
        language = {**old['language'], 'max_tokens': 8192}
        self.profile.write_text(json.dumps({**self.settings, 'language': language}))
        offer = repeat_budget(old, self.catalog)
        self.assertIsNotNone(offer)
        self.assertEqual(offer['money_limit'], 350)
        self.assertEqual(offer['max_tokens'], 8192)
        apply_profile(self.policy, self.catalog, offer['id'], repeat=True)
        self.assertEqual(json.loads(self.policy.read_bytes()), {**old, 'language': language})
        for change in ({'temperature': .1}, {'max_calls': 9}, {'max_calls': 50, 'max_tokens': 2048}):
            self.profile.write_text(json.dumps({**self.settings, 'language': {**language, **change}}))
            self.assertIsNone(repeat_budget(old, self.catalog))
        self.profile.write_text(json.dumps({**self.settings, 'language': {**language, 'max_calls': 50}}))
        self.assertEqual(repeat_budget(old, self.catalog)['max_calls'], 50)

    def test_confirmation_limit_is_explicit_and_keeps_cloud_budget(self):
        from blindspot.agent_models import set_confirmation_limit
        old = {**self.original, **self.settings, 'search_experiments': 26, 'max_experiments': 31,
               'max_candidates': 5, 'confirmation_experiments': 5}
        self.policy.write_text(json.dumps(old))
        for bad in [True, -1, 0, 21, 10.2]:
            with self.assertRaises(StudyError):
                set_confirmation_limit(self.policy, bad)
        self.assertEqual(json.loads(self.policy.read_text()), old)
        set_confirmation_limit(self.policy, 20)
        self.assertEqual(json.loads(self.policy.read_text()),
                         {**old, 'max_candidates': 20, 'max_experiments': 46, 'confirmation_experiments': 20})
