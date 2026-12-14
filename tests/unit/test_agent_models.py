"""Выбор облачного профиля при создании исследования."""
import json
from pathlib import Path
import tempfile
import unittest

from blindspot.agent_models import apply_profile, available_profiles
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

    def test_duplicate_json_fields_are_rejected_before_rewrite(self):
        [item] = available_profiles(self.catalog)
        self.policy.write_text('{"seed": 123, "seed": 456}')
        with self.assertRaises(StudyError):
            apply_profile(self.policy, self.catalog, item['id'])
