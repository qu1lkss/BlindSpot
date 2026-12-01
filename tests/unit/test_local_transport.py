import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))

class TransportTest(unittest.TestCase):
    def test_host_transport_exists(self):
        self.assertIsNotNone(importlib.util.find_spec('model_api'))

    def test_relay_preserves_deadline_and_reports_host_failure(self):
        from blindspot.language import LocalModel
        out=io.StringIO()
        with patch('sys.stdin',io.StringIO('{"error":"Модель недоступна"}\n')), patch('sys.stdout',out):
            with self.assertRaisesRegex(ValueError,'недоступна'):
                LocalModel()({'system':'s','context':{},'task':{}},{},time.time()+10)
        sent=json.loads(out.getvalue())
        self.assertEqual(sent['type'],'model_request')
        self.assertIn('deadline',sent)

    def test_manifest_detects_changed_weights(self):
        from model_api import fingerprint
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'model.safetensors').write_bytes(b'weights')
            (root/'config.json').write_text('{}')
            before=fingerprint(root)
            (root/'model.safetensors').write_bytes(b'changed')
            self.assertNotEqual(before,fingerprint(root))

    def test_response_rejects_truncation_and_missing_content(self):
        from model_api import completion_content
        with self.assertRaisesRegex(ValueError,'обрезан'):
            completion_content({'choices':[{'finish_reason':'length','message':{'content':'{}'}}]})
        with self.assertRaises(ValueError):
            completion_content({'choices':[{'finish_reason':'stop','message':{}}]})
