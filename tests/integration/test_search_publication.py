from contextlib import closing
import io
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch
from blindspot.storage import StudyStore, digest
from blindspot.versions import prepare_version
from blindspot import baseline
from blindspot.baseline_compute import compute_baseline
from blindspot.experiment_compute import compute_experiment
from blindspot.knowledge import retrieve
from blindspot.admission import execute


class SearchPublicationTest(unittest.TestCase):
    def test_publish_once_and_history_uses_verified_result(self):
        from blindspot.search_results import publish, recover
        from blindspot.history import completed_history
        with tempfile.TemporaryDirectory() as tmp:
            store=StudyStore(Path(tmp)); store.initialize()
            inputs=Path(tmp)/'incoming'
            shutil.copytree('examples/binary',inputs)
            study=store.create(inputs,{p.name:digest(p) for p in inputs.iterdir()},'upload')['id']
            store.validate(study,0,'check',lambda _: {'valid':True,'errors':[]})
            prepared=prepare_version(store,study,1,'prepare')
            baseline.start(store,study,prepared['revision'],'start')
            task=baseline.claim(store)
            root=store.versions/study; folder=root/'prepared/search'; work=root/'search-work'
            report=compute_baseline(folder,work/(task['id']+'.parquet'))
            baseline.publish(store,study,task['id'],report)
            context=retrieve(folder,work,study,'segment','x0','',completed_history(store,study))
            proposal={'method':'segment','kind':'segment','feature':'x0','rule':{'op':'le','feature':'x0','value':0},
                      'parameters':{},'sources':['passport:x0','method:segment'],'reason':'Проверка','label_condition':'',
                      'parent':None,'critic_message':None}
            critique={'decision':'accept','sources':['passport:x0'],'reason':'Допустимо','feedback':'Запуск'}
            result=execute(work,proposal,critique,context,json.loads((folder/'passport.json').read_text()),
                           json.loads((folder/'methods.json').read_text()),deadline=time.time()+30,max_experiments=3,
                           baseline_used=1,seed=42,experimenter=lambda spec:compute_experiment(folder,work,spec))
            with closing(sqlite3.connect(work/'search.sqlite3')) as db, db:
                changed = {**result, 'parameters': {**result['parameters'], 'seed': 43}}
                db.execute('UPDATE admission SET record=? WHERE id=?',
                           (json.dumps(changed), result['decision_id']))
                db.commit()
                with self.assertRaisesRegex(ValueError, 'резервом'):
                    publish(store, study, result['decision_id'])
                db.execute('UPDATE admission SET record=? WHERE id=?',
                           (json.dumps(result), result['decision_id']))
            first, = recover(store, study)
            self.assertEqual(recover(store, study), [])
            self.assertEqual(first,publish(store,study,result['decision_id']))
            self.assertEqual(store.detail(study)['baseline']['search_used'],2)
            history=completed_history(store,study)
            self.assertEqual(len(history),2)
            self.assertEqual(history[-1]['method'],'segment')
            from blindspot.cloud_context import prepare as prepare_context
            fresh = prepare_context(store, study, {'method': 'segment'})
            self.assertNotEqual(fresh['feature'], 'x0')
            self.assertIsNone(fresh['payload']['parent'])
            self.assertIn('passport:' + fresh['feature'], fresh['sources'])
            self.assertNotIn('passport:x0', fresh['sources'])
            same = prepare_context(store, study, {'method': 'segment', 'parent': first['decision_id']})
            self.assertEqual(same['feature'], 'x0')
            self.assertEqual(same['review']['parent'], first['decision_id'])
            with store.connection() as db:
                record=db.execute("SELECT path FROM artifact WHERE research_id=? AND id=?",(study,result['experiment_id'])).fetchone()
            self.assertTrue((root/record[0]).is_file())

            from blindspot.confirmation import confirm, freeze
            from blindspot.storage import StudyError
            final = store.detail(study)
            frozen = freeze(store, study, final['revision'], 'freeze')
            self.assertEqual(frozen['plan']['method'], 'clopper-pearson-bonferroni-v2')
            self.assertEqual(frozen['plan']['signal_tests']['segment'], 'fisher')
            self.assertEqual(frozen['plan']['m'], 1)
            self.assertIsNone(frozen['opened'])
            self.assertEqual(freeze(store, study, final['revision'], 'freeze'), frozen)
            confirm_revision = store.detail(study)['revision']
            confirmed = confirm(store, study, confirm_revision, 'confirm')
            self.assertIsNotNone(confirmed['opened'])
            self.assertEqual(confirmed['sha256'], frozen['sha256'])
            self.assertNotIn('reassessment',store.detail(study)['confirmation'])
            self.assertEqual(confirmed['results'][0]['signal_test'],'fisher')
            self.assertEqual(confirmed['results'][0]['measurements']['rows'], 400)
            self.assertEqual(confirm(store, study, confirm_revision, 'confirm'), confirmed)
            with self.assertRaises(StudyError):
                confirm(store, study, store.detail(study)['revision'], 'other')

            from blindspot.conclusion import conclusion_html
            html = conclusion_html(store.detail(study))
            self.assertIn('Заключение BlindSpot', html)
            self.assertIn('x0 ≤', html)
            self.assertIn('Вне сегмента', html)
            self.assertIn('Нижняя граница', html)
            self.assertIn('Клоппера', html)
            self.assertIn(frozen['sha256'], html)
            self.assertIn(result['experiment_id'], html)
            self.assertIn(confirmed['results'][0]['spec']['experiment_id'], html)

            from zipfile import ZipFile
            from blindspot.exports import package, replay
            archive_path = Path(tmp) / 'o3.zip'
            archive_path.write_bytes(package(store, study))
            replay_dir = Path(tmp) / 'replay'
            replay_dir.mkdir()
            repeated = replay(archive_path, replay_dir, result['experiment_id'])
            self.assertEqual(repeated['model_calls'], 0)
            self.assertEqual(repeated['effect_difference'], 0)
            self.assertEqual(repeated['result']['sha256'], result['result']['sha256'])
            corrupt = Path(tmp) / 'corrupt.zip'
            with ZipFile(archive_path) as original, ZipFile(corrupt, 'w') as bad:
                for name in original.namelist():
                    bad.writestr(name, b'broken' if name == 'o2.json' else original.read(name))
            with self.assertRaisesRegex(ValueError, 'Контрольная сумма'):
                replay(corrupt, replay_dir, result['experiment_id'])

            # Старый план доступен для сравнения без перезапуска и перезаписи журнала.
            import hashlib
            from blindspot.knowledge import _json
            from blindspot.exports import journal
            plan = dict(frozen['plan'], method='hoeffding-bonferroni')
            del plan['signal_tests']
            raw = _json(plan)
            sha = hashlib.sha256(raw.encode()).hexdigest()
            original = dict(confirmed['results'][0], status='не подтверждено', lower=-.12)
            with store.connection(write=True) as db:
                db.execute('UPDATE confirmation SET plan=?,sha256=?,results=? WHERE research_id=?',
                           (raw,sha,_json([original]),study))
            with patch('blindspot.experiment_compute.compute_experiment',side_effect=AssertionError):
                detail = store.detail(study)
                report = detail['confirmation']
                self.assertEqual(report['results'],[original])
                self.assertEqual(report['sha256'],sha)
                self.assertEqual(report['reassessment']['mode'],'exploratory')
                self.assertIn('Пересчёт',conclusion_html(detail))
                self.assertIn('Исходная оценка',conclusion_html(detail))
                self.assertEqual(journal(store,study)['confirmation'],report)
                with ZipFile(io.BytesIO(package(store,study))) as archive:
                    self.assertEqual(json.loads(archive.read('o2.json'))['confirmation'],report)
                    self.assertEqual(archive.read('o1.html').decode(),conclusion_html(detail))
            with store.connection() as db:
                self.assertEqual(tuple(db.execute('SELECT plan,sha256,results FROM confirmation WHERE research_id=?',
                                                  (study,)).fetchone()),(raw,sha,_json([original])))
