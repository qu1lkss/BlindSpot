"""Проверка независимых очередей без Docker, облака и реального ожидания."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from threading import Event
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from blindspot import baseline, search_queue
from blindspot.input_schema import Seconds
from blindspot.storage import StudyStore, digest
from blindspot.time_budget import remaining

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import dispatch_jobs
import search_worker


class WaitingTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = StudyStore(Path(tmp.name))
        self.store.initialize()
        self.seconds = dict(baseline=300, search=2580, total=3600, validation=300,
                            preparation=120, confirmation=600, summary=120, report=300, export=600)

    def create(self, *, search=False):
        uploads = self.store.directory / str(uuid4())
        uploads.mkdir()
        for filename in ("model.onnx", "passport.json", "data.csv"):
            (uploads / filename).touch()
        (uploads / 'methods.json').write_text('{"methods":[{"id":"segment"}]}')
        (uploads / 'policy.json').write_text(json.dumps(dict(
            seconds=self.seconds, max_experiments=36, search_experiments=26, seed=42,
            language=dict(model_uri="gpt://local/test"))))
        sid = self.store.create(uploads, {p.name:digest(p) for p in uploads.iterdir()}, str(uuid4()))['id']
        with self.store.connection(write=True) as db:
            db.execute("UPDATE research SET stage=? WHERE id=?", ('поиск' if search else 'подготовлена',sid))
            if search:
                db.execute("""INSERT INTO experiment(research_id,id,kind,status,started,finished,deadline,seed)
                              VALUES (?,?,'baseline','сохранён',100,125,200,42)""", (sid,str(uuid4())))
        return sid

    def test_baseline_waits_for_an_hour_then_uses_total_even_with_legacy_file(self):
        a, b = self.create(), self.create()
        for sid in (a,b):
            baseline.start(self.store,sid,0,'start')
        clock = time.time()+7200
        with patch('blindspot.baseline.time',return_value=clock):
            with self.store.connection(write=True) as db:
                baseline.expire(db)
                self.assertEqual(remaining(db,a,self.seconds,clock).total,3600)
            job = baseline.claim(self.store)
            self.assertEqual(job['research_id'],a)
            self.assertEqual(job['deadline'],clock+3600)
        with patch('blindspot.baseline.time',return_value=clock+301):
            with self.store.connection(write=True) as db:
                baseline.expire(db)
                self.assertEqual(baseline.snapshot(db,a)['status'],'выполняется')
                self.assertEqual(remaining(db,a,self.seconds,clock+301).total,3299)
                self.assertEqual(baseline.snapshot(db,b)['status'],'очередь')
        with patch('blindspot.baseline.time',return_value=clock+3601):
            with self.store.connection(write=True) as db:
                baseline.expire(db)
                self.assertEqual(baseline.snapshot(db,a)['status'],'ошибка')
            self.assertEqual(baseline.claim(self.store)['research_id'],b)

    def test_no_required_five_minute_limit_in_an_uploaded_policy(self):
        self.seconds.pop('baseline')
        self.assertEqual(Seconds.model_validate(self.seconds).total,3600)

    def test_rejected_waiting_job_does_not_lose_time_or_block_next_study(self):
        sid, other = self.create(), self.create()
        for current in (sid,other):
            baseline.start(self.store,current,0,'start')
        (self.store.versions/sid/'inputs/policy.json').write_text('{}')
        now = time.time()+600
        with patch('blindspot.baseline.time',return_value=now):
            self.assertIsNone(baseline.claim(self.store))
            self.assertEqual(baseline.claim(self.store)['research_id'],other)
        with self.store.connection() as db:
            self.assertEqual(remaining(db,sid,self.seconds,now).total,3600)

    def test_dispatcher_skips_the_study_still_writing_its_index(self):
        from blindspot import dispatch
        import os
        first, other = self.create(search=True), self.create(search=True)
        free = self.create()
        for sid in (first,other):
            search_queue.enqueue(self.store,sid,0,'search')
        baseline.start(self.store,free,0,'baseline')
        with patch.dict(os.environ,BLINDSPOT_DATA=str(self.store.directory)):
            with patch.object(sys,'argv',['dispatch','claim-search',first]):
                self.assertEqual(dispatch.main()['research_id'],other)
            with patch.object(sys,'argv',['dispatch','claim-baseline']):
                self.assertEqual(dispatch.main()['research_id'],free)
                self.assertIsNone(dispatch.main())
        with self.store.connection() as db:
            self.assertEqual(search_queue.latest(db,first)['status'],'очередь')
            self.assertEqual(search_queue.latest(db,other)['status'],'выполняется')
            self.assertEqual(baseline.snapshot(db,free)['status'],'выполняется')

    def test_search_only_charges_running_intervals_across_resume(self):
        sid = self.create(search=True)
        start = time.time()+3600
        search_queue.enqueue(self.store,sid,0,'first')
        with patch('blindspot.search_queue.time',return_value=start):
            with self.store.connection(write=True) as db:
                search_queue.expire(db)
                self.assertEqual(search_queue.latest(db,sid)['status'],'очередь')
                self.assertEqual(remaining(db,sid,self.seconds,start), (2580,3575))
            self.assertIsNone(search_queue.claim(self.store,exclude_study=sid))
            job = search_queue.claim(self.store)
            self.assertEqual(job['deadline'],start+2580)
        with patch('blindspot.search_queue.time',return_value=start+180):
            search_queue.finish(self.store,sid,job['id'],'ошибка','Тест')
            search_queue.enqueue(self.store,sid,1,'resume')
        with patch('blindspot.search_queue.time',return_value=start+7200):
            self.assertEqual(search_queue.claim(self.store)['deadline'],start+7200+2400)

    def test_stop_in_queue_does_not_spend_time_or_start_a_task(self):
        for search in (True,False):
            sid = self.create(search=search)
            if search:
                search_queue.enqueue(self.store,sid,0,'search')
            else:
                baseline.start(self.store,sid,0,'baseline')
            now = time.time()+7200
            with patch('blindspot.search_queue.time',return_value=now):
                search_queue.stop(self.store,sid,1,'stop')
            with self.store.connection() as db:
                self.assertEqual(remaining(db,sid,self.seconds,now),(2580,3575 if search else 3600))
            self.assertIsNone(search_queue.claim(self.store))
            self.assertIsNone(baseline.claim(self.store))

    def test_dispatcher_starts_two_baselines_during_one_search(self):
        opened, done = Event(), Event()
        seen = []
        jobs = [dict(research_id=n,id=n,kind=k) for n,k in
                [('a','search'),('b','baseline'),('c','baseline')]]
        def command(project, action, *args):
            if not jobs:
                return None
            if action == 'claim-baseline':
                self.assertTrue(opened.wait(2))
            else:
                self.assertEqual(action, 'claim')
            return jobs.pop(0)
        def run(project, job):
            seen.append(job['id'])
            if job['kind']=='search':
                opened.set()
                self.assertTrue(done.wait(4))
            elif job['id']=='c':
                done.set()
        with patch.object(dispatch_jobs,'command',command), patch.object(dispatch_jobs,'run_job',run):
            dispatch_jobs.serve('test',stop=done)
        self.assertEqual(seen,['a','b','c'])

    def test_baseline_container_does_not_take_timeout_from_search(self):
        sid = str(uuid4())
        record = dict(Image='test',Mounts=[dict(Name='volume', Type='volume', Destination='/var/lib/blindspot')])
        task = dict(seconds=60,policy=dict(seconds=self.seconds),memory_mb=512,disk_mb=128)
        with patch.object(search_worker,'time',return_value=500), patch.object(
                search_worker,'docker',side_effect=['controller',json.dumps([record]),json.dumps(task),'{}']) as docker:
            search_worker.launch(sid,'test',action='baseline',deadline=4000)
        self.assertEqual(docker.call_args.kwargs['timeout'],3500)
