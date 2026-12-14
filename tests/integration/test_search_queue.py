import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from blindspot import search_queue
from blindspot.storage import StudyError, StudyStore
from blindspot.time_budget import remaining


class SearchQueueTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = StudyStore(Path(tmp.name))
        self.store.initialize()
        self.study = str(uuid4())
        self.inputs = self.store.versions / self.study / "inputs"
        self.inputs.mkdir(parents=True)
        self.policy = {"language": {"model_uri": "gpt://folder/yandexgpt-5.1"},
                       "seconds": {"total": 3600, "search": 2600}}
        (self.inputs / "policy.json").write_text(json.dumps(self.policy))
        (self.inputs / "methods.json").write_text('{"methods":[{"id":"segment"}]}')
        now = time.time()
        with self.store.connection(write=True) as db:
            db.execute("INSERT INTO research VALUES (?,?,?,0)", (self.study, "", "поиск"))
            db.execute("""INSERT INTO experiment(research_id,id,kind,status,started,finished,deadline,seed)
                          VALUES (?,?,'baseline','сохранён',?,?,?,0)""",
                       (self.study, str(uuid4()), now - 30, now - 5, now))

    def test_idempotent_search_claim_stop_and_late_result(self):
        key = str(uuid4())
        operation = search_queue.enqueue(self.store, self.study, 0, key)
        self.assertEqual(search_queue.enqueue(self.store, self.study, 0, key), operation)
        with self.assertRaises(StudyError):
            search_queue.enqueue(self.store, self.study, 1, "duplicate")
        job = search_queue.claim(self.store)
        self.assertEqual(job["id"], operation["operation_id"])
        self.assertTrue(search_queue.active(self.store, self.study, job["id"]))
        self.assertIsNone(search_queue.claim(self.store))
        with self.store.connection() as db:
            with self.assertRaises(StudyError):
                search_queue.require_idle(db, self.study)
        stopped = search_queue.stop(self.store, self.study, 1, "stop")
        self.assertEqual(stopped["stage"], "остановлена")
        self.assertEqual(stopped, search_queue.stop(self.store, self.study, 1, "stop"))
        self.assertFalse(search_queue.active(self.store, self.study, job["id"]))
        search_queue.finish(self.store, self.study, job["id"], "завершена", None)
        with self.store.connection() as db:
            self.assertEqual(search_queue.latest(db, self.study)["status"], "остановлена")
        with self.assertRaises(StudyError):
            search_queue.enqueue(self.store, self.study, 2, "again")

    def test_idle_before_search_and_between_attempts_preserves_only_unused_seconds(self):
        start = time.time() + 9*3600
        with patch('blindspot.search_queue.time', return_value=start):
            search_queue.enqueue(self.store, self.study, 0, 'start')
            job = search_queue.claim(self.store)
        self.assertAlmostEqual(job['deadline'], start+2600)
        with patch('blindspot.search_queue.time', return_value=start+500):
            search_queue.finish(self.store, self.study, job['id'], 'ошибка', 'Сбой сервиса.')
        with patch('blindspot.search_queue.time', return_value=start+86400):
            search_queue.enqueue(self.store, self.study, 1, 'continue')
            resumed = search_queue.claim(self.store)
        self.assertAlmostEqual(resumed['deadline'], start+86400+2100)

    def test_legacy_job_uses_last_recorded_activity_without_changing_the_plan_budget(self):
        now = time.time()
        with self.store.connection(write=True) as db:
            db.execute("ALTER TABLE search_job DROP COLUMN finished")
            db.execute("""INSERT INTO search_job VALUES ('old',?,'завершена',?,?,'segment',NULL,NULL)""",
                       (self.study, now, now + 2600))
            db.execute("INSERT INTO model_call VALUES (?,'call',0,NULL,NULL,?)",
                       (self.study, json.dumps(dict(task_id="old", finished=now + 500))))
        self.store.initialize()
        self.store.initialize()
        with self.store.connection() as db:
            left = remaining(db, self.study, self.policy["seconds"], now + 36000)
            self.assertAlmostEqual(left.search, 2100)
            self.assertAlmostEqual(left.total, 3075)

    def test_real_timeout_cannot_be_reset_by_waiting(self):
        search_queue.enqueue(self.store, self.study, 0, 'start')
        job = search_queue.claim(self.store)
        with patch('blindspot.search_queue.time', return_value=job['deadline'] + 36000):
            with self.store.connection(write=True) as db:
                search_queue.expire(db)
                self.assertEqual(search_queue.latest(db, self.study)["finished"], job["deadline"])
                self.assertEqual(remaining(db, self.study, self.policy["seconds"], job['deadline'] + 36000).total, 975)
            with self.assertRaisesRegex(StudyError, "Истёк срок"):
                search_queue.enqueue(self.store, self.study, 1, 'again')

    def test_old_regulation_and_elapsed_time_refuse_before_dispatch(self):
        self.policy["language"] = {"transport": "local_stdio"}
        (self.inputs / "policy.json").write_text(json.dumps(self.policy))
        with self.assertRaisesRegex(StudyError, "облачный регламент"):
            search_queue.enqueue(self.store, self.study, 0, "old")
        self.policy.update(language={"model_uri": "gpt://folder/yandexgpt-5.1"},
                           seconds={"total": 1, "search": 2})
        (self.inputs / "policy.json").write_text(json.dumps(self.policy))
        with self.assertRaisesRegex(StudyError, "Истёк срок"):
            search_queue.enqueue(self.store, self.study, 0, "late")
        self.assertIsNone(search_queue.claim(self.store))

    def test_refinement_uses_last_completed_or_requested_refinement(self):
        first, second = str(uuid4()), str(uuid4())
        with self.store.connection(write=True) as db:
            for decision, status in ((first, "completed"), (second, "rejected")):
                record = {"decision_id": decision, "status": status, "proposal": {"method": "segment"},
                          "critique": {"decision": "refine"}}
                db.execute("INSERT INTO search_receipt VALUES (?,?,?)", (self.study, decision, json.dumps(record)))
        search_queue.enqueue(self.store, self.study, 0, "next")
        job = search_queue.claim(self.store)
        self.assertEqual(job["parent"], second)
        self.assertEqual(job["method"], "segment")

    def test_only_a_successful_stop_for_this_experiment_ends_the_branch(self):
        decision, experiment = str(uuid4()), str(uuid4())
        record = {"decision_id": decision, "experiment_id": experiment, "status": "completed",
                  "proposal": {"method": "segment", "feature": "x0"}}
        with self.store.connection(write=True) as db:
            db.execute("INSERT INTO search_receipt VALUES (?,?,?)", (self.study, decision, json.dumps(record)))
        for revision, (parent, status, verdict, expected) in enumerate([
            (str(uuid4()), "ok", "stop", decision),
            (decision, "error", "stop", decision),
            (decision, "ok", "refine", decision),
            (decision, "ok", "stop", None),
        ]):
            with self.subTest(revision=revision):
                call = {"role": "result_critic", "status": status, "prompt": {"task": {"parent": parent}},
                        "response": {"decision": verdict}}
                with self.store.connection(write=True) as db:
                    db.execute("""INSERT INTO model_call(research_id,id,accounted_microrub,experiment_id,record)
                                  VALUES (?,?,0,?,?)""", (self.study, str(uuid4()), experiment, json.dumps(call)))
                key = str(uuid4())
                result = search_queue.enqueue(self.store, self.study, revision, key)
                self.assertEqual(search_queue.enqueue(self.store, self.study, revision, key), result)
                job = search_queue.claim(self.store)
                self.assertEqual(job["method"], "segment")
                self.assertEqual(job["parent"], expected)
                search_queue.finish(self.store, self.study, job["id"], "завершена", None)
