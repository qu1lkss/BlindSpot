import json
from pathlib import Path
import tempfile
import time
import unittest
from uuid import uuid4

from blindspot import search_queue
from blindspot.storage import StudyError, StudyStore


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
