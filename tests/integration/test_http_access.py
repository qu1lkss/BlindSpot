"""Реальный HTTP-сервер, изоляция пользователей и содержимое скачанного O2."""
import base64
import hashlib
import json
from pathlib import Path
import secrets
import shutil
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import uvicorn

from blindspot.access import assign_legacy
from blindspot.api import create_app
from blindspot.storage import StudyStore, digest
from blindspot.versions import prepare_version
from blindspot.model_budget import search_capacity
from blindspot.agent_models import apply_profile, available_profiles


class HttpAccessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        cls.accounts = root / "accounts"
        cls.accounts.mkdir()
        cls.passwords = {}
        for name in ("alice", "bob"):
            password = secrets.token_hex(32)
            (cls.accounts / name).write_text(hashlib.sha256(password.encode()).hexdigest())
            cls.passwords[name] = password
        cls.store = StudyStore(root / "data")
        cls.profiles = root / "profiles"
        cls.profiles.mkdir()
        with patch.dict("os.environ", {"BLINDSPOT_ACCESS_MODE": "accounts",
                                       "BLINDSPOT_PROFILES": str(cls.profiles),
                                       "BLINDSPOT_ACCOUNTS": str(cls.accounts)}):
            app = create_app(cls.store.directory)
        listener = socket.socket()
        cls.addClassCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        cls.url = "http://127.0.0.1:" + str(listener.getsockname()[1])
        cls.server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(target=cls.server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join, 5)
        cls.addClassCleanup(setattr, cls.server, "should_exit", True)
        deadline = time.monotonic() + 10
        while not cls.server.started:
            if time.monotonic() >= deadline or not thread.is_alive():
                raise AssertionError("Сервер не запустился.")
            time.sleep(.02)

    def http(self, path, user=None, method="GET", data=None, headers=None):
        headers = dict(headers or {})
        if user:
            raw = f"{user}:{self.passwords[user]}".encode()
            headers["Authorization"] = "Basic " + base64.b64encode(raw).decode()
        req = Request(self.url + path, data=data, method=method, headers=headers)
        try:
            res = urlopen(req, timeout=10)
        except HTTPError as error:
            res = error
        with res:
            return res.status, res.headers, res.read()

    def upload(self, user, key):
        boundary = "test-form"
        pieces = []
        for name in ("policy.json", "passport.json", "model.onnx", "methods.json", "data.csv"):
            pieces.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name.split(".")[0]}"; '
                          f'filename="{name}"\r\n\r\n{{}}\r\n')
        pieces.append(f"--{boundary}--\r\n")
        status, _, data = self.http("/studies", user, "POST", "".join(pieces).encode(), {
            "Content-Type": "multipart/form-data; boundary=" + boundary,
            "Idempotency-Key": key, "If-Match": "0",
        })
        self.assertEqual(status, 201, data)
        return json.loads(data)["id"]

    def test_owner_scope_and_downloadable_o2(self):
        status, headers, _ = self.http("/studies")
        self.assertEqual(status, 401)
        self.assertIn("Basic", headers["WWW-Authenticate"])
        self.assertEqual(self.http("/studies", headers={"X-Forwarded-User": "alice"})[0], 401)
        key = str(uuid4())
        study = self.upload("alice", key)
        self.assertEqual(self.upload("alice", key), study)
        other = self.upload("bob", key)
        self.assertNotEqual(study, other)
        path = "/studies/" + study
        for endpoint in ("", "/exports/o1", "/exports/o2", "/exports/o3", "/predictions"):
            with self.subTest(endpoint=endpoint):
                self.assertEqual(self.http(path + endpoint, "bob")[0], 404)
                self.assertEqual(self.http(path + endpoint)[0], 401)
        for action in ("validate", "prepare", "start", "search", "stop", "freeze", "confirm", "repeat"):
            self.assertEqual(self.http(path + "/" + action, "bob", "POST", b"",
                                       {"If-Match": "0", "Idempotency-Key": key})[0], 404)
        listed = json.loads(self.http("/studies", "bob")[2])["items"]
        self.assertIn(other, [r["id"] for r in listed])
        self.assertNotIn(study, [r["id"] for r in listed])

        status, headers, data = self.http(path + "/exports/o2", "alice")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get_content_type(), "application/json")
        self.assertEqual(headers["Content-Disposition"], 'attachment; filename="blindspot-o2.json"')
        self.assertEqual(headers["X-Content-SHA256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(json.loads(data)["study"], study)
        self.assertIsInstance(json.loads(data)["model_calls"], list)
        self.assertNotIn(self.passwords["alice"].encode(), data)

    def test_repeat_is_private_and_idempotent(self):
        folder = self.store.directory / "repeat-input"
        shutil.copytree("examples/binary", folder)
        study = self.store.create(folder, {p.name: digest(p) for p in folder.iterdir()},
                                  str(uuid4()), owner="alice")["id"]
        self.store.validate(study, 0, "check", lambda _: {"valid": True, "errors": []})
        prepared = prepare_version(self.store, study, 1, "prepare")
        with self.store.connection(write=True) as db:
            db.execute("UPDATE research SET stage='остановлена' WHERE id=?", (study,))
        path = "/studies/" + study + "/repeat"
        headers = {"If-Match": str(prepared["revision"]), "Idempotency-Key": str(uuid4())}
        self.assertEqual(self.http(path, "bob", "POST", b"", headers)[0], 404)
        status, _, data = self.http(path, "alice", "POST", b"", headers)
        self.assertEqual(status, 201, data)
        self.assertEqual(data, self.http(path, "alice", "POST", b"", headers)[2])
        child = json.loads(data)["id"]
        self.assertEqual(self.http("/studies/" + child, "bob")[0], 404)
        self.assertEqual(json.loads(self.http("/studies/" + child, "alice")[2])["repeat_of"], study)
        items = json.loads(self.http("/studies", "alice")[2])["items"]
        self.assertEqual([i["id"] for i in items if i.get("repeat_of") == study], [child])

    def test_repeat_updates_only_the_copy_with_the_displayed_budget(self):
        folder = self.store.directory / "budget-input"
        shutil.copytree("examples/binary", folder)
        profile = self.profiles / "qwen.json"
        self.addCleanup(profile.unlink, missing_ok=True)
        language = dict(transport="yandex_ai_studio", api="chat", prompt_version="3",
                        model_uri="gpt://fixture/qwen-test", model_version="qwen-test", max_calls=10,
                        max_tokens=4096, context_tokens=262144, retries=0, call_seconds=90,
                        temperature=0., input_rub_per_1k=.2, output_rub_per_1k=.3)
        profile.write_text(json.dumps(dict(paid=True, language=language, money_limit=100)))
        policy = folder / "policy.json"
        original = json.loads(policy.read_text())
        original.update(search_experiments=11, max_experiments=16, confirmation_experiments=5, max_candidates=5)
        policy.write_text(json.dumps(original))
        apply_profile(policy, self.profiles, available_profiles(self.profiles)[0]["id"])
        before = policy.read_bytes()
        sid = self.store.create(folder, {p.name: digest(p) for p in folder.iterdir()}, str(uuid4()), owner="alice")["id"]
        self.store.validate(sid, 0, "validate", lambda _: dict(valid=True, errors=[]))
        ready = prepare_version(self.store, sid, 1, "prepare")
        with self.store.connection(write=True) as db:
            db.execute("UPDATE research SET stage='остановлена' WHERE id=?", (sid,))
        path = "/studies/" + sid
        self.assertFalse(json.loads(self.http(path, "alice")[2]).get("repeat_budget"))
        language["max_calls"] = 50
        language["max_tokens"] = 8192
        profile.write_text(json.dumps(dict(paid=True, language=language, money_limit=150)))
        offer = json.loads(self.http(path, "alice")[2]).get("repeat_budget")
        self.assertIsNotNone(offer)
        self.assertEqual((offer["max_calls"], offer["money_limit"]), (50, 150))
        body = ("budget_profile=" + offer["id"]).encode()
        headers = {"If-Match": str(ready["revision"]), "Idempotency-Key": str(uuid4())}
        status, _, data = self.http(path + "/repeat", "alice", "POST", body, headers)
        self.assertEqual(status, 201, data)
        child = json.loads(data)["id"]
        self.assertEqual(self.http(path + "/repeat", "alice", "POST", body, headers)[2], data)
        self.assertEqual(self.http(path + "/repeat", "alice", "POST", b"", headers)[0], 409)
        root = self.store.versions / child
        updated = json.loads((root / "inputs/policy.json").read_bytes())
        self.assertEqual((updated["language"]["max_calls"], updated["money_limit"]), (50, 150))
        self.assertEqual(updated["language"]["max_tokens"], 8192)
        self.assertEqual((updated["search_experiments"], updated["max_experiments"]), (26, 31))
        self.assertEqual((updated["confirmation_experiments"], updated["max_candidates"]), (5, 5))
        self.assertEqual((self.store.versions / sid / "inputs/policy.json").read_bytes(), before)
        manifest = json.loads((root / "prepared/manifest.json").read_text())
        self.assertEqual(next(e["sha256"] for e in manifest["artifacts"] if e["path"] == "inputs/policy.json"),
                         digest(root / "inputs/policy.json"))
        with self.store.connection() as db:
            self.assertEqual(search_capacity(self.store, db, child), (50, None))
        headers["Idempotency-Key"] = str(uuid4())
        for bad in [b"21", b"0", b"-2", b"3.5"]:
            self.assertEqual(self.http(path + "/repeat", "alice", "POST",
                                       body + b"&confirmation_limit=" + bad, headers)[0], 422)
        status, _, payload = self.http(path + "/repeat", "alice", "POST",
                                       body + b"&confirmation_limit=20", headers)
        self.assertEqual(status, 201, payload)
        expanded = json.loads(payload)["id"]
        actual = json.loads((self.store.versions / expanded / "inputs/policy.json").read_bytes())
        self.assertEqual(actual, {**updated, "max_experiments": 46, "max_candidates": 20,
                                  "confirmation_experiments": 20})
        self.assertEqual(json.loads(self.http("/studies/" + expanded, "alice")[2])["confirmation_limit"], 20)
        self.assertEqual((self.store.versions / sid / "inputs/policy.json").read_bytes(), before)
        profile.write_text(json.dumps(dict(paid=True, language=language, money_limit=175)))
        headers["Idempotency-Key"] = str(uuid4())
        self.assertEqual(self.http(path + "/repeat", "alice", "POST", body, headers)[0], 409)

    def test_existing_unowned_study_requires_explicit_assignment(self):
        study = str(uuid4())
        with self.store.connection(write=True) as db:
            db.execute("INSERT INTO research VALUES (?,?,?,0)", (study, "2026-01-01", "черновик"))
        path = f"/studies/{study}/exports/o2"
        self.assertEqual(self.http(path, "alice")[0], 404)
        assign_legacy(self.store, study, "alice", self.accounts)
        self.assertEqual(self.http(path, "alice")[0], 200)
        self.assertEqual(self.http(path, "bob")[0], 404)
        with self.assertRaises(ValueError):
            assign_legacy(self.store, study, "bob", self.accounts)
