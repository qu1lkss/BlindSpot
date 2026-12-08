"""Реальный HTTP-сервер, изоляция пользователей и содержимое скачанного O2."""
import base64
import hashlib
import json
from pathlib import Path
import secrets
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
from blindspot.storage import StudyStore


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
        with patch.dict("os.environ", {"BLINDSPOT_ACCESS_MODE": "accounts",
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
        for action in ("validate", "prepare", "start", "search", "stop", "freeze", "confirm"):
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
