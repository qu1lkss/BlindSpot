"""Индивидуальный вход и назначение владельца архивного исследования."""
import argparse
import base64
import binascii
import hashlib
import hmac
import os
from pathlib import Path
import re

from .storage import StudyStore


def username_ok(value):
    return re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value) is not None


def authenticate(header, accounts):
    scheme, _, payload = header.partition(" ")
    if scheme.lower() != "basic" or len(payload) > 180:
        return None
    try:
        login = base64.b64decode(payload, validate=True).decode("ascii")
    except (binascii.Error, UnicodeError):
        return None
    username, _, password = login.partition(":")
    if not username_ok(username) or not re.fullmatch(r"[0-9a-f]{64}", password):
        return None
    try:
        verifier = (accounts / username).read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return None
    digest = hashlib.sha256(password.encode("ascii")).hexdigest()
    return username if hmac.compare_digest(digest, verifier) else None


def check_owner(store, study, username):
    with store.connection() as db:
        row = db.execute("""SELECT r.id FROM research r LEFT JOIN study_owner o ON r.id=o.research_id
                            WHERE r.id=? AND o.username IS ?""", (study, username)).fetchone()
    if row is None:
        from .storage import StudyError
        raise StudyError(404, "unknown_study", "Исследование не найдено.")


def assign_legacy(store, study, username, accounts):
    if not username_ok(username) or not (accounts / username).is_file():
        raise ValueError("Сначала создайте учётную запись владельца.")
    with store.connection(write=True) as db:
        store.row(db, study)
        if db.execute("SELECT 1 FROM study_owner WHERE research_id=?", (study,)).fetchone():
            raise ValueError("Владелец уже указан.")
        db.execute("INSERT INTO study_owner VALUES (?,?)", (study, username))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Назначить владельца старого исследования.")
    parser.add_argument("study")
    parser.add_argument("username")
    args = parser.parse_args()
    assign_legacy(StudyStore(Path(os.environ["BLINDSPOT_DATA"])), args.study, args.username,
                  Path(os.environ["BLINDSPOT_ACCOUNTS"]))
