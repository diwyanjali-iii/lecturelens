"""Local accounts and expiring, revocable browser sessions."""

import hashlib
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path


class Accounts:
    def __init__(self, root: Path):
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.root = root
        self.path = root / "accounts.db"
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY, username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    salt BLOB NOT NULL, digest BLOB NOT NULL, library TEXT NOT NULL UNIQUE
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
                    expires INTEGER NOT NULL
                );
            """)

    @staticmethod
    def digest(password, salt):
        return hashlib.scrypt(
            password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64 * 1024**2
        )

    def register(self, username, password):
        salt = secrets.token_bytes(16)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO users(username,salt,digest,library) VALUES(?,?,?,?)",
                (username, salt, self.digest(password, salt), secrets.token_hex(16)),
            )

    def login(self, username, password):
        with closing(sqlite3.connect(self.path)) as db, db:
            row = db.execute(
                "SELECT id,salt,digest FROM users WHERE username=?", (username,)
            ).fetchone()
            digest = self.digest(password, row[1] if row else bytes(16))
            if not row or not secrets.compare_digest(digest, row[2]):
                return None
            token = secrets.token_urlsafe(32)
            db.execute("DELETE FROM sessions WHERE expires<=?", (time.time(),))
            db.execute(
                "INSERT INTO sessions VALUES (?,?,?)",
                (self.key(token), row[0], int(time.time()) + 86400 * 7),
            )
            return token

    @staticmethod
    def key(token):
        return hashlib.sha256(token.encode()).hexdigest()

    def user(self, token):
        if not token:
            return None
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            return db.execute(
                """SELECT username,library FROM sessions JOIN users ON users.id=user_id
                WHERE token=? AND expires>?""",
                (self.key(token), time.time()),
            ).fetchone()

    def logout(self, token):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM sessions WHERE token=?", (self.key(token),))
