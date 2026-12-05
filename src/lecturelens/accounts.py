"""Local accounts and expiring, revocable browser sessions."""

import hashlib
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

ATTEMPT_WINDOW = 300
ACCOUNT_ATTEMPT_LIMIT = 5
CLIENT_ATTEMPT_LIMIT = 50
_PASSWORDS = PasswordHasher()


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
                CREATE TABLE IF NOT EXISTS login_limits (
                    key TEXT PRIMARY KEY, expires INTEGER NOT NULL, count INTEGER NOT NULL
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
        digest = _PASSWORDS.hash(password).encode()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO users(username,salt,digest,library) VALUES(?,?,?,?)",
                (username, b"", digest, secrets.token_hex(16)),
            )

    def reserve_login(self, username, host):
        """Reserve an attempt before hashing to bound concurrent login retries."""
        now = int(time.time())
        keys = (
            (self.key("account:" + username.casefold()), ACCOUNT_ATTEMPT_LIMIT),
            (self.key("client:" + host), CLIENT_ATTEMPT_LIMIT),
        )
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM login_limits WHERE expires<=?", (now,))
            retry = 0
            for key, limit in keys:
                row = db.execute(
                    "SELECT expires,count FROM login_limits WHERE key=?", (key,)
                ).fetchone()
                if row and row[1] >= limit:
                    retry = max(retry, row[0] - now)
            if retry:
                return retry
            db.executemany(
                """INSERT INTO login_limits VALUES (?, ?, 1)
                   ON CONFLICT(key) DO UPDATE SET count=count+1""",
                ((key, now + ATTEMPT_WINDOW) for key, _ in keys),
            )
            return 0

    def login(self, username, password):
        with closing(sqlite3.connect(self.path)) as db, db:
            row = db.execute(
                "SELECT id,salt,digest FROM users WHERE username=? COLLATE NOCASE",
                (username,),
            ).fetchone()
            if not row:
                self.digest(password, bytes(16))
                return None
            user_id, salt, digest = row
            if digest.startswith(b"$argon2"):
                try:
                    _PASSWORDS.verify(digest, password)
                except (InvalidHashError, VerificationError):
                    return None
                needs_upgrade = _PASSWORDS.check_needs_rehash(digest)
            else:
                if not secrets.compare_digest(self.digest(password, salt), digest):
                    return None
                needs_upgrade = True
            if needs_upgrade:
                db.execute(
                    "UPDATE users SET salt=?,digest=? WHERE id=? AND digest=?",
                    (b"", _PASSWORDS.hash(password).encode(), user_id, digest),
                )
            token = secrets.token_urlsafe(32)
            now = int(time.time())
            db.execute("DELETE FROM sessions WHERE expires<=?", (now,))
            db.execute(
                "INSERT INTO sessions VALUES (?,?,?)",
                (self.key(token), user_id, now + 86400 * 7),
            )
            db.execute(
                "DELETE FROM login_limits WHERE key=?",
                (self.key("account:" + username.casefold()),),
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
