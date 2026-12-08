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
    # Keep account metadata in a separate database from each library.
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
                CREATE TABLE IF NOT EXISTS profiles (
                    user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                    first_name TEXT NOT NULL, second_name TEXT NOT NULL,
                    birthday TEXT NOT NULL, education_status TEXT NOT NULL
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
            # Run a password derivation even for a missing user to reduce timing differences.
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
            # Refresh legacy or outdated password hashes after successful verification.
            if needs_upgrade:
                db.execute(
                    "UPDATE users SET salt=?,digest=? WHERE id=? AND digest=?",
                    (b"", _PASSWORDS.hash(password).encode(), user_id, digest),
                )
            # Give the browser the session token and store only its hash in SQLite.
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
                """SELECT u.id, u.username, u.library, p.first_name, p.second_name
                FROM sessions s JOIN users u ON u.id=s.user_id
                LEFT JOIN profiles p ON p.user_id=u.id
                WHERE s.token=? AND s.expires>?""",
                (self.key(token), time.time()),
            ).fetchone()

    # Load optional profile details separately from sign-in and session verification.
    def profile(self, user_id):
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            return db.execute(
                """SELECT first_name, second_name, birthday, education_status
                FROM profiles WHERE user_id=?""",
                (user_id,),
            ).fetchone()

    def save_profile(
        self, user_id, *, first_name, second_name, birthday, education_status
    ):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute(
                """INSERT INTO profiles(user_id, first_name, second_name, birthday, education_status)
                VALUES (?,?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET
                    first_name=excluded.first_name, second_name=excluded.second_name,
                    birthday=excluded.birthday, education_status=excluded.education_status""",
                (user_id, first_name, second_name, birthday, education_status),
            )

    def logout(self, token):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM sessions WHERE token=?", (self.key(token),))
