"""Local account, email verification, session, and feedback storage."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
import hashlib
import hmac
import os
from pathlib import Path
import secrets
import smtplib
import sqlite3
import ssl


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
DATABASE_PATH = Path(os.getenv("VERDANT_DATABASE", PROJECT_ROOT / "instance" / "verdant.sqlite3"))
SESSION_COOKIE = "verdant_session"
SESSION_DAYS = 30
CODE_MINUTES = 10
PASSWORD_ITERATIONS = 310_000


class EmailDeliveryNotConfigured(RuntimeError):
    pass


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class _ConnectionAdapter:
    """Keep the local SQLite and hosted PostgreSQL calls behind one small API."""

    def __init__(self, connection, postgres: bool):
        self.connection = connection
        self.postgres = postgres

    def __enter__(self):
        self.connection.__enter__()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return self.connection.__exit__(exc_type, exc_value, traceback)
        finally:
            self.connection.close()

    def execute(self, statement: str, parameters=()):
        if self.postgres:
            statement = statement.replace("?", "%s")
        return self.connection.execute(statement, parameters)

    def executescript(self, script: str):
        if not self.postgres:
            return self.connection.executescript(script)
        cursor = None
        for statement in script.split(";"):
            if statement.strip():
                cursor = self.execute(statement)
        return cursor

    def commit(self):
        self.connection.commit()


def _connect() -> _ConnectionAdapter:
    if DATABASE_URL:
        import psycopg
        from psycopg.rows import dict_row

        connection = psycopg.connect(
            DATABASE_URL,
            row_factory=dict_row,
            connect_timeout=10,
        )
        return _ConnectionAdapter(connection, postgres=True)

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return _ConnectionAdapter(connection, postgres=False)


def initialize_auth_db() -> None:
    id_type = "BIGSERIAL PRIMARY KEY" if DATABASE_URL else "INTEGER PRIMARY KEY AUTOINCREMENT"
    user_id_type = "BIGINT" if DATABASE_URL else "INTEGER"
    with _connect() as connection:
        connection.executescript(
            f"""
            {"" if DATABASE_URL else "PRAGMA journal_mode=WAL;"}
            CREATE TABLE IF NOT EXISTS users (
                id {id_type},
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                verified_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS verification_codes (
                email TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                code_hash TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS feedback (
                id {id_type},
                user_id {user_id_type} NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                category TEXT NOT NULL,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )


def _password_hash(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PASSWORD_ITERATIONS)
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${salt.hex()}${digest.hex()}"


def _password_matches(password: str, encoded: str) -> bool:
    try:
        algorithm, rounds, salt_hex, digest_hex = encoded.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac(
            "sha256", password.encode(), bytes.fromhex(salt_hex), int(rounds)
        ).hex()
        return hmac.compare_digest(candidate, digest_hex)
    except (ValueError, TypeError):
        return False


def _code_hash(email: str, code: str) -> str:
    secret = os.getenv("VERDANT_CODE_SECRET", "local-verification-code-key").encode()
    return hmac.new(secret, f"{email}:{code}".encode(), hashlib.sha256).hexdigest()


def start_registration(name: str, email: str, password: str) -> tuple[str, str]:
    email = email.strip().lower()
    now = utc_now()
    code = f"{secrets.randbelow(1_000_000):06d}"
    with _connect() as connection:
        existing = connection.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if existing:
            raise ValueError("An account with this email already exists. Sign in instead.")
        connection.execute(
            """INSERT INTO verification_codes(email,name,password_hash,code_hash,expires_at,attempts,created_at)
               VALUES(?,?,?,?,?,0,?) ON CONFLICT(email) DO UPDATE SET
               name=excluded.name,password_hash=excluded.password_hash,code_hash=excluded.code_hash,
               expires_at=excluded.expires_at,attempts=0,created_at=excluded.created_at""",
            (
                email,
                name.strip(),
                _password_hash(password),
                _code_hash(email, code),
                (now + timedelta(minutes=CODE_MINUTES)).isoformat(),
                now.isoformat(),
            ),
        )
    return email, code


def resend_registration(email: str) -> tuple[str, str]:
    email = email.strip().lower()
    now = utc_now()
    with _connect() as connection:
        challenge = connection.execute(
            "SELECT name,expires_at,attempts,created_at FROM verification_codes WHERE email = ?",
            (email,),
        ).fetchone()
        if not challenge:
            raise ValueError("No active verification request was found. Start account creation again.")
        if datetime.fromisoformat(challenge["expires_at"]) < now:
            connection.execute("DELETE FROM verification_codes WHERE email = ?", (email,))
            connection.commit()
            raise ValueError("That code has expired. Start account creation again.")
        if challenge["attempts"] >= 5:
            connection.execute("DELETE FROM verification_codes WHERE email = ?", (email,))
            connection.commit()
            raise ValueError("Too many attempts. Start account creation again.")
        elapsed = (now - datetime.fromisoformat(challenge["created_at"])).total_seconds()
        if elapsed < 60:
            wait_seconds = max(1, int(60 - elapsed + 0.999))
            raise ValueError(f"Wait {wait_seconds} seconds before requesting another code.")

        code = f"{secrets.randbelow(1_000_000):06d}"
        connection.execute(
            """UPDATE verification_codes
               SET code_hash=?, expires_at=?, created_at=?
               WHERE email=?""",
            (
                _code_hash(email, code),
                (now + timedelta(minutes=CODE_MINUTES)).isoformat(),
                now.isoformat(),
                email,
            ),
        )
    return challenge["name"], code


def _deliver_verification_code(email: str, name: str, code: str) -> str:
    host = os.getenv("SMTP_HOST")
    if not host:
        raise EmailDeliveryNotConfigured("Email verification is not configured.")

    message = EmailMessage()
    message["Subject"] = "Your Verdant verification code"
    message["From"] = os.getenv("SMTP_FROM", os.getenv("SMTP_USERNAME", ""))
    message["To"] = email
    message.set_content(
        f"Hello {name},\n\nYour Verdant verification code is {code}. "
        f"It expires in {CODE_MINUTES} minutes.\n\nIf you did not request this, ignore this email."
    )
    port = int(os.getenv("SMTP_PORT", "587"))
    timeout = 15
    if os.getenv("SMTP_SSL", "false").lower() == "true":
        with smtplib.SMTP_SSL(host, port, timeout=timeout, context=ssl.create_default_context()) as server:
            _smtp_login_and_send(server, message)
    else:
        with smtplib.SMTP(host, port, timeout=timeout) as server:
            server.ehlo()
            if os.getenv("SMTP_STARTTLS", "true").lower() == "true":
                server.starttls(context=ssl.create_default_context())
                server.ehlo()
            _smtp_login_and_send(server, message)
    return "email"


def _smtp_login_and_send(server: smtplib.SMTP, message: EmailMessage) -> None:
    username = os.getenv("SMTP_USERNAME")
    if username:
        server.login(username, os.getenv("SMTP_PASSWORD", ""))
    server.send_message(message)


def verify_registration(email: str, code: str) -> tuple[dict, str]:
    email = email.strip().lower()
    now = utc_now()
    with _connect() as connection:
        challenge = connection.execute(
            "SELECT * FROM verification_codes WHERE email = ?", (email,)
        ).fetchone()
        if not challenge:
            raise ValueError("No active verification request was found. Start again to get a new code.")
        if datetime.fromisoformat(challenge["expires_at"]) < now:
            connection.execute("DELETE FROM verification_codes WHERE email = ?", (email,))
            connection.commit()
            raise ValueError("That code has expired. Start again to request a new one.")
        if challenge["attempts"] >= 5:
            connection.execute("DELETE FROM verification_codes WHERE email = ?", (email,))
            connection.commit()
            raise ValueError("Too many attempts. Start again to request a new code.")
        if not hmac.compare_digest(_code_hash(email, code), challenge["code_hash"]):
            connection.execute(
                "UPDATE verification_codes SET attempts=attempts+1 WHERE email = ?", (email,)
            )
            connection.commit()
            raise ValueError("That code does not match. Check it and try again.")
        insert_user = "INSERT INTO users(name,email,password_hash,verified_at,created_at) VALUES(?,?,?,?,?)"
        if DATABASE_URL:
            user_id = connection.execute(
                insert_user + " RETURNING id",
                (challenge["name"], email, challenge["password_hash"], now.isoformat(), now.isoformat()),
            ).fetchone()["id"]
        else:
            user_id = connection.execute(
                insert_user,
                (challenge["name"], email, challenge["password_hash"], now.isoformat(), now.isoformat()),
            ).lastrowid
        connection.execute("DELETE FROM verification_codes WHERE email = ?", (email,))
        user = connection.execute("SELECT id,name,email,verified_at,created_at FROM users WHERE id=?", (user_id,)).fetchone()
    return dict(user), create_session(int(user_id))


def authenticate(email: str, password: str) -> tuple[dict, str]:
    email = email.strip().lower()
    with _connect() as connection:
        user = connection.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    if not user or not _password_matches(password, user["password_hash"]):
        raise ValueError("Email or password is incorrect.")
    public_user = {key: user[key] for key in ("id", "name", "email", "verified_at", "created_at")}
    return public_user, create_session(int(user["id"]))


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(36)
    now = utc_now()
    with _connect() as connection:
        connection.execute("DELETE FROM sessions WHERE expires_at < ?", (now.isoformat(),))
        connection.execute(
            "INSERT INTO sessions(token_hash,user_id,expires_at,created_at) VALUES(?,?,?,?)",
            (
                hashlib.sha256(token.encode()).hexdigest(),
                user_id,
                (now + timedelta(days=SESSION_DAYS)).isoformat(),
                now.isoformat(),
            ),
        )
    return token


def get_user_for_session(token: str | None) -> dict | None:
    if not token:
        return None
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with _connect() as connection:
        row = connection.execute(
            """SELECT u.id,u.name,u.email,u.verified_at,u.created_at,s.expires_at
               FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=?""",
            (token_hash,),
        ).fetchone()
        if not row:
            return None
        if datetime.fromisoformat(row["expires_at"]) < utc_now():
            connection.execute("DELETE FROM sessions WHERE token_hash=?", (token_hash,))
            return None
        return {key: row[key] for key in ("id", "name", "email", "verified_at", "created_at")}


def delete_session(token: str | None) -> None:
    if token:
        with _connect() as connection:
            connection.execute("DELETE FROM sessions WHERE token_hash=?", (hashlib.sha256(token.encode()).hexdigest(),))


def save_feedback(user_id: int, category: str, message: str) -> None:
    with _connect() as connection:
        connection.execute(
            "INSERT INTO feedback(user_id,category,message,created_at) VALUES(?,?,?,?)",
            (user_id, category, message.strip(), utc_now().isoformat()),
        )


def list_users() -> list[dict]:
    with _connect() as connection:
        rows = connection.execute(
            "SELECT id,name,email,verified_at,created_at FROM users ORDER BY created_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]
