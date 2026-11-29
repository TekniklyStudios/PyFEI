"""Store bounded compute jobs for a polling worker on the owner's computer."""

from __future__ import annotations

import base64
from contextlib import closing, contextmanager
import json
from pathlib import Path
import re
import sqlite3
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import UUID, uuid4


MAX_JOB_BYTES = 2 * 1024 * 1024
MAX_RESULT_BYTES = 6 * 1024 * 1024
MAX_OUTSTANDING = 3
MAX_HISTORY = 24
MAX_ERROR_BYTES = 512
QUEUE_SECONDS = 15 * 60
RETENTION_SECONDS = 60 * 60
HEARTBEAT_SECONDS = 35
STATUSES = {"queued", "running", "done", "failed"}


class BrokerError(RuntimeError):
    """Report a broker error without printing credentials or job data."""


class QueueFull(BrokerError):
    """The owner already has the maximum number of outstanding jobs."""


class BrokerUnavailable(BrokerError):
    """The broker encountered a transient connection or availability problem."""


def _json_bytes(value: object) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (ValueError, TypeError, OverflowError, RecursionError) as error:
        raise BrokerError("Compute data must be finite, valid JSON.") from error


def _document(value: dict, limit: int, name: str) -> str:
    if not isinstance(value, dict):
        raise BrokerError(f"The compute {name} must be a JSON object.")
    data = _json_bytes(value)
    if len(data) > limit:
        raise BrokerError(f"The compute {name} exceeds {limit // 2**20} MiB.")
    return data.decode("utf-8")


def _uuid(value: str) -> str:
    if not isinstance(value, str):
        raise BrokerError("Invalid compute job identifier.")
    try:
        return str(UUID(value))
    except ValueError as error:
        raise BrokerError("Invalid compute job identifier.") from error


def _lease(value: int) -> int:
    if type(value) is not int or not 5 <= value <= 3600:
        raise BrokerError("The worker lease must be between 5 and 3600 seconds.")
    return value


def _completion(result: dict | None, error: str | None) -> tuple[str, str | None]:
    if (result is None) == (error is None):
        raise BrokerError("Provide either a result or an error for a completed job.")
    if error is not None:
        if not isinstance(error, str) or not error.strip():
            raise BrokerError("A failed job requires a nonempty error message.")
        try:
            if len(error.encode("utf-8")) > MAX_ERROR_BYTES:
                raise BrokerError("The compute error message is too long.")
        except UnicodeError as failure:
            raise BrokerError("The compute error message must be valid UTF-8.") from failure
        return "failed", None
    return "done", _document(result, MAX_RESULT_BYTES, "result")


class SqliteBroker:
    """Use a shared database file for two processes on the same computer."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        with self._transaction() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, job TEXT, status TEXT NOT NULL,
                    created REAL NOT NULL, token TEXT, lease REAL, finished REAL,
                    result TEXT, error TEXT
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS worker (
                    id INTEGER PRIMARY KEY CHECK (id = 1), seen REAL NOT NULL
                )
            """)

    @contextmanager
    def _transaction(self):
        try:
            with closing(sqlite3.connect(self.path, timeout=10)) as connection, connection:
                connection.row_factory = sqlite3.Row
                # A write transaction serializes cap checks, claims and lease expiry.
                connection.execute("BEGIN IMMEDIATE")
                yield connection
        except sqlite3.Error as error:
            raise BrokerError("The local compute database is unavailable.") from error

    @staticmethod
    def _expire(connection, now):
        connection.execute(
            """UPDATE jobs SET status='failed', finished=?, job=NULL, error='The queued job expired.'
               WHERE status='queued' AND created<=?""",
            (now, now - QUEUE_SECONDS),
        )
        connection.execute(
            """UPDATE jobs SET status='failed', finished=?, token=NULL, lease=NULL, job=NULL,
                       error='The computer did not finish before its job lease expired.'
               WHERE status='running' AND lease<=?""",
            (now, now),
        )
        connection.execute("DELETE FROM jobs WHERE finished<=?", (now - RETENTION_SECONDS,))

    @staticmethod
    def _trim(connection):
        connection.execute(
            """DELETE FROM jobs WHERE id IN (
                SELECT id FROM jobs WHERE finished IS NOT NULL
                ORDER BY finished DESC, id DESC LIMIT -1 OFFSET ?
            )""",
            (MAX_HISTORY,),
        )

    def submit(self, job: dict) -> str:
        body = _document(job, MAX_JOB_BYTES, "job")
        identifier = str(uuid4())
        with self._transaction() as connection:
            now = time.time()
            self._expire(connection, now)
            count = connection.execute("SELECT count(*) FROM jobs WHERE finished IS NULL").fetchone()[0]
            if count >= MAX_OUTSTANDING:
                raise QueueFull("The PC compute queue is full. Wait for a job to finish.")
            connection.execute(
                "INSERT INTO jobs (id, job, status, created) VALUES (?, ?, 'queued', ?)",
                (identifier, body, now),
            )
            self._trim(connection)
        return identifier

    def claim(self, lease_seconds: int = 120) -> dict | None:
        lease_seconds = _lease(lease_seconds)
        with self._transaction() as connection:
            now = time.time()
            self._expire(connection, now)
            self._trim(connection)
            row = connection.execute(
                "SELECT id, job FROM jobs WHERE status='queued' ORDER BY created, id LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            token = str(uuid4())
            connection.execute("UPDATE jobs SET status='running', token=?, lease=? WHERE id=?",
                               (token, now + lease_seconds, row["id"]))
            return {"id": row["id"], "token": token, "job": json.loads(row["job"])}

    def complete(self, id: str, token: str, *, result: dict | None = None,
                 error: str | None = None) -> bool:
        identifier, token = _uuid(id), _uuid(token)
        status, body = _completion(result, error)
        with self._transaction() as connection:
            now = time.time()
            self._expire(connection, now)
            cursor = connection.execute(
                """UPDATE jobs SET status=?, finished=?, result=?, error=?, token=NULL, lease=NULL, job=NULL
                   WHERE id=? AND status='running' AND token=?""",
                (status, now, body, error, identifier, token),
            )
            self._trim(connection)
            return cursor.rowcount == 1

    def status(self, id: str) -> dict | None:
        identifier = _uuid(id)
        with self._transaction() as connection:
            self._expire(connection, time.time())
            self._trim(connection)
            row = connection.execute("SELECT status, result, error FROM jobs WHERE id=?",
                                     (identifier,)).fetchone()
            if row is None:
                return None
            return {"status": row["status"], "result": json.loads(row["result"]) if row["result"] else None,
                    "error": row["error"]}

    def heartbeat(self) -> None:
        with self._transaction() as connection:
            now = time.time()
            self._expire(connection, now)
            self._trim(connection)
            connection.execute(
                "INSERT INTO worker VALUES(1, ?) ON CONFLICT(id) DO UPDATE SET seen=excluded.seen", (now,)
            )

    def online(self) -> bool:
        with self._transaction() as connection:
            row = connection.execute("SELECT seen FROM worker WHERE id=1").fetchone()
            return row is not None and row["seen"] >= time.time() - HEARTBEAT_SECONDS


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward a service key to a redirected endpoint.
        return None


def _legacy_service_key(key: str) -> bool:
    if not re.fullmatch(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+", key):
        return False
    metadata = key.split(".")[1]
    try:
        claims = json.loads(base64.urlsafe_b64decode(metadata + "=" * (-len(metadata) % 4)))
    except (ValueError, UnicodeError, RecursionError):
        return False
    # This gate detects a copied anonymous key. Supabase verifies the signature.
    return isinstance(claims, dict) and claims.get("role") == "service_role"


class SupabaseBroker:
    """Call private, service-role-only RPCs on a hosted Supabase project."""

    def __init__(self, url: str, key: str):
        try:
            address = urlsplit(url.strip())
        except (AttributeError, ValueError) as error:
            raise BrokerError("Enter the Supabase project HTTPS URL.") from error
        if (address.scheme != "https" or not re.fullmatch(r"[a-z0-9-]+\.supabase\.co", address.netloc)
                or address.path not in {"", "/"} or address.query or address.fragment):
            raise BrokerError("Enter the hosted Supabase project URL as https://PROJECT.supabase.co.")
        if not isinstance(key, str) or len(key) > 4096:
            raise BrokerError("Enter a Supabase server secret key.")
        key = key.strip()
        legacy = _legacy_service_key(key)
        if not legacy and not re.fullmatch(r"sb_secret_[A-Za-z0-9_-]+", key):
            raise BrokerError("Use a Supabase secret key or legacy service_role key on this server.")
        self._endpoint = f"https://{address.netloc}/rest/v1/rpc/pyfei_"
        self._headers = {"apikey": key, "Content-Type": "application/json", "Accept": "application/json"}
        if legacy:
            self._headers["Authorization"] = f"Bearer {key}"
        self._opener = build_opener(_NoRedirect())

    def _rpc(self, name: str, parameters: dict):
        request = Request(self._endpoint + name, data=_json_bytes(parameters),
                          headers=self._headers, method="POST")
        limit = MAX_RESULT_BYTES + 64 * 1024
        try:
            with self._opener.open(request, timeout=12) as response:
                raw = response.read(limit + 1)
        except HTTPError as error:
            with closing(error):
                if error.code in (400, 409):
                    try:
                        fault = json.loads(error.read(8192))
                    except (ValueError, OSError):
                        fault = None
                    if isinstance(fault, dict) and fault.get("code") == "PFE01":
                        raise QueueFull("The PC compute queue is full. Wait for a job to finish.") from None
                if error.code in (401, 403):
                    raise BrokerError("Supabase denied access. Check the server key and broker permissions.") from None
                if error.code == 404:
                    raise BrokerError("The Supabase broker is missing. Apply compute/supabase.sql to the project.") from None
                if error.code in (429, 502, 503, 504):
                    raise BrokerUnavailable("The Supabase broker is temporarily unavailable.") from None
                raise BrokerError(f"The Supabase broker returned HTTP {error.code}.") from None
        except (URLError, OSError):
            raise BrokerUnavailable("Could not reach the Supabase broker.") from None
        if len(raw) > limit:
            raise BrokerError("The Supabase broker response exceeds the data limit.")
        try:
            return json.loads(raw)
        except (ValueError, RecursionError):
            raise BrokerError("The Supabase broker returned an invalid response.") from None

    def submit(self, job: dict) -> str:
        body = _document(job, MAX_JOB_BYTES, "job")
        # Preserve the exact job through Postgres. JSONB objects can change
        # number representations such as negative zero before hashing.
        return _uuid(self._rpc("submit", {"p_job": body}))

    def claim(self, lease_seconds: int = 120) -> dict | None:
        claim = self._rpc("claim", {"p_lease_seconds": _lease(lease_seconds)})
        if claim is None:
            return None
        if (not isinstance(claim, dict) or not {"job", "id", "token"} <= claim.keys()
                or not isinstance(claim["job"], str)):
            raise BrokerError("The Supabase broker returned an invalid job claim.")
        try:
            job = json.loads(claim["job"])
        except (ValueError, RecursionError):
            raise BrokerError("The Supabase broker returned an invalid job claim.") from None
        _document(job, MAX_JOB_BYTES, "job")
        return {"id": _uuid(claim["id"]), "token": _uuid(claim["token"]), "job": job}

    def complete(self, id: str, token: str, *, result: dict | None = None,
                 error: str | None = None) -> bool:
        _completion(result, error)
        return self._boolean(self._rpc("complete", {"p_id": _uuid(id), "p_token": _uuid(token),
                                                     "p_result": result, "p_error": error}))

    def status(self, id: str) -> dict | None:
        status = self._rpc("status", {"p_id": _uuid(id)})
        if status is None:
            return None
        if (not isinstance(status, dict) or not isinstance(status.get("status"), str)
                or status["status"] not in STATUSES):
            raise BrokerError("The Supabase broker returned an invalid job status.")
        data, error = status.get("result"), status.get("error")
        if status["status"] == "done":
            _completion(data, None)
        elif status["status"] == "failed":
            _completion(None, error)
        return {"status": status["status"], "result": data, "error": error}

    def heartbeat(self) -> None:
        self._boolean(self._rpc("heartbeat", {}))

    def online(self) -> bool:
        return self._boolean(self._rpc("online", {}))

    @staticmethod
    def _boolean(value) -> bool:
        if type(value) is not bool:
            raise BrokerError("The Supabase broker returned an invalid response.")
        return value
