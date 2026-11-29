import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from uuid import uuid4

from compute_broker import (
    BrokerError, BrokerUnavailable, HEARTBEAT_SECONDS, MAX_HISTORY, MAX_JOB_BYTES,
    MAX_OUTSTANDING, MAX_RESULT_BYTES, QUEUE_SECONDS, QueueFull, RETENTION_SECONDS,
    SqliteBroker, SupabaseBroker,
)


class SqliteBrokerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "queue.sqlite3"
        self.queue = SqliteBroker(self.path)

    def test_heartbeat_lifecycle_and_data_cleanup(self):
        with patch("compute_broker.time.time", return_value=10.0) as clock:
            self.assertFalse(self.queue.online())
            self.queue.heartbeat()
            self.assertTrue(self.queue.online())
            identifier = self.queue.submit({"mesh": "bracket"})
            self.assertEqual(self.queue.status(identifier), {"status": "queued", "result": None, "error": None})
            claim = self.queue.claim()
            self.assertEqual(claim["id"], identifier)
            self.assertEqual(claim["job"], {"mesh": "bracket"})
            self.assertIsNone(self.queue.claim())
            self.assertFalse(self.queue.complete(identifier, str(uuid4()), result={"stress": 5}))
            self.assertEqual(self.queue.status(identifier)["status"], "running")
            self.assertTrue(self.queue.complete(identifier, claim["token"], result={"stress": 5}))
            self.assertFalse(self.queue.complete(identifier, claim["token"], error="Already finished"))
            self.assertEqual(self.queue.status(identifier), {"status": "done", "result": {"stress": 5}, "error": None})
            clock.return_value += HEARTBEAT_SECONDS + 1
            self.assertFalse(self.queue.online())
            clock.return_value += RETENTION_SECONDS
            self.assertIsNone(self.queue.status(identifier))

    def test_lease_expiry_is_terminal(self):
        with patch("compute_broker.time.time", return_value=20.0) as clock:
            identifier = self.queue.submit({"mesh": "bracket"})
            claim = self.queue.claim(lease_seconds=5)
            clock.return_value += 6
            self.assertFalse(self.queue.complete(identifier, claim["token"], result={"stress": 5}))
            self.assertEqual(self.queue.status(identifier)["status"], "failed")
            self.assertIsNone(self.queue.claim())

    def test_expired_queue_entries_release_capacity(self):
        with patch("compute_broker.time.time", return_value=20.0) as clock:
            jobs = [self.queue.submit({"mesh": index}) for index in range(MAX_OUTSTANDING)]
            with self.assertRaises(QueueFull):
                self.queue.submit({"mesh": "extra"})
            clock.return_value += QUEUE_SECONDS
            identifier = self.queue.submit({"mesh": "extra"})
            self.assertTrue(all(self.queue.status(job)["status"] == "failed" for job in jobs))
            self.assertEqual(self.queue.claim()["id"], identifier)

    def test_cap_and_claim_are_atomic_across_clients(self):
        other = SqliteBroker(self.path)

        def submit(index):
            try:
                return other.submit({"index": index})
            except QueueFull:
                return None

        with ThreadPoolExecutor(8) as pool:
            identifiers = {value for value in pool.map(submit, range(12)) if value is not None}
            claimed = [value for value in pool.map(lambda _: other.claim(), range(12)) if value is not None]
        self.assertEqual(len(identifiers), MAX_OUTSTANDING)
        self.assertEqual(len(claimed), MAX_OUTSTANDING)
        self.assertEqual({value["id"] for value in claimed}, identifiers)

    def test_history_count_and_bounds(self):
        first = None
        with patch("compute_broker.time.time", return_value=100.0) as clock:
            for _ in range(MAX_HISTORY + 1):
                identifier = self.queue.submit({"a": 1})
                first = first or identifier
                claim = self.queue.claim()
                self.assertTrue(self.queue.complete(identifier, claim["token"], error="Solve failed"))
                clock.return_value += 1
            self.assertIsNone(self.queue.status(first))
            self.assertEqual(self.queue.status(identifier)["error"], "Solve failed")
        with self.assertRaises(BrokerError):
            self.queue.submit({"raw": "x" * MAX_JOB_BYTES})
        with self.assertRaises(BrokerError):
            self.queue.submit({"raw": float("nan")})
        with self.assertRaises(BrokerError):
            self.queue.complete(identifier, claim["token"], result={"raw": "x" * MAX_RESULT_BYTES})


class SupabaseBrokerTests(unittest.TestCase):
    def test_host_and_key_validators(self):
        for url in ("http://example.supabase.co", "https://example.supabase.co:443",
                    "https://example.supabase.co.other.test", "https://example.supabase.co/rest/v1"):
            with self.assertRaises(BrokerError):
                SupabaseBroker(url, "sb_secret_test")
        with self.assertRaises(BrokerError):
            SupabaseBroker("https://example.supabase.co", "sb_publishable_test")

    def test_service_key_header_and_rpc_payloads(self):
        broker = SupabaseBroker("https://example.supabase.co/", "sb_secret_test")
        job_id, token = str(uuid4()), str(uuid4())
        job = {"test": 1, "offset": -0.0, "scale": 1e-7}
        reply = BytesIO(json.dumps({"id": job_id, "token": token, "job": json.dumps(job)}).encode())
        with patch.object(broker._opener, "open", return_value=reply) as request:
            claim = broker.claim(130)
            self.assertEqual(claim, {"id": job_id, "token": token, "job": job})
            self.assertEqual(math.copysign(1.0, claim["job"]["offset"]), -1.0)
        outgoing = request.call_args.args[0]
        self.assertEqual(outgoing.full_url, "https://example.supabase.co/rest/v1/rpc/pyfei_claim")
        self.assertEqual(outgoing.get_method(), "POST")
        self.assertEqual(outgoing.get_header("Apikey"), "sb_secret_test")
        self.assertIsNone(outgoing.get_header("Authorization"))
        self.assertEqual(json.loads(outgoing.data), {"p_lease_seconds": 130})

        with patch.object(broker._opener, "open", return_value=BytesIO(json.dumps(job_id).encode())) as request:
            self.assertEqual(broker.submit(job), job_id)
        outgoing = request.call_args.args[0]
        self.assertEqual(json.loads(outgoing.data), {"p_job": '{"test":1,"offset":-0.0,"scale":1e-07}'})

        claims = base64.urlsafe_b64encode(b'{"role": "service_role"}').decode().rstrip("=")
        legacy_key = f"a.{claims}.b"
        legacy = SupabaseBroker("https://example.supabase.co", legacy_key)
        self.assertEqual(legacy._headers["Authorization"], f"Bearer {legacy_key}")

    def test_safe_transient_and_queue_errors(self):
        broker = SupabaseBroker("https://example.supabase.co", "sb_secret_test")
        for raw_error in (URLError("response may contain confidential values"),
                          HTTPError("", 503, "service unavailable", {}, BytesIO())):
            with patch.object(broker._opener, "open", side_effect=raw_error), self.assertRaises(BrokerUnavailable) as exc:
                broker.online()
            self.assertNotIn("confidential", str(exc.exception))

        queue_error = HTTPError("", 400, "bad request", {}, BytesIO(b'{"code":"PFE01"}'))
        with patch.object(broker._opener, "open", side_effect=queue_error), self.assertRaises(QueueFull):
            broker.submit({"test": 1})


if __name__ == "__main__":
    unittest.main()
