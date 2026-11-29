"""Run validated PyFEI jobs on an opted-in computer, one job at a time."""

from __future__ import annotations

import argparse
import getpass
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Event, Thread, Timer
import time

from compute_broker import BrokerError, BrokerUnavailable, SqliteBroker, SupabaseBroker


MAX_JOB_BYTES = 2 * 1024**2
MAX_RESULT_BYTES = 6 * 1024**2
MAX_RESPONSE_BYTES = MAX_RESULT_BYTES + 4096
SOLVE_TIMEOUT = 60
LEASE_SECONDS = 120
HEARTBEAT_INTERVAL = 10
POLL_INTERVAL = 4
PUBLISH_RETRIES = (1, 2, 4, 8)
_CHILD_ARG = "--solve-child"
_SOLVER_ENV = {"SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL"}
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _encode(value: dict, limit: int) -> bytes:
    try:
        raw = json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError) as error:
        raise ValueError("The compute message must contain finite JSON data.") from error
    if len(raw) > limit:
        raise ValueError("The compute message exceeds this worker's size limit.")
    return raw


def _error_message(error: Exception, fallback: str) -> str:
    message = " ".join(str(error).split()).encode("utf-8", errors="replace")
    return message[:400].decode("utf-8", errors="ignore") or fallback


def _child_env() -> dict[str, str]:
    env = {name: value for name, value in os.environ.items() if name.upper() in _SOLVER_ENV}
    env.update(dict.fromkeys(_THREAD_VARS, "1"))
    return env


def _solve_child() -> None:
    raw = sys.stdin.buffer.read(MAX_JOB_BYTES + 1)
    try:
        if not raw or len(raw) > MAX_JOB_BYTES:
            raise ValueError("The job is empty or exceeds the worker's 2 MiB input limit.")
        job = json.loads(raw.decode("utf-8"))
        if not isinstance(job, dict):
            raise ValueError("The job must be a JSON object.")
    except (ValueError, UnicodeError, RecursionError):
        reply = {"error": "Provide a valid compute job within the 2 MiB input limit."}
    else:
        from compute_protocol import solve_job

        try:
            result = solve_job(job)
            if not isinstance(result, dict):
                raise RuntimeError("The solver did not return a result object.")
            _encode(result, MAX_RESULT_BYTES)
            reply = {"result": result}
        except (ValueError, RuntimeError) as error:
            reply = {"error": _error_message(error, "The analysis could not be completed.")}
    sys.stdout.buffer.write(_encode(reply, MAX_RESPONSE_BYTES))


def _kill(process: subprocess.Popen[bytes]) -> None:
    try:
        process.kill()
    except ProcessLookupError:
        pass


def _exchange(process: subprocess.Popen[bytes], job: bytes, output: Queue) -> None:
    """Read a bounded response without blocking the parent's heartbeat or deadline."""
    try:
        with process.stdin as incoming:
            incoming.write(job)
        with process.stdout as outgoing:
            raw = outgoing.read(MAX_RESPONSE_BYTES + 1)
        output.put(raw)
    except OSError:
        output.put(b"")


def run_solver(job: dict, *, timeout: float = SOLVE_TIMEOUT, heartbeat=None) -> dict:
    """Launch the fixed solver entry point with JSON parameters and a wall limit."""
    if not isinstance(job, dict):
        raise ValueError("The job must be a JSON object.")
    if not 0 < timeout <= SOLVE_TIMEOUT:
        raise ValueError(f"The worker timeout must be within {SOLVE_TIMEOUT} seconds.")
    request = _encode(job, MAX_JOB_BYTES)
    script = Path(__file__).resolve()
    command = [sys.executable, "-E", "-s", "-B", str(script), _CHILD_ARG]
    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          cwd=script.parent, env=_child_env(), **options) as process:
        output = Queue(maxsize=1)
        expired = Event()

        def on_timeout():
            if process.poll() is None:
                expired.set()
                _kill(process)

        timer = Timer(timeout, on_timeout)
        timer.daemon = True
        timer.start()
        reader = Thread(target=_exchange, args=(process, request, output), daemon=True)
        reader.start()
        try:
            while True:
                try:
                    raw = output.get(timeout=HEARTBEAT_INTERVAL)
                    break
                except Empty:
                    if expired.is_set():
                        raise RuntimeError(f"Analysis exceeded the {timeout:g}-second worker limit.")
                    if heartbeat is not None:
                        heartbeat()
            if expired.is_set():
                raise RuntimeError(f"Analysis exceeded the {timeout:g}-second worker limit.")
            if not raw or len(raw) > MAX_RESPONSE_BYTES or process.wait(timeout=2) != 0:
                raise RuntimeError("The solver process stopped without returning a usable result.")
            try:
                reply = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeError, RecursionError) as error:
                raise RuntimeError("The solver returned an invalid compute response.") from error
            if isinstance(reply, dict) and set(reply) == {"result"} and isinstance(reply["result"], dict):
                return reply["result"]
            if isinstance(reply, dict) and set(reply) == {"error"} and isinstance(reply["error"], str):
                raise ValueError(reply["error"])
            raise RuntimeError("The solver returned an invalid compute response.")
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("The solver process did not stop after returning a result.") from error
        finally:
            timer.cancel()
            if process.poll() is None:
                _kill(process)
            process.wait()
            reader.join(timeout=2)


def _report(broker, job_id: str, token: str, outcome: dict, *, announce) -> bool:
    """Retry publishing the same outcome while the job lease is valid."""
    uncertain = False
    for delay in (*PUBLISH_RETRIES, None):
        try:
            accepted = broker.complete(job_id, token, **outcome)
            if accepted or not uncertain:
                return accepted
            # A lost response can follow a committed publication. Check before
            # telling the operator that an already-visible outcome expired.
            saved = broker.status(job_id)
            expected = "done" if "result" in outcome else "failed"
            return bool(saved and saved.get("status") == expected
                        and all(saved.get(key) == value for key, value in outcome.items()))
        except BrokerUnavailable:
            if delay is None:
                raise
            uncertain = True
            announce("Could not publish the result. Retrying without rerunning the solve.")
            time.sleep(delay)
    return False


def process_one(broker, *, timeout: float = SOLVE_TIMEOUT, announce=print) -> bool:
    """Poll once and complete one leased job, if available."""
    broker.heartbeat()
    claim = broker.claim(lease_seconds=LEASE_SECONDS)
    if claim is None:
        return False

    def heartbeat():
        try:
            broker.heartbeat()
        except BrokerUnavailable:
            announce("Worker status could not be refreshed during this solve.")

    announce("Solving a PyFEI job.")
    try:
        outcome = {"result": run_solver(claim["job"], timeout=timeout, heartbeat=heartbeat)}
    except (ValueError, RuntimeError, OSError) as error:
        message = ("The solver process could not be started." if isinstance(error, OSError)
                   else _error_message(error, "The analysis could not be completed."))
        outcome = {"error": message}

    if _report(broker, claim["id"], claim["token"], outcome, announce=announce):
        announce("Result available." if "result" in outcome else "Analysis failed. The website has the details.")
    else:
        announce("The job lease expired before the outcome could be published.")
    return True


def serve(broker, *, once: bool) -> int:
    def announce(message):
        print(message, flush=True)

    announce("PyFEI worker is ready to check for jobs.")
    failures = 0
    try:
        while True:
            try:
                processed = process_one(broker, announce=announce)
            except BrokerUnavailable:
                failures += 1
                if once or failures >= 5:
                    announce("Worker lost its broker connection. Check the connection and restart.")
                    return 1
                delay = min(20, 2**failures)
                announce(f"Broker unavailable. Retrying in {delay} seconds.")
                time.sleep(delay)
                continue
            except (BrokerError, OSError):
                announce("The broker rejected the request. Check the worker configuration and restart.")
                return 1
            failures = 0
            if once:
                return 0
            if not processed:
                time.sleep(POLL_INTERVAL)
    except KeyboardInterrupt:
        announce("PyFEI worker stopped.")
        return 0


def main(argv=None) -> int:
    args_list = sys.argv[1:] if argv is None else argv
    if args_list == [_CHILD_ARG]:
        _solve_child()
        return 0

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", type=Path, metavar="PATH", help="Use a local SQLite broker for testing.")
    parser.add_argument("--once", action="store_true", help="Check for at most one job, then exit.")
    parser.add_argument("--prompt-key", action="store_true", help="Enter the broker key in this terminal.")
    args = parser.parse_args(args_list)

    try:
        if args.sqlite is not None:
            if args.prompt_key:
                parser.error("--prompt-key applies to the cloud broker.")
            broker = SqliteBroker(args.sqlite)
        else:
            url = os.environ.get("PYFEI_COMPUTE_URL", "")
            key = os.environ.get("PYFEI_COMPUTE_KEY", "")
            if args.prompt_key:
                if not sys.stdin.isatty():
                    parser.error("Use an interactive terminal to enter the key.")
                key = getpass.getpass("PyFEI compute broker key: ")
            if not url or not key:
                parser.error("Set PYFEI_COMPUTE_URL and PYFEI_COMPUTE_KEY, or use --sqlite PATH for testing.")
            broker = SupabaseBroker(url, key)
    except (BrokerError, ValueError, OSError):
        parser.error("Could not configure the broker. Check the URL, key or SQLite path.")
    return serve(broker, once=args.once)


if __name__ == "__main__":
    raise SystemExit(main())
