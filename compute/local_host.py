"""Start the PyFEI web app and compute worker on this computer."""

import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def stop(process: subprocess.Popen):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--data-dir", type=Path, default=ROOT / ".pyfei-local")
    parser.add_argument("--stop", action="store_true", help="Ask this local host to stop.")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a port between 1024 and 65535.")
    data_dir = args.data_dir.resolve()
    stop_request = data_dir / f"stop-{args.port}"
    if args.stop:
        if not data_dir.is_dir():
            parser.error("No PyFEI host state exists in that data directory.")
        stop_request.touch()
        return 0
    try:
        with socket.socket() as check:
            check.bind(("127.0.0.1", args.port))
    except OSError:
        parser.error(f"Local port {args.port} is unavailable. Choose another port with --port.")
    data_dir.mkdir(parents=True, exist_ok=True)
    stop_request.unlink(missing_ok=True)
    database = data_dir / "jobs.sqlite3"
    # Keep any configured online relay credentials out of these local processes.
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYFEI_COMPUTE_")}
    env["PYFEI_COMPUTE_DB"] = str(database)
    worker = subprocess.Popen(
        [sys.executable, "-B", str(ROOT / "streamlit/compute_worker.py"), "--sqlite", str(database)],
        cwd=ROOT, env=env,
    )
    site = None
    try:
        site = subprocess.Popen(
            [sys.executable, "-B", "-m", "streamlit", "run", "streamlit/streamlit_app.py",
             "--global.developmentMode=false", "--server.address=127.0.0.1", f"--server.port={args.port}",
             "--server.headless=true", "--browser.gatherUsageStats=false"],
            cwd=ROOT, env=env,
        )
        print(f"PyFEI on this computer · http://127.0.0.1:{args.port}", flush=True)
        # Both services are owned by this command. Stop the survivor if either exits.
        while not stop_request.exists():
            if worker.poll() is not None:
                return worker.returncode or 1
            try:
                return site.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                continue
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        if site is not None:
            stop(site)
        stop(worker)
        stop_request.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
