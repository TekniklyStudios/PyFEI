"""Check the local worker's process boundary and broker handoff."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from compute_broker import BrokerUnavailable, SqliteBroker
from compute_protocol import job_fingerprint, make_job, parse_result
from compute_worker import _child_env, process_one, run_solver
from pyfea_solver import Environment, Temperature, make_demo
from tet10 import promote_mesh


def demo_job():
    return make_job(make_demo("Cantilever", 1), 69_000.0, 0.33, [0, 0, -100])


class ComputeWorkerTests(unittest.TestCase):
    def test_solver_environment_excludes_credentials_and_import_override(self):
        with patch.dict(os.environ, {
            "PYFEI_COMPUTE_URL": "https://example.supabase.co",
            "PYFEI_COMPUTE_KEY": "broker-key",
            "GITHUB_TOKEN": "another-key",
            "PYTHONPATH": "other-source",
            "OPENBLAS_NUM_THREADS": "16",
        }):
            env = _child_env()
        for name in ("PYFEI_COMPUTE_URL", "PYFEI_COMPUTE_KEY", "GITHUB_TOKEN", "PYTHONPATH"):
            self.assertNotIn(name, env)
        self.assertEqual(env["OPENBLAS_NUM_THREADS"], "1")
        self.assertIn("PATH", {name.upper() for name in env})

    def test_invalid_and_oversized_jobs_are_rejected(self):
        with self.assertRaises(ValueError):
            run_solver({})
        with self.assertRaisesRegex(ValueError, "size limit"):
            run_solver({"oversized": "A" * (2 * 1024**2)})

    def test_child_is_terminated_at_its_wall_limit(self):
        with self.assertRaisesRegex(RuntimeError, "worker limit"):
            run_solver(demo_job(), timeout=0.001)

    def test_retry_reuses_the_existing_result(self):
        broker = Mock()
        broker.claim.return_value = {"id": "job-id", "token": "lease-token", "job": {}}
        broker.complete.side_effect = [BrokerUnavailable("temporary failure"), True]
        with patch("compute_worker.run_solver", return_value={"checked": True}) as solver, \
             patch("compute_worker.time.sleep"):
            self.assertTrue(process_one(broker, announce=Mock()))
        self.assertEqual(solver.call_count, 1)
        first, second = broker.complete.call_args_list
        self.assertEqual(first, second)
        self.assertEqual(second.kwargs, {"result": {"checked": True}})

    def test_result_published_before_network_loss_is_recognized(self):
        broker = Mock()
        broker.claim.return_value = {"id": "job-id", "token": "lease-token", "job": {}}
        broker.complete.side_effect = [BrokerUnavailable("response lost"), False]
        broker.status.return_value = {"status": "done", "result": {"checked": True}, "error": None}
        announce = Mock()
        with patch("compute_worker.run_solver", return_value={"checked": True}), \
             patch("compute_worker.time.sleep"):
            self.assertTrue(process_one(broker, announce=announce))
        broker.status.assert_called_once_with("job-id")
        self.assertEqual(announce.call_args.args, ("Result available.",))

    def test_processes_a_job_through_sqlite_and_subprocess(self):
        # Some managed Windows test environments restrict their default TEMP.
        with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix="worker-test-") as directory:
            broker = SqliteBroker(Path(directory) / "jobs.db")
            linear = make_demo("Cantilever", 1)
            for mesh in (linear, promote_mesh(linear)):
                with self.subTest(nodes_per_cell=mesh.tetrahedra.shape[1]):
                    job = make_job(mesh, 69_000.0, 0.33, [0, 0, -100])
                    job_id = broker.submit(job)
                    self.assertTrue(process_one(broker, announce=Mock()))
                    saved = broker.status(job_id)
                    self.assertEqual(saved["status"], "done", saved.get("error"))
                    result = parse_result(saved["result"], job_fingerprint(job), mesh)
                    self.assertAlmostEqual(result.reaction_n[2], 100.0, places=6)
                    self.assertGreater(result.max_displacement_mm, 0)
            self.assertFalse(process_one(broker, announce=Mock()))

    def test_environment_survives_the_worker_boundary(self):
        mesh = promote_mesh(make_demo("Cantilever", 1))
        environment = Environment(density_kg_m3=2500.0, gravity_m_s2=(0.0, 0.0, -10.0), pressure_kpa=50.0)
        job = make_job(mesh, 69_000.0, 0.33, [0.0, 0.0, 0.0], environment=environment)
        baseline = make_job(mesh, 69_000.0, 0.33, [0.0, 0.0, 0.0])
        self.assertNotIn("environment", baseline)
        self.assertNotEqual(job_fingerprint(job), job_fingerprint(baseline))
        result = parse_result(run_solver(job), job_fingerprint(job), mesh)
        self.assertAlmostEqual(result.reaction_n[0], 50e-3 * 24 * 12)
        self.assertAlmostEqual(result.reaction_n[2], 2500 * 100 * 24 * 12 * 1e-9 * 10)

        job["environment"]["gravity_m_s2"] = [True, 0.0, 0.0]
        with self.assertRaisesRegex(ValueError, "supported range"):
            run_solver(job)

    def test_temperature_survives_the_worker_boundary(self):
        mesh = promote_mesh(make_demo("Cantilever", 1))
        temperature = Temperature(reference_c=20.0, specimen_c=70.0, expansion_um_per_m_c=12.0)
        environment = Environment(temperature=temperature)
        job = make_job(mesh, 1000.0, 0.0, [0.0, 0.0, 0.0], environment=environment)
        result = parse_result(run_solver(job), job_fingerprint(job), mesh)
        self.assertAlmostEqual(result.displacement_mm[mesh.load_faces[3::4], 0].mean(), 0.06)
        self.assertGreater(result.max_von_mises_mpa, 0.0)

        job["environment"]["temperature"]["specimen_c"] = True
        with self.assertRaisesRegex(ValueError, "supported range"):
            run_solver(job)


if __name__ == "__main__":
    unittest.main()
