"""Validated, versioned data exchanged between PyFEI and the compute worker."""

from hashlib import sha256
import json
import numpy as np

from pyfea_solver import (
    MAX_DENSITY_KG_M3, MAX_ELEMENTS, MAX_EXPANSION_UM_PER_M_C, MAX_GRAVITY_M_S2, MAX_PRESSURE_KPA,
    MAX_TEMPERATURE_C, MIN_TEMPERATURE_C, Environment, Mesh, Result, Temperature, _face_indices, load_mesh, solve,
)
from tet10 import load_tet10_mesh, solve_tet10


COMPUTE_PROTOCOL_VERSION = 1
MAX_JOB_BYTES = 2 * 1024**2
MAX_RESULT_BYTES = 6 * 1024**2


def json_bytes(value, limit):
    try:
        data = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    except (ValueError, TypeError, RecursionError) as error:
        raise ValueError("Compute data must contain valid, finite JSON values.") from error
    if len(data) > limit:
        raise ValueError(f"Compute data exceeds the {limit // (1024**2)} MiB limit.")
    return data


def mesh_payload(mesh: Mesh):
    payload = {"name": mesh.name, "units": "mm", "nodes": mesh.nodes.tolist(),
               "tetrahedra": mesh.tetrahedra.tolist(), "fixed_nodes": mesh.fixed_nodes.tolist(),
               "load_nodes": mesh.load_nodes.tolist()}
    if mesh.face_selection is not None:
        payload["fixed_face_ids"], payload["load_face_ids"] = map(list, mesh.face_selection)
    if mesh.prescribed_dofs:
        payload["prescribed_dofs"] = [list(row) for row in mesh.prescribed_dofs]
    return payload


def environment_payload(environment: Environment):
    """Use the same explicit SI inputs in queued jobs and run summaries."""
    payload = {"density_kg_m3": environment.density_kg_m3,
               "gravity_m_s2": list(environment.gravity_m_s2),
               "pressure_kpa": environment.pressure_kpa}
    if environment.pressure_faces is not None:
        payload["pressure_faces"] = list(environment.pressure_faces)
    if environment.temperature is not None:
        temperature = environment.temperature
        payload["temperature"] = {"reference_c": temperature.reference_c,
                                  "specimen_c": temperature.specimen_c,
                                  "expansion_um_per_m_c": temperature.expansion_um_per_m_c}
        if temperature.specimen_faces is not None or temperature.reference_faces is not None:
            payload["temperature"].update(specimen_faces=list(temperature.specimen_faces or ()),
                                          reference_faces=list(temperature.reference_faces or ()))
    return payload


def make_job(mesh: Mesh, young_mpa: float, poisson: float, force_n, *,
             environment: Environment = Environment()):
    job = {"version": COMPUTE_PROTOCOL_VERSION, "order": 1 if mesh.tetrahedra.shape[1] == 4 else 2,
           "mesh": mesh_payload(mesh), "young_mpa": young_mpa, "poisson": poisson,
           "force_n": list(force_n)}
    if environment != Environment():
        job["environment"] = environment_payload(environment)
    return job


def job_fingerprint(job):
    return sha256(json_bytes(job, MAX_JOB_BYTES)).hexdigest()


def finite_number(value, minimum, maximum):
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise ValueError("Compute job includes a number outside the supported range.")
    return float(value)


def _parse_temperature(payload):
    keys = {"reference_c", "specimen_c", "expansion_um_per_m_c"}
    if not isinstance(payload, dict) or set(payload) not in (keys, keys | {"specimen_faces", "reference_faces"}):
        raise ValueError("Compute job requires reference and specimen temperatures and an expansion coefficient.")
    return Temperature(
        reference_c=finite_number(payload["reference_c"], MIN_TEMPERATURE_C, MAX_TEMPERATURE_C),
        specimen_c=finite_number(payload["specimen_c"], MIN_TEMPERATURE_C, MAX_TEMPERATURE_C),
        expansion_um_per_m_c=finite_number(payload["expansion_um_per_m_c"],
                                           -MAX_EXPANSION_UM_PER_M_C, MAX_EXPANSION_UM_PER_M_C),
        specimen_faces=_face_indices(payload["specimen_faces"], 4 * MAX_ELEMENTS, "Specimen temperature surfaces")
        if "specimen_faces" in payload else None,
        reference_faces=_face_indices(payload["reference_faces"], 4 * MAX_ELEMENTS, "Reference temperature surfaces")
        if "reference_faces" in payload else None,
    )


def _parse_environment(payload):
    keys = {"density_kg_m3", "gravity_m_s2", "pressure_kpa"}
    if not isinstance(payload, dict) or not keys <= payload.keys() <= keys | {"temperature", "pressure_faces"}:
        raise ValueError("Compute job requires density, XYZ gravity and pressure for its environment.")
    gravity = payload["gravity_m_s2"]
    if not isinstance(gravity, list) or len(gravity) != 3:
        raise ValueError("Compute job requires three gravity components.")
    return Environment(
        density_kg_m3=finite_number(payload["density_kg_m3"], 0.0, MAX_DENSITY_KG_M3),
        gravity_m_s2=tuple(finite_number(value, -MAX_GRAVITY_M_S2, MAX_GRAVITY_M_S2) for value in gravity),
        pressure_kpa=finite_number(payload["pressure_kpa"], -MAX_PRESSURE_KPA, MAX_PRESSURE_KPA),
        temperature=_parse_temperature(payload["temperature"]) if "temperature" in payload else None,
        pressure_faces=_face_indices(payload["pressure_faces"], 4 * MAX_ELEMENTS, "Pressure surfaces")
        if "pressure_faces" in payload else None,
    )


def solve_job(job):
    """Run the requested linear-static Tet4 or Tet10 operation on numeric data."""
    keys = {"version", "order", "mesh", "young_mpa", "poisson", "force_n"}
    if not isinstance(job, dict) or set(job) not in (keys, keys | {"environment"}):
        raise ValueError("Unsupported compute job format.")
    if type(job["version"]) is not int or job["version"] != COMPUTE_PROTOCOL_VERSION:
        raise ValueError("This job requires a different compute worker version.")
    order = job["order"]
    if type(order) is not int or order not in (1, 2):
        raise ValueError("Select Tet4 or Tet10.")
    fingerprint = job_fingerprint(job)
    young = finite_number(job["young_mpa"], 0.01, 1.0e7)
    poisson = finite_number(job["poisson"], -0.95, 0.49)
    force = job["force_n"]
    if not isinstance(force, list) or len(force) != 3:
        raise ValueError("Compute job requires a three-component force vector.")
    force = [finite_number(value, -1.0e6, 1.0e6) for value in force]
    environment = _parse_environment(job["environment"]) if "environment" in job else Environment()
    raw = json_bytes(job["mesh"], MAX_JOB_BYTES)
    if order == 1:
        result = solve(load_mesh(raw), young, poisson, force, environment=environment)
    else:
        result = solve_tet10(load_tet10_mesh(raw), young, poisson, force, environment=environment)
    payload = {"version": COMPUTE_PROTOCOL_VERSION, "job_sha256": fingerprint,
               "displacement_mm": result.displacement_mm.tolist(), "stress_mpa": result.stress_mpa.tolist(),
               "von_mises_mpa": result.von_mises_mpa.tolist(), "reaction_n": result.reaction_n.tolist(),
               "residual_n": result.residual_n}
    if result.max_principal_stress_mpa is not None:
        payload["max_principal_stress_mpa"] = result.max_principal_stress_mpa.tolist()
    json_bytes(payload, MAX_RESULT_BYTES)
    return payload


def parse_result(payload, fingerprint: str, mesh: Mesh) -> Result:
    """Validate a result against the submitted job identity and mesh shapes."""
    keys = {"version", "job_sha256", "displacement_mm", "stress_mpa", "von_mises_mpa", "reaction_n", "residual_n"}
    if (not isinstance(payload, dict) or set(payload) not in (keys, keys | {"max_principal_stress_mpa"})
            or type(payload["version"]) is not int or payload["version"] != COMPUTE_PROTOCOL_VERSION
            or payload["job_sha256"] != fingerprint):
        raise ValueError("Compute result does not match the submitted job.")

    def array(key, shape):
        try:
            value = np.asarray(payload[key], dtype=np.float64)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError("The compute worker returned an invalid result array.") from error
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError("The compute result fields do not match the mesh.")
        return value

    displacement = array("displacement_mm", (len(mesh.nodes), 3))
    stress = array("stress_mpa", (len(mesh.tetrahedra), 6))
    equivalent = array("von_mises_mpa", (len(mesh.tetrahedra),))
    reactions = array("reaction_n", (3,))
    residual = finite_number(payload["residual_n"], 0.0, np.finfo(float).max)
    principal = array("max_principal_stress_mpa", (len(mesh.tetrahedra),)) if "max_principal_stress_mpa" in payload else None
    if np.any(equivalent < 0.0):
        raise ValueError("Compute result has invalid stress or equilibrium data.")
    return Result(displacement_mm=displacement, stress_mpa=stress, von_mises_mpa=equivalent,
                  reaction_n=reactions, residual_n=residual, max_principal_stress_mpa=principal)
