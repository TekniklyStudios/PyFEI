"""Streamlit entry point for the PyFEA linear-statics workbench."""

import csv
from hashlib import sha256
from hmac import compare_digest
from io import StringIO
import json
import os
from typing import NamedTuple

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from pyfei_startup import workbench_imports

with workbench_imports():
    from browser_results import RESULT_FIELDS, UNIT_SYSTEMS, color_limits, contour, principal_field
    from cad_assign import face_assignment_ids
    from cad_view import (EMPTY_SELECTION, CadPreview, MeshSelection, boundary_overlay, cad_selection,
                          customize_mesh_selection, environment_face_controls)
    from compute_broker import BrokerError, SqliteBroker, SupabaseBroker
    from compute_protocol import environment_payload, job_fingerprint, make_job, parse_result
    from pyfea_solver import (
        MAX_DENSITY_KG_M3, MAX_ELEMENTS, MAX_EXPANSION_UM_PER_M_C, MAX_GRAVITY_M_S2, MAX_NODES,
        MAX_PRESSURE_KPA, MAX_REFINEMENT, MAX_TEMPERATURE_C, MAX_UPLOAD_BYTES, MIN_TEMPERATURE_C,
        STRESS_COMPONENTS, Environment, Mesh, Result, Temperature, load_mesh, make_demo, solve,
    )
    from result_playback import playback_html
    from tet10 import MAX_TET10_ELEMENTS, MAX_TET10_NODES, load_tet10_mesh, promote_mesh, solve_tet10


MATERIALS = {
    "Aluminum · illustrative": (69_000.0, 0.33, 2700.0, 23.0),
    "Steel · illustrative": (200_000.0, 0.30, 7850.0, 12.0),
    "PLA · illustrative, isotropic": (3_000.0, 0.35, 1240.0, 68.0),
    "Fused silica · illustrative": (72_700.0, 0.16, 2201.0, 0.52),
    "Custom": (69_000.0, 0.33, 2700.0, 23.0),
}
GRAVITY_PRESETS = {"Earth (−Z)": 9.80665, "Mars (−Z)": 3.71, "Moon (−Z)": 1.62, "Neptune (−Z)": 11.15}
LIMIT_OPTIONS = ("Off", "Yield strength (von Mises)", "Tensile strength (principal stress)")
SUPPORT_COLOR = "#49cfc7"
LOAD_COLOR = "#ffb866"


class RunInputs(NamedTuple):
    """Compare input values across Streamlit's script reruns."""

    mesh_id: str
    young_mpa: float
    poisson: float
    force_n: tuple[float, float, float]
    target: str
    environment: Environment
    validation_name: str | None = None


class PendingRun(NamedTuple):
    job_id: str
    inputs: RunInputs
    fingerprint: str


def setting(name):
    value = os.environ.get(name)
    if value is not None:
        return value
    try:
        return st.secrets.get(name, "")
    except FileNotFoundError:
        return ""


def choose_compute():
    local_db = os.environ.get("PYFEI_COMPUTE_DB")
    url = setting("PYFEI_COMPUTE_URL") if not local_db else ""
    if not local_db and not url:
        return "Website", None, False
    target = st.radio("Compute on", ["Website", "Your computer"], index=1 if local_db else 0,
                      horizontal=True, key="compute_target")
    if target == "Website":
        return target, None, False
    if local_db:
        try:
            return target, SqliteBroker(local_db), True
        except (BrokerError, OSError, ValueError):
            st.warning("The local job queue is unavailable.")
            return target, None, False

    access = setting("PYFEI_COMPUTE_ACCESS_CODE")
    key = setting("PYFEI_COMPUTE_KEY")
    if not isinstance(access, str) or len(access) < 20 or not key:
        st.warning("PC compute needs a configured relay and access code.")
        return target, None, False

    # Keep the configured passphrase on the server. Clear the typed password
    # as soon as the form callback checks it.
    access_digest = sha256(access.encode("utf-8")).hexdigest()
    if st.session_state.get("compute_access") != access_digest:
        def unlock():
            candidate = st.session_state.pop("compute_passphrase", "")
            st.session_state["compute_access"] = (
                access_digest if compare_digest(candidate.encode("utf-8"), access.encode("utf-8")) else None
            )

        with st.form("unlock_pc_compute"):
            st.text_input("PC compute access code", type="password", key="compute_passphrase")
            st.form_submit_button("Unlock PC compute", on_click=unlock)
        if "compute_access" in st.session_state:
            st.warning("That access code did not match.")
        return target, None, False

    if st.button("Lock PC compute"):
        for name in ("compute_access", "pending_run", "accepted_run"):
            st.session_state.pop(name, None)
        st.rerun()
    try:
        return target, SupabaseBroker(url, key), True
    except (BrokerError, ValueError):
        st.warning("The PC compute relay settings are invalid.")
        return target, None, False


@st.fragment(run_every=3)
def track_pc_run(broker, pending: PendingRun, inputs: RunInputs, mesh: Mesh | None):
    """Refresh the signed-in browser's status without rerunning the viewport."""
    try:
        state = broker.status(pending.job_id)
    except BrokerError:
        st.warning("The relay is temporarily unavailable. This page will try again.")
        return
    if state and state["status"] in ("queued", "running"):
        st.info("Waiting for your computer…" if state["status"] == "queued"
                else "Your computer is solving this model…")
        return

    st.session_state.pop("pending_run", None)
    if state and state["status"] == "done":
        if inputs == pending.inputs and mesh is not None:
            try:
                result = parse_result(state["result"], pending.fingerprint, mesh)
                if mesh.tetrahedra.shape[1] == 10 and result.max_principal_stress_mpa is None:
                    raise ValueError("This Tet10 result came from an older PC worker. Update and restart the worker for the new stress fields.")
                st.session_state["accepted_run"] = (inputs, result)
            except ValueError as error:
                st.session_state["pc_notice"] = str(error)
        else:
            st.session_state["pc_notice"] = "The prior solve finished. Run again for the current setup."
    elif state and state.get("error"):
        st.session_state["pc_notice"] = state["error"]
    else:
        st.session_state["pc_notice"] = "The prior compute job expired. Run again when your computer is online."
    st.rerun()


def section_mesh(points, faces, **options):
    return go.Mesh3d(
        x=points[:, 0], y=points[:, 1], z=points[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        flatshading=True, hoverinfo="skip", **options,
    )


def mesh_edges(faces):
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    return np.unique(np.sort(edges, axis=1), axis=0)


def mesh_lines(points, edges):
    segments = np.full((len(edges), 3, 3), np.nan)
    segments[:, :2, :] = points[edges]
    return segments.reshape(-1, 3)


def _selected_triangles(faces, selected):
    keys = set(map(tuple, np.sort(selected, axis=1)))
    return np.fromiter((tuple(face) in keys for face in np.sort(faces, axis=1)), bool, len(faces))


def assignment_groups(mesh):
    support = "Prescribed displacement" if isinstance(mesh, Mesh) and mesh.prescribed_dofs else "Fixed support"
    groups = [(mesh.fixed_faces, SUPPORT_COLOR, support), (mesh.load_faces, LOAD_COLOR, "Loaded surface")]
    if isinstance(mesh, CadPreview):
        groups = [(mesh.focus_faces, "#7eb7ff", "Located boundary"), *groups,
                  (mesh.pressure_faces, "#cf93ff", "Pressure"),
                  (mesh.specimen_faces, "#fc7676", "Specimen temperature"),
                  (mesh.reference_faces, "#9ec6ee", "Reference temperature")]
    return [(triangles, color, label) for triangles, color, label in groups if triangles is not None and len(triangles)]


def viewport(points, faces, edges, units, view_id, *, groups=(), field_data=None, bounds=None) -> go.Figure:
    """Plot exterior triangles and map stress from their owning tetrahedra."""
    options = {"color": "#66839d", "lighting": {"ambient": 0.66, "diffuse": 0.58}}
    if field_data is not None:
        intensity, association, unit, signed, limits = field_data
        vmin, vmax, low, high = limits
        ticks = sorted({vmin, vmax} | ({0.0} if signed else set())) if low != high else [low]
        options = {"colorscale": "RdBu_r" if signed else "Turbo", "cmin": vmin, "cmax": vmax,
                   "intensity": intensity, "intensitymode": association, "showscale": True,
                   "colorbar": {"title": {"text": unit}, "tickvals": ticks, "tickformat": ".4~g"},
                   "lighting": {"ambient": 0.85, "diffuse": 0.25}}

    if groups:
        taken = np.zeros(len(faces), dtype=bool)
        traces = []
        for triangles, color, label in groups:
            available = _selected_triangles(faces, triangles) & ~taken
            taken |= available
            if available.any():
                traces.append(section_mesh(points, faces[available], color=color, name=label,
                                           lighting={"ambient": 1}, showlegend=True))
        fig = go.Figure([section_mesh(points, faces[~taken], name="Exterior", **options), *traces])
    else:
        fig = go.Figure(section_mesh(points, faces, name="Exterior", **options))
    if len(edges):
        lines = mesh_lines(points, edges)
        fig.add_trace(go.Scatter3d(x=lines[:, 0], y=lines[:, 1], z=lines[:, 2],
                                   mode="lines", line={"color": "#a9becd", "width": 1},
                                   hoverinfo="skip", showlegend=False))
    axis = {"showbackground": True, "backgroundcolor": "#132436", "gridcolor": "#304459",
            "zerolinecolor": "#536b83", "color": "#c6d6e5"}
    fig.update_layout(
        height=495, margin={"l": 0, "r": 0, "t": 8, "b": 0},
        paper_bgcolor="#101e2c", font={"color": "#e3edf6"},
        legend={"orientation": "h", "x": 0.02, "y": 0.02, "bgcolor": "#101e2c"},
        scene={"aspectmode": "data", "bgcolor": "#101e2c",
               "xaxis": {**axis, "title": f"X / {units.length}"}, "yaxis": {**axis, "title": f"Y / {units.length}"},
               "zaxis": {**axis, "title": f"Z / {units.length}"},
               "camera": {"eye": {"x": 1.65, "y": -1.6, "z": 1.15}}},
        uirevision=view_id,
    )
    if bounds is not None:
        lower, upper = bounds
        pad = 0.04 * float(np.max(upper - lower))
        ranges = [(float(lo - pad), float(hi + pad)) for lo, hi in zip(lower, upper)]
        fig.update_scenes(xaxis_range=ranges[0], yaxis_range=ranges[1], zaxis_range=ranges[2])
    return fig


def csv_file(columns, rows):
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(columns)
    for index, row in enumerate(rows):
        writer.writerow([index, *row])
    return stream.getvalue()


def result_downloads(mesh: Mesh, result: Result, inputs: RunInputs):
    nodal = np.column_stack((mesh.nodes, result.displacement_mm,
                             np.linalg.norm(result.displacement_mm, axis=1)))
    node_columns = ["node_id", "x_mm", "y_mm", "z_mm", "ux_mm", "uy_mm", "uz_mm", "displacement_mm"]
    element_columns = ["element_id", *[f"{name}_mpa" for name in STRESS_COMPONENTS], "von_mises_mpa",
                       "maximum_principal_mpa", "equivalent_elastic_strain_mm_per_mm"]
    element = np.column_stack((result.stress_mpa, result.von_mises_mpa, principal_field(result),
                               result.von_mises_mpa / inputs.young_mpa))
    fixed_face_ids, load_face_ids = face_assignment_ids(mesh)
    summary = {"mesh": mesh.name, "mesh_id": inputs.mesh_id, "nodes": len(mesh.nodes),
               "elements": len(mesh.tetrahedra), "element_type": f"Tet{mesh.tetrahedra.shape[1]}",
               "compute_target": inputs.target, "young_modulus_mpa": inputs.young_mpa,
               "poisson_ratio": inputs.poisson, "applied_force_n": inputs.force_n,
               "environment": environment_payload(inputs.environment),
               "fixed_face_ids": fixed_face_ids, "load_face_ids": load_face_ids,
               "prescribed_displacements": mesh.prescribed_dofs,
               "support_reaction_n": result.reaction_n.tolist(),
               "max_displacement_mm": result.max_displacement_mm,
               "max_von_mises_mpa": result.max_von_mises_mpa,
               "maximum_principal_mpa": float(principal_field(result).max()),
               "max_equivalent_elastic_strain": result.max_von_mises_mpa / inputs.young_mpa,
               "validation_preset": inputs.validation_name,
               "free_dof_residual_n": result.residual_n}
    a, b, c = st.columns(3)
    a.download_button("Node CSV", csv_file(node_columns, nodal), "pyfea-nodes.csv", "text/csv", on_click="ignore")
    b.download_button("Stress CSV", csv_file(element_columns, element), "pyfea-stress.csv", "text/csv", on_click="ignore")
    c.download_button("Run JSON", json.dumps(summary, indent=2, allow_nan=False),
                      "pyfea-run.json", "application/json", on_click="ignore")


def select_mesh():
    order = st.radio("Element", ["Tet4", "Tet10"], horizontal=True, key="element_order")
    source = st.radio("Mesh source", ["Example", "Upload CAD", "Upload mesh JSON"], horizontal=True)
    if source == "Upload CAD":
        return cad_selection(order)
    if source == "Example":
        name = st.selectbox("Example geometry", ["Bracket", "Cantilever"])
        limit = 2 if order == "Tet10" and name == "Bracket" else MAX_REFINEMENT
        refinement = st.select_slider("Mesh refinement", list(range(1, limit + 1)),
                                      value=1 if order == "Tet10" else 2)
        try:
            mesh = make_demo(name, refinement)
            model = promote_mesh(mesh) if order == "Tet10" else mesh
            key = f"{order}:{name}:{refinement}"
            return customize_mesh_selection(MeshSelection(model, model, key, key))
        except ValueError as error:
            st.error(str(error))
            return EMPTY_SELECTION

    payload = st.file_uploader(f"{order} mesh", type=["json"], help="See the README for the mesh format.",
                               max_upload_size=MAX_UPLOAD_BYTES // (1024 * 1024))
    nodes, elements = (MAX_TET10_NODES, MAX_TET10_ELEMENTS) if order == "Tet10" else (MAX_NODES, MAX_ELEMENTS)
    st.caption(f"Zero-based mesh IDs. Limits are {MAX_UPLOAD_BYTES // 2**20} MiB, "
               f"{nodes:,} nodes and {elements:,} tetrahedra.")
    if payload is None:
        return EMPTY_SELECTION
    try:
        raw = payload.getvalue()
        mesh = load_tet10_mesh(raw) if order == "Tet10" else load_mesh(raw)
        key = f"{order}:{sha256(raw).hexdigest()}"
        return customize_mesh_selection(MeshSelection(mesh, mesh, key, key))
    except ValueError as error:
        st.error(str(error))
        return EMPTY_SELECTION


def select_validation(order):
    from validation_controls import validation_inputs
    from validation_presets import VALIDATION_PRESETS, make_validation_preset

    name = st.selectbox("Validation preset", tuple(VALIDATION_PRESETS), key="validation_preset")
    preset = VALIDATION_PRESETS[name]
    with st.popover("* About this test"):
        st.markdown(f"**{name}**")
        st.write(preset.description)
        st.markdown("**Why it matters**")
        st.write(preset.importance)
        st.markdown("**Solver limits**")
        st.write(preset.limitations)
    st.latex(preset.equation)
    lowest = 2 if name == "Pure shear" else 1
    highest = 2 if order == "Tet10" else MAX_REFINEMENT
    refinement = (st.select_slider("Validation mesh refinement", range(lowest, highest + 1), value=min(2, highest),
                                  key=f"validation_refinement:{order}:{name}") if lowest < highest else lowest)
    inputs = validation_inputs(name, MATERIALS)
    run = make_validation_preset(name, order, refinement, inputs=inputs)
    view_key = f"validation:{order}:{name}:{refinement}"
    revision = sha256(repr(inputs).encode("utf-8")).hexdigest()
    return MeshSelection(run.mesh, run.mesh, f"{view_key}:{revision}", view_key), name, run


def temperature_controls(material: str, reference_expansion: float) -> Temperature | None:
    if not st.checkbox("Enable temperature change", key="temperature_enabled"):
        return None
    left, right = st.columns(2)
    reference = left.number_input(
        "Reference (°C)", min_value=MIN_TEMPERATURE_C, max_value=MAX_TEMPERATURE_C,
        value=20.0, step=1.0, format="%.2f", key="temperature_reference_c",
        help="The temperature at which the model has zero thermal strain.",
    )
    specimen = right.number_input(
        "Specimen (°C)", min_value=MIN_TEMPERATURE_C, max_value=MAX_TEMPERATURE_C,
        value=20.0, step=1.0, format="%.2f", key="temperature_specimen_c",
        help="The specimen temperature used throughout the part or prescribed on selected surfaces.",
    )
    expansion = st.number_input(
        "Linear expansion coefficient (µm/(m·°C))", min_value=-MAX_EXPANSION_UM_PER_M_C,
        max_value=MAX_EXPANSION_UM_PER_M_C, value=reference_expansion, step=1.0, format="%.3f",
        key=f"temperature_expansion_{material}",
        help="The preset is illustrative. Use the coefficient for your material and temperature range.",
    )
    st.caption(f"Temperature change {specimen - reference:+.2f} °C. The expansion model uses constant material properties.")
    return Temperature(reference, specimen, expansion)


def environment_controls(selection, material: str, reference_density: float, reference_expansion: float) -> Environment:
    with st.expander("Environment"):
        mode = st.selectbox("Gravity", ["Off", *GRAVITY_PRESETS, "Custom"], key="gravity_mode")
        gravity = (0.0, 0.0, 0.0)
        density = 0.0
        if mode in GRAVITY_PRESETS:
            gravity = (0.0, 0.0, -GRAVITY_PRESETS[mode])
            st.caption(f"{gravity[2]:g} m/s² along Z")
        elif mode == "Custom":
            gravity = tuple(column.number_input(
                f"Gravity {axis} (m/s²)", min_value=-MAX_GRAVITY_M_S2, max_value=MAX_GRAVITY_M_S2,
                value=default, step=0.1, format="%.5f", key=f"gravity_{axis.lower()}",
            ) for column, axis, default in zip(st.columns(3), "XYZ", (0.0, 0.0, -9.80665)))
        if mode != "Off":
            density = st.number_input(
                "Material density (kg/m³)", min_value=0.01, max_value=MAX_DENSITY_KG_M3,
                value=reference_density, step=10.0, format="%.2f", key=f"environment_density_{material}",
                help="Gravity acts on the entire solid. The density starts at the selected material’s illustrative value.",
            )
        pressure = st.number_input(
            "Pressure difference (kPa)", min_value=-MAX_PRESSURE_KPA, max_value=MAX_PRESSURE_KPA,
            value=0.0, step=1.0, format="%.3f", key="environment_pressure_kpa",
            help="Acts normal to the selected pressure surfaces, using the force surfaces by default. "
                 "Positive pressure pushes inward. Negative pulls outward. Zero turns it off.",
        )
        temperature = temperature_controls(material, reference_expansion)
        st.caption("Set all force components to zero to solve with environment effects alone.")
        environment = Environment(density_kg_m3=density if any(gravity) else 0.0,
                                  gravity_m_s2=gravity, pressure_kpa=pressure, temperature=temperature)
        return environment_face_controls(selection, environment)


def general_inputs(selection):
    st.markdown("**Material**")
    material = st.selectbox("Material preset", list(MATERIALS))
    reference_e, reference_nu, reference_density, reference_expansion = MATERIALS[material]
    a, b = st.columns(2)
    if material == "Custom":
        young = a.number_input("Young’s modulus (MPa)", min_value=0.01, max_value=1.0e7,
                               value=reference_e, format="%.2f")
        poisson = b.number_input("Poisson ratio", min_value=-0.95, max_value=0.48,
                                 value=reference_nu, step=0.01, format="%.2f")
    else:
        young, poisson = reference_e, reference_nu
        a.caption(f"Young’s modulus · {young:,.0f} MPa")
        b.caption(f"Poisson ratio · {poisson:g}")
    st.markdown("**Total applied force**")
    force = tuple(column.number_input(f"F{axis} (N)", min_value=-1.0e6, max_value=1.0e6,
                                      value=default, step=1.0, format="%.2f")
                  for column, axis, default in zip(st.columns(3), "xyz", (0.0, 0.0, -100.0)))
    st.caption("Force is distributed by area over the loaded triangles. Fixed nodes have zero displacement.")
    environment = environment_controls(selection, material, reference_density, reference_expansion)
    return young, poisson, force, environment


def setup():
    st.subheader("Analysis setup")
    mode = st.radio("Workflow", ["Build a model", "Validation presets"], horizontal=True, key="workflow")
    validation_name = None
    if mode == "Validation presets":
        order = st.radio("Element", ["Tet4", "Tet10"], horizontal=True, key="validation_order")
        selection, validation_name, run = select_validation(order)
        young, poisson, force, environment = run.young_mpa, run.poisson, run.force_n, run.environment
    else:
        selection = select_mesh()
        young, poisson, force, environment = general_inputs(selection)
    mesh = selection.model
    target, broker, pc_access = choose_compute()
    inputs = RunInputs(selection.job_id, young, poisson, force, target, environment, validation_name)
    pending = st.session_state.get("pending_run")
    online = False
    if pc_access and pending is None:
        try:
            online = broker.online()
        except BrokerError:
            st.warning("The PC compute relay is unavailable.")
        else:
            st.caption("Your computer is online." if online else "Start your computer’s worker, then check again.")
            if not online:
                st.button("Check worker")
    note = st.session_state.pop("pc_notice", None)
    if note:
        st.error(note)
    second_order = mesh is not None and mesh.tetrahedra.shape[1] == 10
    website_limit = second_order and len(mesh.tetrahedra) > 500
    if target == "Website" and website_limit:
        st.info("The website runs up to 500 Tet10 elements. Select a coarser mesh or use your computer.")
    may_run = ((target == "Website" and not website_limit)
               or (pc_access and online and pending is None))
    if may_run and mesh is not None and validation_name is None:
        if not len(mesh.fixed_faces) and not mesh.prescribed_dofs:
            st.warning("Select at least one fixed surface or triangle to restrain the part.")
            may_run = False
        elif any(force) and not len(mesh.load_faces):
            st.warning("Select a loaded surface or triangle for the applied force, or set the force to zero.")
            may_run = False
    if st.button("Run analysis", type="primary", width="stretch", disabled=mesh is None or not may_run):
        st.session_state.pop("accepted_run", None)
        try:
            if target == "Website":
                with st.spinner("Solving linear equilibrium…"):
                    engine = solve_tet10 if second_order else solve
                    result = engine(mesh, young, poisson, force, environment=environment)
                    st.session_state["accepted_run"] = (inputs, result)
            else:
                job = make_job(mesh, young, poisson, force, environment=environment)
                fingerprint = job_fingerprint(job)
                pending = PendingRun(broker.submit(job), inputs, fingerprint)
                st.session_state["pending_run"] = pending
        except (ValueError, RuntimeError) as error:
            st.error(str(error))
    if pending and pc_access:
        track_pc_run(broker, pending, inputs, mesh)
    elif pending:
        st.caption("Switch to your computer to see the pending job.")
    return selection, inputs


def section_geometry(mesh, units):
    from cutaway_view import cutaway
    from section_view import plane_section

    mode = st.selectbox("Section display", ("Filled cutaway", "Unfilled cutaway", "Thin slice"),
                        help="Filled shows the cut surfaces. Unfilled leaves the opening visible. Thin slice shows only the plane.")
    first_axis, first_position = st.columns(2)
    axis = "XYZ".index(first_axis.selectbox("Normal axis", tuple("XYZ")))
    fraction = first_position.slider("Position across part (%)", 0, 100, 50)
    lower, upper = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)

    def coordinate(direction, percent):
        return float(lower[direction] + (upper[direction] - lower[direction]) * percent / 100)

    cut = coordinate(axis, fraction)
    st.caption(f"Reference plane · {'XYZ'[axis]} = {cut * units.length_factor:.4g} {units.length}")
    if mode == "Thin slice":
        return plane_section(mesh, axis, cut), False

    # The first plane removes its high side by default. A second plane limits
    # removal to where the two discarded half-spaces overlap.
    flip = st.checkbox("Flip cut side", value=axis == 1, key=f"cut_flip:{axis}")
    second_axis = second_cut = None
    second_flip = False
    if st.checkbox("Remove a quadrant", value=True, help="Remove material only where both cut sides overlap."):
        direction, position = st.columns(2)
        options = tuple(item for item in "XYZ" if item != "XYZ"[axis])
        second_axis = "XYZ".index(direction.selectbox("Second normal axis", options))
        second_cut = coordinate(second_axis, position.slider("Second position across part (%)", 0, 100, 50))
        second_flip = st.checkbox("Flip second cut side", value=second_axis == 1,
                                  key=f"second_cut_flip:{second_axis}")
        st.caption(f"Second plane · {'XYZ'[second_axis]} = {second_cut * units.length_factor:.4g} {units.length}")
    return cutaway(mesh, axis, cut, keep_positive=flip, filled=mode == "Filled cutaway", second_axis=second_axis,
                   second_coordinate_mm=second_cut, second_keep_positive=second_flip), True


def cutaway_groups(groups, section, mesh):
    shell = section.source_face_ids >= 0
    exterior = mesh.boundary_faces[section.source_face_ids[shell]]
    clipped = section.triangles[shell]
    patches = [(clipped[_selected_triangles(exterior, triangles)], color, label)
               for triangles, color, label in groups]
    patches.append((section.triangles[~shell], "#91aebf", "Section face"))
    return patches


def show_view(selection, result, inputs, units):
    st.subheader("Model viewer")
    mesh = selection.model
    display = boundary_overlay(selection, inputs.environment)
    summary = mesh if mesh is not None else display
    st.text(f"{summary.name}  ·  {len(summary.nodes):,} nodes  ·  {len(summary.tetrahedra):,} tetrahedra")
    options = ["Setup", *RESULT_FIELDS] if result is not None else ["Setup"]
    field = st.selectbox("View field", options, index=0 if result is None else 1)
    left, right = st.columns(2)
    show_edges = left.checkbox("Show mesh edges", value=True)
    view = right.selectbox("View geometry", ("Exterior", "Cross-section"), disabled=mesh is None)
    if mesh is None:
        view = "Exterior"
    active_result = None if field == "Setup" else result
    model = mesh if active_result is not None or view == "Cross-section" else display
    scale = 0.0
    if active_result is not None and result.max_displacement_mm > 0:
        extent = max(float(np.ptp(mesh.nodes, axis=0).max()), 1e-12)
        recommended = min(10_000.0, max(1.0, 0.12 * extent / result.max_displacement_mm))
        scale = st.slider("Displayed deformation scale", 0.0, float(max(10, np.ceil(recommended * 2))),
                          float(np.round(recommended, 1)), help="Scales the shape in the viewer only.")
    points, faces = model.nodes, model.boundary_faces
    offsets = None if active_result is None else result.displacement_mm
    owners = None if active_result is None else mesh.boundary_cells
    section = bounds = None
    is_cutaway = False
    if view == "Cross-section":
        section, is_cutaway = section_geometry(mesh, units)
        if is_cutaway:
            bounds = np.array([mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)]) * units.length_factor
        points, faces, owners = section.points, section.triangles, section.triangle_cells
        if not len(faces):
            st.info("Nothing is visible at this cut position. Move the section toward the part.")
            return
        if offsets is not None:
            offsets = section.interpolate(offsets)

    edges = np.empty((0, 2), dtype=int)
    if is_cutaway:
        edges = (np.unique(np.vstack((section.edges, section.cap_edges)), axis=0) if show_edges else section.cap_edges)
    elif show_edges:
        edges = section.edges if section is not None else mesh_edges(faces)
    points = points * units.length_factor
    view_id = f"{selection.view_id}:{view}:{units.length}"
    if active_result is None:
        groups = assignment_groups(display) if section is None or is_cutaway else []
        if len(groups) > 1 and any(label in {"Pressure", "Specimen temperature", "Reference temperature"}
                                   for _, _, label in groups):
            inspect = st.selectbox("Highlight assignment", ("All assignments", *(group[2] for group in groups)))
            if inspect != "All assignments":
                groups = [group for group in groups if group[2] in ("Located boundary", inspect)]
        if is_cutaway:
            groups = cutaway_groups(groups, section, mesh)
        fig = viewport(points, faces, edges, units, view_id, groups=groups, bounds=bounds)
        if view == "Exterior" and selection.pick_enabled:
            from boundary_picker import show_pickable_chart

            show_pickable_chart(fig, selection)
        else:
            st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})
        return
    field_data = contour(field, result, inputs.young_mpa, units, offsets, owners)
    values, association, unit, signed = field_data
    visible_values = values[np.unique(faces)] if association == "vertex" else values
    limits = color_limits(visible_values, signed)
    offsets = offsets * (scale * units.length_factor)
    figure = viewport(points + offsets, faces, edges, units, view_id, field_data=(*field_data, limits))
    autoplay = st.session_state.get("playback_result") is not result
    st.iframe(playback_html(figure, points, offsets, edges, autoplay=autoplay, bounds=bounds),
              height=555, alt="3D analysis result playback")
    st.session_state["playback_result"] = result
    _, _, low, high = limits
    st.caption(f"Range at 100% · Low {low:.4g} {unit} · High {high:.4g} {unit}")
    if inputs.environment.temperature is None:
        st.caption("21 snapshots show the static response as the prescribed conditions go from 0% to 100%.")
    else:
        st.caption("21 snapshots scale the loads and temperature change together.")


def show_strength_check(result, units):
    with st.expander("Material strength check"):
        check = st.selectbox("Compare stress with", LIMIT_OPTIONS)
        if check == "Off":
            return
        key = f"strength_limit_display_{units.stress}"
        default = st.session_state.get("strength_limit_mpa", 0.0) * units.stress_factor

        def remember_limit():
            st.session_state["strength_limit_mpa"] = st.session_state[key] / units.stress_factor

        strength = st.number_input(f"Material limit ({units.stress})", min_value=0.0, value=default, step=1.0,
                                   key=key, on_change=remember_limit,
                                   help="Enter a measured or specified limit for your material and condition.")
        if not strength:
            st.info("Enter a positive material limit to check the full-load stress.")
            return
    yielding = check == LIMIT_OPTIONS[1]
    stress = result.max_von_mises_mpa if yielding else float(principal_field(result).max())
    stress *= units.stress_factor
    if stress > strength:
        criterion = "yield strength" if yielding else "tensile strength"
        st.error(f"Stress exceeds {criterion}. Peak {stress:.4g} {units.stress} exceeds your limit of "
                 f"{strength:.4g} {units.stress}. The elastic result cannot predict behavior beyond that limit.")
    else:
        st.success(f"Peak {stress:.4g} {units.stress} is within the entered limit of {strength:.4g} {units.stress}.")


def show_validation_results(name, mesh, result, inputs, units):
    from validation_presets import validation_comparisons

    checks = validation_comparisons(name, mesh, result, inputs.young_mpa, inputs.poisson,
                                    inputs.force_n, inputs.environment)
    if checks:
        st.markdown("**Analytical comparison**")
        conversion = {"mm": (units.length_factor, units.length), "N": (units.force_factor, units.force),
                      "MPa": (units.stress_factor, units.stress), "mm/mm": (1e6, "µε")}
        rows = []
        for check in checks:
            factor, unit = conversion.get(check.unit, (1.0, check.unit))
            rows.append({"Quantity": check.label, "Model": f"{check.actual * factor:.5g}",
                         "Equation": f"{check.expected * factor:.5g}", "Unit": unit, "Comparison": check.note})
        st.table(rows)


def main():
    st.set_page_config(page_title="PyFEA Workbench", page_icon="🔧", layout="wide")
    st.html("<style>.block-container{padding-top:2.7rem}</style>")
    view, controls = st.columns([2.15, 1], gap="medium")
    with controls:
        with st.container(border=True):
            selection, inputs = setup()
    mesh = selection.model
    accepted = st.session_state.get("accepted_run")
    if accepted is not None and accepted[0] != inputs:
        st.session_state.pop("accepted_run", None)
        accepted = None
    result = accepted[1] if accepted is not None else None
    if result is None:
        st.session_state.pop("playback_result", None)

    with view:
        if selection.display is None:
            st.info("Upload a geometry file, open a mesh, or select an example.")
        else:
            units = UNIT_SYSTEMS[st.selectbox("Display units", tuple(UNIT_SYSTEMS))]
            show_view(selection, result, inputs, units)
    if mesh is not None and result is not None:
        st.subheader("Results")
        a, b, c = st.columns(3)
        a.metric("Peak displacement", f"{result.max_displacement_mm * units.length_factor:.4g} {units.length}")
        b.metric("Peak von Mises stress", f"{result.max_von_mises_mpa * units.stress_factor:.4g} {units.stress}")
        c.metric("Support reaction magnitude", f"{np.linalg.norm(result.reaction_n) * units.force_factor:.4g} {units.force}")
        reaction = ", ".join(f"{value * units.force_factor:.4g}" for value in result.reaction_n)
        residual = result.residual_n * units.force_factor
        st.caption(f"Support reaction (X, Y, Z) = ({reaction}) {units.force} · Free-DOF residual {residual:.3g} {units.force}")
        if inputs.validation_name is not None:
            show_validation_results(inputs.validation_name, mesh, result, inputs, units)
        show_strength_check(result, units)
        st.caption("CSV and JSON downloads use mm, N, and MPa.")
        result_downloads(mesh, result, inputs)


if __name__ == "__main__":
    main()
