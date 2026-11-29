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

from cad_view import EMPTY_SELECTION, CadPreview, MeshSelection, cad_selection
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
    "Custom": (69_000.0, 0.33, 2700.0, 23.0),
}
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


def viewport(mesh: Mesh | CadPreview, result: Result | None, field: str, scale: float,
             show_edges: bool, mesh_id: str, *, edge_nodes=None) -> go.Figure:
    """Plot exterior triangles and map stress from their owning tetrahedra."""
    points = mesh.nodes if result is None else mesh.nodes + scale * result.displacement_mm
    faces = mesh.boundary_faces
    options = {"color": "#66839d", "lighting": {"ambient": 0.66, "diffuse": 0.58}}
    if result is not None and field != "Setup":
        options = {"colorscale": "Turbo", "cmin": 0, "showscale": True,
                   "lighting": {"ambient": 0.85, "diffuse": 0.25}}
        if field == "Displacement":
            options.update(intensity=np.linalg.norm(result.displacement_mm, axis=1),
                           intensitymode="vertex", colorbar={"title": {"text": "mm"}})
        else:
            options.update(intensity=result.von_mises_mpa[mesh.boundary_cells],
                           intensitymode="cell", colorbar={"title": {"text": "MPa"}})
        options["cmax"] = max(float(np.max(options["intensity"])), np.finfo(float).tiny)

    if field == "Setup":
        patches = [(mesh.fixed_faces, SUPPORT_COLOR, "Fixed support"),
                   (mesh.load_faces, LOAD_COLOR, "Loaded surface")]
        if isinstance(mesh, CadPreview):
            patches.append((mesh.focus_faces, "#7eb7ff", "Located surface"))
        taken = np.zeros(len(faces), dtype=bool)
        traces = []
        for triangles, color, label in patches:
            if len(triangles):
                available = _selected_triangles(faces, triangles) & ~taken
                taken |= available
                if available.any():
                    traces.append(section_mesh(points, faces[available], color=color, name=label,
                                               lighting={"ambient": 1}, showlegend=True))
        fig = go.Figure([section_mesh(points, faces[~taken], name="Exterior", **options), *traces])
    else:
        fig = go.Figure(section_mesh(points, faces, name="Exterior", **options))
    if show_edges:
        edges = mesh_edges(faces) if edge_nodes is None else edge_nodes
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
               "xaxis": {**axis, "title": "X / mm"}, "yaxis": {**axis, "title": "Y / mm"},
               "zaxis": {**axis, "title": "Z / mm"},
               "camera": {"eye": {"x": 1.65, "y": -1.6, "z": 1.15}}},
        uirevision=mesh_id,
    )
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
    element_columns = ["element_id", *[f"{name}_mpa" for name in STRESS_COMPONENTS], "von_mises_mpa"]
    element = np.column_stack((result.stress_mpa, result.von_mises_mpa))
    summary = {"mesh": mesh.name, "mesh_id": inputs.mesh_id, "nodes": len(mesh.nodes),
               "elements": len(mesh.tetrahedra), "element_type": f"Tet{mesh.tetrahedra.shape[1]}",
               "compute_target": inputs.target, "young_modulus_mpa": inputs.young_mpa,
               "poisson_ratio": inputs.poisson, "applied_force_n": inputs.force_n,
               "environment": environment_payload(inputs.environment),
               "support_reaction_n": result.reaction_n.tolist(),
               "max_displacement_mm": result.max_displacement_mm,
               "max_von_mises_mpa": result.max_von_mises_mpa,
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
            return MeshSelection(model, model, key, key)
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
        return MeshSelection(mesh, mesh, key, key)
    except ValueError as error:
        st.error(str(error))
        return EMPTY_SELECTION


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
        help="The final uniform temperature throughout the part.",
    )
    expansion = st.number_input(
        "Linear expansion coefficient (µm/(m·°C))", min_value=-MAX_EXPANSION_UM_PER_M_C,
        max_value=MAX_EXPANSION_UM_PER_M_C, value=reference_expansion, step=1.0, format="%.3f",
        key=f"temperature_expansion_{material}",
        help="The preset is illustrative. Use the coefficient for your material and temperature range.",
    )
    st.caption(f"Temperature change {specimen - reference:+.2f} °C. The expansion model uses constant material properties.")
    return Temperature(reference, specimen, expansion)


def environment_controls(material: str, reference_density: float, reference_expansion: float) -> Environment:
    with st.expander("Environment"):
        mode = st.selectbox("Gravity", ["Off", "Earth (−Z)", "Custom"], key="gravity_mode")
        gravity = (0.0, 0.0, 0.0)
        density = 0.0
        if mode == "Earth (−Z)":
            gravity = (0.0, 0.0, -9.80665)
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
            help="Acts normal to the loaded surfaces. Positive pushes inward. Negative pulls outward. Zero turns it off.",
        )
        temperature = temperature_controls(material, reference_expansion)
        st.caption("Set all force components to zero to solve with environment effects alone.")
    return Environment(density_kg_m3=density if any(gravity) else 0.0,
                       gravity_m_s2=gravity, pressure_kpa=pressure, temperature=temperature)


def setup():
    st.subheader("Analysis setup")
    selection = select_mesh()
    mesh = selection.model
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
    st.caption("Force is spread over the loaded surface by triangle area. The fixed surface has zero displacement.")
    environment = environment_controls(material, reference_density, reference_expansion)
    target, broker, pc_access = choose_compute()
    inputs = RunInputs(selection.job_id, young, poisson, force, target, environment)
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
        st.warning(note)
    second_order = mesh is not None and mesh.tetrahedra.shape[1] == 10
    website_limit = second_order and len(mesh.tetrahedra) > 500
    if target == "Website" and website_limit:
        st.info("The website runs up to 500 Tet10 elements. Select a coarser mesh or use your computer.")
    may_run = ((target == "Website" and not website_limit)
               or (pc_access and online and pending is None))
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


def main():
    st.set_page_config(page_title="PyFEA Workbench", page_icon="🔧", layout="wide")
    st.markdown(
        '<style>.block-container{padding-top:2.4rem}.pyfea-title{'
        'background:#101e2c;border-radius:14px;padding:1.35rem 1.65rem;color:#eff7ff;'
        'border-top:4px solid #39b9ab;margin-bottom:1.25rem}'
        '.pyfea-title h1{font-size:2rem;line-height:1.2;padding:0;margin:0 0 .4rem}'
        '.pyfea-title p{font-size:1rem;color:#c9dae9;margin:0}.pyfea-title span{'
        'font-size:.875rem;color:#7ee0d4;display:block;margin-bottom:.45rem}</style>'
        '<header class="pyfea-title"><span>LINEAR STATICS · TET4 / TET10</span>'
        '<h1>PyFEA Workbench</h1><p>Explore how a supported part responds to a steady load.</p></header>',
        unsafe_allow_html=True,
    )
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
            st.subheader("Model viewer")
            summary_mesh = mesh if mesh is not None else selection.display
            st.text(f"{summary_mesh.name}  ·  {len(summary_mesh.nodes):,} nodes  ·  "
                    f"{len(summary_mesh.tetrahedra):,} tetrahedra")
            options = ["Setup", "Displacement", "von Mises stress"] if result is not None else ["Setup"]
            field = st.radio("View field", options, index=0 if result is None else 1, horizontal=True)
            show_edges = st.checkbox("Show mesh edges", value=True)
            scale = 0.0
            if result is not None and field != "Setup" and result.max_displacement_mm > 0:
                extent = max(float(np.ptp(mesh.nodes, axis=0).max()), 1.e-12)
                recommended = min(10_000.0, max(1.0, 0.12 * extent / result.max_displacement_mm))
                scale = st.slider("Displayed deformation scale", 0.0, float(max(10, np.ceil(recommended * 2))),
                                  float(np.round(recommended, 1)), help="Scales the shape in the viewer only.")
            model_to_draw = selection.display if field == "Setup" else mesh
            plotted_result = None if field == "Setup" else result
            if plotted_result is None:
                st.plotly_chart(viewport(model_to_draw, None, field, scale, show_edges, selection.view_id),
                                width="stretch", theme=None, config={"displaylogo": False})
            else:
                edges = mesh_edges(mesh.boundary_faces) if show_edges else np.empty((0, 2), dtype=int)
                figure = viewport(mesh, result, field, scale, show_edges, selection.view_id, edge_nodes=edges)
                autoplay = st.session_state.get("playback_result") is not result
                html = playback_html(figure, mesh.nodes, scale * result.displacement_mm, edges, autoplay=autoplay)
                st.iframe(html, height=555, alt="3D analysis result playback")
                st.session_state["playback_result"] = result
                if inputs.environment.temperature is None:
                    st.caption("Playback shows 21 snapshots from zero to full applied load. The analysis is static.")
                else:
                    st.caption("Playback scales the loads and temperature change together over 21 static snapshots.")
            if field == "Setup":
                st.caption("Teal marks fixed surfaces. Amber marks loaded surfaces. Blue locates a CAD surface.")
            elif field == "von Mises stress":
                if mesh.tetrahedra.shape[1] == 10:
                    st.caption("Each colored face shows the highest corner von Mises stress of its element. "
                               "The peak metric includes interior elements.")
                else:
                    st.caption("Color shows element stress on exterior faces. The peak metric includes interior elements.")
    if mesh is not None and result is not None:
        st.subheader("Results")
        a, b, c = st.columns(3)
        a.metric("Peak displacement", f"{result.max_displacement_mm:.4g} mm")
        b.metric("Peak von Mises stress", f"{result.max_von_mises_mpa:.4g} MPa")
        c.metric("Support reaction magnitude", f"{np.linalg.norm(result.reaction_n):.4g} N")
        reaction = ", ".join(f"{value:.4g}" for value in result.reaction_n)
        st.caption(f"Support reaction (X, Y, Z) = ({reaction}) N · Free-DOF residual {result.residual_n:.3g} N")
        result_downloads(mesh, result, inputs)
    st.caption("Model assumptions · Small deformation, one uniform isotropic material, and linear elastic statics.")


if __name__ == "__main__":
    main()
