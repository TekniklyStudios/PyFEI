"""Streamlit entry point for the PyFEA linear-statics workbench."""

import csv
from hashlib import sha256
from io import StringIO
import json
from typing import NamedTuple

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from pyfea_solver import (
    MAX_ELEMENTS, MAX_NODES, MAX_REFINEMENT, MAX_UPLOAD_BYTES,
    STRESS_COMPONENTS, Mesh, Result, load_mesh, make_demo, solve,
)


MATERIALS = {
    "Aluminum · illustrative": (69_000.0, 0.33),
    "Steel · illustrative": (200_000.0, 0.30),
    "PLA · illustrative, isotropic": (3_000.0, 0.35),
    "Custom": (69_000.0, 0.33),
}
SUPPORT_COLOR = "#49cfc7"
LOAD_COLOR = "#ffb866"


class RunInputs(NamedTuple):
    """Compare input values across Streamlit's script reruns."""

    mesh_id: str
    young_mpa: float
    poisson: float
    force_n: tuple[float, float, float]


def section_mesh(points, faces, **options):
    return go.Mesh3d(
        x=points[:, 0], y=points[:, 1], z=points[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        flatshading=True, hoverinfo="skip", **options,
    )


def mesh_lines(points, faces):
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    segments = np.full((len(edges), 3, 3), np.nan)
    segments[:, :2, :] = points[edges]
    return segments.reshape(-1, 3)


def viewport(mesh: Mesh, result: Result | None, field: str, scale: float,
             show_edges: bool, mesh_id: str) -> go.Figure:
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
        fixed = np.isin(faces, mesh.fixed_nodes).all(axis=1)
        loaded = np.isin(faces, mesh.load_nodes).all(axis=1)
        fig = go.Figure(section_mesh(points, faces[~(fixed | loaded)], name="Exterior", **options))
        fig.add_trace(section_mesh(points, mesh.fixed_faces, color=SUPPORT_COLOR,
                                   name="Fixed support", lighting={"ambient": 1}, showlegend=True))
        fig.add_trace(section_mesh(points, mesh.load_faces, color=LOAD_COLOR,
                                   name="Loaded surface", lighting={"ambient": 1}, showlegend=True))
    else:
        fig = go.Figure(section_mesh(points, faces, name="Exterior", **options))
    if show_edges:
        lines = mesh_lines(points, faces)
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
               "elements": len(mesh.tetrahedra), "young_modulus_mpa": inputs.young_mpa,
               "poisson_ratio": inputs.poisson, "applied_force_n": inputs.force_n,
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
    source = st.radio("Mesh source", ["Example", "Upload Tet4 JSON"], horizontal=True)
    if source == "Example":
        name = st.selectbox("Example geometry", ["Bracket", "Cantilever"])
        refinement = st.select_slider("Mesh refinement", list(range(1, MAX_REFINEMENT + 1)), value=2)
        return make_demo(name, refinement), f"{name}:{refinement}"

    payload = st.file_uploader("Tet4 mesh", type=["json"], help="See the README for the mesh format.",
                               max_upload_size=MAX_UPLOAD_BYTES // (1024 * 1024))
    st.caption(f"Zero-based mesh IDs. Limits are {MAX_UPLOAD_BYTES // 2**20} MiB, "
               f"{MAX_NODES:,} nodes and {MAX_ELEMENTS:,} tetrahedra.")
    if payload is None:
        return None, ""
    try:
        raw = payload.getvalue()
        return load_mesh(raw), sha256(raw).hexdigest()
    except ValueError as error:
        st.error(str(error))
        return None, ""


def setup():
    st.subheader("Analysis setup")
    mesh, mesh_id = select_mesh()
    st.markdown("**Material**")
    material = st.selectbox("Material preset", list(MATERIALS))
    reference_e, reference_nu = MATERIALS[material]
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
    inputs = RunInputs(mesh_id, young, poisson, force)
    if st.button("Run analysis", type="primary", width="stretch", disabled=mesh is None):
        st.session_state.pop("accepted_run", None)
        try:
            with st.spinner("Solving linear equilibrium…"):
                st.session_state["accepted_run"] = (inputs, solve(mesh, young, poisson, force))
        except (ValueError, RuntimeError) as error:
            st.error(str(error))
    return mesh, inputs


def main():
    st.set_page_config(page_title="PyFEA Workbench", page_icon="🔧", layout="wide")
    st.markdown(
        '<style>.block-container{padding-top:2.4rem}.pyfea-title{'
        'background:#101e2c;border-radius:14px;padding:1.35rem 1.65rem;color:#eff7ff;'
        'border-top:4px solid #39b9ab;margin-bottom:1.25rem}'
        '.pyfea-title h1{font-size:2rem;line-height:1.2;padding:0;margin:0 0 .4rem}'
        '.pyfea-title p{font-size:1rem;color:#c9dae9;margin:0}.pyfea-title span{'
        'font-size:.875rem;color:#7ee0d4;display:block;margin-bottom:.45rem}</style>'
        '<header class="pyfea-title"><span>LINEAR STATICS · TET4</span>'
        '<h1>PyFEA Workbench</h1><p>Explore how a supported part responds to a steady load.</p></header>',
        unsafe_allow_html=True,
    )
    view, controls = st.columns([2.15, 1], gap="medium")
    with controls:
        with st.container(border=True):
            mesh, inputs = setup()
    accepted = st.session_state.get("accepted_run")
    if accepted is not None and accepted[0] != inputs:
        st.session_state.pop("accepted_run", None)
        accepted = None
    result = accepted[1] if accepted is not None else None

    with view:
        if mesh is None:
            st.info("Upload a Tet4 mesh or select an example to open the model viewer.")
        else:
            st.subheader("Model viewer")
            st.text(f"{mesh.name}  ·  {len(mesh.nodes):,} nodes  ·  {len(mesh.tetrahedra):,} tetrahedra")
            options = ["Setup", "Displacement", "von Mises stress"] if result is not None else ["Setup"]
            field = st.radio("View field", options, index=0 if result is None else 1, horizontal=True)
            show_edges = st.checkbox("Show mesh edges", value=True)
            scale = 0.0
            if result is not None and field != "Setup" and result.max_displacement_mm > 0:
                extent = max(float(np.ptp(mesh.nodes, axis=0).max()), 1.e-12)
                recommended = min(10_000.0, max(1.0, 0.12 * extent / result.max_displacement_mm))
                scale = st.slider("Displayed deformation scale", 0.0, float(max(10, np.ceil(recommended * 2))),
                                  float(np.round(recommended, 1)), help="Scales the shape in the viewer only.")
            st.plotly_chart(viewport(mesh, result, field, scale, show_edges, inputs.mesh_id),
                            width="stretch", theme=None, config={"displaylogo": False})
            if field == "Setup":
                st.caption("Teal marks the fixed surface. Amber marks the loaded surface.")
            elif field == "von Mises stress":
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
