"""Bind the setup viewer's rendered exterior cells to the matching mesh triangles."""

from pathlib import Path

import numpy as np
import streamlit as st

from cad_view import MeshSelection, accept_boundary_hit


_CHART_CONTAINER = "boundary-pick-chart"
_PICK_COMPONENT = "boundary-hit"
_BRIDGE_SOURCE = Path(__file__).with_suffix(".js").read_text(encoding="utf-8")


def prepare_boundary_pick(figure, boundary_faces: np.ndarray, facets_per_triangle: int):
    """Render per-cell colors so Plotly's native 3D hit reports a cell index."""
    triangle_ids = {
        tuple(sorted(face)): index // facets_per_triangle for index, face in enumerate(boundary_faces.tolist())
    }
    for trace in figure.data:
        if trace.type != "mesh3d" or not len(trace.i):
            continue
        trace.meta = {"triangleIds": [triangle_ids[tuple(sorted(face))] for face in zip(trace.i, trace.j, trace.k)]}
        trace.facecolor = [trace.color] * len(trace.i)
        # Plotly's 'none' suppresses tooltips while preserving hit events.
        trace.hoverinfo = "none"
    return figure


def show_pickable_chart(figure, selection: MeshSelection):
    """Display one Plotly viewer and forward a click to its boundary dropdown."""
    mesh = selection.model
    prepare_boundary_pick(figure, mesh.boundary_faces, 1 if mesh.tetrahedra.shape[1] == 4 else 4)
    render_bridge = st.components.v2.component(
        "pyfei_mesh_click", html="<span aria-hidden='true'></span>",
        js=_BRIDGE_SOURCE, isolate_styles=False,
    )

    def receive_hit():
        component = st.session_state.get(_PICK_COMPONENT)
        if component is not None:
            accept_boundary_hit(selection, component.hit)

    with st.container(key=_CHART_CONTAINER):
        st.plotly_chart(figure, width="stretch", theme=None, key="boundary-picker-plot",
                        config={"displaylogo": False})
        render_bridge(data={"mesh": selection.view_id}, key=_PICK_COMPONENT,
                      on_hit_change=receive_hit, height=1)
