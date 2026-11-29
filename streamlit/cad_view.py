"""Streamlit controls for meshing an uploaded solid and tagging its surfaces."""

from hashlib import sha256
from pathlib import PurePosixPath
from typing import NamedTuple

import numpy as np
import streamlit as st

from pyfea_solver import Mesh


class CadPreview(NamedTuple):
    """Display-only mesh with deliberately incomplete analysis assignments."""

    name: str
    nodes: np.ndarray
    tetrahedra: np.ndarray
    boundary_faces: np.ndarray
    fixed_faces: np.ndarray
    load_faces: np.ndarray
    focus_faces: np.ndarray


class MeshSelection(NamedTuple):
    model: Mesh | None
    display: Mesh | CadPreview | None
    job_id: str
    view_id: str


EMPTY_SELECTION = MeshSelection(None, None, "", "")
STL_UNITS = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}


def cad_selection(order: str) -> MeshSelection:
    from cad_assign import assign_patches, describe_patches
    from cad_mesh import MAX_CAD_BYTES, generate_mesh

    upload = st.file_uploader("STL or STEP file", type=["stl", "step", "stp"],
                              max_upload_size=MAX_CAD_BYTES // 2**20)
    if upload is None:
        st.caption("Upload a closed STL or a STEP solid to generate a tetrahedral mesh.")
        return EMPTY_SELECTION

    filename = PurePosixPath(upload.name.replace("\\", "/"))
    extension = filename.suffix.lower()
    name = " ".join(filename.stem.split())[:80].strip() or "Imported part"
    payload = upload.getvalue()
    if len(payload) > MAX_CAD_BYTES:
        st.error(f"The geometry file exceeds {MAX_CAD_BYTES // 2**20} MiB.")
        return EMPTY_SELECTION
    size = st.number_input("Target element size (mm)", min_value=0.05, max_value=1.0e5,
                           value=5.0, step=0.5, format="%.3f",
                           help="A smaller size usually produces more tetrahedra.")
    scale = 1.0
    if extension == ".stl":
        unit = st.selectbox("STL source units", tuple(STL_UNITS), help="STL files carry no unit metadata.")
        scale = STL_UNITS[unit]
    geometry_id = f"cad:{sha256(payload).hexdigest()}:{extension}:{float(size).hex()}:{scale.hex()}"
    saved = st.session_state.get("generated_cad")
    if saved and saved[0] != geometry_id:
        st.session_state.pop("generated_cad", None)
        saved = None

    if st.button("Generate mesh", width="stretch"):
        try:
            with st.spinner("Generating tetrahedra…"):
                cad = generate_mesh(payload, extension, size, stl_scale=scale)
                labels = describe_patches(cad)
                saved = (geometry_id, cad, labels)
                st.session_state["generated_cad"] = saved
        except (ValueError, RuntimeError, OSError) as error:
            st.error(str(error))

    if saved is None:
        return EMPTY_SELECTION

    _, cad, labels = saved
    st.caption(f"Generated {len(cad.tetrahedra):,} tetrahedra and {len(labels):,} selectable surfaces.")
    st.markdown("**Boundary surfaces**")
    options = sorted(labels)
    fixed = st.multiselect("Fixed surfaces", options, format_func=labels.__getitem__, key=f"fixed:{geometry_id}")
    loaded = st.multiselect("Loaded surfaces", options, format_func=labels.__getitem__, key=f"loaded:{geometry_id}")
    focus_options = [patch for patch in options if patch not in fixed and patch not in loaded]
    preview_patch = st.selectbox("Locate a surface", [None, *focus_options],
                                format_func=lambda patch: "Choose a surface" if patch is None else labels[patch],
                                key=f"locate:{geometry_id}")
    preview = CadPreview(
        name, cad.nodes, cad.tetrahedra, cad.triangles,
        cad.triangles[np.isin(cad.patch_ids, fixed)],
        cad.triangles[np.isin(cad.patch_ids, loaded)],
        cad.triangles[cad.patch_ids == preview_patch],
    )
    if not fixed or not loaded:
        st.caption("Select at least one fixed surface and one loaded surface to run the analysis.")
        return MeshSelection(None, preview, "", geometry_id)
    try:
        model = assign_patches(cad, fixed, loaded, 1 if order == "Tet4" else 2, name)
    except (ValueError, RuntimeError) as error:
        st.warning(str(error))
        return MeshSelection(None, preview, "", geometry_id)

    mesh_revision = sha256()
    for array in (model.nodes, model.tetrahedra, model.fixed_faces, model.load_faces):
        mesh_revision.update(repr((array.shape, array.dtype.str)).encode("ascii"))
        mesh_revision.update(array.tobytes(order="C"))
    key = f"{geometry_id}:{order}:{mesh_revision.hexdigest()}"
    # Preserve the inspection overlay when valid assignments exist, but show
    # solved displacements and stresses with the solver's actual connectivity.
    return MeshSelection(model, preview, key, geometry_id)
