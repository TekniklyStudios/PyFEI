"""Streamlit controls for meshing an uploaded solid and tagging its surfaces."""

from dataclasses import replace
from hashlib import sha256
from pathlib import PurePosixPath
from typing import NamedTuple

import numpy as np
import streamlit as st

from cad_assign import (cad_geometry, corner_faces, describe_face_groups, face_assignment_ids,
                        geometric_surface_tags, set_mesh_faces)
from pyfea_solver import Environment, Mesh, boundary_face_groups


class CadPreview(NamedTuple):
    """Display-only mesh with deliberately incomplete analysis assignments."""

    name: str
    nodes: np.ndarray
    tetrahedra: np.ndarray
    boundary_faces: np.ndarray
    fixed_faces: np.ndarray
    load_faces: np.ndarray
    focus_faces: np.ndarray
    pressure_faces: np.ndarray | None = None
    specimen_faces: np.ndarray | None = None
    reference_faces: np.ndarray | None = None


class MeshSelection(NamedTuple):
    model: Mesh | None
    display: Mesh | CadPreview | None
    job_id: str
    view_id: str
    surface_tags: np.ndarray | None = None


EMPTY_SELECTION = MeshSelection(None, None, "", "")
STL_UNITS = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}


class SurfaceCatalog(NamedTuple):
    mesh: Mesh
    triangles: np.ndarray
    tags: np.ndarray
    labels: dict[int, str]
    centers: np.ndarray


def _catalog(selection: MeshSelection) -> SurfaceCatalog:
    mesh = selection.model
    triangles = corner_faces(mesh)
    tags = selection.surface_tags if selection.surface_tags is not None else geometric_surface_tags(mesh)
    return SurfaceCatalog(mesh, triangles, tags, describe_face_groups(mesh.nodes, triangles, tags),
                          mesh.nodes[triangles].mean(axis=1))


def _triangle_label(catalog: SurfaceCatalog, index: int) -> str:
    center = catalog.centers[index]
    position = ", ".join(f"{point:.3g}" for point in center)
    return f"Triangle {index + 1} · surface {catalog.tags[index]} · center ({position}) mm"


def _face_rows(mesh: Mesh, selected: tuple[int, ...]) -> np.ndarray:
    return boundary_face_groups(mesh)[list(selected)].reshape(-1, 3)


def _choose_faces(catalog: SurfaceCatalog, label: str, prefix: str, defaults=(), *, alias=None):
    # A complete patch can be represented compactly. Any partial patch is
    # initialized with just its original triangles to preserve imported data.
    patches = []
    if defaults:
        tags, tagged, counts = np.unique(catalog.tags, return_inverse=True, return_counts=True)
        selected = np.bincount(tagged[list(defaults)], minlength=len(tags))
        patches = tags[selected == counts].tolist()
    covered = set(patches)
    extra = [index for index in defaults if catalog.tags[index] not in covered]
    surface_ids = st.multiselect(alias or f"{label} surfaces", list(catalog.labels), default=patches,
                                 format_func=catalog.labels.__getitem__, key=f"{prefix}:surfaces")
    show_triangles = st.checkbox(f"Pick individual triangles for {label.lower()}", value=bool(extra),
                                 key=f"{prefix}:pick-triangles")
    individual = []
    if show_triangles:
        individual = st.multiselect(
            f"{label} triangles", range(len(catalog.triangles)), default=extra,
            format_func=lambda index: _triangle_label(catalog, index), key=f"{prefix}:triangles",
        )
    chosen = np.flatnonzero(np.isin(catalog.tags, surface_ids)).tolist()
    return tuple(sorted(set(chosen) | set(individual)))


def customize_mesh_selection(selection: MeshSelection, *, cad: bool = False) -> MeshSelection:
    """Choose surfaces or individual exterior triangles for zero displacement and force."""
    if selection.model is None:
        return selection
    mesh = selection.model
    key = selection.view_id
    if not cad and not st.checkbox("Customize fixed and loaded surfaces", key=f"choose-faces:{key}"):
        return selection
    st.markdown("**Boundary surfaces**")
    catalog = _catalog(selection)
    fixed_default, load_default = face_assignment_ids(mesh)
    fixed = _choose_faces(catalog, "Fixed", f"fixed:{key}", fixed_default)
    loaded = _choose_faces(catalog, "Force", f"loaded:{key}", load_default, alias="Loaded surfaces")
    preview_patch = st.selectbox("Locate a surface", [None, *catalog.labels],
                                format_func=lambda patch: "Choose a surface" if patch is None else catalog.labels[patch],
                                key=f"locate:{key}")
    located = np.flatnonzero(catalog.tags == preview_patch).tolist() if preview_patch is not None else []
    if st.checkbox("Locate an individual triangle", key=f"locate-triangle:{key}"):
        preview_id = st.selectbox("Locate a triangle", [None, *range(len(catalog.triangles))],
                                   format_func=lambda index: "Choose a triangle" if index is None else _triangle_label(catalog, index),
                                   key=f"locate-triangle-id:{key}")
        if preview_id is not None:
            located = [preview_id]
    assigned = set_mesh_faces(mesh, fixed, loaded)
    if mesh.prescribed_dofs and fixed != fixed_default:
        assigned = replace(assigned, prescribed_dofs=())
        st.caption("Custom fixed faces replace the imported component restraints.")
    focus = _face_rows(mesh, tuple(located))
    display = CadPreview(mesh.name, mesh.nodes, mesh.tetrahedra, mesh.boundary_faces,
                         assigned.fixed_faces, assigned.load_faces, focus)
    revision = sha256(repr((fixed, loaded)).encode("ascii")).hexdigest()
    if not fixed:
        st.caption("Select at least one fixed surface or triangle to constrain the model.")
    return MeshSelection(assigned, display, f"{selection.job_id}:{revision}", key, catalog.tags)


def environment_face_controls(selection: MeshSelection, environment: Environment) -> Environment:
    """Attach independent pressure and temperature boundaries to the current mesh."""
    if selection.model is None or (environment.pressure_kpa == 0 and environment.temperature is None):
        return environment
    key = selection.view_id
    catalog = _catalog(selection)
    pressure = None
    if environment.pressure_kpa and st.checkbox("Choose separate pressure surfaces", key=f"separate-pressure:{key}"):
        pressure = _choose_faces(catalog, "Pressure", f"pressure:{key}")
    temperature = environment.temperature
    if temperature is not None:
        mode = st.radio("Temperature application", ("Uniform solid", "Selected faces"),
                        key=f"temperature-application:{key}", horizontal=True)
        if mode == "Selected faces":
            st.caption("Set specimen and reference faces for steady heat conduction. The other exterior faces are insulated.")
            specimen = _choose_faces(catalog, "Specimen temperature", f"specimen-temperature:{key}")
            reference = _choose_faces(catalog, "Reference temperature", f"reference-temperature:{key}")
            temperature = replace(temperature, specimen_faces=specimen, reference_faces=reference)
    return replace(environment, temperature=temperature, pressure_faces=pressure)


def boundary_overlay(selection: MeshSelection, environment: Environment):
    """Display applied thermal and pressure boundaries alongside solver or CAD assignments."""
    mesh, display = selection.model, selection.display
    if mesh is None or display is None:
        return display
    temperature = environment.temperature
    pressure = environment.pressure_faces
    specimen = temperature.specimen_faces if temperature is not None else None
    reference = temperature.reference_faces if temperature is not None else None
    if environment.pressure_kpa and pressure is None:
        pressure = face_assignment_ids(mesh)[1]
    if pressure is None and specimen is None and reference is None:
        return display
    empty = np.empty((0, 3), dtype=np.int64)
    return CadPreview(mesh.name, mesh.nodes, mesh.tetrahedra, mesh.boundary_faces, mesh.fixed_faces, mesh.load_faces,
                      getattr(display, "focus_faces", empty), _face_rows(mesh, pressure or ()),
                      _face_rows(mesh, specimen or ()), _face_rows(mesh, reference or ()))


def cad_selection(order: str) -> MeshSelection:
    from cad_assign import describe_patches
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
        st.session_state.pop("validated_cad_mesh", None)
        saved = None

    if st.button("Generate mesh", width="stretch"):
        try:
            with st.spinner("Generating tetrahedra…"):
                cad = generate_mesh(payload, extension, size, stl_scale=scale)
                labels = describe_patches(cad)
                saved = (geometry_id, cad, labels)
                st.session_state["generated_cad"] = saved
                st.session_state.pop("validated_cad_mesh", None)
        except (ValueError, RuntimeError, OSError) as error:
            st.error(str(error))

    if saved is None:
        return EMPTY_SELECTION

    _, cad, labels = saved
    st.caption(f"Generated {len(cad.tetrahedra):,} tetrahedra and {len(labels):,} selectable surfaces.")
    requested = geometry_id, order, name
    cached = st.session_state.get("validated_cad_mesh")
    if cached is None or cached[0] != requested:
        try:
            mesh, tags = cad_geometry(cad, order, name)
        except (ValueError, RuntimeError) as error:
            st.warning(str(error))
            return EMPTY_SELECTION
        revision = sha256()
        for array in (mesh.nodes, mesh.tetrahedra, mesh.boundary_faces, tags):
            revision.update(repr((array.shape, array.dtype.str)).encode("ascii"))
            revision.update(array.tobytes(order="C"))
        key = f"{geometry_id}:{order}:{revision.hexdigest()}"
        cached = requested, mesh, tags, key
        st.session_state["validated_cad_mesh"] = cached
    _, mesh, tags, key = cached
    return customize_mesh_selection(MeshSelection(mesh, mesh, key, key, tags), cad=True)
