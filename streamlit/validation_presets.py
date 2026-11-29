"""Analytical verification examples for the browser's linear-elastic solver."""

from dataclasses import dataclass, replace

import numpy as np

from cad_assign import set_mesh_faces
from pyfea_solver import (
    MAX_REFINEMENT, Environment, Mesh, Result, Temperature, _build_mesh,
    _PERMUTATIONS, boundary_face_groups, make_demo,
)
from tet10 import promote_mesh


@dataclass(frozen=True)
class ValidationPreset:
    equation: str
    description: str
    importance: str
    limitations: str


VALIDATION_PRESETS = {
    "Bar under tension": ValidationPreset(
        r"\Delta L=\frac{FL}{EA},\qquad R_x=-F",
        "Pull the right end of a rectangular bar. Three symmetry-plane restraints prevent rigid motion while allowing lateral contraction.",
        "Compare the end displacement and support reaction with axial stiffness and force balance.",
        "The bar has a uniform section, small strain, and one linear-elastic material. The fixture has ideal end traction and no grip deformation.",
    ),
    "Cantilever beam": ValidationPreset(
        r"u_z(L)=\frac{F_z L^3}{3EI_y},\qquad I_y=\frac{b h^3}{12}",
        "Apply a downward end force to a slender beam whose left end is clamped.",
        "Compare the average tip displacement with the elementary bending formula to see the effect of stiffness and mesh refinement.",
        "The reference uses Euler–Bernoulli bending. The solid model includes shear and end effects. Coarse Tet4 meshes can predict too little displacement.",
    ),
    "Uniaxial Stress": ValidationPreset(
        r"\sigma_{xx}=\frac{F}{A},\qquad\sigma_{yy}=\sigma_{zz}=0",
        "Create uniform axial stress by applying traction to one end. The sides allow lateral contraction.",
        "Verify that the stress recovery reproduces a constant field and keeps the transverse stresses near zero.",
        "The fixture uses symmetry supports and ideal traction. End details, stress concentrations, and yielding are outside this linear model.",
    ),
    "Free thermal expansion": ValidationPreset(
        r"\Delta L=\alpha\,\Delta T\,L,\qquad\boldsymbol\sigma=\boldsymbol 0",
        "Heat a rectangular solid uniformly. Three symmetry-plane restraints allow each dimension to expand from the origin.",
        "Free thermal expansion should grow the solid without generating stress. This checks the sign and units of thermal strain.",
        "The temperature is uniform and the expansion coefficient is constant. The fixture contains no heat transfer or material phase change.",
    ),
    "Fully restrained uniaxial expansion": ValidationPreset(
        r"\varepsilon_{xx}=0,\qquad\sigma_{xx}=-E\alpha\,\Delta T",
        "Heat the solid while holding both ends in X. The sides remain free to expand in Y and Z.",
        "The axial displacement is zero and heating generates compressive stress. This isolates the effect of restraint.",
        "Only the axial direction is fully restrained. The reference assumes uniform temperature and constant linear-elastic properties.",
    ),
    "Pure shear": ValidationPreset(
        r"\tau_{xy}=G\gamma_{xy},\qquad G=\frac{E}{2(1+\nu)},\qquad\sigma_{\rm vM}=\sqrt{3}\,|\tau_{xy}|",
        "Move the exterior by a prescribed symmetric shear deformation in the XY plane. Interior motion comes from the solver.",
        "Verify engineering shear strain, shear modulus, and the equivalent stress recovered from a single shear component.",
        "This ideal displacement-driven test uses small strain and homogeneous elasticity. It does not model friction or grips.",
    ),
    "Poisson contraction": ValidationPreset(
        r"\varepsilon_{yy}=-\nu\varepsilon_{xx}=-\nu\frac{F}{EA}",
        "Pull the solid along X and measure the change in width between its Y faces.",
        "Compare lateral contraction with Poisson's ratio. This checks how the solver couples normal strains.",
        "The solid is isotropic and linear elastic. Its lateral faces are free and receive no traction.",
    ),
}


@dataclass(frozen=True)
class ValidationRun:
    mesh: Mesh
    force_n: tuple[float, float, float]
    environment: Environment
    young_mpa: float = 69_000.0
    poisson: float = 0.33


@dataclass(frozen=True)
class ValidationInputs:
    """The editable material and excitation for a validation case."""

    young_mpa: float = 69_000.0
    poisson: float = 0.33
    force_n: float = 0.0
    temperature: Temperature | None = None
    shear_strain: float = 0.002


@dataclass(frozen=True)
class ValidationComparison:
    label: str
    actual: float
    expected: float
    unit: str
    note: str = ""


def validation_defaults(name: str) -> ValidationInputs:
    """Return the reference input set used when first opening a fixture."""
    if name == "Cantilever beam":
        return ValidationInputs(force_n=-100.0)
    if name in {"Free thermal expansion", "Fully restrained uniaxial expansion"}:
        return ValidationInputs(temperature=Temperature(20.0, 80.0, 23.0))
    if name == "Pure shear":
        return ValidationInputs()
    return ValidationInputs(force_n=1_000.0)


def _symmetry_constraints(mesh: Mesh, *, restrain_far_end=False) -> tuple[tuple[int, int, float], ...]:
    """Constrain only the normal displacement on the three low coordinate planes."""
    rows = [(int(node), axis, 0.0) for axis in range(3)
            for node in np.flatnonzero(mesh.nodes[:, axis] == 0.0)]
    if restrain_far_end:
        rows.extend((int(node), 0, 0.0) for node in np.flatnonzero(mesh.nodes[:, 0] == mesh.nodes[:, 0].max()))
    return tuple(sorted(rows))


def _pure_shear_constraints(mesh: Mesh, shear_strain: float) -> tuple[tuple[int, int, float], ...]:
    exterior_nodes = np.unique(mesh.boundary_faces)
    centered = mesh.nodes[exterior_nodes] - np.mean([mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)], axis=0)
    x, y, z = centered.T
    # Equal symmetric shear gradients give engineering shear gamma without rigid rotation.
    displacement = np.column_stack((y, x, np.zeros_like(z))) * (shear_strain * 0.5)
    return tuple((int(node), axis, float(value)) for node, point in zip(exterior_nodes, displacement)
                 for axis, value in enumerate(point))


def _cantilever_beam(order: str, refinement: int) -> Mesh:
    """Use extra span and depth divisions to resolve bending in the linear mesh."""
    dimensions = (80.0, 10.0, 8.0)
    divisions = ((30, 2, 8), (36, 2, 10), (40, 2, 12)) if order == "Tet4" else (
        (10, 2, 2), (20, 2, 2), (30, 2, 2),
    )
    shape = divisions[refinement - 1]
    axes = [np.linspace(0.0, length, count + 1) for length, count in zip(dimensions, shape)]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    origins = np.indices(shape).reshape(3, -1).T
    templates = np.stack([np.vstack(([0, 0, 0], np.cumsum(path, axis=0))) for path in _PERMUTATIONS])
    corners = origins[:, None, None, :] + templates[None, :, :, :]
    cells = np.ravel_multi_index(tuple(np.moveaxis(corners, -1, 0)), tuple(count + 1 for count in shape))
    fixed = np.flatnonzero(nodes[:, 0] == 0.0)
    loaded = np.flatnonzero(nodes[:, 0] == dimensions[0])
    mesh = _build_mesh("Cantilever beam", nodes, cells.reshape(-1, 4), fixed, loaded)
    return promote_mesh(mesh) if order == "Tet10" else mesh


def make_validation_preset(name: str, order: str = "Tet4", refinement: int = 1, *,
                           inputs: ValidationInputs | None = None) -> ValidationRun:
    """Make the prescribed fixture, loading, and illustrative material settings."""
    if name not in VALIDATION_PRESETS:
        raise ValueError("Choose an analytical preset from the list.")
    if order not in {"Tet4", "Tet10"}:
        raise ValueError("Select Tet4 or Tet10.")
    if type(refinement) is not int or not 1 <= refinement <= MAX_REFINEMENT:
        raise ValueError(f"Mesh refinement must be an integer from 1 to {MAX_REFINEMENT}.")
    defaults = validation_defaults(name)
    settings = defaults if inputs is None else inputs
    properties = {"young_mpa": settings.young_mpa, "poisson": settings.poisson}
    if name == "Cantilever beam":
        return ValidationRun(_cantilever_beam(order, refinement), (0.0, 0.0, settings.force_n), Environment(),
                             **properties)
    mesh = make_demo("Cantilever", max(2, refinement) if name == "Pure shear" else refinement)
    dimensions = np.array([100.0, 10.0, 10.0])
    if name == "Pure shear":
        dimensions[0] = 20.0
    vertices = mesh.nodes / mesh.nodes.max(axis=0) * dimensions
    vertices.setflags(write=False)
    mesh = replace(mesh, name=name, nodes=vertices)
    if order == "Tet10":
        mesh = promote_mesh(mesh)

    faces = boundary_face_groups(mesh)
    if name == "Pure shear":
        if not np.isfinite(settings.shear_strain) or abs(settings.shear_strain) > 0.05:
            raise ValueError("Use a finite engineering shear strain within ±0.05 for this small-strain fixture.")
        mesh = set_mesh_faces(mesh, tuple(range(len(faces))), ())
        prescribed = _pure_shear_constraints(mesh, settings.shear_strain)
        return ValidationRun(replace(mesh, prescribed_dofs=prescribed), (0.0, 0.0, 0.0), Environment(), **properties)
    points = mesh.nodes[faces.reshape(len(faces), -1)]
    fixed = (points == 0.0).all(axis=1).any(axis=1)
    far_end = (points[:, :, 0] == dimensions[0]).all(axis=1)
    fully_restrained = name == "Fully restrained uniaxial expansion"
    if fully_restrained:
        fixed |= far_end
    load_ids = () if defaults.temperature is not None else tuple(map(int, np.flatnonzero(far_end)))
    mesh = set_mesh_faces(mesh, tuple(map(int, np.flatnonzero(fixed))), load_ids)
    mesh = replace(mesh, prescribed_dofs=_symmetry_constraints(mesh, restrain_far_end=fully_restrained))
    if defaults.temperature is not None:
        temperature = settings.temperature if settings.temperature is not None else defaults.temperature
        return ValidationRun(mesh, (0.0, 0.0, 0.0), Environment(temperature=temperature), **properties)
    return ValidationRun(mesh, (settings.force_n, 0.0, 0.0), Environment(), **properties)


def validation_comparisons(name: str, mesh: Mesh, result: Result, young_mpa: float, poisson: float,
                           force_n, environment: Environment) -> tuple[ValidationComparison, ...]:
    """Compare fields from the accepted result with their analytical references."""
    length, width, height = np.ptp(mesh.nodes, axis=0)
    tip = mesh.nodes[:, 0] == mesh.nodes[:, 0].max()
    end_extension = float(result.displacement_mm[tip, 0].mean())
    axial_stress = float(result.stress_mpa[:, 0].mean())
    stress_reference = force_n[0] / (width * height)
    if name == "Bar under tension":
        return (ValidationComparison("End extension", end_extension, stress_reference * length / young_mpa, "mm"),
                ValidationComparison("X support reaction", float(result.reaction_n[0]), -force_n[0], "N"))
    if name == "Cantilever beam":
        bending_inertia = width * height**3 / 12.0
        tip_displacement = float(result.displacement_mm[tip, 2].mean())
        reference = force_n[2] * length**3 / (3.0 * young_mpa * bending_inertia)
        return (ValidationComparison("Tip Z displacement", tip_displacement, reference, "mm", "Euler–Bernoulli estimate"),)
    if name == "Uniaxial Stress":
        transverse = float(np.max(np.abs(result.stress_mpa[:, 1:3])))
        return (ValidationComparison("Mean axial stress", axial_stress, stress_reference, "MPa"),
                ValidationComparison("Peak absolute transverse normal stress", transverse, 0.0, "MPa"))
    if name == "Poisson contraction":
        y = mesh.nodes[:, 1]
        lateral = result.displacement_mm[:, 1]
        width_change = float(lateral[y == y.max()].mean() - lateral[y == y.min()].mean())
        return (ValidationComparison("Lateral strain", width_change / width, -poisson * stress_reference / young_mpa, "mm/mm"),)
    if name in {"Free thermal expansion", "Fully restrained uniaxial expansion"} and environment.temperature is not None:
        temperature = environment.temperature
        expansion = temperature.expansion_um_per_m_c * 1e-6 * (temperature.specimen_c - temperature.reference_c)
        if name == "Free thermal expansion":
            return (ValidationComparison("End extension", end_extension, expansion * length, "mm"),
                    ValidationComparison("Peak von Mises stress", result.max_von_mises_mpa, 0.0, "MPa"))
        return (ValidationComparison("End extension", end_extension, 0.0, "mm"),
                ValidationComparison("Mean axial stress", axial_stress, -young_mpa * expansion, "MPa"))
    if name == "Pure shear":
        # Compare with the prescribed shear that was actually sent to the solver.
        nodes, prescribed_x = zip(*[(node, displacement) for node, axis, displacement in mesh.prescribed_dofs if axis == 0])
        y = mesh.nodes[:, 1]
        y_offset = y[list(nodes)] - 0.5 * (y.min() + y.max())
        gamma = 2.0 * np.dot(y_offset, prescribed_x) / np.dot(y_offset, y_offset)
        shear = young_mpa / (2.0 * (1.0 + poisson)) * gamma
        return (ValidationComparison("Mean XY shear stress", float(result.stress_mpa[:, 3].mean()), shear, "MPa"),
                ValidationComparison("Peak von Mises stress", result.max_von_mises_mpa, np.sqrt(3.0) * abs(shear), "MPa"))
    return ()
