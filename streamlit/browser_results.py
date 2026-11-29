"""Result fields and display units for the linear static browser workbench."""

from dataclasses import dataclass

import numpy as np

from pyfea_solver import _maximum_principal as maximum_principal


@dataclass(frozen=True)
class DisplayUnits:
    length: str
    force: str
    stress: str
    length_factor: float = 1.0
    force_factor: float = 1.0
    stress_factor: float = 1.0


UNIT_SYSTEMS = {
    "Metric (mm, N, MPa)": DisplayUnits("mm", "N", "MPa"),
    "US customary (in, lbf, psi)": DisplayUnits("in", "lbf", "psi", 1 / 25.4, 1 / 4.4482216152605,
                                                 145.0377377302092),
}

RESULT_FIELDS = (
    "Total displacement", "X displacement", "Y displacement", "Z displacement",
    "von Mises stress", "Maximum principal stress", "Equivalent elastic strain",
)


def principal_field(result):
    principal = getattr(result, "max_principal_stress_mpa", None)
    return maximum_principal(result.stress_mpa) if principal is None else principal


def contour(field, result, young_mpa, units, displacements, owners):
    """Map an entire field onto the chosen exterior surface or cross-section."""
    if field == RESULT_FIELDS[0]:
        return np.linalg.norm(displacements, axis=1) * units.length_factor, "vertex", units.length, False
    if field in RESULT_FIELDS[1:4]:
        axis = RESULT_FIELDS.index(field) - 1
        return displacements[:, axis] * units.length_factor, "vertex", units.length, True
    if field == "Maximum principal stress":
        return principal_field(result)[owners] * units.stress_factor, "cell", units.stress, True
    if field == "Equivalent elastic strain":
        # The material Poisson ratio is used in the equivalent strain definition.
        return (result.von_mises_mpa[owners] * (1e6 / young_mpa), "cell", "µε", False)
    return result.von_mises_mpa[owners] * units.stress_factor, "cell", units.stress, False


def color_limits(values, signed):
    """Keep one color range for the entire replay and identify its true extrema."""
    low, high = float(values.min()), float(values.max())
    if signed:
        extent = max(abs(low), abs(high), 1e-15)
        return -extent, extent, low, high
    return 0.0, max(high, 1e-15), low, high
