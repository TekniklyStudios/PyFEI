"""Independent equilibrium and analytical checks for ambient loads."""

from dataclasses import replace
import unittest

import numpy as np

from pyfea_solver import Environment, make_demo, solve
from tet10 import promote_mesh, solve_tet10


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.linear = make_demo("Cantilever", 1)
        self.quadratic = promote_mesh(self.linear)

    def test_signed_pressure_matches_axial_solution_at_both_orders(self):
        modulus = 1_000.0
        area = 24.0 * 12.0
        for mesh, solver in ((self.linear, solve), (self.quadratic, solve_tet10)):
            for pressure_kpa in (+25.0, -25.0):
                with self.subTest(order=mesh.tetrahedra.shape[1], pressure=pressure_kpa):
                    result = solver(mesh, modulus, 0.0, [0, 0, 0],
                                    environment=Environment(pressure_kpa=pressure_kpa))
                    stress = -pressure_kpa / 1_000
                    np.testing.assert_allclose(result.displacement_mm[:, 0], mesh.nodes[:, 0] * stress / modulus,
                                               atol=1e-13)
                    np.testing.assert_allclose(result.stress_mpa[:, 0], stress, atol=1e-12)
                    np.testing.assert_allclose(result.reaction_n, [-stress * area, 0, 0], atol=1e-10)

    def test_gravity_has_exact_quadratic_axial_displacement_in_tet10(self):
        density = 7_850.0
        gravity = 9.81
        modulus = 1_000.0
        result = solve_tet10(self.quadratic, modulus, 0.0, [0, 0, 0],
                             environment=Environment(density, (gravity, 0, 0)))
        x = self.quadratic.nodes[:, 0]
        expected = density * 1e-9 * gravity * (100.0 * x - x**2 / 2) / modulus
        np.testing.assert_allclose(result.displacement_mm[:, 0], expected, atol=1e-13)
        np.testing.assert_allclose(result.displacement_mm[:, 1:], 0.0, atol=1e-13)

    def test_gravity_pressure_and_surface_force_balance_on_rotated_mesh(self):
        rotation = np.array([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])
        density = 2_700.0
        gravity = np.array([2.5, -4.0, -9.81])
        pressure_kpa = 130.0
        force = np.array([200.0, 15.0, -100.0])
        area = 24.0 * 12.0
        mass_kg = density * 1e-9 * 100.0 * area
        reaction = -(force + mass_kg * gravity - (pressure_kpa / 1_000 * area) * rotation[:, 0])
        for mesh, solver in ((self.linear, solve), (self.quadratic, solve_tet10)):
            with self.subTest(order=mesh.tetrahedra.shape[1]):
                rotated = replace(mesh, nodes=mesh.nodes @ rotation.T)
                result = solver(rotated, 69_000.0, 0.33, force,
                                environment=Environment(density, tuple(gravity), pressure_kpa))
                np.testing.assert_allclose(result.reaction_n, reaction, atol=1e-9)
                self.assertLess(result.residual_n, 1e-9)

    def test_environment_input_bounds(self):
        for environment, error in (
            (Environment(gravity_m_s2=(0.0, 0.0, -9.81)), "positive material density"),
            (Environment(density_kg_m3=100_001.0), "Density"),
            (Environment(density_kg_m3=2700.0, gravity_m_s2=(0.0, float("nan"), 0.0)), "gravity components"),
            (Environment(pressure_kpa=10_001.0), "Pressure"),
        ):
            with self.subTest(environment=environment):
                with self.assertRaisesRegex(ValueError, error):
                    solve(self.linear, 69_000.0, 0.33, [0, 0, 0], environment=environment)
