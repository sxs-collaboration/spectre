# Distributed under the MIT License.
# See LICENSE.txt for details.

import unittest

import numpy as np
import numpy.testing as npt

import spectre.PointwiseFunctions.AnalyticSolutions.RelativisticEuler as spectre_re_solutions
import spectre.PointwiseFunctions.Hydro.EquationsOfState as spectre_eos


class TestTov(unittest.TestCase):
    def test_creation(self):
        eos = spectre_eos.RelativisticPolytropicFluid(
            polytropic_constant=8, polytropic_exponent=2
        )
        tov = spectre_re_solutions.Tov(
            equation_of_state=eos, central_mass_density=1e-3
        )
        # Just making sure we can call the member functions
        outer_radius = tov.outer_radius()
        self.assertAlmostEqual(outer_radius, 3.4685521362)
        expected_mass = 0.0531036941
        self.assertAlmostEqual(tov.total_mass(), expected_mass)
        self.assertAlmostEqual(
            tov.injection_energy(),
            np.sqrt(1.0 - 2.0 * tov.total_mass() / outer_radius),
        )
        self.assertAlmostEqual(
            tov.mass_over_radius(outer_radius) * outer_radius, expected_mass
        )
        self.assertAlmostEqual(tov.log_specific_enthalpy(outer_radius), 0.0)
        # Test vectorization of member functions
        radii = np.array([0.0, outer_radius])
        npt.assert_allclose(
            tov.mass_over_radius(radii) * radii, np.array([0.0, expected_mass])
        )
        # Testing `log_specific_enthalpy` only at outer radius because we
        # haven't wrapped any EOS functions yet, so it's not trivial to compute
        # the specific enthalpy at other points
        npt.assert_allclose(
            tov.log_specific_enthalpy(np.array([outer_radius, outer_radius])),
            np.array([0.0, 0.0]),
            atol=1e-14,
            rtol=0.0,
        )
        # Test accessing interpolants
        self.assertTrue(len(tov.mass_over_radius_interpolant.y_values()) > 0)
        self.assertTrue(
            len(tov.log_specific_enthalpy_interpolant.y_values()) > 0
        )

    def test_harmonic(self):
        eos = spectre_eos.RelativisticPolytropicFluid(
            polytropic_constant=100, polytropic_exponent=2
        )
        tov = spectre_re_solutions.Tov(
            equation_of_state=eos,
            central_mass_density=1.28e-3,
            coordinate_system=spectre_re_solutions.TovCoordinates.Harmonic,
        )
        outer_radius = tov.outer_radius()
        self.assertAlmostEqual(outer_radius, 8.164737727360704)
        self.assertAlmostEqual(
            tov.harmonic_exterior_constant(), -2.0876684202842486
        )
        outer_areal_radius = tov.conformal_factor(outer_radius) ** 2 * (
            outer_radius
        )
        self.assertAlmostEqual(outer_areal_radius, 9.585624017232606)
        # The exterior solution matches the interior at the surface
        self.assertAlmostEqual(
            tov.harmonic_radius_in_exterior(outer_areal_radius), outer_radius
        )
        self.assertAlmostEqual(
            tov.dlog_harmonic_radius_dlog_areal_radius(outer_radius),
            outer_areal_radius
            / outer_radius
            * tov.dr_harmonic_radius_in_exterior(outer_areal_radius),
        )
        # Inverse of the exterior solution
        harmonic_radii = np.array([2.0, 10.0]) * outer_radius
        npt.assert_allclose(
            tov.harmonic_radius_in_exterior(
                tov.areal_radius_in_exterior(harmonic_radii)
            ),
            harmonic_radii,
            rtol=1e-14,
        )
        interpolant = tov.dlog_harmonic_radius_dlog_areal_radius_interpolant
        self.assertTrue(len(interpolant.y_values()) > 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
