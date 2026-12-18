// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <pup.h>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Framework/TestHelpers.hpp"
#include "PointwiseFunctions/AnalyticSolutions/RelativisticEuler/Tov.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/PolytropicFluid.hpp"
#include "PointwiseFunctions/Hydro/SpecificEnthalpy.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Serialization/Serialize.hpp"

namespace {

constexpr double polytropic_constant = 8.0;
double expected_newtonian_radius() {
  /* Analytic solution in Newtonian limit for polytropic TOV integration has
  $R = \pi / \alpha$ ; $M = 4\pi^{2}\rho_{0c} / \alpha^{3}$
   Here $\rho_{0c}$ is the central mass density and $\alpha = sqrt(2\pi/K)$
   with $K$ the polytropic constant
  */
  return M_PI / sqrt(2.0 * M_PI / polytropic_constant);
}

double expected_newtonian_mass(const double central_mass_density) {
  return 4.0 * central_mass_density * square(M_PI) /
         (cube(sqrt(2.0 * M_PI / polytropic_constant)));
}

void test_tov(
    const EquationsOfState::EquationOfState<true, 1>& equation_of_state,
    const double central_mass_density, const size_t num_pts,
    const size_t current_iteration, const bool newtonian_limit) {
  CAPTURE(central_mass_density);
  CAPTURE(num_pts);
  CAPTURE(current_iteration);
  CAPTURE(newtonian_limit);
  Approx custom_approx = Approx::custom().epsilon(1.0e-08).scale(1.0);
  const double initial_log_enthalpy =
      std::log(get(hydro::relativistic_specific_enthalpy(
          Scalar<double>{central_mass_density},
          equation_of_state.specific_internal_energy_from_density(
              Scalar<double>{central_mass_density}),
          equation_of_state.pressure_from_density(
              Scalar<double>{central_mass_density}))));
  const double surface_log_enthalpy = 0.0;
  const double step = (surface_log_enthalpy - initial_log_enthalpy) / num_pts;
  const double final_log_enthalpy =
      num_pts == current_iteration + 1
          ? surface_log_enthalpy
          : initial_log_enthalpy + (current_iteration + 1.0) * step;
  const RelativisticEuler::Solutions::TovSolution tov_out_full(
      equation_of_state, central_mass_density,
      RelativisticEuler::Solutions::TovCoordinates::Schwarzschild,
      surface_log_enthalpy);

  if (newtonian_limit) {
    const double final_radius{tov_out_full.outer_radius()};
    const double final_mass{tov_out_full.total_mass()};
    CHECK(final_mass ==
          approx(tov_out_full.mass_over_radius(final_radius) * final_radius));
    CHECK(expected_newtonian_radius() == custom_approx(final_radius));
    CHECK(expected_newtonian_mass(central_mass_density) ==
          custom_approx(final_mass));
  } else {
    //  Values in relativistic limit obtained from SpEC for
    //  polytropic_constant = 8.0 and polytropic_exponent = 2.0
    constexpr double expected_relativistic_radius = 3.4685521362;
    constexpr double expected_relativistic_mass = 0.0531036941;
    const double final_radius{tov_out_full.outer_radius()};
    const double final_mass{tov_out_full.total_mass()};
    CHECK(final_mass ==
          approx(tov_out_full.mass_over_radius(final_radius) * final_radius));
    CHECK(expected_relativistic_radius == custom_approx(final_radius));
    CHECK(expected_relativistic_mass == custom_approx(final_mass));
  }
  CHECK(tov_out_full.injection_energy() ==
        approx(sqrt(1. - 2. * tov_out_full.total_mass() /
                             tov_out_full.outer_radius())));

  // Integrate only to some intermediate value, not the surface. Then compare to
  // interpolated values.
  const RelativisticEuler::Solutions::TovSolution tov_out_intermediate(
      equation_of_state, central_mass_density,
      RelativisticEuler::Solutions::TovCoordinates::Schwarzschild,
      final_log_enthalpy);
  const double intermediate_radius{tov_out_intermediate.outer_radius()};
  const double intermediate_mass{tov_out_intermediate.total_mass()};
  CHECK(intermediate_mass ==
        approx(tov_out_intermediate.mass_over_radius(intermediate_radius) *
               intermediate_radius));
  const double intermediate_log_enthalpy{
      tov_out_intermediate.log_specific_enthalpy(intermediate_radius)};
  const double interpolated_mass{
      tov_out_full.mass_over_radius(intermediate_radius) * intermediate_radius};
  const double interpolated_log_enthalpy{
      tov_out_full.log_specific_enthalpy(intermediate_radius)};
  CHECK(intermediate_mass == custom_approx(interpolated_mass));
  CHECK(intermediate_log_enthalpy == custom_approx(interpolated_log_enthalpy));

  const auto deserialized_tov_out_full =
      serialize_and_deserialize(tov_out_full);
  const auto deserialized_tov_out_intermediate =
      serialize_and_deserialize(tov_out_intermediate);
  const double intermediate_radius_ds{
      deserialized_tov_out_intermediate.outer_radius()};
  const double intermediate_mass_ds{
      deserialized_tov_out_intermediate.total_mass()};
  const double intermediate_log_enthalpy_ds{
      deserialized_tov_out_intermediate.log_specific_enthalpy(
          intermediate_radius_ds)};
  const double interpolated_mass_ds{
      deserialized_tov_out_full.mass_over_radius(intermediate_radius_ds) *
      intermediate_radius_ds};
  const double interpolated_log_enthalpy_ds{
      deserialized_tov_out_full.log_specific_enthalpy(intermediate_radius_ds)};
  CHECK(intermediate_mass_ds == custom_approx(interpolated_mass_ds));
  CHECK(intermediate_log_enthalpy_ds ==
        custom_approx(interpolated_log_enthalpy_ds));
}

void test_tov_dp_dr(const EquationsOfState::EquationOfState<true, 1>& eos) {
  INFO("dp/dr");
  const double central_rest_mass_density = 1.0e-3;
  const RelativisticEuler::Solutions::TovSolution radial_tov_solution{
      eos, central_rest_mass_density};

  // Evaluate the radial solution at equally spaced points
  const size_t num_radial_pts = 500;
  const double dx = radial_tov_solution.outer_radius() / num_radial_pts;
  DataVector radii{num_radial_pts};
  Scalar<DataVector> density{num_radial_pts};
  Scalar<DataVector> pressure{num_radial_pts};
  DataVector dp_dr{num_radial_pts};
  for (size_t i = 0; i < num_radial_pts; ++i) {
    const double radius = i * dx;
    radii[i] = radius;
    const double mass_over_radius =
        radial_tov_solution.mass_over_radius(radius);
    const double specific_enthalpy =
        exp(radial_tov_solution.log_specific_enthalpy(radius));
    const Scalar<double> density_i =
        eos.rest_mass_density_from_enthalpy(Scalar<double>(specific_enthalpy));
    get(density)[i] = get(density_i);
    get(pressure)[i] = get(eos.pressure_from_density(density_i));
    // This is the TOV equation in its standard form
    if (radius > 0.) {
      const double specific_internal_energy =
          get(eos.specific_internal_energy_from_density(density_i));
      dp_dr[i] =
          -(get(density)[i] * (1. + specific_internal_energy) +
            get(pressure)[i]) *
          (mass_over_radius / radius + 4. * M_PI * radius * get(pressure)[i]) /
          (1. - 2 * mass_over_radius);
    } else {
      dp_dr[i] = 0.;
      // Check the central density
      CHECK(get(density)[i] == approx(central_rest_mass_density));
    }
  }

  // Take a finite-difference numerical derivative of the pressure from the
  // radial solution, and compare to the TOV equation dp/dr
  auto custom_approx = Approx::custom().epsilon(2.e-5);
  for (size_t i = 2; i < num_radial_pts - 2; ++i) {
    CAPTURE(i);
    CAPTURE(radii[i]);
    CAPTURE(radial_tov_solution.outer_radius());
    CAPTURE(get(pressure)[i]);
    CAPTURE(get(density)[i]);
    if (radii[i + 2] < radial_tov_solution.outer_radius()) {
      CHECK((-get(pressure)[i + 2] / 12.0 + 2.0 / 3.0 * get(pressure)[i + 1] -
             2.0 / 3.0 * get(pressure)[i - 1] + get(pressure)[i - 2] / 12.0) /
                dx ==
            custom_approx(dp_dr[i]));
    } else if (radii[i] >= radial_tov_solution.outer_radius()) {
      CHECK(dp_dr[i] == 0.0);
    }
  }
}

void test_baumgarte_shapiro() {
  INFO("BaumgarteShapiro");
  // Reproduces Fig. 1.2 in BaumgarteShapiro, as suggested in footnote 25 on p.
  // 18, and as listed in Table 14.1
  // We use the polytropic scaling relations to prevent
  // nonsensical behavior inside of the NS
  const double K = 100.0;
  const double Gamma = 2.0;
  const EquationsOfState::PolytropicFluid<true> eos{K, Gamma};
  const double central_energy_density = 0.42 / K;
  const double K_over_Gamma_minus_1 = K / (Gamma - 1);
  const double central_rest_mass_density =
      (sqrt(1.0 + 4.0 * K_over_Gamma_minus_1 * central_energy_density) - 1.) /
      (2 * K_over_Gamma_minus_1);
  const RelativisticEuler::Solutions::TovSolution tov{
      eos, central_rest_mass_density};
  // The values in BaumgarteShapiro are given to this precision
  // rescale macroscopic quantites to new units
  const double target_total_mass = 0.164 * pow(K, 0.5);
  const double target_outer_radius = 0.763 * pow(K, 0.5);
  Approx custom_approx = Approx::custom().epsilon(1.e-03).scale(pow(K, 0.5));
  CHECK(tov.total_mass() == custom_approx(target_total_mass));
  CHECK(tov.outer_radius() == custom_approx(target_outer_radius));
}

void test_tov_isotropic(const EquationsOfState::EquationOfState<true, 1>& eos,
                        const double central_mass_density) {
  INFO("Isotropic");
  const RelativisticEuler::Solutions::TovSolution tov_areal{
      eos, central_mass_density,
      RelativisticEuler::Solutions::TovCoordinates::Schwarzschild};
  const RelativisticEuler::Solutions::TovSolution tov_isotropic{
      eos, central_mass_density,
      RelativisticEuler::Solutions::TovCoordinates::Isotropic};
  const double outer_isotropic_radius = tov_isotropic.outer_radius();
  CHECK(tov_areal.total_mass() == approx(tov_isotropic.total_mass()));
  const double outer_areal_radius =
      outer_isotropic_radius *
      square(tov_isotropic.conformal_factor(outer_isotropic_radius));
  CHECK(tov_areal.outer_radius() == approx(outer_areal_radius));
  CHECK(tov_isotropic.mass_over_radius(0.) == approx(0.));
  CHECK(tov_isotropic.mass_over_radius(outer_isotropic_radius) ==
        approx(tov_isotropic.total_mass() / outer_areal_radius));
  CHECK(
      tov_isotropic.log_specific_enthalpy(0.) ==
      approx(log(get(hydro::relativistic_specific_enthalpy(
          Scalar<double>{central_mass_density},
          eos.specific_internal_energy_from_density(
              Scalar<double>{central_mass_density}),
          eos.pressure_from_density(Scalar<double>{central_mass_density}))))));
  CHECK(tov_isotropic.log_specific_enthalpy(outer_isotropic_radius) ==
        approx(0.));
  CHECK(tov_isotropic.conformal_factor(outer_isotropic_radius) ==
        approx(1 + 0.5 * tov_isotropic.total_mass() / outer_isotropic_radius));
}

void test_rueter() {
  INFO("Rueter");
  // Reproduces the values in Sec. V.C and Fig. 8 in
  // https://arxiv.org/abs/1708.07358
  const EquationsOfState::PolytropicFluid<true> eos{123.6489, 2};
  RelativisticEuler::Solutions::TovSolution solution{
      eos,
      0.0008087415253997405,  // Central enthalpy h=1.2
      RelativisticEuler::Solutions::TovCoordinates::Isotropic};
  const double outer_radius = solution.outer_radius();
  // The values in the paper are given to this precision
  Approx custom_approx = Approx::custom().epsilon(1e-4).scale(1.);
  CHECK(outer_radius == custom_approx(9.7098));
  CHECK(solution.conformal_factor(0.) == custom_approx(1.16));
  CHECK(solution.conformal_factor(outer_radius) == custom_approx(1.0727));
}

void test_legendre_q1() {
  INFO("Legendre Q1");
  using RelativisticEuler::Solutions::tov_detail::deriv_legendre_q1;
  using RelativisticEuler::Solutions::tov_detail::legendre_q1;
  // Reference values computed with mpmath at 40 digits of precision from
  // Q_1(x) = x artanh(1/x) - 1 and Q_1'(x) = artanh(1/x) - x / (x^2 - 1).
  // The values cover both the closed form and the series (x >= 4).
  const std::array<std::array<double, 3>, 7> reference_values{
      {{{1.5, 0.20707843432557528095, -0.3952810437829498127}},
       {{2.0, 0.098612288668109691395, -0.11736052233261182097}},
       {{3.999, 0.021662505832790262602, -0.011262748415435162769}},
       {{4.0, 0.021651247531981366411, -0.011253854783671325064}},
       {{10.0, 0.0033534773107558063573, -0.00067475327902542946528}},
       {{100.0, 0.000033335333476201588211, -6.667466752389842179e-7}},
       {{1.0e4, 3.3333333533333334762e-9, -6.6666667466666675238e-13}}}};
  // Compare relative to the (possibly tiny) reference values
  const Approx relative_approx = Approx::custom().epsilon(5.e-14).scale(0.);
  for (const auto& [x, q1, dq1] : reference_values) {
    CAPTURE(x);
    CHECK(legendre_q1(x) == relative_approx(q1));
    CHECK(deriv_legendre_q1(x) == relative_approx(dq1));
  }
  // Q_1 solves Legendre's equation of degree one,
  // d/dx[(x^2 - 1) dQ_1/dx] = 2 Q_1. Check with finite differences of Q_1'.
  for (const double x : {1.7, 3.0, 3.99, 4.01, 25.0}) {
    CAPTURE(x);
    const auto flux = [](const std::array<double, 1>& local_x) {
      return (square(local_x[0]) - 1.) * deriv_legendre_q1(local_x[0]);
    };
    const double deriv_flux =
        numerical_derivative(flux, std::array{x}, 0, 1.e-4 * x);
    CHECK(deriv_flux == approx(2. * legendre_q1(x)).epsilon(1.e-9));
  }
}

void test_tov_harmonic() {
  INFO("Harmonic");
  using RelativisticEuler::Solutions::TovCoordinates;
  using RelativisticEuler::Solutions::TovSolution;
  const EquationsOfState::PolytropicFluid<true> eos{100.0, 2.0};
  {
    INFO("Canonical star");
    // Reference values computed independently with scipy (DOP853 with relative
    // tolerance 1e-13) by integrating the TOV equations together with the
    // harmonic condition, and checked against an integration of the
    // second-order ODE for the harmonic radius in the areal radius.
    const TovSolution tov{eos, 1.28e-3, TovCoordinates::Harmonic};
    CHECK(tov.coordinate_system() == TovCoordinates::Harmonic);
    const Approx custom_approx = Approx::custom().epsilon(1.e-9).scale(1.);
    CHECK(tov.total_mass() == custom_approx(1.4001597295166488));
    CHECK(tov.outer_radius() == custom_approx(8.164737727360704));
    CHECK(tov.harmonic_exterior_constant() ==
          custom_approx(-2.0876684202842486));
    CHECK(tov.dlog_harmonic_radius_dlog_areal_radius(tov.outer_radius()) ==
          custom_approx(1.1800797086138597));
    CHECK(tov.conformal_factor(tov.outer_radius()) ==
          custom_approx(sqrt(9.585624017232606 / 8.164737727360704)));
    CHECK(tov.conformal_factor(0.) == custom_approx(1.1847860160843815));
  }
  // B / R for a sequence of stars (same reference as above)
  const std::array<std::array<double, 2>, 5> central_densities_and_b_over_r{
      {{{1.e-5, -0.281902}},
       {{1.e-4, -0.275243}},
       {{4.e-4, -0.256112}},
       {{1.28e-3, -0.217792}},
       {{3.e-3, -0.178463}}}};
  for (const auto& [central_density, b_over_r] :
       central_densities_and_b_over_r) {
    CAPTURE(central_density);
    const TovSolution tov_areal{eos, central_density,
                                TovCoordinates::Schwarzschild};
    const TovSolution tov_isotropic{eos, central_density,
                                    TovCoordinates::Isotropic};
    const TovSolution tov{eos, central_density, TovCoordinates::Harmonic};
    const double total_mass = tov.total_mass();
    const double outer_radius = tov.outer_radius();
    const double outer_areal_radius =
        square(tov.conformal_factor(outer_radius)) * outer_radius;
    const double exterior_constant = tov.harmonic_exterior_constant();
    // The coordinate choice doesn't change the physical properties of the star
    CHECK(total_mass == approx(tov_areal.total_mass()));
    CHECK(outer_areal_radius == approx(tov_areal.outer_radius()));
    CHECK(tov.injection_energy() == approx(tov_areal.injection_energy()));
    CHECK(tov.mass_over_radius(outer_radius) ==
          approx(total_mass / outer_areal_radius));
    CHECK(tov.log_specific_enthalpy(0.) ==
          approx(tov_areal.log_specific_enthalpy(0.)));
    CHECK(tov.log_specific_enthalpy(outer_radius) == approx(0.));
    // The values are given to this precision
    CHECK(exterior_constant / outer_areal_radius ==
          Approx::custom().epsilon(5.e-6).scale(1.)(b_over_r));
    // The harmonic radius is smaller than in harmonic Schwarzschild
    // coordinates (because B < 0) but larger than the isotropic radius
    CHECK(outer_radius < outer_areal_radius - total_mass);
    CHECK(outer_radius > tov_isotropic.outer_radius());
    // Regularity at the center
    CHECK(tov.dlog_harmonic_radius_dlog_areal_radius(0.) == 1.);
    CHECK(tov.mass_over_radius(0.) == 0.);
    {
      INFO("Matching to the exterior solution");
      CHECK(tov.harmonic_radius_in_exterior(outer_areal_radius) ==
            approx(outer_radius));
      // w = dln(rbar)/dln(r) is continuous at the surface
      CHECK(tov.dlog_harmonic_radius_dlog_areal_radius(outer_radius) ==
            approx(outer_areal_radius / outer_radius *
                   tov.dr_harmonic_radius_in_exterior(outer_areal_radius)));
      // Explicit form of the exterior solution
      const double areal_radius = 3. * outer_areal_radius;
      const double x = areal_radius / total_mass - 1.;
      const double expected_harmonic_radius =
          areal_radius - total_mass +
          exterior_constant *
              RelativisticEuler::Solutions::tov_detail::legendre_q1(x);
      CHECK(tov.harmonic_radius_in_exterior(areal_radius) ==
            approx(expected_harmonic_radius));
      const auto harmonic_radius =
          [&tov](const std::array<double, 1>& local_areal_radius) {
            return tov.harmonic_radius_in_exterior(local_areal_radius[0]);
          };
      CHECK(numerical_derivative(harmonic_radius, std::array{areal_radius}, 0,
                                 1.e-3 * areal_radius) ==
            approx(tov.dr_harmonic_radius_in_exterior(areal_radius))
                .epsilon(1.e-10));
    }
    {
      INFO("Inverse of the exterior solution");
      const DataVector harmonic_radii{
          outer_radius,       1.0001 * outer_radius, 1.5 * outer_radius,
          10. * outer_radius, 1.e3 * outer_radius,   1.e6 * outer_radius};
      const DataVector areal_radii =
          tov.areal_radius_in_exterior(harmonic_radii);
      CHECK(areal_radii[0] == approx(outer_areal_radius));
      for (size_t i = 0; i < harmonic_radii.size(); ++i) {
        CAPTURE(harmonic_radii[i]);
        CHECK(tov.areal_radius_in_exterior(harmonic_radii[i]) ==
              areal_radii[i]);
        CHECK(tov.harmonic_radius_in_exterior(areal_radii[i]) ==
              approx(harmonic_radii[i]));
      }
      // Asymptotically rbar = r - M
      CHECK(areal_radii[5] - total_mass ==
            approx(harmonic_radii[5]).epsilon(1.e-14));
    }
    {
      INFO("Interior consistency: dr/drbar = psi^2 / w");
      const auto areal_radius =
          [&tov](const std::array<double, 1>& harmonic_radius) {
            return square(tov.conformal_factor(harmonic_radius[0])) *
                   harmonic_radius[0];
          };
      for (const double fraction : {0.1, 0.3, 0.5, 0.7, 0.9}) {
        CAPTURE(fraction);
        const double harmonic_radius = fraction * outer_radius;
        const double numerical_dr_areal_radius = numerical_derivative(
            areal_radius, std::array{harmonic_radius}, 0, 1.e-3 * outer_radius);
        CHECK(
            numerical_dr_areal_radius ==
            approx(square(tov.conformal_factor(harmonic_radius)) /
                   tov.dlog_harmonic_radius_dlog_areal_radius(harmonic_radius))
                .epsilon(1.e-7));
      }
    }
    {
      INFO("Serialization");
      const auto deserialized_tov = serialize_and_deserialize(tov);
      CHECK(deserialized_tov.coordinate_system() == TovCoordinates::Harmonic);
      CHECK(deserialized_tov.outer_radius() == outer_radius);
      CHECK(deserialized_tov.harmonic_exterior_constant() == exterior_constant);
      const double harmonic_radius = 0.6 * outer_radius;
      CHECK(deserialized_tov.conformal_factor(harmonic_radius) ==
            tov.conformal_factor(harmonic_radius));
      CHECK(deserialized_tov.dlog_harmonic_radius_dlog_areal_radius(
                harmonic_radius) ==
            tov.dlog_harmonic_radius_dlog_areal_radius(harmonic_radius));
      CHECK(deserialized_tov.areal_radius_in_exterior(2. * outer_radius) ==
            tov.areal_radius_in_exterior(2. * outer_radius));
    }
  }
}

SPECTRE_TEST_CASE("Unit.PointwiseFunctions.AnalyticSolutions.Gr.Tov",
                  "[Unit][PointwiseFunctions]") {
  std::unique_ptr<EquationsOfState::EquationOfState<true, 1>>
      equation_of_state =
          std::make_unique<EquationsOfState::PolytropicFluid<true>>(
              polytropic_constant, 2.0);
  /* Each iteration of the loop is for a different value of the final
     log_enthalpy in the integration. This is done to test the interpolation:
     the integration is stopped at some final log_enthalpy between the center
     and surface, and values are compared to those obtained by interpolation of
     the full integration up to the surface.
  */
  const size_t num_pts = 25;
  for (size_t i = 0; i < num_pts; i++) {
    test_tov(*equation_of_state, 1.0e-10, num_pts, i, true);
    test_tov(*equation_of_state, 1.0e-03, num_pts, i, false);
  }

  test_tov_dp_dr(*equation_of_state);
  test_baumgarte_shapiro();
  test_tov_isotropic(*equation_of_state, 1.e-3);
  test_rueter();
  test_legendre_q1();
  test_tov_harmonic();
}

}  // namespace
