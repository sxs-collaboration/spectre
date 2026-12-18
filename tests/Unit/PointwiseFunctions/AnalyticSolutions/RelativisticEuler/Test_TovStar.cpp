// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <pup.h>
#include <random>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/EagerMath/Trace.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/Creators/Rectilinear.hpp"
#include "Domain/Domain.hpp"
#include "Framework/TestCreation.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/PointwiseFunctions/AnalyticSolutions/GeneralRelativity/VerifyGrSolution.hpp"
#include "Helpers/PointwiseFunctions/AnalyticSolutions/GrMhd/VerifyGrMhdSolution.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "PointwiseFunctions/AnalyticSolutions/RelativisticEuler/TovStar.hpp"
#include "PointwiseFunctions/GeneralRelativity/Christoffel.hpp"
#include "PointwiseFunctions/GeneralRelativity/DerivativesOfSpacetimeMetric.hpp"
#include "PointwiseFunctions/GeneralRelativity/InverseSpacetimeMetric.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/Factory.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "PointwiseFunctions/InitialDataUtilities/InitialData.hpp"
#include "PointwiseFunctions/InitialDataUtilities/Tags/InitialData.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Serialization/RegisterDerivedClassesWithCharm.hpp"
#include "Utilities/Serialization/Serialize.hpp"
#include "Utilities/StdArrayHelpers.hpp"

namespace RelativisticEuler::Solutions {
namespace {

using TovCoordinates = RelativisticEuler::Solutions::TovCoordinates;

void verify_solution(const TovStar& solution, const std::array<double, 3>& x) {
  const std::array<double, 3> dx{{1.e-4, 1.e-4, 1.e-4}};
  domain::creators::Brick brick(x - dx, x + dx, {{0, 0, 0}}, {{5, 5, 5}},
                                {{false, false, false}});
  Mesh<3> mesh{brick.initial_extents()[0], Spectral::Basis::Legendre,
               Spectral::Quadrature::GaussLobatto};
  const auto domain = brick.create_domain();
  verify_grmhd_solution(solution, domain.blocks()[0], mesh, 1.e-7, 1.234,
                        1.e-4);

  // Check that analytically computed dp/dx^i actually equals numerical
  // derivative of pressure
  using DerivPressure = ::Tags::deriv<hydro::Tags::Pressure<double>,
                                      tmpl::size_t<3>, Frame::Inertial>;
  const auto dpdx_from_solution = get<DerivPressure>(solution.variables(
      tnsr::I<double, 3>(x), 0.0, tmpl::list<DerivPressure>{}));

  for (size_t d = 0; d < 3; ++d) {
    using Pressure = hydro::Tags::Pressure<double>;

    const auto dpdx_numerical =
        numerical_derivative(
            [&solution](const std::array<double, 3>& local_x) {
              return std::array<double, 1>{get(get<Pressure>(solution.variables(
                  tnsr::I<double, 3>(local_x), 0., tmpl::list<Pressure>{})))};
            },
            x, d, 1e-4)
            .at(0);

    CHECK(dpdx_numerical - dpdx_from_solution.get(d) ==
          Approx::custom().epsilon(1.0e-10).scale(1.0));
  }
}

// Compare the radial derivatives of the conformal factor and the areal radius,
// which are used internally to compute the metric derivatives, to finite
// differences
void verify_radial_derivatives(const TovStar& solution, const double radius) {
  CAPTURE(radius);
  using ConformalFactor = tov_detail::Tags::ConformalFactor<double>;
  using DrConformalFactor = tov_detail::Tags::DrConformalFactor<double>;
  using ArealRadius = tov_detail::Tags::ArealRadius<double>;
  using DrArealRadius = tov_detail::Tags::DrArealRadius<double>;
  const auto point = [](const double local_radius) {
    return tnsr::I<double, 3>{
        {{0.36 * local_radius, 0.48 * local_radius, 0.8 * local_radius}}};
  };
  const auto analytic_derivs = solution.variables(
      point(radius), 0., tmpl::list<DrConformalFactor, DrArealRadius>{});
  const auto conformal_factor_and_areal_radius =
      [&solution, &point](const std::array<double, 1>& local_radius) {
        const auto vars =
            solution.variables(point(local_radius[0]), 0.,
                               tmpl::list<ConformalFactor, ArealRadius>{});
        return std::array<double, 2>{
            {get(get<ConformalFactor>(vars)), get(get<ArealRadius>(vars))}};
      };
  const auto numerical_derivs = numerical_derivative(
      conformal_factor_and_areal_radius, std::array{radius}, 0, 1.e-3);
  const Approx custom_approx = Approx::custom().epsilon(1.e-8).scale(1.);
  CHECK(numerical_derivs[0] ==
        custom_approx(get(get<DrConformalFactor>(analytic_derivs))));
  CHECK(numerical_derivs[1] ==
        custom_approx(get(get<DrArealRadius>(analytic_derivs))));
}

// Compute the trace of the spacetime Christoffel symbols of the first kind,
// Gamma_a = g^{bc} Gamma_{abc}, which vanishes in harmonic coordinates. This is
// the gauge constraint of the generalized harmonic system with vanishing gauge
// source functions.
tnsr::a<DataVector, 3> trace_christoffel(const TovStar& solution,
                                         const tnsr::I<DataVector, 3>& x) {
  using Lapse = gr::Tags::Lapse<DataVector>;
  using Shift = gr::Tags::Shift<DataVector, 3>;
  using SpatialMetric = gr::Tags::SpatialMetric<DataVector, 3>;
  using Dim = tmpl::size_t<3>;
  const auto vars = solution.variables(
      x, 0.,
      tmpl::list<Lapse, ::Tags::dt<Lapse>,
                 ::Tags::deriv<Lapse, Dim, Frame::Inertial>, Shift,
                 ::Tags::dt<Shift>, ::Tags::deriv<Shift, Dim, Frame::Inertial>,
                 SpatialMetric, ::Tags::dt<SpatialMetric>,
                 ::Tags::deriv<SpatialMetric, Dim, Frame::Inertial>,
                 gr::Tags::InverseSpatialMetric<DataVector, 3>>{});
  const auto deriv_spacetime_metric = gr::derivatives_of_spacetime_metric(
      get<Lapse>(vars), get<::Tags::dt<Lapse>>(vars),
      get<::Tags::deriv<Lapse, Dim, Frame::Inertial>>(vars), get<Shift>(vars),
      get<::Tags::dt<Shift>>(vars),
      get<::Tags::deriv<Shift, Dim, Frame::Inertial>>(vars),
      get<SpatialMetric>(vars), get<::Tags::dt<SpatialMetric>>(vars),
      get<::Tags::deriv<SpatialMetric, Dim, Frame::Inertial>>(vars));
  const auto christoffel = gr::christoffel_first_kind(deriv_spacetime_metric);
  const auto inv_spacetime_metric = gr::inverse_spacetime_metric(
      get<Lapse>(vars), get<Shift>(vars),
      get<gr::Tags::InverseSpatialMetric<DataVector, 3>>(vars));
  return trace_last_indices(christoffel, inv_spacetime_metric);
}

void test_harmonic_gauge(const TovStar& solution,
                         const TovCoordinates coord_system) {
  INFO("Harmonic gauge condition");
  // Points in the interior and exterior of the star, including the center and
  // the surface, in various directions
  const double outer_radius = solution.radial_solution().outer_radius();
  const std::array<double, 12> fractions{
      {0., 0.01, 0.2, 0.5, 0.8, 0.99, 1., 1.01, 1.5, 3., 10., 100.}};
  const std::array<std::array<double, 3>, 3> directions{
      {{{1., 0., 0.}}, {{0.6, 0., 0.8}}, {{2. / 3., -2. / 3., 1. / 3.}}}};
  tnsr::I<DataVector, 3> x{fractions.size() * directions.size()};
  for (size_t i = 0; i < fractions.size(); ++i) {
    for (size_t j = 0; j < directions.size(); ++j) {
      for (size_t d = 0; d < 3; ++d) {
        x.get(d)[i * directions.size() + j] =
            gsl::at(fractions, i) * outer_radius *
            gsl::at(gsl::at(directions, j), d);
      }
    }
  }
  const auto trace = trace_christoffel(solution, x);
  // Check that the trace vanishes in harmonic coordinates and not in the other
  // coordinates, so the test is sensitive to the choice of coordinates
  double max_abs_trace = 0.;
  for (const auto& component : trace) {
    max_abs_trace = std::max(max_abs_trace, max(abs(component)));
  }
  CAPTURE(max_abs_trace);
  if (coord_system == TovCoordinates::Harmonic) {
    CHECK(max_abs_trace < 1.e-12);
    // Also check points that are all in the interior or all in the exterior,
    // which are evaluated with DataVectors instead of pointwise
    for (const auto& [min_fraction, max_fraction] :
         std::array<std::pair<double, double>, 2>{{{0.1, 0.95}, {1.0, 20.}}}) {
      CAPTURE(min_fraction);
      CAPTURE(max_fraction);
      tnsr::I<DataVector, 3> x_region{fractions.size()};
      for (size_t i = 0; i < fractions.size(); ++i) {
        const double radius =
            (min_fraction + (max_fraction - min_fraction) *
                                static_cast<double>(i) /
                                static_cast<double>(fractions.size() - 1)) *
            outer_radius;
        get<0>(x_region)[i] = 0.6 * radius;
        get<1>(x_region)[i] = 0.;
        get<2>(x_region)[i] = 0.8 * radius;
      }
      const auto trace_region = trace_christoffel(solution, x_region);
      for (const auto& component : trace_region) {
        CHECK(max(abs(component)) < 1.e-12);
      }
    }
  } else {
    CHECK(max_abs_trace > 1.e-3);
  }
}

void test_tov_star(const TovCoordinates coord_system) {
  CAPTURE(coord_system);
  register_classes_with_charm<RelativisticEuler::Solutions::TovStar>();
  register_classes_with_charm<EquationsOfState::PolytropicFluid<true>>();
  const std::unique_ptr<evolution::initial_data::InitialData> option_solution =
      TestHelpers::test_option_tag_factory_creation<
          evolution::initial_data::OptionTags::InitialData,
          RelativisticEuler::Solutions::TovStar>(
          "TovStar:\n"
          "  CentralDensity: 1.0e-3\n"
          "  EquationOfState:\n"
          "    PolytropicFluid:\n"
          "      PolytropicConstant: 100.0\n"
          "      PolytropicExponent: 2.0\n"
          "  Coordinates: " +
          get_output(coord_system))
          ->get_clone();
  const auto deserialized_option_solution =
      serialize_and_deserialize(option_solution);
  const auto& solution =
      dynamic_cast<const RelativisticEuler::Solutions::TovStar&>(
          *deserialized_option_solution);
  {
    INFO("Semantics");
    CHECK(solution ==
          TovStar{1.0e-3,
                  std::make_unique<EquationsOfState::PolytropicFluid<true>>(
                      100.0, 2.0),
                  coord_system});
    // Add support for arbitrary EOSes would require custom copy
    // semantics that we haven't needed yet.
    test_copy_semantics(solution);
    TovStar star_copy = solution;
    test_move_semantics(std::move(star_copy), solution);
    test_serialization(solution);
  }
  if (coord_system == TovCoordinates::Schwarzschild) {
    INFO("Properties");
    Approx custom_approx = Approx::custom().epsilon(1.0e-08).scale(1.0);
    CHECK(solution.radial_solution().outer_radius() ==
          custom_approx(10.0473500683));
    // Check a second solution
    TovStar second_solution{
        1.0e-3,
        std::make_unique<EquationsOfState::PolytropicFluid<true>>(8.0, 2.0)};
    CHECK(second_solution.radial_solution().outer_radius() ==
          custom_approx(3.4685521362));
  }

  // Check the solution numerically solves the GRMHD equations
  const double radius_of_star = solution.radial_solution().outer_radius();
  verify_solution(solution, {{0.0, 0.0, 0.0}});
  verify_solution(solution, {{0.0, 0.0, 0.5 * radius_of_star}});
  verify_solution(solution, {{0.0, radius_of_star, 0.0}});
  verify_solution(solution, {{1.5 * radius_of_star, 0.0, 0.0}});
  MAKE_GENERATOR(gen);
  std::uniform_real_distribution<> real_dis(-1.1 * radius_of_star,
                                            1.1 * radius_of_star);
  std::array<double, 3> random_point{};
  for (size_t i = 0; i < 3; i++) {
    gsl::at(random_point, i) = real_dis(gen);
  }
  verify_solution(solution, random_point);

  // Check the consistency of the metric quantities and their derivatives in
  // the interior and exterior of the star
  for (const double fraction : {0.3, 0.7, 1.5, 4.}) {
    TestHelpers::VerifyGrSolution::verify_consistency(
        solution, 0.,
        tnsr::I<double, 3>{{{0.36 * fraction * radius_of_star,
                             0.48 * fraction * radius_of_star,
                             0.8 * fraction * radius_of_star}}},
        1.e-3, 1.e-8);
  }
  if (coord_system != TovCoordinates::Schwarzschild) {
    for (const double fraction : {0.3, 0.7, 1.5, 4.}) {
      verify_radial_derivatives(solution, fraction * radius_of_star);
    }
  }
  test_harmonic_gauge(solution, coord_system);
}

SPECTRE_TEST_CASE("Unit.PointwiseFunctions.AnalyticSolutions.RelEuler.Tov",
                  "[Unit][PointwiseFunctions]") {
  test_tov_star(TovCoordinates::Schwarzschild);
  test_tov_star(TovCoordinates::Isotropic);
  test_tov_star(TovCoordinates::Harmonic);
}

}  // namespace
}  // namespace RelativisticEuler::Solutions
