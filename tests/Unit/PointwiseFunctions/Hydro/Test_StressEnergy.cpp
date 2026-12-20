// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <cmath>
#include <cstddef>
#include <string>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tags/TempTensor.hpp"
#include "DataStructures/TempBuffer.hpp"
#include "DataStructures/Tensor/EagerMath/DeterminantAndInverse.hpp"
#include "DataStructures/Tensor/EagerMath/DotProduct.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/GrMhd/GhValenciaDivClean/StressEnergy.hpp"
#include "Framework/CheckWithRandomValues.hpp"
#include "Framework/SetupLocalPythonEnvironment.hpp"
#include "Helpers/DataStructures/DataBox/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "Helpers/PointwiseFunctions/GeneralRelativity/TestHelpers.hpp"
#include "PointwiseFunctions/GeneralRelativity/InverseSpacetimeMetric.hpp"
#include "PointwiseFunctions/GeneralRelativity/SpacetimeMetric.hpp"
#include "PointwiseFunctions/Hydro/ComovingMagneticField.hpp"
#include "PointwiseFunctions/Hydro/LorentzFactor.hpp"
#include "PointwiseFunctions/Hydro/StressEnergy.hpp"
#include "Utilities/MakeWithValue.hpp"

namespace {
// Verifies that the trace-reversed stress-energy tensor, computed from the
// upper-index stress-energy tensor, matches the result of the function
// "trace_reversed_stress_energy" from
// Evolution/Systems/GrMhd/GhValenciaDivClean/StressEnergy.cpp.
// Note: The function "trace_reversed_stress_energy" only supports DataVector,
// so this test is restricted to DataVector.
void consistency_check(const DataVector& used_for_size) {
  MAKE_GENERATOR(generator);

  // Generate random lapse, shift, spatial metric.
  const auto lapse =
      TestHelpers::gr::random_lapse(make_not_null(&generator), used_for_size);
  const auto shift = TestHelpers::gr::random_shift<3>(make_not_null(&generator),
                                                      used_for_size);
  const auto spatial_metric = TestHelpers::gr::random_spatial_metric<3>(
      make_not_null(&generator), used_for_size);
  const tnsr::II<DataVector, 3, Frame::Inertial> inverse_spatial_metric =
      determinant_and_inverse(spatial_metric).second;

  std::uniform_real_distribution<> distribution1(-1.0, 1.0);
  std::uniform_real_distribution<> distribution2(0.01, 1.0);

  // Generate random hydro variables.
  auto spatial_velocity = make_with_random_values<tnsr::I<DataVector, 3>>(
      make_not_null(&generator), make_not_null(&distribution1), used_for_size);
  const auto magnetic_field = make_with_random_values<tnsr::I<DataVector, 3>>(
      make_not_null(&generator), make_not_null(&distribution1), used_for_size);

  const auto rest_mass_density = make_with_random_values<Scalar<DataVector>>(
      make_not_null(&generator), make_not_null(&distribution2), used_for_size);
  const auto pressure = make_with_random_values<Scalar<DataVector>>(
      make_not_null(&generator), make_not_null(&distribution2), used_for_size);
  const auto specific_internal_energy =
      make_with_random_values<Scalar<DataVector>>(make_not_null(&generator),
                                                  make_not_null(&distribution2),
                                                  used_for_size);

  TempBuffer<tmpl::list<
      ::Tags::TempScalar<0, DataVector>, ::Tags::TempScalar<1, DataVector>,
      ::Tags::TempScalar<2, DataVector>, ::Tags::TempScalar<3, DataVector>,
      ::Tags::TempScalar<4, DataVector>, ::Tags::TempScalar<5, DataVector>,
      ::Tags::Tempi<6, 3, Frame::Inertial, DataVector>,
      ::Tags::Tempi<7, 3, Frame::Inertial, DataVector>,
      ::Tags::Tempaa<8, 3, Frame::Inertial, DataVector>,
      ::Tags::Tempaa<9, 3, Frame::Inertial, DataVector>,
      ::Tags::Tempaa<10, 3, Frame::Inertial, DataVector>,
      ::Tags::Tempaa<11, 3, Frame::Inertial, DataVector>,
      ::Tags::TempAA<12, 3, Frame::Inertial, DataVector>,
      ::Tags::TempAA<13, 3, Frame::Inertial, DataVector>>>
      buffer(get_size(used_for_size));

  auto& spatial_velocity_squared =
      get<::Tags::TempScalar<0, DataVector>>(buffer);
  auto& magnetic_field_squared = get<::Tags::TempScalar<1, DataVector>>(buffer);
  auto& magnetic_field_dot_spatial_velocity =
      get<::Tags::TempScalar<2, DataVector>>(buffer);
  auto& lorentz_factor_v = get<::Tags::TempScalar<3, DataVector>>(buffer);
  auto& one_over_w_squared = get<::Tags::TempScalar<4, DataVector>>(buffer);
  auto& comoving_magnetic_field_magnitude_v =
      get<::Tags::TempScalar<5, DataVector>>(buffer);

  auto& spatial_velocity_one_form =
      get<::Tags::Tempi<6, 3, Frame::Inertial, DataVector>>(buffer);
  auto& magnetic_field_one_form =
      get<::Tags::Tempi<7, 3, Frame::Inertial, DataVector>>(buffer);

  auto& spacetime_metric_v =
      get<::Tags::Tempaa<8, 3, Frame::Inertial, DataVector>>(buffer);
  auto& stress_energy_tensor_lowered =
      get<::Tags::Tempaa<9, 3, Frame::Inertial, DataVector>>(buffer);
  auto& trace_reversed_stress_energy_tensor_v =
      get<::Tags::Tempaa<10, 3, Frame::Inertial, DataVector>>(buffer);
  auto& trace_reversed_stress_energy_tensor_calc =
      get<::Tags::Tempaa<11, 3, Frame::Inertial, DataVector>>(buffer);
  auto& inverse_spacetime_metric_v =
      get<::Tags::TempAA<12, 3, Frame::Inertial, DataVector>>(buffer);
  auto& stress_energy_tensor_v =
      get<::Tags::TempAA<13, 3, Frame::Inertial, DataVector>>(buffer);

  dot_product(make_not_null(&spatial_velocity_squared), spatial_velocity,
              spatial_velocity, spatial_metric);

  // To avoid speeds exceeding the speed of light,
  // normalize the spatial velocity so that its magnitude is 0.6c.
  for (size_t i = 0; i < 3; ++i) {
    spatial_velocity.get(i) /= (5. / 3.) * sqrt(get(spatial_velocity_squared));
  }
  get(spatial_velocity_squared) = 9. / 25.;

  dot_product(make_not_null(&magnetic_field_squared), magnetic_field,
              magnetic_field, spatial_metric);
  dot_product(make_not_null(&magnetic_field_dot_spatial_velocity),
              magnetic_field, spatial_velocity, spatial_metric);
  hydro::lorentz_factor(make_not_null(&lorentz_factor_v),
                        spatial_velocity_squared);
  get(one_over_w_squared) = 1. / square(get(lorentz_factor_v));

  tenex::evaluate<ti::i>(
      make_not_null(&spatial_velocity_one_form),
      spatial_velocity(ti::J) * spatial_metric(ti::j, ti::i));

  tenex::evaluate<ti::i>(make_not_null(&magnetic_field_one_form),
                         magnetic_field(ti::J) * spatial_metric(ti::j, ti::i));

  hydro::comoving_magnetic_field_squared(
      make_not_null(&comoving_magnetic_field_magnitude_v),
      magnetic_field_squared, magnetic_field_dot_spatial_velocity,
      lorentz_factor_v);
  get(comoving_magnetic_field_magnitude_v) =
      sqrt(get(comoving_magnetic_field_magnitude_v));

  hydro::stress_energy_tensor(
      make_not_null(&stress_energy_tensor_v), rest_mass_density,
      specific_internal_energy, pressure, lorentz_factor_v, lapse,
      comoving_magnetic_field_magnitude_v, spatial_velocity, shift,
      magnetic_field, spatial_metric, inverse_spatial_metric);

  gr::spacetime_metric(make_not_null(&spacetime_metric_v), lapse, shift,
                       spatial_metric);

  gr::inverse_spacetime_metric(make_not_null(&inverse_spacetime_metric_v),
                               lapse, shift, inverse_spatial_metric);

  tnsr::a<DataVector, 3> four_velocity_one_form_buffer;
  tnsr::a<DataVector, 3> comoving_magnetic_field_one_form_buffer;
  ::grmhd::GhValenciaDivClean::trace_reversed_stress_energy(
      make_not_null(&trace_reversed_stress_energy_tensor_v),
      make_not_null(&four_velocity_one_form_buffer),
      make_not_null(&comoving_magnetic_field_one_form_buffer),
      rest_mass_density, spatial_velocity_one_form, magnetic_field_one_form,
      magnetic_field_squared, magnetic_field_dot_spatial_velocity,
      lorentz_factor_v, one_over_w_squared, pressure, specific_internal_energy,
      spacetime_metric_v, shift, lapse);

  tenex::evaluate<ti::a, ti::b>(make_not_null(&stress_energy_tensor_lowered),
                                stress_energy_tensor_v(ti::C, ti::D) *
                                    spacetime_metric_v(ti::c, ti::a) *
                                    spacetime_metric_v(ti::d, ti::b));
  tenex::evaluate<ti::a, ti::b>(
      make_not_null(&trace_reversed_stress_energy_tensor_calc),
      stress_energy_tensor_lowered(ti::a, ti::b) -
          0.5 * spacetime_metric_v(ti::a, ti::b) *
              inverse_spacetime_metric_v(ti::C, ti::D) *
              stress_energy_tensor_lowered(ti::d, ti::c));

  // Test cases sometimes fail with the default scale/epsilon value due to
  // catastrophic cancellation in the computation for the test.
  // Therefore, we use a custom scale and epsilon values here.
  Approx approx = Approx::custom().epsilon(1.e-11).scale(1.0);
  CHECK_ITERABLE_CUSTOM_APPROX(trace_reversed_stress_energy_tensor_calc,
                               trace_reversed_stress_energy_tensor_v, approx);
}
}  // namespace

namespace hydro {

SPECTRE_TEST_CASE("Unit.PointwiseFunctions.Hydro.StressEnergy",
                  "[Unit][Hydro]") {
  pypp::SetupLocalPythonEnvironment local_python_env(
      "PointwiseFunctions/Hydro/Python/");
  const DataVector used_for_size(5);
  const double tolerance(1.e-11);
  pypp::check_with_random_values<1>(&energy_density<DataVector>,
                                    "Test_StressEnergy", {"energy_density"},
                                    {{{0.0, 1.0}}}, used_for_size);
  pypp::check_with_random_values<1>(&momentum_density<DataVector>,
                                    "Test_StressEnergy", {"momentum_density"},
                                    {{{0.0, 1.0}}}, used_for_size);
  pypp::check_with_random_values<1>(
      &stress_energy_tensor<DataVector>, "Test_StressEnergy",
      {"stress_energy_tensor"}, {{{0.0, 1.0}}}, used_for_size, tolerance);

  consistency_check(used_for_size);
  TestHelpers::db::test_compute_tag<
      hydro::Tags::StressEnergyCompute<DataVector>>("StressEnergy");
}

SPECTRE_TEST_CASE("Unit.PointwiseFunctions.Hydro.MomentumDensityCancellation",
                  "[Unit][Hydro]") {
  struct State {
    std::array<double, 3> velocity{};
    std::array<double, 3> magnetic_field{};
    double density = 1.;
    bool curved_metric = false;
    double enthalpy = 1.;
  };
  const double large_field = std::ldexp(1., 30);
  const double nonbinary_field = 1.e9 + 0.1;
  const std::array states{
      State{.velocity = {0.5, 0.5, 0.5},
            .magnetic_field = {large_field, large_field, large_field}},
      State{.velocity = {0.499, 0.499, 0.499},
            .magnetic_field = {large_field, large_field, large_field}},
      State{.velocity = {0.499, 0.499, 0.499},
            .magnetic_field = {large_field, large_field, large_field},
            .density = 1.e-20},
      State{.velocity = {0.499, std::nextafter(0.499, 1.), 0.499},
            .magnetic_field = {nonbinary_field, nonbinary_field,
                               nonbinary_field}},
      State{
          .velocity = {0.2, std::nextafter(0.2, 1.), 0.2},
          .magnetic_field = {nonbinary_field, nonbinary_field, nonbinary_field},
          .curved_metric = true},
      State{.velocity = {0.2, 0.1, -0.3},
            .magnetic_field = {1., 2., -0.5},
            .density = 0.73,
            .curved_metric = true,
            .enthalpy = 1.3},
      State{.velocity = {0.2, 0., 0.}, .magnetic_field = {0., 100., 0.}},
      State{.velocity = {0.2, 0.1, -0.3}, .curved_metric = true}};

  const DataVector size(states.size());
  auto densities = make_with_value<Scalar<DataVector>>(size, 0.);
  auto enthalpies = make_with_value<Scalar<DataVector>>(size, 0.);
  auto lorentz_factors = make_with_value<Scalar<DataVector>>(size, 0.);
  auto velocities = make_with_value<tnsr::I<DataVector, 3>>(size, 0.);
  auto fields = make_with_value<tnsr::I<DataVector, 3>>(size, 0.);
  auto metrics = make_with_value<tnsr::ii<DataVector, 3>>(size, 0.);
  auto expected = make_with_value<tnsr::I<DataVector, 3>>(size, 0.);
  const auto tolerance = Approx::custom().epsilon(1.e-12).scale(0.);

  // Evaluate the original electromagnetic contraction in high precision,
  // using the exact binary64 inputs to distinguish cancellation from errors
  // in representing the initial conditions.
  using HighPrecision = boost::multiprecision::cpp_bin_float_100;
  for (size_t s = 0; s < states.size(); ++s) {
    CAPTURE(s);
    const auto& state = states.at(s);
    const Scalar<double> density{state.density};
    const Scalar<double> enthalpy{state.enthalpy};
    tnsr::I<double, 3> velocity{};
    tnsr::I<double, 3> field{};
    tnsr::ii<double, 3> metric{};
    for (size_t i = 0; i < 3; ++i) {
      velocity.get(i) = state.velocity.at(i);
      field.get(i) = state.magnetic_field.at(i);
      for (size_t j = i; j < 3; ++j) {
        metric.get(i, j) = i == j ? 1. : 0.;
      }
    }
    if (state.curved_metric) {
      get<0, 0>(metric) = 1.25;
      get<1, 1>(metric) = 0.875;
      get<2, 2>(metric) = 1.125;
      get<0, 1>(metric) = 0.125;
      get<0, 2>(metric) = -0.0625;
      get<1, 2>(metric) = 0.03125;
    }
    const auto w = lorentz_factor(dot_product(velocity, velocity, metric));
    tnsr::I<double, 3> momentum{};
    momentum_density_from_metric(make_not_null(&momentum), density, enthalpy,
                                 velocity, w, field, metric);

    HighPrecision field_squared = 0;
    HighPrecision field_dot_velocity = 0;
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        const HighPrecision lowered_term =
            HighPrecision(field.get(i)) * metric.get(i, j);
        field_squared += lowered_term * field.get(j);
        field_dot_velocity += lowered_term * velocity.get(j);
      }
    }
    get(densities)[s] = get(density);
    get(enthalpies)[s] = get(enthalpy);
    get(lorentz_factors)[s] = get(w);
    for (size_t i = 0; i < 3; ++i) {
      const HighPrecision reference = (field_squared * velocity.get(i) -
                                       field_dot_velocity * field.get(i)) +
                                      HighPrecision(get(density)) *
                                          get(enthalpy) * get(w) * get(w) *
                                          velocity.get(i);
      const auto reference_double = static_cast<double>(reference);
      CHECK(momentum.get(i) == tolerance(reference_double));
      expected.get(i)[s] = reference_double;
      velocities.get(i)[s] = velocity.get(i);
      fields.get(i)[s] = field.get(i);
      for (size_t j = i; j < 3; ++j) {
        metrics.get(i, j)[s] = metric.get(i, j);
      }
    }
  }
  tnsr::I<DataVector, 3> momentum{};
  momentum_density_from_metric(make_not_null(&momentum), densities, enthalpies,
                               velocities, lorentz_factors, fields, metrics);
  CHECK_ITERABLE_CUSTOM_APPROX(momentum, expected, tolerance);
}

}  // namespace hydro
