// Distributed under the MIT License.
// See LICENSE.txt for details.

// \file
// Tests of power monitors.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>

#include "DataStructures/ComplexDataVector.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/ModalVector.hpp"
#include "DataStructures/StripeIterator.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Framework/TestCreation.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "NumericalAlgorithms/LinearOperators/CoefficientTransforms.hpp"
#include "NumericalAlgorithms/LinearOperators/PowerMonitors.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/BasisFunctionValue.hpp"
#include "NumericalAlgorithms/Spectral/CollocationPoints.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/Spherepack.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/SpherepackCache.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/SpherepackIterator.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"

namespace {

Mesh<3> shell_mesh(const size_t radial_extents, const size_t ell_max) {
  return Mesh<3>{
      {{radial_extents, ell_max + 1, 2 * ell_max + 1}},
      {{Spectral::Basis::Legendre, Spectral::Basis::SphericalHarmonic,
        Spectral::Basis::SphericalHarmonic}},
      {{Spectral::Quadrature::GaussLobatto, Spectral::Quadrature::Gauss,
        Spectral::Quadrature::Equiangular}}};
}

void set_constant_angular_radial_profile(
    const gsl::not_null<DataVector*> component, const Mesh<3>& mesh,
    const DataVector& radial_profile, const double scale) {
  const auto extents = mesh.extents();
  for (size_t r = 0; r < extents[0]; ++r) {
    for (size_t theta = 0; theta < extents[1]; ++theta) {
      for (size_t phi = 0; phi < extents[2]; ++phi) {
        Index<3> index{};
        index[0] = r;
        index[1] = theta;
        index[2] = phi;
        (*component)[collapsed_index(index, extents)] =
            scale * radial_profile[r];
      }
    }
  }
}

void test_power_monitors_impl() {
  const size_t number_of_points_per_dimension = 4;
  const size_t number_of_points = pow<2>(number_of_points_per_dimension);

  // Test a constant function
  const DataVector test_data_vector{number_of_points, 1.0};
  const ComplexDataVector test_complex_data_vector{
      number_of_points, std::complex<double>(1.0, 1.0)};

  const Mesh<2_st> mesh{number_of_points_per_dimension,
                        Spectral::Basis::Legendre,
                        Spectral::Quadrature::GaussLobatto};

  const auto test_power_monitors =
      PowerMonitors::power_monitors(test_data_vector, mesh);
  const auto test_power_monitors_complex =
      PowerMonitors::power_monitors(test_complex_data_vector, mesh);

  // The only non-zero modal coefficient of a constant is the one corresponding
  // to the first Legendre polynomial
  DataVector check_data_vector =
      DataVector{number_of_points_per_dimension, 0.0};
  check_data_vector[0] = 1.0 / sqrt(number_of_points_per_dimension);
  DataVector check_data_vector_complex =
      DataVector{number_of_points_per_dimension, 0.0};
  check_data_vector_complex[0] = sqrt(2) / sqrt(number_of_points_per_dimension);

  const std::array<DataVector, 2> expected_power_monitors{check_data_vector,
                                                          check_data_vector};
  const std::array<DataVector, 2> expected_power_monitors_complex{
      check_data_vector_complex, check_data_vector_complex};

  CHECK_ITERABLE_APPROX(test_power_monitors, expected_power_monitors);
  CHECK_ITERABLE_APPROX(test_power_monitors_complex,
                        expected_power_monitors_complex);
}

void test_power_monitors_second_impl() {
  const size_t number_of_points_per_dimension = 4;

  const Mesh<2_st> mesh{number_of_points_per_dimension,
                        Spectral::Basis::Legendre,
                        Spectral::Quadrature::GaussLobatto};

  const auto logical_coords = logical_coordinates(mesh);

  // Build a test function containing only one Legendre basis function
  // per dimension
  const size_t x_mode = 0;
  const size_t y_mode = 1;
  const std::array<size_t, 2> coeff = {x_mode, y_mode};

  DataVector u_nodal(mesh.number_of_grid_points(), 1.0);
  for (size_t dim = 0; dim < 2; ++dim) {
    u_nodal *=
        Spectral::compute_basis_function_value<Spectral::Basis::Legendre>(
            gsl::at(coeff, dim), logical_coords.get(dim));
  }

  const auto test_power_monitors = PowerMonitors::power_monitors(u_nodal, mesh);

  // The only non-zero modal coefficient of a constant is the one corresponding
  // to the specified Legendre polynomial

  // In the x direction
  DataVector check_data_vector_x =
      DataVector{number_of_points_per_dimension, 0.0};
  check_data_vector_x[x_mode] = 1.0 / sqrt(number_of_points_per_dimension);

  // In the y direction
  DataVector check_data_vector_y =
      DataVector{number_of_points_per_dimension, 0.0};
  check_data_vector_y[y_mode] = 1.0 / sqrt(number_of_points_per_dimension);

  // We compare against the expected array
  const std::array<DataVector, 2> expected_power_monitors{check_data_vector_x,
                                                          check_data_vector_y};

  CHECK_ITERABLE_APPROX(test_power_monitors, expected_power_monitors);
}

void test_relative_truncation_error_impl() {
  // We recompute the truncation error for a function where we know the
  // power monitors analytically
  const size_t number_of_points_per_dimension = 8;
  const Mesh<1_st> mesh{number_of_points_per_dimension,
                        Spectral::Basis::Legendre,
                        Spectral::Quadrature::GaussLobatto};
  const auto logical_coords = logical_coordinates(mesh);

  // Build a test function with no zero power monitors
  const std::vector<int> coeffs = {0, 1, 2, 3, 4, 5, 6, 7};
  DataVector u_nodal(mesh.number_of_grid_points(), 0.0);
  double ampl = 0.0;
  for (auto coeff : coeffs) {
    ampl = pow(10.0, -coeff);
    u_nodal +=
        ampl *
        Spectral::compute_basis_function_value<Spectral::Basis::Legendre>(
            static_cast<size_t>(coeff), logical_coords.get(0_st));
  }

  // Compute the relative truncation error
  const int last_coeff = 7;
  double weight = 0.0;
  double avg = 0.0;
  double weight_sum = 0.0;
  for (auto coeff : coeffs) {
    ampl = pow(10.0, -coeff);
    weight = exp(-square(coeff - last_coeff + 0.5));
    avg += log10(ampl) * weight;
    weight_sum += weight;
  }
  avg = avg / weight_sum;
  // By construction the maximum of the magnitude of the first two modes is
  // unity.
  // We test the order of magnitude of the relative error
  const double expected_relative_truncation_error = pow(10.0, avg);

  const auto power_monitors = PowerMonitors::power_monitors(u_nodal, mesh);
  const DataVector& power_monitor_x = gsl::at(power_monitors, 0_st);
  // We use all of the modes as above
  const double test_relative_truncation_error =
      PowerMonitors::relative_truncation_error(power_monitor_x,
                                               power_monitor_x.size());

  CHECK_ITERABLE_APPROX(expected_relative_truncation_error,
                        test_relative_truncation_error);

  // Test truncation error
  const double test_truncation_error =
      PowerMonitors::absolute_truncation_error(u_nodal, mesh)[0];

  // Compare with the result from the relative truncation error
  const double expected_truncation_error_x =
      max(abs(u_nodal)) * PowerMonitors::relative_truncation_error(
                              power_monitor_x, power_monitor_x.size());

  CHECK_ITERABLE_APPROX(test_truncation_error, expected_truncation_error_x);
}

void test_relative_truncation_error_with_symmetry() {
  // Try to resolve half a period of a sinusoid
  const size_t num_modes = 12;
  const Mesh<1> mesh{num_modes, Spectral::Basis::Legendre,
                     Spectral::Quadrature::GaussLobatto};
  const auto xi = Spectral::collocation_points(mesh);
  const double wave_number = 0.5;
  const DataVector u_nodal = sin((xi + 1.) * M_PI * wave_number);
  CAPTURE(u_nodal);
  auto modes = PowerMonitors::power_monitors(u_nodal, mesh)[0];
  // Add some more noise to the modes
  modes += 10. * std::numeric_limits<double>::epsilon();
  CAPTURE(modes);
  const double relative_truncation_error =
      PowerMonitors::relative_truncation_error(modes, num_modes);
  // Last mode should be zero by symmetry
  REQUIRE(modes[num_modes - 1] == approx(0.));
  // Expect the relative truncation error to be the ratio of the first and last
  // nonzero modes
  const double expected_relative_truncation_error =
      modes[num_modes - 2] / modes[0];
  const Approx custom_approx = Approx::custom().epsilon(5e-2);
  CHECK(relative_truncation_error ==
        custom_approx(expected_relative_truncation_error));
}

void test_relative_truncation_error_linear_function() {
  // Resolve a linear function with a few modes. We technically need only 2.
  const auto get_modes = [](const size_t num_modes) {
    const Mesh<1> mesh{num_modes, Spectral::Basis::Legendre,
                       Spectral::Quadrature::GaussLobatto};
    const auto xi = Spectral::collocation_points(mesh);
    const DataVector u_nodal = (xi + 1.) * 0.5;
    auto modes = PowerMonitors::power_monitors(u_nodal, mesh)[0];
    // Add some noise to the modes
    modes += 10. * std::numeric_limits<double>::epsilon();
    const double relative_truncation_error =
        PowerMonitors::relative_truncation_error(modes, num_modes);
    return std::make_pair(modes, relative_truncation_error);
  };
  {
    INFO("2 modes");
    const auto [modes, rel_error] = get_modes(2);
    CAPTURE(modes);
    CHECK_ITERABLE_APPROX(modes, (DataVector{0.5, 0.5}));
    // We don't know for sure that we have resolved the function exactly,
    // because we have two nonzero modes and nothing else.
    CHECK(rel_error == approx(1.));
  }
  {
    INFO("3 modes");
    const auto [modes, rel_error] = get_modes(3);
    CAPTURE(modes);
    CHECK_ITERABLE_APPROX(modes, (DataVector{0.5, 0.5, 0.}));
    // The last mode is zero, but we still don't know if we have resolved the
    // function because the last mode could be zero by symmetry.
    CHECK(rel_error == approx(1.));
  }
  {
    INFO("4 modes");
    const auto [modes, rel_error] = get_modes(4);
    CAPTURE(modes);
    CHECK_ITERABLE_APPROX(modes, (DataVector{0.5, 0.5, 0., 0.}));
    // We have two zero modes, so we know we have resolved the function exactly.
    CHECK(rel_error < 1.e-14);
  }
}

void test_convergence_rate(const gsl::not_null<std::mt19937*> gen) {
  // First, check that a power monitor with an exact, constant slope has the
  // expected convergence rate
  std::uniform_real_distribution<> slope_dis(-4.0, -1.0);
  const double expected_slope = slope_dis(*gen);
  std::uniform_real_distribution<> offset_dis(-0.4, -0.1);
  const double offset = offset_dis(*gen);
  const size_t size_of_power_monitor{10};
  DataVector power_monitor_with_known_slope{size_of_power_monitor};
  for (size_t i = 0; i < size_of_power_monitor; ++i) {
    power_monitor_with_known_slope[i] =
        pow(10.0, static_cast<double>(i) * expected_slope + offset);
  }
  constexpr size_t filtered_modes = 2;

  double convergence_rate =
      PowerMonitors::convergence_rate_and_number_of_pile_up_modes(
          power_monitor_with_known_slope, filtered_modes)
          .convergence_rate;
  CHECK(approx(convergence_rate) == -expected_slope);

  // Change the filtered modes' power to a NaN, and ensure that this mode
  // is ignored when computing the convergence rate.
  power_monitor_with_known_slope[8] =
      std::numeric_limits<double>::signaling_NaN();
  power_monitor_with_known_slope[9] =
      std::numeric_limits<double>::signaling_NaN();
  convergence_rate =
      PowerMonitors::convergence_rate_and_number_of_pile_up_modes(
          power_monitor_with_known_slope, filtered_modes)
          .convergence_rate;
  CHECK(approx(convergence_rate) == -expected_slope);

  // Test that adding noise of amplitude 1e-2 affects the slope recovered
  // by no more than that amount
  constexpr double noise_amp = 0.01;
  std::uniform_real_distribution<> noise_dis(-noise_amp, noise_amp);
  for (size_t i = 0; i < size_of_power_monitor - filtered_modes; ++i) {
    power_monitor_with_known_slope[i] *= pow(10.0, noise_dis(*gen));
  }
  convergence_rate =
      PowerMonitors::convergence_rate_and_number_of_pile_up_modes(
          power_monitor_with_known_slope, filtered_modes)
          .convergence_rate;
  // define custom approx for higher derivative checks
  const Approx custom_approx = Approx::custom().epsilon(noise_amp).scale(1.0);
  CHECK(custom_approx(convergence_rate) == -expected_slope);

// Check assert that sufficient modes were provided
#ifdef SPECTRE_DEBUG
  CHECK_THROWS_WITH(
      PowerMonitors::convergence_rate_and_number_of_pile_up_modes(
          power_monitor_with_known_slope, size_of_power_monitor - 3),
      Catch::Matchers::ContainsSubstring(
          "Power monitor needs at least 4 unfiltered modes to compute "
          "convergence"));
#endif
}

void test_pile_up_modes(const gsl::not_null<std::mt19937*> gen) {
  // Check assert that sufficient modes were provided
  // First, check that a power monitor with an exact, constant slope has the
  // vanishing pile up modes
  std::uniform_real_distribution<> slope_dis(-2.0, -1.0);
  const double expected_slope = slope_dis(*gen);
  std::uniform_real_distribution<> offset_dis(-0.4, -0.1);
  const double offset = offset_dis(*gen);
  const size_t size_of_power_monitor{20};
  DataVector power_monitor_with_known_slope{size_of_power_monitor};
  for (size_t i = 0; i < size_of_power_monitor; ++i) {
    power_monitor_with_known_slope[i] =
        pow(10.0, static_cast<double>(i) * expected_slope + offset);
  }
  constexpr size_t filtered_modes = 2;

  const double pile_up_modes_known_slope =
      PowerMonitors::convergence_rate_and_number_of_pile_up_modes(
          power_monitor_with_known_slope, filtered_modes)
          .number_of_pile_up_modes;
  const Approx custom_approx = Approx::custom().epsilon(1.e-10).scale(1.0);
  CHECK(custom_approx(pile_up_modes_known_slope) == 0.0);

  // Revise the power monitor to artificially introduce pile up modes
  // Set the top n modes to be equal to the n-1 power, so the slope is zero.
  // Because the number of pile up modes is defined as a double, the computed
  // pile up mode count will have a fractional part as well as the expected
  // integer number of pile up modes. In the test, ignore the fractional part,
  // but make sure that the expected integer number of pile up modes is
  // recovered. Always leave at least 2 unfiltered modes not piled up.
  for (size_t expected_pile_up_modes = 1;
       expected_pile_up_modes < size_of_power_monitor - filtered_modes - 2;
       ++expected_pile_up_modes) {
    DataVector power_monitor_with_pile_up_modes =
        power_monitor_with_known_slope;
    for (size_t i =
             size_of_power_monitor - filtered_modes - expected_pile_up_modes;
         i < size_of_power_monitor - filtered_modes; ++i) {
      power_monitor_with_pile_up_modes[i] =
          power_monitor_with_pile_up_modes[size_of_power_monitor -
                                           filtered_modes -
                                           expected_pile_up_modes - 1];
    }
    // Ensure that filtered modes are not used by replacing them with NaN
    for (size_t i = size_of_power_monitor - filtered_modes;
         i < size_of_power_monitor; ++i) {
      power_monitor_with_pile_up_modes[i] =
          std::numeric_limits<double>::signaling_NaN();
    }
    const double pile_up_modes =
        PowerMonitors::convergence_rate_and_number_of_pile_up_modes(
            power_monitor_with_pile_up_modes, filtered_modes)
            .number_of_pile_up_modes;
    CHECK(static_cast<size_t>(std::floor(pile_up_modes)) ==
          expected_pile_up_modes);
  }

  // Check that a power monitor with zero convergence rate returns zero piled up
  // modes
  power_monitor_with_known_slope = power_monitor_with_known_slope[0];
  const double pile_up_modes_zero_convergence =
      PowerMonitors::convergence_rate_and_number_of_pile_up_modes(
          power_monitor_with_known_slope, filtered_modes)
          .number_of_pile_up_modes;
  CHECK(pile_up_modes_zero_convergence == 0.0);
}

// A power monitor that falls off by `rate` orders of magnitude per mode up to
// the given mode, and by `tail_rate` orders of magnitude per mode above it.
DataVector power_monitor_with_tail(const size_t number_of_modes,
                                   const double rate,
                                   const size_t last_converging_mode,
                                   const double tail_rate) {
  DataVector result(number_of_modes);
  for (size_t k = 0; k < number_of_modes; ++k) {
    result[k] =
        k <= last_converging_mode
            ? pow(10.0, -rate * static_cast<double>(k))
            : pow(10.0, -rate * static_cast<double>(last_converging_mode) -
                            tail_rate *
                                static_cast<double>(k - last_converging_mode));
  }
  return result;
}

DataVector power_monitor_from_log(const std::vector<double>& log_power) {
  DataVector result(log_power.size());
  for (size_t k = 0; k < log_power.size(); ++k) {
    result[k] = pow(10.0, log_power[k]);
  }
  return result;
}

// The slope of the least-squares fit of a line to the modes `first` to `last`,
// and the error of the slope.
std::array<double, 2> slope_and_error(const std::vector<double>& log_power,
                                      const size_t first, const size_t last) {
  const auto number_of_points = static_cast<double>(last - first + 1);
  double mean_mode = 0.0;
  double mean_log_power = 0.0;
  for (size_t k = first; k <= last; ++k) {
    mean_mode += static_cast<double>(k) / number_of_points;
    mean_log_power += log_power[k] / number_of_points;
  }
  double variance_of_modes = 0.0;
  double covariance = 0.0;
  for (size_t k = first; k <= last; ++k) {
    variance_of_modes += square(static_cast<double>(k) - mean_mode);
    covariance +=
        (static_cast<double>(k) - mean_mode) * (log_power[k] - mean_log_power);
  }
  const double slope = covariance / variance_of_modes;
  double sum_of_squared_residuals = 0.0;
  for (size_t k = first; k <= last; ++k) {
    sum_of_squared_residuals +=
        square(log_power[k] - mean_log_power -
               slope * (static_cast<double>(k) - mean_mode));
  }
  return {{slope, last - first < 2
                      ? 0.0
                      : sqrt(sum_of_squared_residuals /
                             (number_of_points - 2.0) / variance_of_modes)}};
}

// The contribution of a mode to the number of pile up modes
double pile_up_term(const double local_slope, const double convergence_rate) {
  return exp(-32.0 * square(std::max(0.0, -local_slope) / convergence_rate));
}

void test_spec_convergence_rate_and_pile_up_modes(
    const gsl::not_null<std::mt19937*> gen) {
  const auto info = [](const DataVector& power_monitor,
                       const size_t number_of_filtered_modes) {
    return PowerMonitors::spec_convergence_rate_and_number_of_pile_up_modes(
        power_monitor, number_of_filtered_modes);
  };
  const Approx custom_approx = Approx::custom().epsilon(1.e-10).scale(1.0);
  std::uniform_real_distribution<> rate_dis(1.0, 2.0);
  const double rate = rate_dis(*gen);
  CAPTURE(rate);
  {
    INFO("Power law");
    DataVector power_monitor = power_monitor_with_tail(12, rate, 11, 0.0);
    // The filtered modes are ignored.
    power_monitor[10] = 1.0;
    power_monitor[11] = 1.0;
    const auto result = info(power_monitor, 2);
    CHECK(result.convergence_rate == custom_approx(rate));
    CHECK(result.number_of_pile_up_modes < 1.e-10);
    // An offset of the power does not matter.
    const auto shifted_result = info(DataVector(1.e-5 * power_monitor), 2);
    CHECK(shifted_result.convergence_rate == custom_approx(rate));
    CHECK(shifted_result.number_of_pile_up_modes < 1.e-10);
    // The fits to these modes can be exact, so that their errors vanish.
    const auto exact_result =
        info(DataVector{1.0, 0.1, 0.01, 1.e-3, 1.e-4, 1.e-5}, 0);
    CHECK(exact_result.convergence_rate == custom_approx(1.0));
    CHECK(exact_result.number_of_pile_up_modes < 1.e-10);
  }
  {
    INFO("Flat tail");
    // The modes of the tail count as one pile up mode each. The modes just
    // below the tail count as a fraction of a pile up mode.
    const size_t number_of_modes = 20;
    const size_t number_of_filtered_modes = 2;
    for (size_t expected_pile_up_modes = 1; expected_pile_up_modes <= 12;
         ++expected_pile_up_modes) {
      CAPTURE(expected_pile_up_modes);
      const size_t last_converging_mode = number_of_modes -
                                          number_of_filtered_modes -
                                          expected_pile_up_modes - 1;
      const auto power_monitor = power_monitor_with_tail(
          number_of_modes, rate, last_converging_mode, 0.0);
      const auto result = info(power_monitor, number_of_filtered_modes);
      CHECK(static_cast<size_t>(std::floor(result.number_of_pile_up_modes)) ==
            expected_pile_up_modes);
      // The filtered modes are ignored.
      DataVector unfiltered_power_monitor(number_of_modes -
                                          number_of_filtered_modes);
      for (size_t k = 0; k < unfiltered_power_monitor.size(); ++k) {
        unfiltered_power_monitor[k] = power_monitor[k];
      }
      const auto unfiltered_result = info(unfiltered_power_monitor, 0);
      CHECK(unfiltered_result.convergence_rate == result.convergence_rate);
      CHECK(unfiltered_result.number_of_pile_up_modes ==
            result.number_of_pile_up_modes);
    }
  }
  {
    INFO("Tail with increasing power");
    // The four modes of the tail increase, so the highest of them cannot be
    // judged. The other three and the two modes below them have no local
    // convergence, so they count as one pile up mode each.
    const auto result = info(power_monitor_with_tail(12, 1.0, 7, -0.5), 0);
    CHECK(result.convergence_rate == approx(1.0).epsilon(1.e-2));
    CHECK(result.number_of_pile_up_modes > 5.0);
    CHECK(result.number_of_pile_up_modes < 5.5);
    // If the power increases everywhere, then all modes that can be judged
    // are pile up modes.
    const auto increasing_result =
        info(power_monitor_with_tail(12, -rate, 11, 0.0), 0);
    CHECK(increasing_result.convergence_rate == custom_approx(-rate));
    CHECK(increasing_result.number_of_pile_up_modes == custom_approx(10.0));
  }
  {
    INFO("Tail that begins at the first mode");
    const auto result = info(power_monitor_with_tail(10, rate, 1, 0.0), 0);
    CHECK(result.number_of_pile_up_modes == custom_approx(8.0));
  }
  {
    INFO("Noisy spectrum");
    // The expected values are from a Python copy of SpEC's
    // `ComputeGridDiagnostics`.
    const auto result =
        info(power_monitor_from_log({0.3, -0.6, -1.9, -2.4, -3.8, -4.5, -5.2,
                                     -6.6, -7.1, -8.4, -8.9, -9.6, -9.9, -10.3,
                                     -10.2, -10.4, -11.0, -12.5}),
             2);
    CHECK(result.convergence_rate == custom_approx(0.8903878140919246));
    CHECK(result.number_of_pile_up_modes == custom_approx(1.8016536711086848));
  }
  {
    INFO("Five modes");
    // The convergence rate averages the fit to the lowest four modes and the
    // fit to all five modes.
    const std::vector<double> log_power{0.0, -1.5, -2.4, -2.5, -2.55};
    const auto lowest_modes = slope_and_error(log_power, 0, 3);
    const auto all_modes = slope_and_error(log_power, 0, 4);
    const double epsilon = 1.e-3 * std::max(lowest_modes[1], all_modes[1]);
    const double weight_of_lowest_modes = 1.0 / (epsilon + lowest_modes[1]);
    const double weight_of_all_modes = 1.0 / (epsilon + all_modes[1]);
    const double expected_convergence_rate =
        -(weight_of_lowest_modes * lowest_modes[0] +
          weight_of_all_modes * all_modes[0]) /
        (weight_of_lowest_modes + weight_of_all_modes);
    const auto result = info(power_monitor_from_log(log_power), 0);
    CHECK(result.convergence_rate == custom_approx(expected_convergence_rate));
    const double expected_pile_up_modes =
        pile_up_term(slope_and_error(log_power, 1, 4)[0],
                     expected_convergence_rate) +
        pile_up_term(slope_and_error(log_power, 2, 4)[0],
                     expected_convergence_rate) +
        pile_up_term(slope_and_error(log_power, 3, 4)[0],
                     expected_convergence_rate);
    // Make sure that this checks more than the highest mode.
    CHECK(expected_pile_up_modes > 1.1);
    CHECK(result.number_of_pile_up_modes ==
          custom_approx(expected_pile_up_modes));
  }
  {
    INFO("Four modes");
    // The convergence rate is given by the fit to all four modes.
    const std::vector<double> log_power{0.0, -1.5, -2.0, -2.1};
    const double expected_convergence_rate =
        -slope_and_error(log_power, 0, 3)[0];
    const auto result = info(power_monitor_from_log(log_power), 0);
    CHECK(result.convergence_rate == custom_approx(expected_convergence_rate));
    CHECK(result.number_of_pile_up_modes ==
          custom_approx(pile_up_term(slope_and_error(log_power, 1, 3)[0],
                                     expected_convergence_rate) +
                        pile_up_term(slope_and_error(log_power, 2, 3)[0],
                                     expected_convergence_rate)));
  }
  {
    INFO("Three modes");
    const std::vector<double> log_power{0.0, -1.0, -1.2, -3.0};
    const auto power_monitor = power_monitor_from_log(log_power);
    DataVector three_modes(3);
    for (size_t k = 0; k < 3; ++k) {
      three_modes[k] = power_monitor[k];
    }
    const auto result = info(three_modes, 0);
    CHECK(result.convergence_rate == custom_approx(0.6));
    CHECK(result.number_of_pile_up_modes ==
          custom_approx(pile_up_term(-0.2, 0.6)));
    // SpEC fits four modes for the convergence rate, even if one of them is
    // filtered.
    const double expected_convergence_rate =
        -slope_and_error(log_power, 0, 3)[0];
    const auto filtered_result = info(power_monitor, 1);
    CHECK(filtered_result.convergence_rate ==
          custom_approx(expected_convergence_rate));
    CHECK(filtered_result.number_of_pile_up_modes ==
          custom_approx(pile_up_term(-0.2, expected_convergence_rate)));
  }
  {
    INFO("Fewer than three modes");
    const DataVector power_monitor{1.0, 1.e-2, 1.e-5, 1.e-6};
    for (size_t number_of_filtered_modes = 2; number_of_filtered_modes <= 4;
         ++number_of_filtered_modes) {
      CAPTURE(number_of_filtered_modes);
      const auto result = info(power_monitor, number_of_filtered_modes);
      CHECK(result.convergence_rate ==
            custom_approx(number_of_filtered_modes == 2 ? 2.0 : 0.0));
      CHECK(result.number_of_pile_up_modes == 0.0);
    }
    const auto result = info(DataVector{1.0, 1.e-2}, 0);
    CHECK(result.convergence_rate == custom_approx(2.0));
    CHECK(result.number_of_pile_up_modes == 0.0);
  }
  {
    INFO("Modes that are zero");
    // The odd modes vanish, as they do for an even function.
    DataVector power_monitor = power_monitor_with_tail(14, rate, 13, 0.0);
    DataVector power_monitor_with_flat_tail =
        power_monitor_with_tail(14, rate, 6, 0.0);
    for (size_t k = 1; k < 14; k += 2) {
      power_monitor[k] = 0.0;
      power_monitor_with_flat_tail[k] = 0.0;
    }
    const auto result = info(power_monitor, 2);
    CHECK(result.convergence_rate == custom_approx(rate));
    CHECK(result.number_of_pile_up_modes < 1.e-10);
    // The modes 6, 8 and 10 are equal. Mode 10 is the highest unfiltered
    // nonzero mode, so it cannot be judged.
    const auto result_with_flat_tail = info(power_monitor_with_flat_tail, 2);
    CHECK(result_with_flat_tail.number_of_pile_up_modes > 2.0);
    CHECK(result_with_flat_tail.number_of_pile_up_modes < 3.0);
  }
  {
    INFO("Spectra without information");
    DataVector nearly_constant(8);
    for (size_t k = 0; k < nearly_constant.size(); ++k) {
      nearly_constant[k] = 3.0 * (1.0 - 1.e-12 * static_cast<double>(k));
    }
    for (const auto& power_monitor :
         {DataVector(8, 0.0), DataVector(8, 3.0), DataVector(1, 3.0),
          DataVector{3.0, 0.0, 0.0, 0.0, 0.0}, nearly_constant, DataVector{}}) {
      CAPTURE(power_monitor);
      const auto result = info(power_monitor, 0);
      CHECK(result.convergence_rate == 0.0);
      CHECK(result.number_of_pile_up_modes == 0.0);
    }
    // The unfiltered modes do not converge at all.
    const auto result = info(DataVector{3.0, 3.0, 3.0, 3.0, 3.0, 1.0}, 1);
    CHECK(result.convergence_rate == 0.0);
    CHECK(result.number_of_pile_up_modes == 0.0);
  }
#ifdef SPECTRE_DEBUG
  CHECK_THROWS_WITH(
      info(DataVector(4, 1.0), 5),
      Catch::Matchers::ContainsSubstring(
          "The power monitor has 4 modes, which is fewer than the number of "
          "filtered modes 5."));
#endif
}

void test_spherical_shell_radial_power_monitor() {
  const Mesh<3> mesh = shell_mesh(3, 2);
  const DataVector radial_profile{1.0, -0.5, 2.0};
  DataVector component(mesh.number_of_grid_points(), 0.0);
  set_constant_angular_radial_profile(make_not_null(&component), mesh,
                                      radial_profile, 2.0);

  ModalVector radial_modes(radial_profile.size(), 0.0);
  to_modal_coefficients(make_not_null(&radial_modes), radial_profile,
                        mesh.slice_through(0));
  DataVector expected_radial(radial_profile.size(), 0.0);
  for (size_t i = 0; i < expected_radial.size(); ++i) {
    expected_radial[i] = 2.0 * std::abs(radial_modes[i]);
  }
  DataVector result{};
  PowerMonitors::spherical_shell_radial_power_monitor(make_not_null(&result),
                                                      component, mesh);
  CHECK_ITERABLE_APPROX(result, expected_radial);
  CHECK_ITERABLE_APPROX(
      PowerMonitors::spherical_shell_radial_power_monitor(component, mesh),
      expected_radial);
}

void test_spherical_shell_angular_power_monitor() {
  const Mesh<3> mesh = shell_mesh(2, 2);
  const size_t radial_extents = mesh.extents(0);
  const ylm::SpherepackIterator iterator{2, 2, 1, false};
  DataVector coefficients(iterator.spherepack_array_size() * radial_extents,
                          0.0);
  for (ylm::SpherepackIterator it{2, 2, 1, false}; it; ++it) {
    for (size_t r = 0; r < radial_extents; ++r) {
      coefficients[it() * radial_extents + r] = static_cast<double>(it.l() + 1);
    }
  }

  DataVector result{};
  PowerMonitors::spherical_shell_angular_power_monitor(
      make_not_null(&result), coefficients, mesh, 1, false);
  CHECK_ITERABLE_APPROX(result, (DataVector{0.0, 2.0, 3.0}));
  CHECK_ITERABLE_APPROX(PowerMonitors::spherical_shell_angular_power_monitor(
                            coefficients, mesh, -1, false),
                        (DataVector{0.0, 2.0, 3.0}));
}

void test_power_monitors_fourier(const gsl::not_null<std::mt19937*> gen) {
  const size_t num_points = 7;
  const Mesh<1> mesh{num_points, Spectral::Basis::Fourier,
                     Spectral::Quadrature::Equiangular};
  const auto x = Spectral::collocation_points(mesh);
  const size_t num_points_combined = num_points / 2 + 1;

  std::uniform_int_distribution<size_t> k_dis(1, num_points / 2);
  const size_t k = k_dis(*gen);

  // Pure cosine: only wavenumber k has power.
  {
    DataVector f(num_points);
    f = cos(static_cast<double>(k) * x);
    const auto pm = PowerMonitors::power_monitors(f, mesh);
    CHECK(pm[0].size() == num_points_combined);
    DataVector expected(num_points_combined, 0.0);
    expected[k] = 1.0;
    CHECK_ITERABLE_APPROX(pm[0], expected);
  }

  // Pure sine: only wavenumber k has power.
  {
    DataVector f(num_points);
    for (size_t j = 0; j < num_points; ++j) {
      f[j] = sin(static_cast<double>(k) * x[j]);
    }
    const auto pm = PowerMonitors::power_monitors(f, mesh);
    CHECK(pm[0].size() == num_points_combined);
    DataVector expected(num_points_combined, 0.0);
    expected[k] = 1.0;
    CHECK_ITERABLE_APPROX(pm[0], expected);
  }

  // cos(k*x) + sin(k*x): combined power at wavenumber k is sqrt(2).
  {
    DataVector f(num_points);
    for (size_t j = 0; j < num_points; ++j) {
      f[j] = cos(static_cast<double>(k) * x[j]) +
             sin(static_cast<double>(k) * x[j]);
    }
    const auto pm = PowerMonitors::power_monitors(f, mesh);
    CHECK(pm[0].size() == num_points_combined);
    DataVector expected(num_points_combined, 0.0);
    expected[k] = sqrt(2.0);
    CHECK_ITERABLE_APPROX(pm[0], expected);
  }
}

void test_power_monitors_fourier_multidim(
    const gsl::not_null<std::mt19937*> gen) {
  constexpr size_t n_fourier = 7;  // must be odd
  constexpr size_t n_legendre_x = 4;
  constexpr size_t n_legendre_z = 5;

  std::uniform_int_distribution<size_t> k_dis(1, n_fourier / 2);

  {
    const size_t k = k_dis(*gen);
    std::uniform_int_distribution<size_t> j_dis(0, n_legendre_x - 1);
    const size_t j = j_dis(*gen);

    const Mesh<2> mesh{{n_legendre_x, n_fourier},
                       {Spectral::Basis::Legendre, Spectral::Basis::Fourier},
                       {Spectral::Quadrature::GaussLobatto,
                        Spectral::Quadrature::Equiangular}};
    const DataVector& xi = Spectral::collocation_points(mesh.slice_through(0));
    const DataVector xi_to_power =
        Spectral::compute_basis_function_value<Spectral::Basis::Legendre>(j,
                                                                          xi);
    const DataVector& eta = Spectral::collocation_points(mesh.slice_through(1));

    DataVector f(mesh.number_of_grid_points());
    for (size_t i_f = 0; i_f < n_fourier; ++i_f) {
      for (size_t i_l = 0; i_l < n_legendre_x; ++i_l) {
        f[i_l + n_legendre_x * i_f] =
            xi_to_power[i_l] * cos(static_cast<double>(k) * eta[i_f]);
      }
    }

    const auto pm = PowerMonitors::power_monitors(f, mesh);
    const size_t n_combined = n_fourier / 2 + 1;

    CHECK(pm[0].size() == n_legendre_x);
    DataVector expected_l(n_legendre_x, 0.0);
    expected_l[j] = 1.0 / sqrt(static_cast<double>(n_fourier));
    CHECK_ITERABLE_APPROX(pm[0], expected_l);

    CHECK(pm[1].size() == n_combined);
    DataVector expected_f(n_combined, 0.0);
    expected_f[k] = 1.0 / sqrt(static_cast<double>(n_legendre_x));
    CHECK_ITERABLE_APPROX(pm[1], expected_f);
  }
  {
    const size_t k = k_dis(*gen);
    std::uniform_int_distribution<size_t> jx_dis(0, n_legendre_x - 1);
    std::uniform_int_distribution<size_t> jz_dis(0, n_legendre_z - 1);
    const size_t j_x = jx_dis(*gen);
    const size_t j_z = jz_dis(*gen);

    const Mesh<3> mesh{
        {n_legendre_x, n_fourier, n_legendre_z},
        {Spectral::Basis::Legendre, Spectral::Basis::Fourier,
         Spectral::Basis::Legendre},
        {Spectral::Quadrature::GaussLobatto, Spectral::Quadrature::Equiangular,
         Spectral::Quadrature::GaussLobatto}};
    const DataVector& xi = Spectral::collocation_points(mesh.slice_through(0));
    const DataVector& eta = Spectral::collocation_points(mesh.slice_through(1));
    const DataVector& zeta =
        Spectral::collocation_points(mesh.slice_through(2));
    const DataVector xi_to_power =
        Spectral::compute_basis_function_value<Spectral::Basis::Legendre>(j_x,
                                                                          xi);
    const DataVector zeta_to_power =
        Spectral::compute_basis_function_value<Spectral::Basis::Legendre>(j_z,
                                                                          zeta);

    DataVector f(mesh.number_of_grid_points());
    for (size_t i_lz = 0; i_lz < n_legendre_z; ++i_lz) {
      for (size_t i_f = 0; i_f < n_fourier; ++i_f) {
        for (size_t i_lx = 0; i_lx < n_legendre_x; ++i_lx) {
          f[i_lx + n_legendre_x * (i_f + n_fourier * i_lz)] =
              xi_to_power[i_lx] * cos(static_cast<double>(k) * eta[i_f]) *
              zeta_to_power[i_lz];
        }
      }
    }

    const auto pm = PowerMonitors::power_monitors(f, mesh);
    const size_t n_combined = n_fourier / 2 + 1;

    CHECK(pm[0].size() == n_legendre_x);
    DataVector expected_x(n_legendre_x, 0.0);
    expected_x[j_x] = 1.0 / sqrt(static_cast<double>(n_fourier * n_legendre_z));
    CHECK_ITERABLE_APPROX(pm[0], expected_x);

    CHECK(pm[1].size() == n_combined);
    DataVector expected_f(n_combined, 0.0);
    expected_f[k] =
        1.0 / sqrt(static_cast<double>(n_legendre_x * n_legendre_z));
    CHECK_ITERABLE_APPROX(pm[1], expected_f);

    CHECK(pm[2].size() == n_legendre_z);
    DataVector expected_z(n_legendre_z, 0.0);
    expected_z[j_z] = 1.0 / sqrt(static_cast<double>(n_legendre_x * n_fourier));
    CHECK_ITERABLE_APPROX(pm[2], expected_z);
  }
}

void test_power_monitors_b2_cylinder() {
  // Regression test: exact analytical values for u = r * cos(phi) * z.
  // Test of underlying implementation is in ../Spectral/Test_ZernikeB2.cpp
    const size_t n_r = 3;
    const size_t n_phi = 5;
    const size_t n_z = 4;
    const size_t M = n_phi / 2;
    const Mesh<3> mesh{{n_r, n_phi, n_z},
                       {Spectral::Basis::ZernikeB2, Spectral::Basis::ZernikeB2,
                        Spectral::Basis::Legendre},
                       {Spectral::Quadrature::GaussRadauUpper,
                        Spectral::Quadrature::Equiangular,
                        Spectral::Quadrature::GaussLobatto}};
    const auto coords = logical_coordinates(mesh);
    const DataVector r = 0.5 * (get<0>(coords) + 1.0);
    const DataVector& phi = get<1>(coords);
    const DataVector& z = get<2>(coords);
    const DataVector u = r * cos(phi) * z;
    const auto pm = PowerMonitors::power_monitors(u, mesh);
    CHECK(pm[0].size() == n_r);
    CHECK_ITERABLE_APPROX(pm[0], (DataVector{0.0, sqrt(3.0) / 10.0, 0.0}));
    CHECK(pm[1].size() == M + 1);
    CHECK_ITERABLE_APPROX(pm[1], (DataVector{0.0, sqrt(15.0) / 20.0, 0.0}));
    CHECK(pm[2].size() == n_z);
    CHECK_ITERABLE_APPROX(pm[2],
                          (DataVector{0.0, sqrt(30.0) / 10.0, 0.0, 0.0}));
}
void test_normalize_b3_power() {
  const DataVector sum_sq{4.0, 0.0, 9.0};
  const DataVector counts{4.0, 0.0, 9.0};
  DataVector result{};
  PowerMonitors::normalize_b3_power(make_not_null(&result), sum_sq, counts);
  CHECK_ITERABLE_APPROX(result, (DataVector{1.0, 0.0, 1.0}));
}

// Minimal sanity check: a single pure ZernikeB3 Jacobi mode at angular degree
// l_ang and radial Jacobi degree n_jacobi should only contribute power to
// the angular bin l_ang and the radial bin (l_ang + 2 * n_jacobi + 1) / 2
void test_accumulate_b3_tensor_sums_scalar() {
  const size_t n_r = 3;
  const size_t l_max = 2;
  const size_t n_r_max = 2 * n_r - 2;

  const auto& spherepack = ylm::get_spherepack_cache(l_max);
  const size_t n_spectral = spherepack.spectral_size();

  std::vector<std::vector<size_t>> offsets_by_l_real(l_max + 1);
  for (ylm::SpherepackIterator it{l_max, l_max, 1, true}; it; ++it) {
    offsets_by_l_real[it.l()].push_back(it());
  }
  std::vector<std::vector<size_t>> offsets_by_l_complex(l_max + 1);
  for (ylm::SpherepackIterator it{l_max, l_max, 1, false}; it; ++it) {
    offsets_by_l_complex[it.l()].push_back(it());
  }

  const size_t l_ang = 1;
  const size_t n_jacobi = 0;
  ylm::SpherepackIterator iter{l_max, l_max};
  iter.set(l_ang, 0, ylm::SpherepackIterator::CoefficientArray::a);
  const size_t s = iter();

  const DataVector& radial_pts =
      Spectral::collocation_points<Spectral::Basis::ZernikeB3,
                                   Spectral::Quadrature::GaussRadauUpper>(n_r);
  const DataVector radial_profile =
      Spectral::compute_basis_function_value<Spectral::Basis::ZernikeB3>(
          l_ang + 2 * n_jacobi, l_ang, radial_pts);

  Scalar<DataVector> component{DataVector(n_spectral * n_r, 0.0)};
  for (size_t i_r = 0; i_r < n_r; ++i_r) {
    get(component)[s * n_r + i_r] = radial_profile[i_r];
  }

  const size_t max_n_modes_l = 2 * (l_max + 1);
  std::vector<double> gathered(max_n_modes_l * n_r);
  std::vector<double> modal_buf(max_n_modes_l * n_r);

  DataVector sum_sq_radial(n_r, 0.0);
  DataVector counts_radial(n_r, 0.0);
  DataVector sum_sq_angular(l_max + 1, 0.0);
  DataVector counts_angular(l_max + 1, 0.0);

  PowerMonitors::accumulate_b3_tensor_sums(
      make_not_null(&sum_sq_radial), make_not_null(&counts_radial),
      make_not_null(&sum_sq_angular), make_not_null(&counts_angular), component,
      n_r, n_r_max, offsets_by_l_real, offsets_by_l_complex, gathered.data(),
      modal_buf.data());

  DataVector angular_power{};
  PowerMonitors::normalize_b3_power(make_not_null(&angular_power),
                                    sum_sq_angular, counts_angular);
  DataVector radial_power{};
  PowerMonitors::normalize_b3_power(make_not_null(&radial_power), sum_sq_radial,
                                    counts_radial);

  const size_t expected_radial_mode = (l_ang + 2 * n_jacobi + 1) / 2;
  // The angular monitor at l_ang averages over all radial Jacobi degrees k at
  // that l (spectral_size_l) as well as all SH modes at that l
  // (2 * l_ang + 1); only one of those (k, m) pairs is excited here.
  const size_t spectral_size_l = (n_r_max - l_ang + 2) / 2;
  const size_t scalar_modes_at_l = spectral_size_l * (2 * l_ang + 1);
  CHECK(angular_power[l_ang] ==
        approx(1.0 / sqrt(static_cast<double>(scalar_modes_at_l))));
  for (size_t l = 0; l <= l_max; ++l) {
    if (l != l_ang) {
      CHECK(angular_power[l] == approx(0.0));
    }
  }
  CHECK(radial_power[expected_radial_mode] > 0.0);
  for (size_t r = 0; r < n_r; ++r) {
    if (r != expected_radial_mode) {
      CHECK(radial_power[r] == approx(0.0));
    }
  }
}

void test_spherical_shell_tensor_radial_power_monitor() {
  const Mesh<3> mesh = shell_mesh(3, 2);
  const DataVector radial_profile{1.0, -0.5, 2.0};
  const std::array<double, 3> scales{1.0, 2.0, 3.0};

  tnsr::i<DataVector, 3> tensor{};
  for (size_t d = 0; d < 3; ++d) {
    DataVector component(mesh.number_of_grid_points(), 0.0);
    set_constant_angular_radial_profile(make_not_null(&component), mesh,
                                        radial_profile, gsl::at(scales, d));
    tensor.get(d) = component;
  }

  ModalVector radial_modes(radial_profile.size(), 0.0);
  to_modal_coefficients(make_not_null(&radial_modes), radial_profile,
                        mesh.slice_through(0));
  DataVector expected(radial_profile.size(), 0.0);
  for (size_t i = 0; i < expected.size(); ++i) {
    double sum_sq = 0.0;
    for (size_t d = 0; d < 3; ++d) {
      const double val = gsl::at(scales, d) * std::abs(radial_modes[i]);
      sum_sq += val * val;
    }
    expected[i] = sqrt(sum_sq / 3.0);
  }

  const auto result =
      PowerMonitors::spherical_shell_tensor_radial_power_monitor(tensor, mesh);
  CHECK_ITERABLE_APPROX(result, expected);
}

void test_spherical_shell_number_of_angular_coefficients() {
  // l < |spin_weight| vanishes.
  CHECK(PowerMonitors::spherical_shell_number_of_angular_coefficients(
            0, 1, false, 4) == 0);
  // zero_m_is_real=true: 2*ell+1 coefficients per radial point.
  CHECK(PowerMonitors::spherical_shell_number_of_angular_coefficients(
            2, 0, true, 4) == 4_st * (2 * 2 + 1));
  // zero_m_is_real=false: 2*(ell+1) coefficients per radial point.
  CHECK(PowerMonitors::spherical_shell_number_of_angular_coefficients(
            2, 0, false, 4) == 4_st * 2 * (2 + 1));
}

// Minimal sanity check: for a single scalar (spin weight 0) TensorYlm
// component with a constant value at each angular degree, the accumulated and
// normalized angular power monitor should recover that value exactly, and
// accumulating twice into the same buffers should not change the normalized
// result
void test_accumulate_and_normalize_spherical_shell_angular_power() {
  const Mesh<3> mesh = shell_mesh(2, 2);
  const size_t radial_extents = mesh.extents(0);
  DataVector coefficients(
      ylm::SpherepackIterator{2, 2, 1, true}.spherepack_array_size() *
          radial_extents,
      0.0);
  for (ylm::SpherepackIterator it{2, 2, 1, true}; it; ++it) {
    for (size_t r = 0; r < radial_extents; ++r) {
      coefficients[it() * radial_extents + r] = static_cast<double>(it.l() + 1);
    }
  }
  const Scalar<DataVector> scalar_tensor{coefficients};

  DataVector weighted_squared_power(mesh.extents(1), 0.0);
  std::vector<size_t> counts(mesh.extents(1), 0);
  PowerMonitors::accumulate_spherical_shell_tensor_angular_power(
      make_not_null(&weighted_squared_power), make_not_null(&counts),
      scalar_tensor, mesh);
  PowerMonitors::normalize_spherical_shell_angular_power(
      make_not_null(&weighted_squared_power), counts);
  CHECK_ITERABLE_APPROX(weighted_squared_power, (DataVector{1.0, 2.0, 3.0}));

  DataVector weighted_squared_power_twice(mesh.extents(1), 0.0);
  std::vector<size_t> counts_twice(mesh.extents(1), 0);
  PowerMonitors::accumulate_spherical_shell_tensor_angular_power(
      make_not_null(&weighted_squared_power_twice),
      make_not_null(&counts_twice), scalar_tensor, mesh);
  PowerMonitors::accumulate_spherical_shell_tensor_angular_power(
      make_not_null(&weighted_squared_power_twice),
      make_not_null(&counts_twice), scalar_tensor, mesh);
  PowerMonitors::normalize_spherical_shell_angular_power(
      make_not_null(&weighted_squared_power_twice), counts_twice);
  CHECK_ITERABLE_APPROX(weighted_squared_power_twice,
                        (DataVector{1.0, 2.0, 3.0}));
}

// The SpEC power monitor must match a line-by-line transform, must
// agree with power_monitors in 1D, where there is a single line, and up to a
// factor per direction for a function that factorizes, and must reject other
// bases.
void test_spec_power_monitors(const gsl::not_null<std::mt19937*> gen) {
  INFO("spec_power_monitors");
  std::uniform_real_distribution<double> dist{-1.0, 1.0};

  {
    INFO("1D");
    const Mesh<1> mesh{7, Spectral::Basis::Legendre,
                       Spectral::Quadrature::GaussLobatto};
    const auto u = make_with_random_values<DataVector>(
        gen, make_not_null(&dist), mesh.number_of_grid_points());
    CHECK_ITERABLE_APPROX(PowerMonitors::spec_power_monitors(u, mesh),
                          PowerMonitors::power_monitors(u, mesh));
  }

  {
    INFO("3D against a line-by-line transform");
    const Mesh<3> mesh{
        {{5, 6, 4}},
        {{Spectral::Basis::Legendre, Spectral::Basis::Chebyshev,
          Spectral::Basis::Legendre}},
        {{Spectral::Quadrature::GaussLobatto, Spectral::Quadrature::Gauss,
          Spectral::Quadrature::Gauss}}};
    const auto& extents = mesh.extents();
    const auto u = make_with_random_values<DataVector>(
        gen, make_not_null(&dist), mesh.number_of_grid_points());
    std::array<DataVector, 3> expected{};
    for (size_t d = 0; d < 3; ++d) {
      gsl::at(expected, d) = DataVector(extents[d], 0.0);
      DataVector line(extents[d]);
      size_t number_of_lines = 0;
      for (StripeIterator stripe(extents, d); stripe; ++stripe) {
        ++number_of_lines;
        for (size_t k = 0; k < extents[d]; ++k) {
          line[k] = u[stripe.offset() + k * stripe.stride()];
        }
        const ModalVector modes =
            to_modal_coefficients(line, mesh.slice_through(d));
        for (size_t k = 0; k < extents[d]; ++k) {
          gsl::at(expected, d)[k] += square(modes[k]);
        }
      }
      gsl::at(expected, d) =
          sqrt(gsl::at(expected, d) / static_cast<double>(number_of_lines));
    }
    CHECK_ITERABLE_APPROX(PowerMonitors::spec_power_monitors(u, mesh),
                          expected);
    std::array<DataVector, 3> result{};
    PowerMonitors::spec_power_monitors(make_not_null(&result), u, mesh);
    CHECK_ITERABLE_APPROX(result, expected);
  }

  {
    INFO("factorizing function");
    const Mesh<3> mesh{{{6, 5, 7}},
                       Spectral::Basis::Legendre,
                       Spectral::Quadrature::GaussLobatto};
    const auto& extents = mesh.extents();
    const auto x = logical_coordinates(mesh);
    const std::array<DataVector, 3> factors{
        {exp(-square(get<0>(x)) / 0.6) + 0.3 * get<0>(x),
         1.0 + 0.5 * get<1>(x) - 0.2 * square(get<1>(x)),
         cos(1.3 * get<2>(x))}};
    const DataVector u = factors[0] * factors[1] * factors[2];
    const auto result = PowerMonitors::spec_power_monitors(u, mesh);
    const auto full = PowerMonitors::power_monitors(u, mesh);
    for (size_t d = 0; d < 3; ++d) {
      CAPTURE(d);
      // The factor along d, sampled on the first line along d.
      DataVector line(extents[d]);
      for (size_t k = 0; k < extents[d]; ++k) {
        Index<3> point{{{0, 0, 0}}};
        point[d] = k;
        line[k] = gsl::at(factors, d)[collapsed_index(point, extents)];
      }
      const ModalVector modes =
          to_modal_coefficients(line, mesh.slice_through(d));
      // The other two factors are constant along d, so their nodal RMS over
      // the lines is the RMS over the whole grid.
      DataVector transverse(mesh.number_of_grid_points(), 1.0);
      for (size_t other = 0; other < 3; ++other) {
        if (other != d) {
          transverse *= gsl::at(factors, other);
        }
      }
      const double transverse_rms = sqrt(mean(square(transverse)));
      DataVector expected(extents[d]);
      for (size_t k = 0; k < extents[d]; ++k) {
        expected[k] = abs(modes[k]) * transverse_rms;
      }
      CHECK_ITERABLE_APPROX(gsl::at(result, d), expected);
      // Up to a constant factor this is also what power_monitors gives.
      const double ratio = gsl::at(result, d)[0] / gsl::at(full, d)[0];
      for (size_t k = 0; k < extents[d]; ++k) {
        if (gsl::at(full, d)[k] > 1.e-10 * max(gsl::at(full, d))) {
          CHECK(gsl::at(result, d)[k] == approx(ratio * gsl::at(full, d)[k]));
        }
      }
    }
  }

  {
    INFO("unsupported basis");
    const Mesh<3> mesh = shell_mesh(4, 4);
    CHECK_THROWS_WITH(PowerMonitors::spec_power_monitors(
                          DataVector(mesh.number_of_grid_points(), 1.0), mesh),
                      Catch::Matchers::ContainsSubstring(
                          "supports only the Legendre and Chebyshev bases"));
  }
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Numerical.LinearOperators.PowerMonitors",
                  "[NumericalAlgorithms][LinearOperators][Unit]") {
  MAKE_GENERATOR(gen);
  test_power_monitors_impl();
  test_power_monitors_second_impl();
  test_spec_power_monitors(make_not_null(&gen));
  test_relative_truncation_error_impl();
  test_relative_truncation_error_with_symmetry();
  test_relative_truncation_error_linear_function();
  test_convergence_rate(make_not_null(&gen));
  test_pile_up_modes(make_not_null(&gen));
  test_spec_convergence_rate_and_pile_up_modes(make_not_null(&gen));
  test_spherical_shell_radial_power_monitor();
  test_spherical_shell_angular_power_monitor();
  test_power_monitors_fourier(make_not_null(&gen));
  test_power_monitors_fourier_multidim(make_not_null(&gen));
  test_power_monitors_b2_cylinder();
  test_spherical_shell_tensor_radial_power_monitor();
  test_spherical_shell_number_of_angular_coefficients();
  test_accumulate_and_normalize_spherical_shell_angular_power();
  test_normalize_b3_power();
  test_accumulate_b3_tensor_sums_scalar();
}
