// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GeneralizedHarmonic/AmrCriteria/SpecP.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <pup.h>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/Amr/Flag.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/System.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/Filter.hpp"
#include "NumericalAlgorithms/LinearOperators/PowerMonitors.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/MakeArray.hpp"

namespace gh::AmrCriteria {
namespace {
// Adds the squared power monitors of every component of the tensor to the sum
// of squares.
template <typename TensorType>
void add_squared_power_monitors(
    const gsl::not_null<std::array<DataVector, 3>*> sum_of_squares,
    const gsl::not_null<std::array<DataVector, 3>*> buffer,
    const TensorType& tensor, const Mesh<3>& mesh) {
  for (const auto& component : tensor) {
    PowerMonitors::spec_power_monitors(buffer, component, mesh);
    for (size_t d = 0; d < 3; ++d) {
      gsl::at(*sum_of_squares, d) += square(gsl::at(*buffer, d));
    }
  }
}
}  // namespace

SpecP::SpecP(const double relative_truncation_target,
             const double max_pile_up_modes)
    : relative_truncation_target_(relative_truncation_target),
      max_pile_up_modes_(max_pile_up_modes) {}

SpecP::SpecP(CkMigrateMessage* msg) : amr::Criterion(msg) {}

std::array<amr::Flag, 3> SpecP::impl(
    const tnsr::aa<DataVector, 3>& spacetime_metric,
    const tnsr::aa<DataVector, 3>& pi, const tnsr::iaa<DataVector, 3>& phi,
    const Mesh<3>& mesh,
    const Filters::Filter<3, System<3>::variables_tag::tags_list>& filter)
    const {
  // The two groups that SpEC monitors: the metric, and Pi and Phi together.
  // The normalization by the number of components is omitted because it
  // cancels in the relative truncation error.
  std::array<std::array<DataVector, 3>, 2> group_powers{};
  for (auto& group_power : group_powers) {
    for (size_t d = 0; d < 3; ++d) {
      gsl::at(group_power, d) = DataVector(mesh.extents(d), 0.0);
    }
  }
  auto& [metric_power, derivative_power] = group_powers;
  std::array<DataVector, 3> buffer{};
  add_squared_power_monitors(make_not_null(&metric_power),
                             make_not_null(&buffer), spacetime_metric, mesh);
  add_squared_power_monitors(make_not_null(&derivative_power),
                             make_not_null(&buffer), pi, mesh);
  add_squared_power_monitors(make_not_null(&derivative_power),
                             make_not_null(&buffer), phi, mesh);

  const auto filtered_modes = filter.number_of_filtered_modes(mesh);
  // SpEC only removes a mode if the truncation error predicted for one less
  // mode is below the target by 0.1 in log10, i.e. by a factor of 10^0.1.
  constexpr double coarsening_margin = 1.2589254117941673;
  // SpEC only adds a mode if the number of pile-up modes is below the maximum
  // by this buffer, so that the added mode is not removed again right away.
  constexpr double pile_up_buffer = 1.5;
  // SpEC removes a pile-up mode if there are still too many pile-up modes
  // with one mode less. It allows for an error of 0.1 in their number.
  constexpr double one_pile_up_mode = 1.1;
  auto result = make_array<3>(amr::Flag::DoNothing);
  for (size_t d = 0; d < 3; ++d) {
    if (mesh.extents(d) < gsl::at(filtered_modes, d) + 2) {
      ERROR(
          "SpecP needs at least two unfiltered modes in every "
          "direction, but direction "
          << d << " of the mesh " << mesh << " has " << mesh.extents(d)
          << " modes of which the filter '" << filter.name() << "' removes "
          << gsl::at(filtered_modes, d) << ".");
    }
    const size_t number_of_unfiltered_modes =
        mesh.extents(d) - gsl::at(filtered_modes, d);
    bool any_group_is_nonzero = false;
    double error = 0.0;
    double error_with_one_less_mode = 0.0;
    double number_of_pile_up_modes = std::numeric_limits<double>::infinity();
    for (auto& group_power : group_powers) {
      DataVector& power = gsl::at(group_power, d);
      power = sqrt(power);
      if (max(power) == 0.0) {
        continue;
      }
      any_group_is_nonzero = true;
      const double group_error = PowerMonitors::relative_truncation_error(
          power, number_of_unfiltered_modes);
      // As in SpEC, the error predicted for one less mode is at least the
      // current error, because pile-up in the highest modes can make the
      // error for one less mode look smaller than it is. With only two
      // unfiltered modes there is no truncation error for one less mode, so
      // the direction is never coarsened.
      const double group_error_with_one_less_mode =
          number_of_unfiltered_modes > 2
              ? std::max(group_error,
                         PowerMonitors::relative_truncation_error(
                             power, number_of_unfiltered_modes - 1))
              : std::numeric_limits<double>::infinity();
      const double group_pile_up_modes =
          PowerMonitors::spec_convergence_rate_and_number_of_pile_up_modes(
              power, gsl::at(filtered_modes, d))
              .number_of_pile_up_modes;
      // The group with the larger error decides, and the group with the
      // smaller number of pile-up modes.
      error = std::max(error, group_error);
      error_with_one_less_mode =
          std::max(error_with_one_less_mode, group_error_with_one_less_mode);
      number_of_pile_up_modes =
          std::min(number_of_pile_up_modes, group_pile_up_modes);
    }
    if (not any_group_is_nonzero) {
      continue;
    }
    const bool remove_pile_up_mode =
        number_of_pile_up_modes > max_pile_up_modes_ and
        (number_of_pile_up_modes - one_pile_up_mode > max_pile_up_modes_ or
         error_with_one_less_mode < relative_truncation_target_);
    const bool remove_unneeded_mode =
        coarsening_margin * error_with_one_less_mode <=
        relative_truncation_target_;
    const bool add_mode =
        error > relative_truncation_target_ and
        number_of_pile_up_modes <=
            std::max(1.0, max_pile_up_modes_ - pile_up_buffer);
    if (remove_pile_up_mode or remove_unneeded_mode) {
      gsl::at(result, d) = amr::Flag::DecreaseResolution;
    } else if (add_mode) {
      gsl::at(result, d) = amr::Flag::IncreaseResolution;
    }
  }
  return result;
}

void SpecP::pup(PUP::er& p) {
  amr::Criterion::pup(p);
  p | relative_truncation_target_;
  p | max_pile_up_modes_;
}

PUP::able::PUP_ID SpecP::my_PUP_ID = 0;  // NOLINT
}  // namespace gh::AmrCriteria
