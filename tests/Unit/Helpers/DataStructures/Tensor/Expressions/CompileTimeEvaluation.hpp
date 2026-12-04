// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <random>
#include <type_traits>
#include <utility>

#include "DataStructures/Tensor/Tensor.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/TMPL.hpp"

namespace TestHelpers::tenex {
namespace CompileTimeEvaluation_detail {
template <typename... Indices>
constexpr std::array<size_t, sizeof...(Indices)> index_dims(
    tmpl::list<Indices...> /*meta*/) {
  return {{Indices::dim...}};
}

// All multi-indices of the tensor that `Expression` represents
template <typename Expression>
constexpr auto all_multi_indices() {
  constexpr auto dims = index_dims(typename Expression::index_list{});
  constexpr size_t num_multi_indices = []() {
    size_t result = 1;
    for (const size_t dim : index_dims(typename Expression::index_list{})) {
      result *= dim;
    }
    return result;
  }();
  std::array<std::array<size_t, dims.size()>, num_multi_indices> result{};
  for (size_t i = 0; i < num_multi_indices; ++i) {
    size_t remainder = i;
    for (size_t j = 0; j < dims.size(); ++j) {
      gsl::at(gsl::at(result, i), j) = remainder % gsl::at(dims, j);
      remainder /= gsl::at(dims, j);
    }
  }
  return result;
}

template <typename Expression, size_t... Is>
void check_compile_time_get_impl(const Expression& expression,
                                 std::index_sequence<Is...> /*meta*/) {
  constexpr auto multi_indices = all_multi_indices<Expression>();
  const auto check = [](const double compile_time, const double runtime) {
    CHECK(compile_time == approx(runtime));
  };
  (check(expression.template get<multi_indices[Is]>(),
         expression.get(multi_indices[Is])),
   ...);
}
}  // namespace CompileTimeEvaluation_detail

/// \ingroup TestingFrameworkGroup
/// \brief A tensor of type `TensorType` with random values in [0.5, 1.5], so
/// that they can be divided by and their square roots taken
template <typename TensorType, typename Generator>
TensorType make_compile_time_test_tensor(
    const gsl::not_null<Generator*> generator) {
  std::uniform_real_distribution<double> distribution(0.5, 1.5);
  return make_with_random_values<TensorType>(generator,
                                             make_not_null(&distribution), 0.0);
}

/// \ingroup TestingFrameworkGroup
/// \brief Check that the compile-time multi-index access of a tensor
/// expression of doubles, `get<MultiIndex>()`, gives the same as the runtime
/// access, `get(multi_index)`, for all multi-indices of the expression
///
/// \details The other tests of tensor expressions check the runtime access
/// against explicit loops. The generic indices of `expression` must be valid
/// for all values of the indices, i.e. no generic spatial indices for
/// spacetime indices and no concrete time indices (they may be contracted
/// within the expression, though).
template <typename Expression>
void check_compile_time_get(const Expression& expression) {
  CompileTimeEvaluation_detail::check_compile_time_get_impl(
      expression,
      std::make_index_sequence<
          CompileTimeEvaluation_detail::all_multi_indices<Expression>()
              .size()>{});
}

/// \ingroup TestingFrameworkGroup
/// \brief Check that `tenex::evaluate` of an expression of doubles, which
/// evaluates with compile-time multi-indices, gives the same as the runtime
/// evaluation (`tenex::detail::evaluate_impl`)
///
/// \details Both evaluations start from the LHS tensor `initial`, so this also
/// checks that the LHS components that aren't evaluated (e.g. for concrete
/// time indices) are left unchanged by both.
template <auto&... LhsTensorIndices, typename LhsTensor, typename Expression>
void check_compile_time_evaluate(const LhsTensor& initial,
                                 const Expression& expression) {
  LhsTensor compile_time = initial;
  LhsTensor runtime = initial;
  ::tenex::evaluate<LhsTensorIndices...>(make_not_null(&compile_time),
                                         expression);
  ::tenex::detail::evaluate_impl<false,
                                 std::decay_t<decltype(LhsTensorIndices)>...>(
      make_not_null(&runtime), expression);
  CHECK_ITERABLE_APPROX(compile_time, runtime);
}
}  // namespace TestHelpers::tenex
