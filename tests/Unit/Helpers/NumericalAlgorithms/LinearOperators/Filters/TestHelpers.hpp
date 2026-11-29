// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Framework/TestingFramework.hpp"

#include "DataStructures/Variables.hpp"
#include "Framework/TestHelpers.hpp"
#include "Utilities/Gsl.hpp"

namespace TestHelpers::LinearOperators::Filters {
/// Check that the filter applied by `apply` (to a
/// `gsl::not_null<Variables<TagList>*>`) filters a non-owning view in place,
/// as `ApplyBoundaryCorrections` does for the boundary corrections
template <typename TagList, typename Apply>
void check_filters_view_in_place(const Variables<TagList>& initial,
                                 const Variables<TagList>& expected,
                                 const Apply& apply,
                                 const Approx& custom_approx) {
  auto backing_vars = initial;
  auto view =
      backing_vars
          .template reference_with_different_prefixes<Variables<TagList>>();
  const auto* const original_data = backing_vars.data();
  REQUIRE_FALSE(view.is_owning());
  apply(make_not_null(&view));
  CHECK_FALSE(view.is_owning());
  CHECK(view.data() == original_data);
  CHECK_VARIABLES_CUSTOM_APPROX(backing_vars, expected, custom_approx);
}
}  // namespace TestHelpers::LinearOperators::Filters
