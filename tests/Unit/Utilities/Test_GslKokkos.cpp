// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>

#include "Helpers/Utilities/Kokkos/CheckOnDevice.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"

namespace {
// `gsl::span` is device-capable (see `tt::is_device_capable`), so spans can be
// created and used in a kernel
void test_span_on_device() {
  const auto function = KOKKOS_LAMBDA() {
    std::array<int, 5> values{{3, 1, 4, 1, 5}};
    std::array<int, 5> other_values{{3, 1, 4, 2, 0}};
    const gsl::span<int> span(values.data(), values.size());
    const gsl::span<int> other(other_values.data(), other_values.size());
    std::array<int, 16> r{};
    r[0] = static_cast<int>(span.size());
    r[1] = span[2];
    span[4] = 9;
    r[2] = values[4];
    const gsl::span<int> sub = span.subspan(1, 3);
    r[3] = static_cast<int>(sub.size());
    r[4] = sub[0];
    r[5] = span.first(2)[1];
    r[6] = span.last(2)[0];
    int sum = 0;
    for (const int x : span) {
      sum += x;
    }
    r[7] = sum;
    r[8] = span == other ? 2 : 1;
    r[9] = span != other ? 2 : 1;
    r[10] = span < other ? 2 : 1;
    r[11] = span <= other ? 2 : 1;
    r[12] = span > other ? 2 : 1;
    r[13] = span >= other ? 2 : 1;
    r[14] = span.first(3) == other.first(3) ? 2 : 1;
    r[15] = span.first(3) < span ? 2 : 1;
    return r;
  };
  TestHelpers::check_on_device(function);
  // The expected values are also checked directly, since `check_on_device`
  // compares the device with the same code on the host
  CHECK(function() ==
        std::array<int, 16>{{5, 4, 9, 3, 1, 1, 1, 18, 1, 2, 2, 2, 1, 1, 2, 2}});
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Utilities.Gsl.Kokkos", "[Unit][Utilities][Kokkos]") {
  test_span_on_device();
}
