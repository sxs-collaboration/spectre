// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <numeric>
#include <vector>

#include "Utilities/GetOutput.hpp"
#include "Utilities/Gsl.hpp"

namespace {
template <typename T>
void func(const gsl::not_null<T*> t) { *t += 2; }

void test_make_not_null() {
  int x = 5;
  func(make_not_null(&x));
  CHECK(x == 7);
}

void test_span_stream() {
  std::vector<double> a(4);
  std::iota(a.begin(), a.end(), 1.3);
  gsl::span<const double> span_a(a.data(), a.size());
  CHECK(get_output(span_a) == "(1.3,2.3,3.3,4.3)");
}

// The comparisons of spans are lexicographical like those of `std::vector`,
// also for empty spans and spans of different sizes
void test_span_comparisons() {
  const std::vector<std::vector<int>> values{{},        {1}, {1, 2},   {1, 3},
                                             {1, 2, 3}, {2}, {0, 5, 5}};
  for (const auto& lhs : values) {
    for (const auto& rhs : values) {
      CAPTURE(lhs);
      CAPTURE(rhs);
      const gsl::span<const int> l(lhs.data(), lhs.size());
      const gsl::span<const int> r(rhs.data(), rhs.size());
      CHECK((l == r) == (lhs == rhs));
      CHECK((l != r) == (lhs != rhs));
      CHECK((l < r) == (lhs < rhs));
      CHECK((l <= r) == (lhs <= rhs));
      CHECK((l > r) == (lhs > rhs));
      CHECK((l >= r) == (lhs >= rhs));
    }
  }
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Utilities.Gsl", "[Unit][Utilities]") {
  test_make_not_null();
  test_span_stream();
  test_span_comparisons();
}
