// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/ExtractPoint.hpp"
#include "DataStructures/GatherScatterKokkos.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/SliceIterator.hpp"
#include "DataStructures/SliceVariables.hpp"
#include "DataStructures/Variables.hpp"
#include "DataStructures/VariablesKokkos.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "Helpers/DataStructures/TestTags.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS

namespace {
using HostVars = Variables<tmpl::list<TestHelpers::Tags::Vector<DataVector>,
                                      TestHelpers::Tags::Scalar<DataVector>>>;
using DeviceVars = std::decay_t<decltype(copy_to_device(HostVars{}))>;

Kokkos::View<uint32_t*> to_device(const std::vector<uint32_t>& offsets) {
  const Kokkos::View<uint32_t*> result{"offsets", offsets.size()};
  Kokkos::deep_copy(result, Kokkos::View<const uint32_t*, Kokkos::HostSpace>{
                                offsets.data(), offsets.size()});
  return result;
}

// Test general device gather/scatter with an offset table
void test_gather_and_scatter(const gsl::not_null<std::mt19937*> generator) {
  const std::uniform_real_distribution<> dist(-1.0, 1.0);
  const size_t num_points = 10;
  // Unique offsets of some of the points, in random order
  std::vector<uint32_t> offsets(num_points);
  std::iota(offsets.begin(), offsets.end(), 0U);
  std::shuffle(offsets.begin(), offsets.end(), *generator);
  offsets.resize(4);
  const auto vars = make_with_random_values<HostVars>(generator, dist,
                                                      DataVector{num_points});
  const auto other_vars = make_with_random_values<HostVars>(
      generator, dist, DataVector{offsets.size()});
  HostVars expected_gathered{offsets.size()};
  auto expected_added = vars;
  for (size_t i = 0; i < offsets.size(); ++i) {
    auto point = extract_point(vars, offsets[i]);
    overwrite_point(make_not_null(&expected_gathered), point, i);
    point += extract_point(other_vars, i);
    overwrite_point(make_not_null(&expected_added), point, offsets[i]);
  }

  const auto exec = Kokkos::DefaultExecutionSpace{};
  const auto offsets_device = to_device(offsets);
  DeviceVars gathered{offsets.size()};
  gather(exec, make_not_null(&gathered), copy_to_device(vars), offsets_device);
  CHECK(copy_to_host(gathered) == expected_gathered);
  auto added = copy_to_device(vars);
  scatter_add(exec, make_not_null(&added), copy_to_device(other_vars),
              offsets_device);
  CHECK(copy_to_host(added) == expected_added);
}

// Test that the device gather/scatter with an offset table are equivalent to
// slicing of volume data on the host
template <size_t Dim>
void test_slices(const gsl::not_null<std::mt19937*> generator) {
  // Treat the last dimension as a batch dimension, so we can test multiple
  // batched elements. The last dimension varies slowest, so the layout is that
  // first come all points of the first element, then all points of the second
  // element, etc. Our host volume slicing code for a single element in D
  // dimensions can therefore be used to test the device slicing of a batch of
  // elements in D-1 dimensions.
  Index<Dim + 1> batch_extents{};
  for (size_t d = 0; d < Dim; ++d) {
    batch_extents[d] = d + 2;
  }
  batch_extents[Dim] = 2;
  const size_t number_of_elements = batch_extents[Dim];
  const auto extents = batch_extents.slice_away(Dim);
  const auto volume_host = make_with_random_values<HostVars>(
      generator, std::uniform_real_distribution<>(-1.0, 1.0),
      DataVector{batch_extents.product()});
  const auto volume = copy_to_device(volume_host);
  const auto exec = Kokkos::DefaultExecutionSpace{};

  for (size_t sliced_dim = 0; sliced_dim < Dim; ++sliced_dim) {
    for (size_t fixed_index = 0; fixed_index < extents[sliced_dim];
         ++fixed_index) {
      CAPTURE(sliced_dim);
      CAPTURE(fixed_index);
      // [slice_offsets]
      std::vector<uint32_t> offsets{};
      for (size_t e = 0; e < number_of_elements; ++e) {
        for (SliceIterator si(extents, sliced_dim, fixed_index); si; ++si) {
          offsets.push_back(static_cast<uint32_t>(e * extents.product() +
                                                  si.volume_offset()));
        }
      }
      // [slice_offsets]
      const auto offsets_device = to_device(offsets);
      const auto expected_slice =
          data_on_slice(volume_host, batch_extents, sliced_dim, fixed_index);
      DeviceVars slice{offsets.size()};
      gather(exec, make_not_null(&slice), volume, offsets_device);
      CHECK(copy_to_host(slice) == expected_slice);

      auto expected_volume = volume_host;
      add_slice_to_data(make_not_null(&expected_volume), expected_slice,
                        batch_extents, sliced_dim, fixed_index);
      auto added = copy_to_device(volume_host);
      scatter_add(exec, make_not_null(&added), slice, offsets_device);
      CHECK(copy_to_host(added) == expected_volume);
    }
  }
}
}  // namespace

SPECTRE_TEST_CASE("Unit.DataStructures.GatherScatterKokkos",
                  "[DataStructures][Unit][Kokkos]") {
  MAKE_GENERATOR(generator);
  test_gather_and_scatter(make_not_null(&generator));
  test_slices<1>(make_not_null(&generator));
  test_slices<2>(make_not_null(&generator));
}

#endif  // SPECTRE_KOKKOS
