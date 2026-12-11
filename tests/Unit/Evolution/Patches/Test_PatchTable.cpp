// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <optional>
#include <unordered_set>
#include <vector>

#include "DataStructures/Index.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "Domain/Block.hpp"
#include "Domain/Domain.hpp"
#include "Domain/DomainHelpers.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/InitialElementIds.hpp"
#include "Domain/Structure/SegmentId.hpp"
#include "Domain/Structure/ZCurve.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Utilities/GetOutput.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/TMPL.hpp"

namespace {
using evolution::patches::Method;
template <size_t Dim>
using Kind = typename evolution::patches::PatchTable<Dim>::Kind;
template <size_t Dim>
using Location = typename evolution::patches::PatchTable<Dim>::Location;

template <size_t Dim>
Mesh<Dim> mesh(const size_t extent) {
  return {extent, Spectral::Basis::Legendre,
          Spectral::Quadrature::GaussLobatto};
}

Domain<2> two_blocks() {
  return rectilinear_domain<2>(
      Index<2>{2, 1},
      std::array<std::vector<double>, 2>{{{0.0, 1.0, 2.0}, {0.0, 1.0}}});
}

// Every element in a patch is at its slot, and every slot holds an element
// whose location is that slot
template <size_t Dim>
void check_locations(const evolution::patches::PatchTable<Dim>& table) {
  size_t number_of_elements = 0;
  for (size_t patch = 0; patch < table.number_of_patches(); ++patch) {
    CHECK_FALSE(table.element_ids(patch).empty());
    for (size_t slot = 0; slot < table.element_ids(patch).size(); ++slot) {
      CHECK(table.location(table.element_ids(patch)[slot]) ==
            Location<Dim>{patch, slot});
      ++number_of_elements;
    }
  }
  CHECK(table.number_of_elements() == number_of_elements);
}

// The patch kind decides which elements go into patches and with which method
// and mesh, and the table groups them by kind
void test_kinds() {
  const auto domain = two_blocks();
  const std::vector<std::array<size_t, 2>> refinement(2, {{1, 1}});
  const auto mesh_a = mesh<2>(4);
  const auto mesh_b = mesh<2>(6);
  // Block 0 in FD patches with mesh a
  // The lower half of block 1 with mesh b
  // The upper left element of block 1 in DG patches with mesh a
  // The upper right element of block 1 isn't in a patch
  const evolution::patches::PatchTable<2> table{
      domain.blocks(), refinement,
      [&](const Element<2>& element) -> std::optional<Kind<2>> {
        if (element.id().block_id() == 0) {
          return Kind<2>{Method::FiniteDifference, mesh_a};
        }
        if (element.id().segment_id(1).index() == 0) {
          return Kind<2>{Method::FiniteDifference, mesh_b};
        }
        if (element.id().segment_id(0).index() == 0) {
          return Kind<2>{Method::DiscontinuousGalerkin, mesh_a};
        }
        return std::nullopt;
      }};
  REQUIRE(table.number_of_patches() == 3);
  CHECK(table.dg_mesh(0) == mesh_a);
  CHECK(table.dg_mesh(1) == mesh_b);
  CHECK(table.dg_mesh(2) == mesh_a);
  CHECK(table.method(0) == Method::FiniteDifference);
  CHECK(table.method(1) == Method::FiniteDifference);
  CHECK(table.method(2) == Method::DiscontinuousGalerkin);
  CHECK(Kind<2>{}.method == Method::Uninitialized);
  CHECK(get_output(Method::Uninitialized) == "Uninitialized");
  CHECK(get_output(Method::FiniteDifference) == "FiniteDifference");
  CHECK(get_output(Method::DiscontinuousGalerkin) == "DiscontinuousGalerkin");
  CHECK(table.element_ids(0) == initial_element_ids(0, refinement[0]));
  CHECK(table.element_ids(1) ==
        std::vector<ElementId<2>>{
            ElementId<2>{1, {{SegmentId{1, 0}, SegmentId{1, 0}}}},
            ElementId<2>{1, {{SegmentId{1, 1}, SegmentId{1, 0}}}}});
  CHECK(table.element_ids(2) == std::vector<ElementId<2>>{ElementId<2>{
                                    1, {{SegmentId{1, 0}, SegmentId{1, 1}}}}});
  CHECK(table.number_of_elements() == 7);
  CHECK(table.number_of_elements_outside_patches() == 1);
  CHECK_FALSE(table.dedicated_procs());
  CHECK_FALSE(
      table.location(ElementId<2>{1, {{SegmentId{1, 1}, SegmentId{1, 1}}}})
          .has_value());
  check_locations(table);
  test_serialization(table);
  test_copy_semantics(table);
  CHECK(table != evolution::patches::PatchTable<2>{});

  // No elements in patches
  const evolution::patches::PatchTable<2> no_patches{
      domain.blocks(), refinement,
      [](const Element<2>& /*element*/) -> std::optional<Kind<2>> {
        return std::nullopt;
      }};
  CHECK(no_patches.number_of_patches() == 0);
  CHECK(no_patches.number_of_elements() == 0);
  CHECK(no_patches.number_of_elements_outside_patches() == 8);
  CHECK(no_patches != evolution::patches::PatchTable<2>{});

#ifdef SPECTRE_DEBUG
  CHECK_THROWS_WITH(table.element_ids(3),
                    Catch::Matchers::ContainsSubstring(
                        "Patch 3 is out of range; there are 3 patches."));
  CHECK_THROWS_WITH(table.dg_mesh(3), Catch::Matchers::ContainsSubstring(
                                          "Patch 3 is out of range"));
  CHECK_THROWS_WITH(table.method(3), Catch::Matchers::ContainsSubstring(
                                         "Patch 3 is out of range"));
  // Patch kinds must be initialized
  for (const auto& kind : {Kind<2>{Method::Uninitialized, mesh_a},
                           Kind<2>{Method::FiniteDifference, Mesh<2>{}}}) {
    CHECK_THROWS_WITH(
        (evolution::patches::PatchTable<2>{
            domain.blocks(), refinement,
            [&kind](const Element<2>& /*element*/) -> std::optional<Kind<2>> {
              return kind;
            }}),
        Catch::Matchers::ContainsSubstring("has an uninitialized method"));
  }
#endif  // SPECTRE_DEBUG
}

// The elements of several blocks split into several patches: each patch is a
// consecutive piece of the order of the blocks and their Z-curves, the pieces
// differ in size by at most one, and the elements of a patch are sorted.
void test_split() {
  const auto domain = two_blocks();
  const auto all_in_patches =
      [](const Element<2>& /*element*/) -> std::optional<Kind<2>> {
    return Kind<2>{Method::FiniteDifference, mesh<2>(4)};
  };
  // 16 elements in block 0, 8 in block 1
  const std::vector<std::array<size_t, 2>> refinement{{{2, 2}}, {{1, 2}}};
  // The order of the elements along the Z-curves of the blocks
  std::vector<ElementId<2>> z_curve_order{};
  for (const size_t block : {0_st, 1_st}) {
    auto block_ids = initial_element_ids(block, refinement[block]);
    std::ranges::sort(
        block_ids, [](const ElementId<2>& lhs, const ElementId<2>& rhs) {
          return domain::z_curve_index(lhs) < domain::z_curve_index(rhs);
        });
    z_curve_order.insert(z_curve_order.end(), block_ids.begin(),
                         block_ids.end());
  }
  const size_t number_of_elements = z_curve_order.size();
  for (const size_t max_elements :
       {1_st, 3_st, 4_st, 5_st, 7_st, 16_st, 24_st, 100_st}) {
    CAPTURE(max_elements);
    const evolution::patches::PatchTable<2> table{domain.blocks(), refinement,
                                                  all_in_patches, max_elements};
    check_locations(table);
    CHECK(table.number_of_elements() == number_of_elements);
    const size_t expected_number_of_patches =
        (number_of_elements + max_elements - 1) / max_elements;
    REQUIRE(table.number_of_patches() == expected_number_of_patches);
    size_t first = 0;
    for (size_t patch = 0; patch < table.number_of_patches(); ++patch) {
      CAPTURE(patch);
      const auto& element_ids = table.element_ids(patch);
      CHECK(element_ids.size() <= max_elements);
      CHECK(element_ids.size() >=
            number_of_elements / expected_number_of_patches);
      CHECK(element_ids.size() <=
            (number_of_elements + expected_number_of_patches - 1) /
                expected_number_of_patches);
      CHECK(std::ranges::is_sorted(element_ids));
      // The next consecutive piece of the Z-curve order
      std::vector<ElementId<2>> expected_piece(
          std::next(z_curve_order.begin(), static_cast<std::ptrdiff_t>(first)),
          std::next(z_curve_order.begin(),
                    static_cast<std::ptrdiff_t>(first + element_ids.size())));
      std::ranges::sort(expected_piece);
      CHECK(element_ids == expected_piece);
      first += element_ids.size();
    }
    CHECK(first == number_of_elements);
  }
  // Block 0 in 2 x 2 quadrants of 4 elements each, and block 1 (a column of 4
  // elements) in one patch
  const std::vector<std::array<size_t, 2>> column_refinement{{{2, 2}},
                                                             {{0, 2}}};
  const evolution::patches::PatchTable<2> quadrants{
      domain.blocks(), column_refinement, all_in_patches, 4};
  REQUIRE(quadrants.number_of_patches() == 5);
  CHECK(quadrants.element_ids(0) ==
        std::vector<ElementId<2>>{
            ElementId<2>{0, {{SegmentId{2, 0}, SegmentId{2, 0}}}},
            ElementId<2>{0, {{SegmentId{2, 0}, SegmentId{2, 1}}}},
            ElementId<2>{0, {{SegmentId{2, 1}, SegmentId{2, 0}}}},
            ElementId<2>{0, {{SegmentId{2, 1}, SegmentId{2, 1}}}}});
  CHECK(quadrants.element_ids(4) == initial_element_ids<2>(1, {{0, 2}}));
  // A patch across the blocks: the last 6 elements of block 0 along its
  // Z-curve and the 4 of block 1
  const evolution::patches::PatchTable<2> across{
      domain.blocks(), column_refinement, all_in_patches, 10};
  REQUIRE(across.number_of_patches() == 2);
  CHECK(across.element_ids(1).size() == 10);
  CHECK(across.element_ids(1).front().block_id() == 0);
  CHECK(across.element_ids(1).back().block_id() == 1);

  // Each kind is split on its own: blocks 0 and 2 have one kind and are split
  // into 2 patches of 2 elements, and block 1 has another kind
  const auto three_blocks = rectilinear_domain<1>(
      Index<1>{3}, std::array<std::vector<double>, 1>{{{0.0, 1.0, 2.0, 3.0}}});
  const auto mesh_5 = mesh<1>(5);
  const auto mesh_6 = mesh<1>(6);
  const evolution::patches::PatchTable<1> by_kind{
      three_blocks.blocks(), std::vector<std::array<size_t, 1>>(3, {{1}}),
      [&](const Element<1>& element) -> std::optional<Kind<1>> {
        return Kind<1>{Method::FiniteDifference,
                       element.id().block_id() == 1 ? mesh_6 : mesh_5};
      },
      3};
  check_locations(by_kind);
  REQUIRE(by_kind.number_of_patches() == 3);
  CHECK(by_kind.dg_mesh(0) == mesh_5);
  CHECK(by_kind.dg_mesh(1) == mesh_5);
  CHECK(by_kind.dg_mesh(2) == mesh_6);
  CHECK(by_kind.element_ids(0) == initial_element_ids<1>(0, {{1}}));
  CHECK(by_kind.element_ids(1) == initial_element_ids<1>(2, {{1}}));
  CHECK(by_kind.element_ids(2) == initial_element_ids<1>(1, {{1}}));

  CHECK_THROWS_WITH(
      (evolution::patches::PatchTable<2>{domain.blocks(), refinement,
                                         all_in_patches, 0}),
      Catch::Matchers::ContainsSubstring(
          "The maximum number of elements per patch must be positive"));
}

// In 3D, the 8 elements of a block split into 2 patches along the Z-curve
void test_3d() {
  const auto domain = rectilinear_domain<3>(
      Index<3>{1, 1, 1},
      std::array<std::vector<double>, 3>{{{0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}}});
  const std::vector<std::array<size_t, 3>> refinement{{{1, 1, 1}}};
  const evolution::patches::PatchTable<3> table{
      domain.blocks(), refinement,
      [](const Element<3>& /*element*/) -> std::optional<Kind<3>> {
        return Kind<3>{Method::DiscontinuousGalerkin, mesh<3>(4)};
      },
      4};
  check_locations(table);
  REQUIRE(table.number_of_patches() == 2);
  for (size_t patch = 0; patch < 2; ++patch) {
    CAPTURE(patch);
    const auto& element_ids = table.element_ids(patch);
    REQUIRE(element_ids.size() == 4);
    CHECK(std::ranges::is_sorted(element_ids));
    CHECK(std::ranges::any_of(
        std::array{0_st, 1_st, 2_st}, [&](const size_t dim) {
          return std::ranges::all_of(element_ids, [&](const ElementId<3>& id) {
            return id.segment_id(dim) == element_ids.front().segment_id(dim);
          });
        }));
  }
  test_serialization(table);
}

struct Metavariables {
  using component_list = tmpl::list<>;
};

// The patches are spread round-robin over the nodes and then over the
// processors of each node
void test_procs() {
  using evolution::patches::patch_procs;
  CHECK(patch_procs(0, {}).empty());
  CHECK(patch_procs(0, {{}, {}}).empty());
  // One node: round-robin over its processors
  CHECK(patch_procs(5, {{0, 1, 2}}) == std::vector<size_t>{0, 1, 2, 0, 1});
  // Two nodes (e.g. one per GPU): first over the nodes
  CHECK(patch_procs(4, {{0, 1, 2}, {3, 4, 5}}) ==
        std::vector<size_t>{0, 3, 1, 4});
  // Nodes without usable processors are skipped
  CHECK(patch_procs(4, {{}, {3, 5}, {7}}) == std::vector<size_t>{3, 7, 5, 7});
  CHECK_THROWS_WITH(
      patch_procs(1, {{}, {}}),
      Catch::Matchers::ContainsSubstring(
          "All processors of the 2 nodes are ignored, so none can hold the 1 "
          "patches."));

  // The processors of the nodes of a cache, without the ignored ones
  const auto domain = two_blocks();
  const std::vector<std::array<size_t, 2>> refinement(2, {{1, 1}});
  const auto block_0_in_patches =
      [](const Element<2>& element) -> std::optional<Kind<2>> {
    if (element.id().block_id() == 1) {
      return std::nullopt;
    }
    return Kind<2>{Method::FiniteDifference, mesh<2>(4)};
  };
  const evolution::patches::PatchTable<2> table{domain.blocks(), refinement,
                                                block_0_in_patches, 1,
                                                /*dedicated_procs=*/true};
  REQUIRE(table.number_of_patches() == 4);
  CHECK(table.number_of_elements_outside_patches() == 4);
  CHECK(table.dedicated_procs());
  CHECK(table != evolution::patches::PatchTable<2>{domain.blocks(), refinement,
                                                   block_0_in_patches, 1});
  test_serialization(table);
  // Two nodes with two processors each
  // NOLINTNEXTLINE(clang-analyzer-cplusplus.NewDelete)
  const Parallel::GlobalCache<Metavariables> cache{
      tuples::TaggedTuple<>{}, tuples::TaggedTuple<>{},
      std::vector<size_t>{2, 2}, 0, 0};
  CHECK(table.procs(cache, {}) == std::vector<size_t>{0, 2, 1, 3});
  CHECK(table.procs(cache, {1}) == std::vector<size_t>{0, 2, 0, 3});
  CHECK(table.procs(cache, {0, 1}) == std::vector<size_t>{2, 3, 2, 3});
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Patches.PatchTable", "[Evolution][Unit]") {
  test_kinds();
  test_split();
  test_3d();
  test_procs();
}
