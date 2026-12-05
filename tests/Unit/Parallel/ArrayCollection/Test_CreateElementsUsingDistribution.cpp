// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "DataStructures/TaggedTuple.hpp"
#include "Domain/Creators/AlignedLattice.hpp"
#include "Domain/ElementDistribution.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/InitialElementIds.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Parallel/ArrayCollection/CreateElementsUsingDistribution.hpp"
#include "Parallel/GlobalCache.hpp"

namespace {
struct Metavars {
  using component_list = tmpl::list<>;
};

// Builds a domain with two blocks (stacked along dimension 1), each with the
// same refinement level and the same (DG) extents.
domain::creators::AlignedLattice<2> make_two_block_domain() {
  return domain::creators::AlignedLattice<2>(
      {{{{0.0, 1.0}}, {{0.0, 1.0, 2.0}}}}, {{{}, {}}}, {{{}, {}}}, {{2, 2}},
      {{3, 3}}, {}, {}, {});
}

// Records, for each `ElementId`, the target processor it was assigned to.
template <size_t Dim>
std::unordered_map<ElementId<Dim>, size_t> get_distribution(
    const domain::creators::AlignedLattice<Dim>& domain_creator,
    const std::optional<
        std::unordered_map<ElementId<Dim>, std::array<size_t, Dim>>>&
        weighting_extents_override,
    const std::optional<domain::ElementWeight>& element_weight =
        domain::ElementWeight::NumGridPoints,
    const std::function<bool(const ElementId<Dim>&)>& skip_element = {}) {
  const auto domain = domain_creator.create_domain();
  // NOLINTNEXTLINE(clang-analyzer-cplusplus.NewDelete)
  const Parallel::GlobalCache<Metavars> cache{tuples::TaggedTuple<>{},
                                              tuples::TaggedTuple<>{},
                                              std::vector<size_t>{2, 2}, 0, 0};

  std::unordered_map<ElementId<Dim>, size_t> element_to_proc{};
  Parallel::create_elements_using_distribution(
      [&element_to_proc](const ElementId<Dim>& element_id,
                         const size_t target_proc,
                         const size_t /*target_node*/) {
        element_to_proc[element_id] = target_proc;
      },
      element_weight, domain.blocks(), domain_creator.initial_extents(),
      domain_creator.initial_refinement_levels(), Spectral::Basis::Legendre,
      Spectral::Quadrature::GaussLobatto, std::unordered_set<size_t>{},
      /*number_of_procs=*/4, /*number_of_nodes=*/2,
      /*num_of_procs_to_use=*/4, cache, false, weighting_extents_override,
      skip_element);
  return element_to_proc;
}

// The skipped elements aren't created, and the others are distributed as if
// the skipped ones had no cost, for all element weights and for the
// round-robin distribution
void test_skip_elements() {
  const auto domain_creator = make_two_block_domain();
  const auto domain = domain_creator.create_domain();
  const auto& refinement_levels = domain_creator.initial_refinement_levels();
  // All elements of block 1 and every other column of block 0, so 8 of the 32
  // elements are created
  const auto skip_element = [](const ElementId<2>& element_id) {
    return element_id.block_id() == 1 or
           element_id.segment_id(0).index() % 2 == 0;
  };
  for (const auto element_weight :
       {domain::ElementWeight::Uniform, domain::ElementWeight::NumGridPoints,
        domain::ElementWeight::NumGridPointsAndGridSpacing}) {
    CAPTURE(element_weight);
    const auto distribution = get_distribution<2>(domain_creator, std::nullopt,
                                                  element_weight, skip_element);
    auto costs = domain::get_element_costs(
        domain.blocks(), refinement_levels, domain_creator.initial_extents(),
        element_weight, Spectral::Basis::Legendre,
        Spectral::Quadrature::GaussLobatto);
    for (auto& [element_id, cost] : costs) {
      if (skip_element(element_id)) {
        cost = 0.0;
      }
    }
    const domain::BlockZCurveProcDistribution<2> expected_distribution{
        costs, 4, domain.blocks(), refinement_levels};
    std::vector<size_t> elements_per_proc(4, 0);
    for (size_t block = 0; block < 2; ++block) {
      for (const auto& element_id :
           initial_element_ids(block, refinement_levels[block])) {
        CAPTURE(element_id);
        if (skip_element(element_id)) {
          CHECK(not distribution.contains(element_id));
        } else {
          CHECK(distribution.at(element_id) ==
                expected_distribution.get_proc_for_element(element_id));
          ++elements_per_proc.at(distribution.at(element_id));
        }
      }
    }
    CHECK(distribution.size() == 8);
    if (element_weight == domain::ElementWeight::Uniform) {
      CHECK(elements_per_proc == std::vector<size_t>{2, 2, 2, 2});
    }
  }

  // The round-robin distribution passes over the skipped elements
  const auto round_robin = get_distribution<2>(domain_creator, std::nullopt,
                                               std::nullopt, skip_element);
  CHECK(round_robin.size() == 8);
  size_t expected_proc = 0;
  for (size_t block = 0; block < 2; ++block) {
    for (const auto& element_id :
         initial_element_ids(block, refinement_levels[block])) {
      if (not skip_element(element_id)) {
        CHECK(round_robin.at(element_id) == expected_proc);
        expected_proc = (expected_proc + 1) % 4;
      }
    }
  }
}
}  // namespace

SPECTRE_TEST_CASE(
    "Unit.Parallel.ArrayCollection.CreateElementsUsingDistribution",
    "[Unit][Parallel]") {
  const auto domain_creator = make_two_block_domain();

  // Baseline: no override, both blocks weighted by their true (3x3) DG
  // extents.
  const auto baseline_distribution =
      get_distribution<2>(domain_creator, std::nullopt);

  // Override the weighting extents of block 1's elements to be much larger
  // than their actual (3x3) DG extents, e.g. as if they were being weighted by
  // a much finer subcell grid. This should change how elements are assigned
  // to procs relative to the baseline, since block 1's elements now dominate
  // the total cost.
  std::unordered_map<ElementId<2>, std::array<size_t, 2>>
      weighting_extents_override{};
  for (const auto& element_id :
       initial_element_ids(1, domain_creator.initial_refinement_levels()[1])) {
    weighting_extents_override.emplace(element_id,
                                       std::array<size_t, 2>{{9, 9}});
  }
  const auto overridden_distribution =
      get_distribution<2>(domain_creator, weighting_extents_override);

  // Sanity check: both distributions cover the same set of elements.
  CHECK(baseline_distribution.size() == overridden_distribution.size());
  for (const auto& element_id_and_proc : baseline_distribution) {
    CHECK(overridden_distribution.count(element_id_and_proc.first) == 1);
  }

  // The two distributions should differ, since the override changes the
  // relative cost of block 1's elements compared to block 0's.
  CHECK(baseline_distribution != overridden_distribution);

  // An empty override is the same as no override
  CHECK(get_distribution<2>(
            domain_creator,
            std::unordered_map<ElementId<2>, std::array<size_t, 2>>{}) ==
        baseline_distribution);

  // Overriding every element of block 1 is equivalent to substituting the
  // overridden extents into `initial_extents` for block 1 when computing the
  // element costs.
  const auto domain = domain_creator.create_domain();
  std::vector<std::array<size_t, 2>> manually_merged_extents =
      domain_creator.initial_extents();
  manually_merged_extents.at(1) = {{9, 9}};
  const auto expected_costs = domain::get_element_costs(
      domain.blocks(), domain_creator.initial_refinement_levels(),
      manually_merged_extents, domain::ElementWeight::NumGridPoints,
      Spectral::Basis::Legendre, Spectral::Quadrature::GaussLobatto);
  const domain::BlockZCurveProcDistribution<2> expected_distribution{
      expected_costs, 4, domain.blocks(),
      domain_creator.initial_refinement_levels(), std::unordered_set<size_t>{}};
  for (const auto& [element_id, proc] : overridden_distribution) {
    CHECK(proc == expected_distribution.get_proc_for_element(element_id));
  }

  test_skip_elements();
}
