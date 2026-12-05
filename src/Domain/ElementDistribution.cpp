// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Domain/ElementDistribution.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/IndexType.hpp"
#include "Domain/Block.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/ElementMap.hpp"
#include "Domain/MinimumGridSpacing.hpp"
#include "Domain/Structure/CreateInitialMesh.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/InitialElementIds.hpp"
#include "Domain/Structure/ZCurve.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Options/Options.hpp"
#include "Options/ParseError.hpp"
#include "Options/ParseOptions.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/Numeric.hpp"

namespace domain {
namespace {
// \brief Get the cost of an `Element` computed as
// `(number of grid points) / sqrt(minimum grid spacing in Frame::Grid)`
//
// \details As grid points in an `Element` increase, we expect the
// computational cost of an `Element` to scale proportionally (if the minimum
// grid spacing is held constant). In addition, the minimum grid spacing
// between two points in an `Element` informs the time step that we take, where
// the smaller the minimum spacing, the smaller time step we must take, which
// means we expect computational work to scale inversely with the minimum grid
// spacing.
//
// The reason that we use the square root of the spacing as opposed to just the
// spacing in the denominator of the cost is that it was found experimentally
// that using the square root yielded faster BBH simulation runtimes when using
// local time stepping.
template <size_t Dim>
double get_num_points_and_grid_spacing_cost(
    const ElementId<Dim>& element_id, const std::vector<Block<Dim>>& blocks,
    const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
    const std::vector<std::array<size_t, Dim>>& initial_extents,
    const Spectral::Basis i1_basis, const Spectral::Quadrature i1_quadrature) {
  const Element<Dim> element = ::domain::create_initial_element(
      element_id, blocks, initial_refinement_levels);
  const Mesh<Dim> mesh = ::domain::create_initial_mesh(initial_extents, element,
                                                       i1_basis, i1_quadrature);
  const ElementMap<Dim, Frame::Grid> element_map{element_id,
                                                 blocks[element_id.block_id()]};
  const tnsr::I<DataVector, Dim, Frame::ElementLogical> logical_coords =
      logical_coordinates(mesh);
  const tnsr::I<DataVector, Dim, Frame::Grid> grid_coords =
      element_map(logical_coords);
  const double min_grid_spacing =
      minimum_grid_spacing(mesh.extents(), grid_coords);

  return mesh.number_of_grid_points() / sqrt(min_grid_spacing);
}
}  //  namespace

std::ostream& operator<<(std::ostream& os, ElementWeight weight) {
  switch (weight) {
    case ElementWeight::Uniform:
      return os << "Uniform";
    case ElementWeight::NumGridPoints:
      return os << "NumGridPoints";
    case ElementWeight::NumGridPointsAndGridSpacing:
      return os << "NumGridPointsAndGridSpacing";
    default:
      ERROR("Unknown ElementWeight type");
  }
}

template <size_t Dim>
std::unordered_map<ElementId<Dim>, double> get_element_costs(
    const std::vector<Block<Dim>>& blocks,
    const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
    const std::vector<std::array<size_t, Dim>>& initial_extents,
    const ElementWeight element_weight,
    const std::optional<Spectral::Basis>& i1_basis,
    const std::optional<Spectral::Quadrature>& i1_quadrature,
    const std::unordered_map<ElementId<Dim>, std::array<size_t, Dim>>&
        extents_override) {
  std::unordered_map<ElementId<Dim>, double> element_costs{};

  for (size_t block_number = 0; block_number < blocks.size(); block_number++) {
    const auto& block = blocks[block_number];
    const auto initial_ref_levs = initial_refinement_levels[block_number];
    const std::vector<ElementId<Dim>> element_ids =
        initial_element_ids(block.id(), initial_ref_levs);
    const size_t grid_points_per_element = alg::accumulate(
        initial_extents[block_number], 1_st, std::multiplies<size_t>());

    for (const auto& element_id : element_ids) {
      if (element_weight == ElementWeight::Uniform) {
        element_costs.insert({element_id, 1.0});
      } else if (element_weight == ElementWeight::NumGridPoints) {
        const auto override_it = extents_override.find(element_id);
        element_costs.insert(
            {element_id, override_it == extents_override.end()
                             ? grid_points_per_element
                             : alg::accumulate(override_it->second, 1_st,
                                               std::multiplies<size_t>())});
      } else {
        ASSERT(element_weight == ElementWeight::NumGridPointsAndGridSpacing,
               "Unknown element_weight");
        ASSERT(i1_basis.has_value() and i1_quadrature.has_value(),
               "Since element_weight is "
               "ElementWeight::NumGridPointsAndGridSpacing, i1_basis and "
               "i1_quadrature must have values");
        ASSERT(extents_override.empty(),
               "Since element_weight is "
               "ElementWeight::NumGridPointsAndGridSpacing, extents_override "
               "must be empty, because the grid spacing is computed on the DG "
               "mesh built from initial_extents.");

        element_costs.insert(
            {element_id,
             get_num_points_and_grid_spacing_cost(
                 element_id, blocks, initial_refinement_levels, initial_extents,
                 i1_basis.value(), i1_quadrature.value())});
      }
    }
  }

  return element_costs;
}

template <size_t Dim>
BlockZCurveProcDistribution<Dim>::BlockZCurveProcDistribution(
    const std::unordered_map<ElementId<Dim>, double>& element_costs,
    const size_t number_of_procs_with_elements,
    const std::vector<Block<Dim>>& blocks,
    const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
    const std::unordered_set<size_t>& global_procs_to_ignore) {
  const size_t num_blocks = blocks.size();

  ASSERT(
      number_of_procs_with_elements > 0,
      "Must have a non-zero number of processors to distribute elements to.");
  ASSERT(num_blocks > 0, "Must have a non-zero number of blocks.");
  ASSERT(
      initial_refinement_levels.size() == num_blocks,
      "`initial_refinement_levels` is not the same size as number of blocks");

  size_t num_elements = 0;
  std::vector<size_t> num_elements_by_block(num_blocks);
  for (size_t i = 0; i < num_blocks; i++) {
    const size_t num_elements_current_block = two_to_the(alg::accumulate(
        initial_refinement_levels[i], 0_st, std::plus<size_t>()));
    num_elements_by_block[i] = num_elements_current_block;
    num_elements += num_elements_current_block;
  }

  ASSERT(element_costs.size() == num_elements,
         "`element_costs` is not the same size as the total number of elements "
         "computed from `initial_refinement_levels`");

  block_element_distribution_ =
      std::vector<std::vector<std::pair<size_t, size_t>>>(num_blocks);

  std::vector<std::vector<ElementId<Dim>>> initial_element_ids_by_block(
      num_blocks);
  for (size_t i = 0; i < num_blocks; i++) {
    initial_element_ids_by_block[i].reserve(num_elements_by_block[i]);
    initial_element_ids_by_block[i] =
        initial_element_ids(blocks[i].id(), initial_refinement_levels[i]);
    alg::sort(initial_element_ids_by_block[i],
              [](const ElementId<Dim>& lhs, const ElementId<Dim>& rhs) {
                return z_curve_index(lhs) < z_curve_index(rhs);
              });
  }

  double total_cost = 0.0;
  // Elements without cost don't count as elements to distribute (see below)
  size_t total_elements_left_to_distribute = 0;
  for (const auto& [element_id, element_cost] : element_costs) {
    ASSERT(element_cost >= 0.0, "The cost of element " << element_id
                                                       << " is negative ("
                                                       << element_cost << ").");
    total_cost += element_cost;
    if (element_cost > 0.0) {
      ++total_elements_left_to_distribute;
    }
  }

  size_t current_block_num = 0;
  size_t element_num_of_block = 0;
  double cost_remaining = total_cost;
  size_t number_of_ignored_procs_so_far = 0;
  // distribute Elements to all but the final proc
  for (size_t i = 0; i < number_of_procs_with_elements - 1; ++i) {
    size_t global_proc_number = i + number_of_ignored_procs_so_far;
    while (global_procs_to_ignore.find(global_proc_number) !=
           global_procs_to_ignore.end()) {
      ++number_of_ignored_procs_so_far;
      ++global_proc_number;
    }

    // The target cost per proc is updated as we distribute to each proc since
    // the total cost on a proc will nearly never be exactly the target average.
    // If we don't adjust the target cost, then we risk either not using all
    // procs (from overshooting the average too much on multiple procs) or
    // piling up cost on the last proc (from undershooting the average on
    // multiple procs). Updating the target cost per proc keeps the total cost
    // spread somewhat evenly to each proc.
    double target_cost_per_proc =
        cost_remaining / static_cast<double>(number_of_procs_with_elements - i);
    double cost_spent_on_proc = 0.0;
    size_t total_elements_distributed_to_proc = 0;
    bool add_more_elements_to_proc = true;
    // while we haven't yet distributed all blocks and we still have cost
    // allowed on the proc
    while (add_more_elements_to_proc and (current_block_num < num_blocks)) {
      const size_t num_elements_current_block =
          num_elements_by_block[current_block_num];
      size_t num_elements_distributed_to_proc = 0;
      // while we still have elements left on the block to distribute and we
      // still have cost allowed on the proc
      while (add_more_elements_to_proc and
             (element_num_of_block < num_elements_current_block)) {
        const ElementId<Dim>& element_id =
            initial_element_ids_by_block[current_block_num]
                                        [element_num_of_block];
        const double element_cost = element_costs.at(element_id);

        if (element_cost == 0.0) {
          // An element without cost (e.g. one that another parallel component
          // evolves) joins the current proc without counting as one of its
          // elements, so the other elements are distributed as if it weren't
          // there.
          num_elements_distributed_to_proc++;
          element_num_of_block++;
        } else if (total_elements_distributed_to_proc == 0) {
          // if we haven't yet assigned any elements to this proc, assign the
          // current element to the current proc to ensure it gets at least one
          // element
          cost_remaining -= element_cost;
          cost_spent_on_proc = element_cost;
          num_elements_distributed_to_proc++;
          total_elements_distributed_to_proc = 1;
          element_num_of_block++;
          total_elements_left_to_distribute--;
        } else {
          const double current_cost_diff =
              abs(target_cost_per_proc - cost_spent_on_proc);
          const double next_cost_diff =
              abs(target_cost_per_proc - (cost_spent_on_proc + element_cost));

          // This `if` skips adding the current element to the current proc if
          // either of the following criteria are met:
          //
          // (1) If we have less elements left to distribute than processors
          // left to distribute to, don't add the current element to to the
          // current proc, and move on to the next proc. This ensures that when
          // our total number of elements to distribute is less than our total
          // number of procs to distribute to, we only put one element on each
          // proc and the only unused procs are unavoidable because there are
          // less elements than procs. It also ensures that even if we don't
          // have less total elements than total procs, we don't leave any proc
          // unused due to elements piling up too much on early procs and then
          // ending up in a situation later in the element distribution loop
          // with more procs left than elements left, leading to unused procs.
          //
          // (2) If the current proc cost is closer to the target cost than if
          // we were to add one more element, then we're done adding elements to
          // this proc and don't add the current one.
          if ((total_elements_left_to_distribute <
               number_of_procs_with_elements - i) or
              (current_cost_diff <= next_cost_diff)) {
            add_more_elements_to_proc = false;
          } else {
            // Otherwise, (1) we have more elements left to ditrsibute than
            // procs left to distribute to and (2) the current proc cost is
            // farther from the target than if we were to add one more element,
            // so we add the current element to the current proc.
            cost_spent_on_proc += element_cost;
            cost_remaining -= element_cost;
            num_elements_distributed_to_proc++;
            total_elements_distributed_to_proc++;
            element_num_of_block++;
            total_elements_left_to_distribute--;
          }
        }
      }

      // add a proc and its element allowance for the current block
      block_element_distribution_.at(current_block_num)
          .emplace_back(std::make_pair(global_proc_number,
                                       num_elements_distributed_to_proc));
      if (element_num_of_block >= num_elements_current_block) {
        // if we're done assigning elements from the current block, move on to
        // the elements in the next block
        ++current_block_num;
        element_num_of_block = 0;
      }
    }
  }

  // distribute all remaining Elements on the final proc

  size_t global_proc_number =
      number_of_procs_with_elements - 1 + number_of_ignored_procs_so_far;
  while (global_procs_to_ignore.find(global_proc_number) !=
         global_procs_to_ignore.end()) {
    ++global_proc_number;
  }

  // distribute remaining Elements of Block we left off on
  if (current_block_num < num_blocks) {
    block_element_distribution_.at(current_block_num)
        .emplace_back(std::make_pair(
            global_proc_number,
            num_elements_by_block[current_block_num] - element_num_of_block));
  }

  // distribute any Blocks that still remain after the Block we left off on
  current_block_num++;
  while (current_block_num < num_blocks) {
    const size_t num_elements_current_block =
        num_elements_by_block[current_block_num];
    block_element_distribution_.at(current_block_num)
        .emplace_back(
            std::make_pair(global_proc_number, num_elements_current_block));
    current_block_num++;
  }
}

template <size_t Dim>
size_t BlockZCurveProcDistribution<Dim>::get_proc_for_element(
    const ElementId<Dim>& element_id) const {
  const size_t element_order_index = z_curve_index(element_id);
  size_t total_so_far = 0;
  for (const std::pair<size_t, size_t>& element_info :
       gsl::at(block_element_distribution_, element_id.block_id())) {
    if (total_so_far <= element_order_index and
        element_info.second + total_so_far > element_order_index) {
      return element_info.first;
    }
    total_so_far += element_info.second;
  }
  ERROR(
      "Processor not successfully chosen. This indicates a flaw in the logic "
      "of BlockZCurveProcDistribution.");
}

#define GET_DIM(data) BOOST_PP_TUPLE_ELEM(0, data)

#define INSTANTIATION(r, data)                                               \
  template class BlockZCurveProcDistribution<GET_DIM(data)>;                 \
  double get_num_points_and_grid_spacing_cost(                               \
      const ElementId<GET_DIM(data)>& element_id,                            \
      const std::vector<Block<GET_DIM(data)>>& blocks,                       \
      const std::vector<std::array<size_t, GET_DIM(data)>>&                  \
          initial_refinement_levels,                                         \
      const std::vector<std::array<size_t, GET_DIM(data)>>& initial_extents, \
      Spectral::Basis i1_basis, Spectral::Quadrature i1_quadrature);         \
  template std::unordered_map<ElementId<GET_DIM(data)>, double>              \
  get_element_costs(                                                         \
      const std::vector<Block<GET_DIM(data)>>& blocks,                       \
      const std::vector<std::array<size_t, GET_DIM(data)>>&                  \
          initial_refinement_levels,                                         \
      const std::vector<std::array<size_t, GET_DIM(data)>>& initial_extents, \
      ElementWeight element_weight,                                          \
      const std::optional<Spectral::Basis>& i1_basis,                        \
      const std::optional<Spectral::Quadrature>& i1_quadrature,              \
      const std::unordered_map<ElementId<GET_DIM(data)>,                     \
                               std::array<size_t, GET_DIM(data)>>&           \
          extents_override);

GENERATE_INSTANTIATIONS(INSTANTIATION, (1, 2, 3))

#undef GET_DIM
#undef INSTANTIATION
}  // namespace domain

template <>
domain::ElementWeight
Options::create_from_yaml<domain::ElementWeight>::create<void>(
    const Options::Option& options) {
  const auto ordering = options.parse_as<std::string>();
  if (ordering == "Uniform") {
    return domain::ElementWeight::Uniform;
  } else if (ordering == "NumGridPoints") {
    return domain::ElementWeight::NumGridPoints;
  } else if (ordering == "NumGridPointsAndGridSpacing") {
    return domain::ElementWeight::NumGridPointsAndGridSpacing;
  }
  PARSE_ERROR(options.context(),
              "ElementWeight must be 'Uniform', 'NumGridPoints', or, "
              "'NumGridPointsAndGridSpacing'");
}
