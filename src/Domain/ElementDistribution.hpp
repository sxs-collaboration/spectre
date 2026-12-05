// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <iosfwd>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

/// \cond
template <size_t Dim>
class Block;

template <size_t Dim>
class ElementId;

namespace Options {
class Option;
template <typename T>
struct create_from_yaml;
}  // namespace Options

namespace Spectral {
enum class Basis : uint8_t;
enum class Quadrature : uint8_t;
}  // namespace Spectral
/// \endcond

namespace domain {
/// The weighting scheme for assigning computational costs to `Element`s for
/// distributing balanced compuational costs per processor (see
/// `BlockZCurveProcDistribution`)
enum class ElementWeight {
  /// A weighting scheme where each `Element` is assigned the same computational
  /// cost
  Uniform,
  /// A weighting scheme where each `Element`'s computational cost is equal to
  /// the number of grid points in that `Element`
  NumGridPoints,
  /// A weighting scheme where each `Element`'s computational cost is weighted
  /// by both the number of grid points and minimum spacing between grid points
  /// in that `Element` (see `get_num_points_and_grid_spacing_cost()` for
  /// details)
  NumGridPointsAndGridSpacing
};

std::ostream& operator<<(std::ostream& os, ElementWeight weight);

/// \brief Get the cost of each `Element` in a list of `Block`s where
/// `element_weight` specifies which weight distribution scheme to use
///
/// \details It is only necessary to pass in a value for `i1_basis` and
/// `i1_quadrature` if the value for `element_weight` is
/// `ElementWeight::NumGridPointsAndGridSpacing`. Otherwise, the argument isn't
/// needed and will have no effect if it does have a value.
///
/// The `extents_override` gives, for individual `Element`s, the extents to use
/// in place of their block's `initial_extents` when computing their cost (e.g.
/// to weight an element that runs a finite-difference scheme by its
/// finite-difference grid). It is ignored for `ElementWeight::Uniform` and must
/// be empty for `ElementWeight::NumGridPointsAndGridSpacing`, since that weight
/// builds a DG mesh from the extents.
template <size_t Dim>
std::unordered_map<ElementId<Dim>, double> get_element_costs(
    const std::vector<Block<Dim>>& blocks,
    const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
    const std::vector<std::array<size_t, Dim>>& initial_extents,
    ElementWeight element_weight,
    const std::optional<Spectral::Basis>& i1_basis,
    const std::optional<Spectral::Quadrature>& i1_quadrature,
    const std::unordered_map<ElementId<Dim>, std::array<size_t, Dim>>&
        extents_override = {});

/*!
 * \brief Distribution strategy for assigning elements to CPUs using a
 * Morton ('Z-order') space-filling curve to determine placement within each
 * block, where `Element`s are distributed across CPUs
 *
 * \details The element distribution attempts to assign a balanced total
 * computational cost to each processor that is allowed to have `Element`s.
 * First, each `Block`'s `Element`s are ordered by their Z-curve index (see more
 * below). `Element`s are traversed in this order and assigned to CPUs in order,
 * moving onto the next CPU once the target cost per CPU is met. The target cost
 * per CPU is defined as the remaining cost to distribute divided by the
 * remaining number of CPUs to distribute to. This is an important distinction
 * from simply having one constant target cost per CPU defined as the total cost
 * divided by the total number of CPUs with elements. Since the total cost of
 * `Element`s on a processor will nearly never add up to be exactly the average
 * cost per CPU, this means that we would either have to decide to overshoot or
 * undershoot the average as we iterate over the CPUs and assign `Element`s. If
 * we overshoot the average on each processor, the final processor could have a
 * much lower cost than the rest of the processors and we run the risk of
 * overshooting so much that one or more of the requested processors don't get
 * assigned any `Element`s at all. If we undershoot the average on each
 * processor, the final processor could have a much higher cost than the others
 * due to remainder cost piling up. This algorithm avoids these risks by instead
 * adjusting the target cost per CPU as we finish assigning cost to previous
 * CPUs.
 *
 * `Element`s with zero cost (e.g. those that another parallel component
 * evolves) are assigned to the same CPU as the `Element` before them in this
 * order of the `Block`s and their Morton curves (the first CPU if there is
 * none). They count neither towards the cost of that CPU nor as the one
 * `Element` that each CPU is guaranteed, so the other `Element`s are
 * distributed exactly as if they weren't there.
 *
 * Morton curves are a simple and easily-computed space-filling curve that
 * (unlike Hilbert curves) permit diagonal traversal. See, for instance,
 * \cite Borrell2018 for a discussion of mesh partitioning using space-filling
 * curves.
 * A concrete example of the use of a Morton curve in 2d is given below.
 *
 * A sketch of a 2D block with 4x2 elements, with each element labeled according
 * to the order on the Morton curve:
 * ```
 *          x-->
 *          0   1   2   3
 *        ----------------
 *  y  0 |  0   2   4   6
 *  |    |  | / | / | / |
 *  v  1 |  1   3   5   7
 * ```
 * (forming a zig-zag path, that under some rotation/reflection has a 'Z'
 * shape).
 *
 * The Morton curve method is a quick way of getting acceptable spatial locality
 * -- usually, for approximately even distributions, it will ensure that
 * elements are assigned in large volume chunks, and the structure of the Morton
 * curve ensures that for a given processor and block, the elements will be
 * assigned in no more than two orthogonally connected clusters. In principle, a
 * Hilbert curve could potentially improve upon the gains obtained by this class
 * by guaranteeing that all elements within each block form a single
 * orthogonally connected cluster.
 *
 * The assignment of portions of blocks to processors may use partial blocks,
 * and/or multiple blocks to ensure an even distribution of elements to
 * processors.
 * We currently make no distinction between dividing elements between processors
 * within a node and dividing elements between processors across nodes. The
 * current technique aims to have a simple method of reducing communication
 * globally, though it would likely be more efficient to prioritize minimization
 * of inter-node communication, because communication across interconnects is
 * the primary cost of communication in charm++ runs.
 *
 * \warning The use of the Morton curve to generate a well-clustered element
 * distribution currently assumes that the refinement is uniform over each
 * block, with no internal structure that would be generated by, for instance
 * AMR.
 * This distribution method will need alteration to perform well for blocks with
 * internal structure from h-refinement. Morton curves can be defined
 * recursively, so a generalization of the present method is possible for blocks
 * with internal refinement
 *
 * \tparam Dim the number of spatial dimensions of the `Block`s
 */
template <size_t Dim>
struct BlockZCurveProcDistribution {
  BlockZCurveProcDistribution() = default;

  /// The `number_of_procs_with_elements` argument represents how many procs
  /// will have elements. This is not necessarily equal to the total number of
  /// procs because some global procs may be ignored by the fifth argument
  /// `global_procs_to_ignore`. The `element_costs` must not be negative.
  BlockZCurveProcDistribution(
      const std::unordered_map<ElementId<Dim>, double>& element_costs,
      size_t number_of_procs_with_elements,
      const std::vector<Block<Dim>>& blocks,
      const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
      const std::unordered_set<size_t>& global_procs_to_ignore = {});

  /// Gets the suggested processor number for a particular `ElementId`,
  /// determined by the Morton curve weighted element assignment described in
  /// detail in the parent class documentation.
  size_t get_proc_for_element(const ElementId<Dim>& element_id) const;

  const std::vector<std::vector<std::pair<size_t, size_t>>>&
  block_element_distribution() const {
    return block_element_distribution_;
  }

 private:
  // in this nested data structure:
  // - The block id is the first index
  // - There is an arbitrary number of CPUs per block, each with an element
  //   allowance
  // - Each element allowance is represented by a pair of proc number, number of
  //   elements in the allowance
  std::vector<std::vector<std::pair<size_t, size_t>>>
      block_element_distribution_;
};
}  // namespace domain

template <>
struct Options::create_from_yaml<domain::ElementWeight> {
  template <typename Metavariables>
  static domain::ElementWeight create(const Options::Option& options) {
    return create<void>(options);
  }
};

template <>
domain::ElementWeight
Options::create_from_yaml<domain::ElementWeight>::create<void>(
    const Options::Option& options);
