// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Domain/Block.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Creators/OptionTags.hpp"
#include "Domain/Creators/Tags/Domain.hpp"
#include "Domain/Creators/Tags/InitialExtents.hpp"
#include "Domain/Creators/Tags/InitialRefinementLevels.hpp"
#include "Domain/Domain.hpp"
#include "Domain/ElementDistribution.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/InitialElementIds.hpp"
#include "Domain/Tags/ElementDistribution.hpp"
#include "Evolution/DiscontinuousGalerkin/Initialization/QuadratureTag.hpp"
#include "Evolution/DiscontinuousGalerkin/SubcellElementDistribution.hpp"
#include "Evolution/Patches/UsesPatches.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Parallel/Algorithms/AlgorithmArray.hpp"
#include "Parallel/ArrayCollection/CreateElementsUsingDistribution.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Info.hpp"
#include "Parallel/Local.hpp"
#include "Parallel/ParallelComponentHelpers.hpp"
#include "Parallel/Phase.hpp"
#include "Parallel/Printf/Printf.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/Numeric.hpp"
#include "Utilities/System/ParallelInfo.hpp"
#include "Utilities/TMPL.hpp"

/*!
 * \brief The parallel component responsible for managing the DG elements that
 * compose the computational domain
 *
 * This parallel component will perform the actions specified by the
 * `PhaseDepActionList`.
 *
 * An unordered set of `size_t`s can be passed to the `allocate_array`
 * function which represents physical processors to avoid placing
 * elements on.
 *
 * In executables with patches (see `evolution::patches::uses_patches()`) the
 * elements in patches belong to the `evolution::patches::PatchElementArray`
 * instead. They aren't created here and don't count towards the distribution of
 * the other elements. If the patches have dedicated processors
 * (`evolution::patches::PatchTable::dedicated_procs()`), the elements here
 * avoid the processors of the patches.
 */
template <class Metavariables, class PhaseDepActionList>
struct DgElementArray {
  static constexpr size_t volume_dim = Metavariables::volume_dim;

  using chare_type = Parallel::Algorithms::Array;
  static constexpr bool checkpoint_data = true;
  using metavariables = Metavariables;
  using phase_dependent_action_list = PhaseDepActionList;
  using array_index = ElementId<volume_dim>;
  /// Whether some elements are in patches instead of this array
  static constexpr bool uses_patches =
      evolution::patches::uses_patches<Metavariables>();

  using const_global_cache_tags =
      evolution::dg::element_distribution_cache_tags<Metavariables, volume_dim>;

  using simple_tags_from_options = Parallel::get_simple_tags_from_options<
      Parallel::get_initialization_actions_list<phase_dependent_action_list>>;

  using array_allocation_tags = tmpl::list<>;

  static void allocate_array(
      Parallel::CProxy_GlobalCache<Metavariables>& global_cache,
      const tuples::tagged_tuple_from_typelist<simple_tags_from_options>&
          initialization_items,
      const tuples::tagged_tuple_from_typelist<array_allocation_tags>&
          array_allocation_items = {},
      const std::unordered_set<size_t>& procs_to_ignore = {});

  /// Whether the array has no elements, because all elements are in patches
  static bool is_empty(Parallel::GlobalCache<Metavariables>& cache) {
    if constexpr (uses_patches) {
      return Parallel::get<typename Metavariables::patch_table_tag>(cache)
                 .number_of_elements_outside_patches() == 0;
    } else {
      (void)cache;
      return false;
    }
  }

  static void execute_next_phase(
      const Parallel::Phase next_phase,
      Parallel::CProxy_GlobalCache<Metavariables>& global_cache,
      const bool force = false) {
    auto& local_cache = *Parallel::local_branch(global_cache);
    Parallel::get_parallel_component<DgElementArray>(local_cache)
        .start_phase(next_phase, force);
  }
};

template <class Metavariables, class PhaseDepActionList>
void DgElementArray<Metavariables, PhaseDepActionList>::allocate_array(
    Parallel::CProxy_GlobalCache<Metavariables>& global_cache,
    const tuples::tagged_tuple_from_typelist<simple_tags_from_options>&
        initialization_items,
    const tuples::tagged_tuple_from_typelist<array_allocation_tags>&
    /*array_allocation_items*/,
    const std::unordered_set<size_t>& procs_to_ignore) {
  auto& local_cache = *Parallel::local_branch(global_cache);
  auto& dg_element_array =
      Parallel::get_parallel_component<DgElementArray>(local_cache);

  const auto& domain =
      Parallel::get<domain::Tags::Domain<volume_dim>>(local_cache);
  const auto& initial_refinement_levels =
      get<domain::Tags::InitialRefinementLevels<volume_dim>>(
          initialization_items);
  const auto& initial_extents =
      get<domain::Tags::InitialExtents<volume_dim>>(initialization_items);
  const auto i1_basis = Spectral::Basis::Legendre;
  const auto& i1_quadrature =
      get<evolution::dg::Tags::Quadrature>(initialization_items);
  const std::optional<domain::ElementWeight>& element_weight =
      Parallel::get<domain::Tags::ElementDistribution>(local_cache);

  const size_t number_of_procs = Parallel::number_of_procs<size_t>(local_cache);
  const size_t number_of_nodes = Parallel::number_of_nodes<size_t>(local_cache);
  // The elements may avoid the processors of the patches
  std::unordered_set<size_t> dg_procs_to_ignore = procs_to_ignore;
  // The elements in patches belong to the patch component
  std::function<bool(const ElementId<volume_dim>&)> in_patch{};
  if constexpr (uses_patches) {
    const auto& patch_table =
        Parallel::get<typename Metavariables::patch_table_tag>(local_cache);
    if (patch_table.dedicated_procs() and
        patch_table.number_of_elements_outside_patches() > 0) {
      for (const size_t proc :
           patch_table.procs(local_cache, procs_to_ignore)) {
        dg_procs_to_ignore.insert(proc);
      }
      if (dg_procs_to_ignore.size() >= number_of_procs) {
        ERROR(
            "The patches have dedicated processors, so the elements of the "
            "DgElementArray need more processors than the "
            << dg_procs_to_ignore.size()
            << " that the patches and other components use, out of "
            << number_of_procs
            << ". Use more processors or fewer patches, or don't dedicate "
               "processors to the patches.");
      }
    }
    in_patch = [&patch_table](const ElementId<volume_dim>& element_id) {
      return patch_table.location(element_id).has_value();
    };
  }
  const size_t num_of_procs_to_use =
      number_of_procs - dg_procs_to_ignore.size();

  const auto& blocks = domain.blocks();

  const auto weighting_extents_override =
      evolution::dg::weighting_extents_override_from_cache(
          local_cache, initial_refinement_levels, initial_extents);

  size_t number_of_elements_created = 0;
  Parallel::create_elements_using_distribution(
      [&dg_element_array, &global_cache, &initialization_items,
       &number_of_elements_created](const ElementId<volume_dim>& element_id,
                                    const size_t target_proc,
                                    const size_t /*target_node*/) {
        dg_element_array(element_id)
            .insert(global_cache, initialization_items, target_proc);
        ++number_of_elements_created;
      },
      element_weight, blocks, initial_extents, initial_refinement_levels,
      i1_basis, i1_quadrature,

      dg_procs_to_ignore, number_of_procs, number_of_nodes, num_of_procs_to_use,
      local_cache, true, weighting_extents_override, in_patch);
  dg_element_array.doneInserting();
  // The patch table must describe the elements created here, or `Main` waits
  // for the termination of elements that don't exist (or doesn't wait for
  // some that do, see `is_empty`)
  if constexpr (uses_patches) {
    const size_t number_of_elements_outside_patches =
        Parallel::get<typename Metavariables::patch_table_tag>(local_cache)
            .number_of_elements_outside_patches();
    if (number_of_elements_created != number_of_elements_outside_patches) {
      ERROR("The DgElementArray created "
            << number_of_elements_created
            << " elements, but the patch table has "
            << number_of_elements_outside_patches
            << " elements outside patches. The patch table must be computed "
               "from the same domain and initial refinement levels as the "
               "elements.");
    }
  }
}
