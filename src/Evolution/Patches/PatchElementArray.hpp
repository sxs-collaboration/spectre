// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <type_traits>
#include <unordered_set>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "Parallel/AlgorithmExecution.hpp"
#include "Parallel/Algorithms/AlgorithmArray.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Local.hpp"
#include "Parallel/ParallelComponentHelpers.hpp"
#include "Parallel/Phase.hpp"
#include "Parallel/PhaseDependentActionList.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/TMPL.hpp"

namespace evolution::patches {
namespace PatchElementArray_detail {
template <typename PhaseDepActionList>
struct has_load_balancing;

template <typename... PhaseActions>
struct has_load_balancing<tmpl::list<PhaseActions...>>
    : std::bool_constant<(
          (PhaseActions::phase == Parallel::Phase::LoadBalancing) or ...)> {};
}  // namespace PatchElementArray_detail

namespace Actions {
/*!
 * \brief Errors in the `Parallel::Phase::LoadBalancing` phase, because patches
 * can't migrate (see `PatchElementArray`).
 */
struct ErrorOnLoadBalancing {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ArrayIndex, typename ActionList,
            typename ParallelComponent>
  [[noreturn]] static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& /*box*/,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const ArrayIndex& /*array_index*/, const ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    ERROR(
        "Patches can't migrate, so they don't support the LoadBalancing "
        "phase. Remove it from the PhaseChangeAndTriggers.");
  }
};
}  // namespace Actions

/*!
 * \brief The parallel component of the patches: one array member per patch
 * (see `PatchTable`), which evolves all the elements of the patch together.
 *
 * \details Each patch runs on the processor that the `PatchTable` gives it
 * (see `PatchTable::procs()`), avoiding the `procs_to_ignore`. The
 * `DgElementArray` of the same executable holds only the elements that aren't
 * in patches, and avoids the processors of the patches if
 * `PatchTable::dedicated_procs()`. See `uses_patches()` for what else
 * executables with patches provide.
 *
 * Patches can't migrate, e.g. because their data is on the device of their
 * node, so the `Parallel::Phase::LoadBalancing` phase is an error (see
 * `Actions::ErrorOnLoadBalancing`).
 */
template <class Metavariables, class PhaseDepActionList>
struct PatchElementArray {
  static_assert(not PatchElementArray_detail::has_load_balancing<
                    PhaseDepActionList>::value,
                "Patches can't migrate, so their actions must not include the "
                "LoadBalancing phase.");

  using chare_type = Parallel::Algorithms::Array;
  static constexpr bool checkpoint_data = true;
  using metavariables = Metavariables;
  using phase_dependent_action_list = tmpl::push_back<
      PhaseDepActionList,
      Parallel::PhaseActions<Parallel::Phase::LoadBalancing,
                             tmpl::list<Actions::ErrorOnLoadBalancing>>>;
  using array_index = int;

  using const_global_cache_tags =
      tmpl::list<typename Metavariables::patch_table_tag>;

  using simple_tags_from_options = Parallel::get_simple_tags_from_options<
      Parallel::get_initialization_actions_list<phase_dependent_action_list>>;

  using array_allocation_tags = tmpl::list<>;

  static void allocate_array(
      Parallel::CProxy_GlobalCache<Metavariables>& global_cache,
      const tuples::tagged_tuple_from_typelist<simple_tags_from_options>&
          initialization_items,
      const tuples::tagged_tuple_from_typelist<array_allocation_tags>&
      /*array_allocation_items*/
      = {},
      const std::unordered_set<size_t>& procs_to_ignore = {}) {
    auto& local_cache = *Parallel::local_branch(global_cache);
    auto& patch_element_array =
        Parallel::get_parallel_component<PatchElementArray>(local_cache);
    const auto& patch_table =
        Parallel::get<typename Metavariables::patch_table_tag>(local_cache);
    const auto procs = patch_table.procs(local_cache, procs_to_ignore);
    for (size_t patch = 0; patch < patch_table.number_of_patches(); ++patch) {
      patch_element_array(static_cast<int>(patch))
          .insert(global_cache, initialization_items, procs[patch]);
    }
    patch_element_array.doneInserting();
  }

  /// Whether the array has no patches, e.g. because no element is in a patch,
  /// so that `Parallel::Main` doesn't wait for its termination status
  static bool is_empty(Parallel::GlobalCache<Metavariables>& cache) {
    return Parallel::get<typename Metavariables::patch_table_tag>(cache)
               .number_of_patches() == 0;
  }

  static void execute_next_phase(
      const Parallel::Phase next_phase,
      Parallel::CProxy_GlobalCache<Metavariables>& global_cache,
      const bool force = false) {
    auto& local_cache = *Parallel::local_branch(global_cache);
    Parallel::get_parallel_component<PatchElementArray>(local_cache)
        .start_phase(next_phase, force);
  }
};
}  // namespace evolution::patches
