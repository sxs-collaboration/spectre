// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Creators/OptionTags.hpp"
#include "Domain/Creators/Rectilinear.hpp"
#include "Domain/Creators/RegisterDerivedWithCharm.hpp"
#include "Domain/Creators/Tags/InitialExtents.hpp"
#include "Domain/Creators/Tags/InitialRefinementLevels.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/DiscontinuousGalerkin/DgElementArray.hpp"
#include "Evolution/DiscontinuousGalerkin/Initialization/QuadratureTag.hpp"
#include "Evolution/Patches/PatchElementArray.hpp"
#include "Evolution/Patches/PatchTable.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Options/Protocols/FactoryCreation.hpp"
#include "Options/String.hpp"
#include "Parallel/AlgorithmExecution.hpp"
#include "Parallel/Algorithms/AlgorithmSingleton.hpp"
#include "Parallel/CharmMain.tpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Info.hpp"
#include "Parallel/Invoke.hpp"
#include "Parallel/Local.hpp"
#include "Parallel/Main.hpp"
#include "Parallel/ParallelComponentHelpers.hpp"
#include "Parallel/Phase.hpp"
#include "Parallel/PhaseDependentActionList.hpp"
#include "Parallel/Printf/Printf.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/ProtocolHelpers.hpp"
#include "Utilities/TMPL.hpp"

namespace PUP {
class er;
}  // namespace PUP

// The elements in patches are in the `PatchElementArray`, one member per patch
// on the processor that the patch table gives it, and the other elements are in
// the `DgElementArray`. Each element and patch reports to a singleton, which
// checks in the `Testing` phase that it heard from all of them. With all
// columns in patches the `DgElementArray` is empty, and with none the
// `PatchElementArray` is.
namespace PatchElementArrayTest {
using Kind = evolution::patches::PatchTable<2>::Kind;

// A system without boundary conditions, so the domain has none
struct System {};

namespace OptionTags {
struct Group {
  static std::string name() { return "Patches"; }
  static constexpr Options::String help{"Which elements are in patches"};
};

struct ColumnsInPatches {
  using type = size_t;
  static constexpr Options::String help{
      "The number of columns of elements (in x, starting at the lower bound) "
      "that are in patches"};
  using group = Group;
};

struct MaxElementsPerPatch {
  using type = size_t;
  static constexpr Options::String help{
      "The largest number of elements in a patch"};
  using group = Group;
};

struct DedicatedProcs {
  using type = bool;
  static constexpr Options::String help{
      "Whether the elements outside patches avoid the processors of the "
      "patches"};
  using group = Group;
};
}  // namespace OptionTags

namespace Tags {
struct PatchTable : db::SimpleTag {
  using type = evolution::patches::PatchTable<2>;
  using option_tags =
      tmpl::list<domain::OptionTags::DomainCreator<2>,
                 OptionTags::ColumnsInPatches, OptionTags::MaxElementsPerPatch,
                 OptionTags::DedicatedProcs>;
  static constexpr bool pass_metavariables = false;
  static type create_from_options(
      const std::unique_ptr<::DomainCreator<2>>& domain_creator,
      const size_t columns_in_patches, const size_t max_elements_per_patch,
      const bool dedicated_procs) {
    const auto domain = domain_creator->create_domain();
    return {
        domain.blocks(), domain_creator->initial_refinement_levels(),
        [columns_in_patches](const Element<2>& element) -> std::optional<Kind> {
          if (element.id().segment_id(0).index() >= columns_in_patches) {
            return std::nullopt;
          }
          return Kind{evolution::patches::Method::FiniteDifference,
                      Mesh<2>{4, Spectral::Basis::Legendre,
                              Spectral::Quadrature::GaussLobatto}};
        },
        max_elements_per_patch, dedicated_procs};
  }
};

// The processors of the elements in the `DgElementArray` that reported
struct DgElementProcs : db::SimpleTag {
  using type = std::unordered_map<ElementId<2>, size_t>;
};

// The processors of the patches that reported
struct PatchProcs : db::SimpleTag {
  using type = std::unordered_map<int, size_t>;
};
}  // namespace Tags

template <class Metavariables>
struct Registry;

namespace Actions {
struct InitializeDgElement {
  using simple_tags_from_options =
      tmpl::list<domain::Tags::InitialRefinementLevels<2>,
                 domain::Tags::InitialExtents<2>,
                 evolution::dg::Tags::Quadrature>;
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ArrayIndex, typename ActionList,
            typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& /*box*/,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const ArrayIndex& /*array_index*/, const ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    return {Parallel::AlgorithmExecution::Pause, std::nullopt};
  }
};

struct InitializeRegistry {
  using simple_tags = tmpl::list<Tags::DgElementProcs, Tags::PatchProcs>;
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ArrayIndex, typename ActionList,
            typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& /*box*/,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const ArrayIndex& /*array_index*/, const ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    return {Parallel::AlgorithmExecution::Pause, std::nullopt};
  }
};

// Simple action on the `Registry`
template <typename ProcsTag>
struct Record {
  template <typename ParallelComponent, typename DbTagsList,
            typename Metavariables, typename ArrayIndex, typename Index>
  static void apply(db::DataBox<DbTagsList>& box,
                    const Parallel::GlobalCache<Metavariables>& /*cache*/,
                    const ArrayIndex& /*array_index*/, const Index& index,
                    const size_t proc) {
    db::mutate<ProcsTag>(
        [&index, &proc](const gsl::not_null<typename ProcsTag::type*> procs) {
          SPECTRE_PARALLEL_REQUIRE(procs->emplace(index, proc).second);
        },
        make_not_null(&box));
  }
};

// An element of the `DgElementArray` isn't in a patch
struct ReportDgElement {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& /*box*/,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      Parallel::GlobalCache<Metavariables>& cache,
      const ElementId<2>& element_id, const ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    SPECTRE_PARALLEL_REQUIRE(not Parallel::get<Tags::PatchTable>(cache)
                                     .location(element_id)
                                     .has_value());
    Parallel::simple_action<Record<Tags::DgElementProcs>>(
        Parallel::get_parallel_component<Registry<Metavariables>>(cache),
        element_id, Parallel::my_proc<size_t>(cache));
    return {Parallel::AlgorithmExecution::Pause, std::nullopt};
  }
};

// A patch is on the processor that the patch table gives it. The input files
// ignore no processors (`AvoidGlobalProc0: false` and no exclusive
// singletons), so `Main` passes no `procs_to_ignore` to `allocate_array`.
struct ReportPatch {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& /*box*/,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      Parallel::GlobalCache<Metavariables>& cache, const int patch,
      const ActionList /*meta*/, const ParallelComponent* const /*meta*/) {
    const auto& patch_table = Parallel::get<Tags::PatchTable>(cache);
    SPECTRE_PARALLEL_REQUIRE(static_cast<size_t>(patch) <
                             patch_table.number_of_patches());
    SPECTRE_PARALLEL_REQUIRE(
        patch_table.procs(cache, {}).at(static_cast<size_t>(patch)) ==
        Parallel::my_proc<size_t>(cache));
    Parallel::simple_action<Record<Tags::PatchProcs>>(
        Parallel::get_parallel_component<Registry<Metavariables>>(cache), patch,
        Parallel::my_proc<size_t>(cache));
    return {Parallel::AlgorithmExecution::Pause, std::nullopt};
  }
};

// All elements outside patches and all patches reported, with dedicated
// processors no element shares a processor with a patch, and the elements are
// spread evenly over the processors they may use. (All elements have the same
// cost, so the elements in patches would skew this if they counted towards the
// distribution.)
struct CheckReports {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ArrayIndex, typename ActionList,
            typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& cache,
      const ArrayIndex& /*array_index*/, const ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    const auto& patch_table = Parallel::get<Tags::PatchTable>(cache);
    const auto& dg_element_procs = db::get<Tags::DgElementProcs>(box);
    const auto& patch_procs = db::get<Tags::PatchProcs>(box);
    SPECTRE_PARALLEL_REQUIRE(dg_element_procs.size() ==
                             patch_table.number_of_elements_outside_patches());
    SPECTRE_PARALLEL_REQUIRE(patch_procs.size() ==
                             patch_table.number_of_patches());
    std::unordered_set<size_t> procs_with_patches{};
    for (const auto& [patch, proc] : patch_procs) {
      procs_with_patches.insert(proc);
    }
    if (patch_table.dedicated_procs()) {
      for (const auto& [element_id, proc] : dg_element_procs) {
        SPECTRE_PARALLEL_REQUIRE(not procs_with_patches.contains(proc));
      }
    }
    const auto number_of_procs = Parallel::number_of_procs<size_t>(cache);
    std::vector<size_t> elements_per_proc(number_of_procs, 0);
    for (const auto& [element_id, proc] : dg_element_procs) {
      ++elements_per_proc.at(proc);
    }
    std::optional<size_t> fewest_elements{};
    std::optional<size_t> most_elements{};
    for (size_t proc = 0; proc < number_of_procs; ++proc) {
      if (patch_table.dedicated_procs() and procs_with_patches.contains(proc)) {
        continue;
      }
      fewest_elements =
          std::min(fewest_elements.value_or(elements_per_proc[proc]),
                   elements_per_proc[proc]);
      most_elements = std::max(most_elements.value_or(elements_per_proc[proc]),
                               elements_per_proc[proc]);
    }
    SPECTRE_PARALLEL_REQUIRE(most_elements.has_value());
    SPECTRE_PARALLEL_REQUIRE(*most_elements <= *fewest_elements + 1);
    Parallel::printf(
        "%zu elements in the DgElementArray on %zu processors, %zu patches\n",
        dg_element_procs.size(), number_of_procs, patch_procs.size());
    return {Parallel::AlgorithmExecution::Pause, std::nullopt};
  }
};
}  // namespace Actions

template <class Metavariables>
struct Registry {
  using chare_type = Parallel::Algorithms::Singleton;
  static constexpr bool checkpoint_data = true;
  using metavariables = Metavariables;
  using phase_dependent_action_list = tmpl::list<
      Parallel::PhaseActions<Parallel::Phase::Initialization,
                             tmpl::list<Actions::InitializeRegistry>>,
      Parallel::PhaseActions<Parallel::Phase::Testing,
                             tmpl::list<Actions::CheckReports>>>;
  using simple_tags_from_options = Parallel::get_simple_tags_from_options<
      Parallel::get_initialization_actions_list<phase_dependent_action_list>>;

  static void execute_next_phase(
      const Parallel::Phase next_phase,
      Parallel::CProxy_GlobalCache<Metavariables>& global_cache) {
    auto& local_cache = *Parallel::local_branch(global_cache);
    Parallel::get_parallel_component<Registry>(local_cache)
        .start_phase(next_phase);
  }
};
}  // namespace PatchElementArrayTest

struct Metavariables {
  static constexpr size_t volume_dim = 2;
  using system = PatchElementArrayTest::System;
  static constexpr bool use_patches = true;
  using patch_table_tag = PatchElementArrayTest::Tags::PatchTable;

  using component_list = tmpl::list<
      DgElementArray<
          Metavariables,
          tmpl::list<
              Parallel::PhaseActions<Parallel::Phase::Initialization,
                                     tmpl::list<PatchElementArrayTest::Actions::
                                                    InitializeDgElement>>,
              Parallel::PhaseActions<Parallel::Phase::Evolve,
                                     tmpl::list<PatchElementArrayTest::Actions::
                                                    ReportDgElement>>>>,
      evolution::patches::PatchElementArray<
          Metavariables,
          tmpl::list<Parallel::PhaseActions<
              Parallel::Phase::Evolve,
              tmpl::list<PatchElementArrayTest::Actions::ReportPatch>>>>,
      PatchElementArrayTest::Registry<Metavariables>>;

  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes = tmpl::map<
        tmpl::pair<DomainCreator<2>, tmpl::list<domain::creators::Rectangle>>>;
  };

  static constexpr Options::String help{"Test the patch parallel component"};

  static constexpr std::array<Parallel::Phase, 4> default_phase_order{
      {Parallel::Phase::Initialization, Parallel::Phase::Evolve,
       Parallel::Phase::Testing, Parallel::Phase::Exit}};

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& /*p*/) {}
};

extern "C" void CkRegisterMainModule() {
  Parallel::charmxx::register_main_module<Metavariables>();
  Parallel::charmxx::register_init_node_and_proc(
      {&domain::creators::register_derived_with_charm}, {});
}
