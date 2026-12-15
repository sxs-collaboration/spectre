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
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Creators/OptionTags.hpp"
#include "Domain/Creators/Rectilinear.hpp"
#include "Domain/Creators/RegisterDerivedWithCharm.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/ElementPatches/PatchElementArray.hpp"
#include "Evolution/ElementPatches/PatchTable.hpp"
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

// All elements are in the `PatchElementArray`, one member per patch on the
// processor that the patch table gives it. Each patch reports to a singleton,
// which checks in the `Testing` phase that it heard from all of them.
namespace PatchElementArrayTest {
using Kind = evolution::element_patches::PatchTable<2>::Kind;

// A system without boundary conditions, so the domain has none
struct System {};

namespace OptionTags {
struct Group {
  static std::string name() { return "Patches"; }
  static constexpr Options::String help{"Which elements are in patches"};
};

struct FdColumns {
  using type = size_t;
  static constexpr Options::String help{
      "The number of columns of elements (in x, starting at the lower bound) "
      "that are in FD patches. The others are in DG patches."};
  using group = Group;
};

struct MaxElementsPerPatch {
  using type = size_t;
  static constexpr Options::String help{
      "The largest number of elements in a patch"};
  using group = Group;
};
}  // namespace OptionTags

namespace Tags {
struct PatchTable : db::SimpleTag {
  using type = evolution::element_patches::PatchTable<2>;
  using option_tags =
      tmpl::list<domain::OptionTags::DomainCreator<2>, OptionTags::FdColumns,
                 OptionTags::MaxElementsPerPatch>;
  static constexpr bool pass_metavariables = false;
  static type create_from_options(
      const std::unique_ptr<::DomainCreator<2>>& domain_creator,
      const size_t fd_columns, const size_t max_elements_per_patch) {
    const auto domain = domain_creator->create_domain();
    return {
        domain.blocks(), domain_creator->initial_refinement_levels(),
        [fd_columns](const Element<2>& element) {
          return Kind{
              element.id().segment_id(0).index() < fd_columns
                  ? evolution::element_patches::Method::FiniteDifference
                  : evolution::element_patches::Method::DiscontinuousGalerkin,
              Mesh<2>{4, Spectral::Basis::Legendre,
                      Spectral::Quadrature::GaussLobatto}};
        },
        max_elements_per_patch};
  }
};

// The processors of the patches that reported
struct PatchProcs : db::SimpleTag {
  using type = std::unordered_map<int, size_t>;
};
}  // namespace Tags

template <class Metavariables>
struct Registry;

namespace Actions {
struct InitializeRegistry {
  using simple_tags = tmpl::list<Tags::PatchProcs>;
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
struct Record {
  template <typename ParallelComponent, typename DbTagsList,
            typename Metavariables, typename ArrayIndex, typename Index>
  static void apply(db::DataBox<DbTagsList>& box,
                    const Parallel::GlobalCache<Metavariables>& /*cache*/,
                    const ArrayIndex& /*array_index*/, const Index& index,
                    const size_t proc) {
    db::mutate<Tags::PatchProcs>(
        [&index, &proc](const gsl::not_null<Tags::PatchProcs::type*> procs) {
          SPECTRE_PARALLEL_REQUIRE(procs->emplace(index, proc).second);
        },
        make_not_null(&box));
  }
};

// A patch is on the processor that the patch table gives it. The input file
// ignores no processors (`AvoidGlobalProc0: false` and no exclusive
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
    Parallel::simple_action<Record>(
        Parallel::get_parallel_component<Registry<Metavariables>>(cache), patch,
        Parallel::my_proc<size_t>(cache));
    return {Parallel::AlgorithmExecution::Pause, std::nullopt};
  }
};

// All patches reported, and they are spread evenly over the processors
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
    const auto& patch_procs = db::get<Tags::PatchProcs>(box);
    SPECTRE_PARALLEL_REQUIRE(patch_procs.size() ==
                             patch_table.number_of_patches());
    const auto number_of_procs = Parallel::number_of_procs<size_t>(cache);
    std::vector<size_t> patches_per_proc(number_of_procs, 0);
    for (const auto& [patch, proc] : patch_procs) {
      ++patches_per_proc.at(proc);
    }
    const auto [fewest_patches, most_patches] =
        std::ranges::minmax(patches_per_proc);
    SPECTRE_PARALLEL_REQUIRE(most_patches <= fewest_patches + 1);
    Parallel::printf("%zu patches of %zu elements on %zu processors\n",
                     patch_procs.size(), patch_table.number_of_elements(),
                     number_of_procs);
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
  using system = PatchElementArrayTest::System;
  using patch_table_tag = PatchElementArrayTest::Tags::PatchTable;

  using component_list = tmpl::list<
      evolution::element_patches::PatchElementArray<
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
