// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <utility>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/DataVector.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/DirectionalIdMap.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/Side.hpp"
#include "Evolution/DiscontinuousGalerkin/CleanMortarHistory.hpp"
#include "Evolution/DiscontinuousGalerkin/MortarData.hpp"
#include "Evolution/DiscontinuousGalerkin/MortarInfo.hpp"
#include "Evolution/DiscontinuousGalerkin/MortarTags.hpp"
#include "Time/BoundaryHistory.hpp"
#include "Time/LtsMode.hpp"
#include "Time/Slab.hpp"
#include "Time/Tags/TimeStepper.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeSteppers/AdamsBashforth.hpp"
#include "Time/TimeSteppers/LtsTimeStepper.hpp"
#include "Time/TimeSteppers/Rk3HesthavenSsp.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Utilities/Gsl.hpp"

namespace {
using BoundaryHistoryType =
    TimeSteppers::BoundaryHistory<evolution::dg::MortarData<2>,
                                  evolution::dg::MortarData<2>, DataVector>;

template <typename TimeStepperType, typename F>
void test(const LtsMode lts_mode, const size_t local_entries,
          const size_t remote_entries,
          std::unique_ptr<TimeStepperType> time_stepper,
          const F& check_lts_history) {
  const Slab slab(1., 3.);

  BoundaryHistoryType boundary_history{};
  for (size_t i = 0; i < local_entries; ++i) {
    boundary_history.local().insert(
        TimeStepId(true, 0, slab.start() + slab.duration() * i / local_entries),
        2, {});
  }
  for (size_t i = 0; i < remote_entries; ++i) {
    boundary_history.remote().insert(
        TimeStepId(true, 0,
                   slab.start() + slab.duration() * i / remote_entries),
        2, {});
  }
  evolution::dg::Tags::MortarDataHistory<2>::type mortar_histories{};
  evolution::dg::Tags::MortarInfo<2>::type mortar_infos{};
  const std::array lts_mortars{
      DirectionalId<2>{{Direction<2>::Axis::Xi, Side::Lower}, ElementId<2>{}},
      DirectionalId<2>{{Direction<2>::Axis::Xi, Side::Upper}, ElementId<2>{}}};
  const std::array gts_mortars{
      DirectionalId<2>{{Direction<2>::Axis::Eta, Side::Lower}, ElementId<2>{}}};
  for (const auto& mortar : lts_mortars) {
    mortar_infos[mortar].time_stepping_policy() = lts_mode;
    mortar_histories.emplace(mortar, boundary_history);
  }
  for (const auto& mortar : gts_mortars) {
    mortar_infos[mortar].time_stepping_policy() = LtsMode::Off;
    mortar_histories[mortar];
  }

  auto box =
      db::create<db::AddSimpleTags<Tags::ConcreteTimeStepper<TimeStepperType>,
                                   evolution::dg::Tags::MortarDataHistory<2>,
                                   evolution::dg::Tags::MortarInfo<2>>,
                 time_stepper_ref_tags<TimeStepperType>>(
          std::move(time_stepper), std::move(mortar_histories),
          std::move(mortar_infos));

  db::mutate_apply<evolution::dg::CleanMortarHistory<2>>(make_not_null(&box));

  for (const auto& mortar : lts_mortars) {
    check_lts_history(
        db::get<evolution::dg::Tags::MortarDataHistory<2>>(box).at(mortar));
  }
  for (const auto& mortar : gts_mortars) {
    CHECK(db::get<evolution::dg::Tags::MortarDataHistory<2>>(box)
              .at(mortar)
              .local()
              .empty());
    CHECK(db::get<evolution::dg::Tags::MortarDataHistory<2>>(box)
              .at(mortar)
              .remote()
              .empty());
  }
}

SPECTRE_TEST_CASE("Unit.Evolution.DG.CleanMortarHistory", "[Unit][Evolution]") {
  test<LtsTimeStepper>(LtsMode::Conservative, 2, 3,
                       std::make_unique<TimeSteppers::AdamsBashforth>(2),
                       [](const BoundaryHistoryType& history) {
                         CHECK(history.local().size() == 1);
                         CHECK(history.remote().size() == 2);
                       });
  test<TimeStepper>(LtsMode::Extrapolated, 0, 4,
                    std::make_unique<TimeSteppers::Rk3HesthavenSsp>(),
                    [](const BoundaryHistoryType& history) {
                      CHECK(history.local().empty());
                      CHECK(history.remote().size() == 2);
                    });
}
}  // namespace
