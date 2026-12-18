// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>

#include "DataStructures/DataBox/DataBox.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
namespace amr {
enum class Flag;
}  // namespace amr
namespace amr::Tags {
struct Policies;
}  // namespace amr::Tags
namespace domain::Tags {
template <size_t VolumeDim>
struct Element;
}  // namespace domain::Tags
template <size_t VolumeDim>
class Element;

template <size_t VolumeDim>
class ElementId;
/// \endcond

namespace amr {
/// \ingroup AmrGroup
/// \brief Updates the AMR decisions `my_current_amr_flags` of the Element
/// `element` based on the AMR decisions `neighbor_amr_flags` of a neighbor
/// Element with ElementId `neighbor_id`.
///
/// \details  This function is called by each element when it receives the AMR
/// decisions of one of its neighbors.  If any of its flags are updated, the
/// element should send its new decisions to each of its neighbors.  The
/// following changes are made to the current flags of the element:
/// - If the neighbor wants to be two or more refinement levels higher than
///   the element, the flag is updated to bring the element to within one level
///   (unless this occurs in the direction to the neighbor and
///   `enforce_two_to_one_balance_in_normal_direction` is set to false).
/// - If the element wants to join, and the neighbor is a potential sibling but
///   wants to be at a different refinement level in any dimension, the flag is
///   updated to not do h-refinement.
/// - An Element that is splitting in one dimension is not allowed to join
///   in another dimension.  If this is occurs when updating the decision,
///   the decision to join is changed to do nothing.
///
/// \returns true if any flag is changed
///
/// \note Modifies `my_current_amr_flags` which are the AMR decisions of
/// `element`.
template <size_t VolumeDim>
bool update_amr_decision_geometric_restrictions(
    gsl::not_null<std::array<Flag, VolumeDim>*> my_current_amr_flags,
    const Element<VolumeDim>& element, const ElementId<VolumeDim>& neighbor_id,
    const std::array<Flag, VolumeDim>& neighbor_amr_flags,
    bool enforce_two_to_one_balance_in_normal_direction);

/// \ingroup AmrGroup
/// \brief Concept for an AMR projector that can alter the AMR decision.
///
/// Projectors that wish to alter AMR decisions must define a type
/// list of tags `update_amr_decision_argument_tags` and a static
/// member function `update_amr_decision` taking the flags, the
/// requested tags, and the `ElementId` and flags for a neighbor.  The
/// function must return a bool indicating whether it made any
/// changes.
///
/// Example:
///
/// \snippet Amr/Test_UpdateAmrDecision.cpp DecisionUpdater
template <typename T>
concept DecisionUpdater =
    requires { typename T::update_amr_decision_argument_tags; };

/// \ingroup AmrGroup
/// \brief Updates the element's AMR flags in response to a neighbor's decision
///
/// Repeatedly calls `update_amr_decision_geometric_restrictions` and
/// the `update_amr_decision` function for each `DecisionUpdater` in
/// the `AmrMetavars::projectors` list until a fixed point is reached.
template <typename AmrMetavars, size_t VolumeDim, typename DbTags>
bool update_amr_decision(
    const gsl::not_null<std::array<Flag, VolumeDim>*> my_current_amr_flags,
    const db::DataBox<DbTags>& box, const ElementId<VolumeDim>& neighbor_id,
    const std::array<Flag, VolumeDim>& neighbor_amr_flags) {
  bool changed = false;
  bool changed_this_iter = false;
  do {
#ifdef SPECTRE_DEBUG
    const auto orig_amr_flags = *my_current_amr_flags;
#endif
    changed_this_iter = false;
    if (update_amr_decision_geometric_restrictions(
            my_current_amr_flags,
            db::get<domain::Tags::Element<VolumeDim>>(box), neighbor_id,
            neighbor_amr_flags,
            db::get<amr::Tags::Policies>(box)
                .enforce_two_to_one_balance_in_normal_direction())) {
      changed = true;
      changed_this_iter = true;
    }
    tmpl::for_each<
        typename AmrMetavars::projectors>([&]<typename Projector>(
                                              tmpl::type_<Projector> /*meta*/) {
      if constexpr (amr::DecisionUpdater<Projector>) {
        if (db::apply<typename Projector::update_amr_decision_argument_tags>(
                [&](const auto&... args) {
                  return Projector::update_amr_decision(my_current_amr_flags,
                                                        args..., neighbor_id,
                                                        neighbor_amr_flags);
                },
                box)) {
          changed = true;
          changed_this_iter = true;
        }
      }
    });
#ifdef SPECTRE_DEBUG
    using ::operator<<;
    ASSERT(changed_this_iter == (orig_amr_flags != *my_current_amr_flags),
           "AMR flags changed "
               << orig_amr_flags << " -> " << *my_current_amr_flags
               << " but updaters claimed change: " << changed_this_iter);
#endif
  } while (changed_this_iter);
  return changed;
}
}  // namespace amr
