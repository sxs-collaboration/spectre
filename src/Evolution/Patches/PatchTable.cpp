// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Patches/PatchTable.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <optional>
#include <ostream>
#include <pup.h>
#include <pup_stl.h>
#include <utility>
#include <vector>

#include "Domain/Block.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/InitialElementIds.hpp"
#include "Domain/Structure/ZCurve.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"

namespace evolution::patches {
std::ostream& operator<<(std::ostream& os, const Method method) {
  switch (method) {
    case Method::Uninitialized:
      return os << "Uninitialized";
    case Method::FiniteDifference:
      return os << "FiniteDifference";
    case Method::DiscontinuousGalerkin:
      return os << "DiscontinuousGalerkin";
    default:
      ERROR("Unknown patch method " << static_cast<int>(method));
  }
}

template <size_t Dim>
void PatchTable<Dim>::Location::pup(PUP::er& p) {
  p | patch;
  p | slot;
}

template <size_t Dim>
void PatchTable<Dim>::Kind::pup(PUP::er& p) {
  p | method;
  p | dg_mesh;
}

template <size_t Dim>
PatchTable<Dim>::PatchTable(
    const std::vector<Block<Dim>>& blocks,
    const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
    const PatchKind& patch_kind,
    const std::optional<size_t>& max_elements_per_patch,
    const bool dedicated_procs)
    : dedicated_procs_(dedicated_procs) {
  if (max_elements_per_patch.has_value() and *max_elements_per_patch == 0) {
    ERROR("The maximum number of elements per patch must be positive.");
  }
  // The distinct kinds, in order of their first element, and the elements of
  // each kind
  std::vector<Kind> kinds{};
  std::vector<std::vector<ElementId<Dim>>> elements_of_kind{};
  for (const auto& block : blocks) {
    for (const auto& element_id : initial_element_ids(
             block.id(), initial_refinement_levels[block.id()])) {
      const std::optional<Kind> element_kind =
          patch_kind(domain::create_initial_element(element_id, blocks,
                                                    initial_refinement_levels));
      if (not element_kind.has_value()) {
        ++number_of_elements_outside_patches_;
        continue;
      }
      ASSERT(element_kind->method != Method::Uninitialized and
                 element_kind->dg_mesh != Mesh<Dim>{},
             "The patch kind of element "
                 << element_id << " has an uninitialized method ("
                 << element_kind->method << ") or DG mesh ("
                 << element_kind->dg_mesh << ").");
      const auto kind = static_cast<size_t>(
          std::distance(kinds.begin(), alg::find(kinds, *element_kind)));
      if (kind == kinds.size()) {
        kinds.push_back(*element_kind);
        elements_of_kind.emplace_back();
      }
      elements_of_kind[kind].push_back(element_id);
    }
  }

  for (size_t kind = 0; kind < kinds.size(); ++kind) {
    // Order the elements by block and along the Z-curve of each block
    auto& element_ids = elements_of_kind[kind];
    std::ranges::sort(element_ids, {}, [](const ElementId<Dim>& element_id) {
      return std::pair{element_id.block_id(),
                       domain::z_curve_index(element_id)};
    });
    // Cut the elements into the fewest pieces of at most
    // `max_elements_per_patch` elements. Piece `p` of the `k` pieces of the
    // `n` elements holds the elements [floor(p * n / k), floor((p + 1) * n /
    // k)), so the sizes of the pieces differ by at most one.
    const size_t number_of_elements = element_ids.size();
    const size_t number_of_pieces =
        max_elements_per_patch.has_value()
            ? (number_of_elements + *max_elements_per_patch - 1) /
                  *max_elements_per_patch
            : 1;
    const auto piece_boundary = [&](const size_t piece) {
      return std::next(element_ids.begin(),
                       static_cast<std::ptrdiff_t>(piece * number_of_elements /
                                                   number_of_pieces));
    };
    for (size_t piece = 0; piece < number_of_pieces; ++piece) {
      std::vector<ElementId<Dim>> patch_element_ids(piece_boundary(piece),
                                                    piece_boundary(piece + 1));
      std::ranges::sort(patch_element_ids);
      const size_t patch = element_ids_.size();
      for (size_t slot = 0; slot < patch_element_ids.size(); ++slot) {
        locations_.emplace(patch_element_ids[slot], Location{patch, slot});
      }
      element_ids_.push_back(std::move(patch_element_ids));
      kinds_.push_back(kinds[kind]);
    }
  }
}

template <size_t Dim>
const std::vector<ElementId<Dim>>& PatchTable<Dim>::element_ids(
    const size_t patch) const {
  ASSERT(patch < number_of_patches(),
         "Patch " << patch << " is out of range; there are "
                  << number_of_patches() << " patches.");
  return element_ids_[patch];
}

template <size_t Dim>
const Mesh<Dim>& PatchTable<Dim>::dg_mesh(const size_t patch) const {
  ASSERT(patch < number_of_patches(),
         "Patch " << patch << " is out of range; there are "
                  << number_of_patches() << " patches.");
  return kinds_[patch].dg_mesh;
}

template <size_t Dim>
Method PatchTable<Dim>::method(const size_t patch) const {
  ASSERT(patch < number_of_patches(),
         "Patch " << patch << " is out of range; there are "
                  << number_of_patches() << " patches.");
  return kinds_[patch].method;
}

template <size_t Dim>
auto PatchTable<Dim>::location(const ElementId<Dim>& element_id) const
    -> std::optional<Location> {
  const auto it = locations_.find(element_id);
  if (it == locations_.end()) {
    return std::nullopt;
  }
  return it->second;
}

template <size_t Dim>
void PatchTable<Dim>::pup(PUP::er& p) {
  p | element_ids_;
  p | kinds_;
  p | locations_;
  p | number_of_elements_outside_patches_;
  p | dedicated_procs_;
}

std::vector<size_t> patch_procs(
    const size_t number_of_patches,
    const std::vector<std::vector<size_t>>& procs_on_nodes) {
  std::vector<const std::vector<size_t>*> nodes{};
  for (const auto& procs : procs_on_nodes) {
    if (not procs.empty()) {
      nodes.push_back(&procs);
    }
  }
  if (nodes.empty() and number_of_patches > 0) {
    ERROR("All processors of the "
          << procs_on_nodes.size()
          << " nodes are ignored, so none can hold the " << number_of_patches
          << " patches.");
  }
  std::vector<size_t> result(number_of_patches);
  for (size_t patch = 0; patch < number_of_patches; ++patch) {
    const auto& procs = *nodes[patch % nodes.size()];
    result[patch] = procs[(patch / nodes.size()) % procs.size()];
  }
  return result;
}

#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)

#define INSTANTIATION(r, data) template class PatchTable<DIM(data)>;

GENERATE_INSTANTIATIONS(INSTANTIATION, (1, 2, 3))

#undef INSTANTIATION
#undef DIM
}  // namespace evolution::patches
