// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Domain/Structure/ElementId.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Parallel/Info.hpp"

/// \cond
template <size_t VolumeDim>
class Block;
template <size_t VolumeDim>
class Element;
namespace PUP {
class er;
}  // namespace PUP
/// \endcond

/// Evolving elements in patches: one member of a parallel component evolves
/// many elements of the same kind together, e.g. with batched kernels on a
/// device.
namespace evolution::patches {
/// How the elements of a patch are evolved: with FD (on their subcell grid)
/// or with DG
enum class Method : uint8_t {
  Uninitialized = 0,
  FiniteDifference = 1,
  DiscontinuousGalerkin = 2
};

std::ostream& operator<<(std::ostream& os, Method method);

/*!
 * \brief Which elements belong to which patch.
 *
 * \details A function (`PatchKind`) gives the `Kind` of each element that goes
 * into a patch; the other elements aren't in patches. All elements of a patch
 * have the same kind, i.e. method and DG mesh, so that the patch can evolve
 * them together. The elements of a patch may be in several blocks.
 *
 * The elements of each kind are ordered by block and along the Z-curve of
 * each block (see `domain::z_curve_index()`). By default they form one patch.
 * With `max_elements_per_patch`, this order is cut into the fewest
 * consecutive pieces of at most that many elements, whose sizes differ by at
 * most one. So each patch is spatially compact and has few faces with other
 * patches.
 *
 * Patches are numbered by kind (in order of the first element of each kind,
 * ordered by block and `initial_element_ids()`) and then in the Z-curve
 * order. The elements of a patch (its slots) are sorted by `ElementId`.
 *
 * As long as the `PatchKind` depends only on the element, every process
 * computes the same table.
 *
 * The table also decides where the patches run (`procs()`), and whether the
 * elements outside patches avoid those processors (`dedicated_procs()`).
 */
template <size_t Dim>
class PatchTable {
 public:
  /// The patch of an element and its index (slot) within the patch.
  struct Location {
    size_t patch;
    size_t slot;

    // NOLINTNEXTLINE(google-runtime-references)
    void pup(PUP::er& p);

    bool operator==(const Location& rhs) const = default;
  };

  /// How the elements of a patch are evolved and their DG mesh
  struct Kind {
    Method method;
    Mesh<Dim> dg_mesh;

    // NOLINTNEXTLINE(google-runtime-references)
    void pup(PUP::er& p);

    bool operator==(const Kind& rhs) const = default;
  };

  /// The kind of the patch of an element if it goes into a patch, or
  /// `std::nullopt` if it doesn't
  using PatchKind =
      std::function<std::optional<Kind>(const Element<Dim>& element)>;

  PatchTable() = default;

  /// The patches of the initial elements of the `blocks` for which the
  /// `patch_kind` gives a kind, with at most `max_elements_per_patch`
  /// elements each if given
  PatchTable(
      const std::vector<Block<Dim>>& blocks,
      const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
      const PatchKind& patch_kind,
      const std::optional<size_t>& max_elements_per_patch = std::nullopt,
      bool dedicated_procs = false);

  /// The number of patches
  size_t number_of_patches() const { return element_ids_.size(); }

  /// The elements of the `patch`, in slot order
  const std::vector<ElementId<Dim>>& element_ids(size_t patch) const;

  /// The DG mesh shared by all elements of the `patch`
  const Mesh<Dim>& dg_mesh(size_t patch) const;

  /// How the elements of the `patch` are evolved
  Method method(size_t patch) const;

  /// The patch and slot of the element, or `std::nullopt` if it isn't in a
  /// patch
  std::optional<Location> location(const ElementId<Dim>& element_id) const;

  /// The number of elements in all patches
  size_t number_of_elements() const { return locations_.size(); }

  /// The number of initial elements that aren't in a patch
  size_t number_of_elements_outside_patches() const {
    return number_of_elements_outside_patches_;
  }

  /// Whether the elements outside patches (in the `DgElementArray`) avoid the
  /// processors of the patches, so that the patches don't wait for them
  bool dedicated_procs() const { return dedicated_procs_; }

  /// The processor (PE) of each patch, avoiding the `procs_to_ignore` (see
  /// `patch_procs()`). The `distributed_object` (e.g. the local
  /// `Parallel::GlobalCache`) gives the processors of the nodes.
  template <typename DistribObject>
  std::vector<size_t> procs(
      const DistribObject& distributed_object,
      const std::unordered_set<size_t>& procs_to_ignore) const;

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);

  bool operator==(const PatchTable& rhs) const = default;

 private:
  std::vector<std::vector<ElementId<Dim>>> element_ids_{};
  std::vector<Kind> kinds_{};
  std::unordered_map<ElementId<Dim>, Location> locations_{};
  size_t number_of_elements_outside_patches_ = 0;
  bool dedicated_procs_ = false;
};

/*!
 * \brief The processor (PE) of each of the `number_of_patches` patches.
 *
 * \details `procs_on_nodes[n]` are the processors of node (process) `n` that
 * may hold patches. The patches are distributed round-robin over the nodes
 * that have such processors, and the patches of a node round-robin over its
 * processors, so patches on the same node run on different processors as long
 * as there are enough. This balances the number of patches per node (e.g. per
 * GPU), not per processor or by cost, and doesn't keep neighboring patches on
 * the same node.
 */
std::vector<size_t> patch_procs(
    size_t number_of_patches,
    const std::vector<std::vector<size_t>>& procs_on_nodes);

template <size_t Dim>
template <typename DistribObject>
std::vector<size_t> PatchTable<Dim>::procs(
    const DistribObject& distributed_object,
    const std::unordered_set<size_t>& procs_to_ignore) const {
  const auto number_of_nodes =
      Parallel::number_of_nodes<size_t>(distributed_object);
  std::vector<std::vector<size_t>> procs_on_nodes(number_of_nodes);
  for (size_t node = 0; node < number_of_nodes; ++node) {
    const auto first_proc =
        Parallel::first_proc_on_node<size_t>(node, distributed_object);
    const auto number_of_procs =
        Parallel::procs_on_node<size_t>(node, distributed_object);
    for (size_t proc = first_proc; proc < first_proc + number_of_procs;
         ++proc) {
      if (not procs_to_ignore.contains(proc)) {
        procs_on_nodes[node].push_back(proc);
      }
    }
  }
  return patch_procs(number_of_patches(), procs_on_nodes);
}
}  // namespace evolution::patches
