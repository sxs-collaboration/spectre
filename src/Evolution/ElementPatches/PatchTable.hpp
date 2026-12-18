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
#include <vector>

#include "Domain/Structure/ElementId.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"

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
namespace evolution::element_patches {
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
 * \details Every element of the domain is in a patch: executables with patches
 * evolve all their elements in patches, and none in a `DgElementArray`. A
 * function (`PatchKind`) gives the `Kind` of each element (and ERRORs for
 * elements that patches can't evolve). All elements of a patch have the same
 * kind, i.e. method and DG mesh, so that the patch can evolve them together.
 * The elements of a patch may be in several blocks.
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

  /// The kind of the patch of an element
  using PatchKind = std::function<Kind(const Element<Dim>& element)>;

  PatchTable() = default;

  /// The patches of the initial elements of the `blocks`, of the kinds that
  /// the `patch_kind` gives, with at most `max_elements_per_patch` elements
  /// each if given
  PatchTable(
      const std::vector<Block<Dim>>& blocks,
      const std::vector<std::array<size_t, Dim>>& initial_refinement_levels,
      const PatchKind& patch_kind,
      const std::optional<size_t>& max_elements_per_patch = std::nullopt);

  /// The number of patches
  size_t number_of_patches() const { return element_ids_per_patch_.size(); }

  /// The elements of the `patch`, in slot order
  const std::vector<ElementId<Dim>>& element_ids(size_t patch) const;

  /// The DG mesh shared by all elements of the `patch`
  const Mesh<Dim>& dg_mesh(size_t patch) const;

  /// How the elements of the `patch` are evolved
  Method method(size_t patch) const;

  /// The patch and slot of the element (an ERROR if it isn't an element of
  /// the table)
  const Location& location(const ElementId<Dim>& element_id) const;

  /// The number of elements, i.e. in all patches
  size_t number_of_elements() const { return locations_.size(); }

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);

  bool operator==(const PatchTable& rhs) const = default;

 private:
  std::vector<std::vector<ElementId<Dim>>> element_ids_per_patch_{};
  std::vector<Kind> kinds_{};
  std::unordered_map<ElementId<Dim>, Location> locations_{};
};
}  // namespace evolution::element_patches
