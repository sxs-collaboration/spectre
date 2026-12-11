// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

namespace evolution::patches {
/*!
 * \brief Whether the executable evolves elements in patches
 * (`Metavariables::use_patches`).
 *
 * \details Executables with patches also provide the
 * `Metavariables::patch_table_tag`, which holds the `PatchTable`, and have a
 * `PatchElementArray` in their component list. Their `DgElementArray` holds
 * only the elements that aren't in patches.
 */
template <typename Metavariables>
constexpr bool uses_patches() {
  if constexpr (requires { Metavariables::use_patches; }) {
    return Metavariables::use_patches;
  } else {
    return false;
  }
}
}  // namespace evolution::patches
