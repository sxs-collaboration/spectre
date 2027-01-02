// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/VariablesKokkos.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosCore.hpp"
#include "Utilities/TMPL.hpp"

#ifdef SPECTRE_KOKKOS

/// @{
/*!
 * \ingroup DataStructuresGroup
 * \brief Gather grid points of a device `Variables` through an offset table,
 * `dst(i) = src(offsets(i))`, or add them back, `dst(offsets(i)) += src(i)`
 *
 * This can be used to slice volume data like in `data_on_slice` and
 * `add_slice_to_data`. Build the offset table with `SliceIterator` like this:
 *
 * \snippet Test_GatherScatterKokkos.cpp slice_offsets
 *
 * The offset table can cover the faces of all elements and directions, so a
 * single kernel can gather the contiguous data for a communication step. Fused
 * kernels may skip this separate gather/scatter kernel and use the offset table
 * directly.
 *
 * The kernels run on the execution space `exec`, e.g. a stream on one of
 * several GPUs. These functions don't allocate, so `dst` must already be sized
 * correctly. The offsets are 32-bit to save memory. For `scatter_add` they must
 * be unique to avoid race conditions.
 */
template <typename DstTagsList, typename SrcTagsList>
void gather(const Kokkos::DefaultExecutionSpace& exec,
            const gsl::not_null<Variables<DstTagsList>*> dst,
            const Variables<SrcTagsList>& src,
            const Kokkos::View<const uint32_t*>& offsets) {
  static_assert(
      std::is_same_v<
          tmpl::transform<DstTagsList,
                          tmpl::bind<db::remove_all_prefixes, tmpl::_1>>,
          tmpl::transform<SrcTagsList,
                          tmpl::bind<db::remove_all_prefixes, tmpl::_1>>>,
      "Tags do not match up to prefixes.");
  static_assert(
      std::is_same_v<
          tmpl::transform<DstTagsList, tmpl::bind<tmpl::type_from, tmpl::_1>>,
          tmpl::transform<SrcTagsList, tmpl::bind<tmpl::type_from, tmpl::_1>>>,
      "Tensor types do not match.");
  static_assert(std::is_same_v<typename Variables<DstTagsList>::memory_space,
                               Kokkos::DefaultExecutionSpace::memory_space>,
                "The Variables must be in the default (device) memory space.");
  ASSERT(dst->number_of_grid_points() == offsets.extent(0),
         "dst has " << dst->number_of_grid_points()
                    << " grid points, but there are " << offsets.extent(0)
                    << " offsets.");
  constexpr size_t number_of_components =
      Variables<SrcTagsList>::number_of_independent_components;
  const auto dst_view = dst->view();
  const auto src_view = src.view();
  // Points fastest, so consecutive threads access consecutive memory
  Kokkos::parallel_for(
      "gather",
      Kokkos::MDRangePolicy<
          Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>(
          exec, {0, 0}, {offsets.extent(0), number_of_components}),
      KOKKOS_LAMBDA(const size_t i, const size_t c) {
        ASSERT(offsets(i) < src_view.extent(0),
               "Offset " << offsets(i) << " is out of bounds for "
                         << src_view.extent(0) << " grid points.");
        dst_view(i, c) = src_view(offsets(i), c);
      });
}

template <typename DstTagsList, typename SrcTagsList>
void scatter_add(const Kokkos::DefaultExecutionSpace& exec,
                 const gsl::not_null<Variables<DstTagsList>*> dst,
                 const Variables<SrcTagsList>& src,
                 const Kokkos::View<const uint32_t*>& offsets) {
  static_assert(
      std::is_same_v<
          tmpl::transform<DstTagsList,
                          tmpl::bind<db::remove_all_prefixes, tmpl::_1>>,
          tmpl::transform<SrcTagsList,
                          tmpl::bind<db::remove_all_prefixes, tmpl::_1>>>,
      "Tags do not match up to prefixes.");
  static_assert(
      std::is_same_v<
          tmpl::transform<DstTagsList, tmpl::bind<tmpl::type_from, tmpl::_1>>,
          tmpl::transform<SrcTagsList, tmpl::bind<tmpl::type_from, tmpl::_1>>>,
      "Tensor types do not match.");
  static_assert(std::is_same_v<typename Variables<DstTagsList>::memory_space,
                               Kokkos::DefaultExecutionSpace::memory_space>,
                "The Variables must be in the default (device) memory space.");
  ASSERT(src.number_of_grid_points() == offsets.extent(0),
         "src has " << src.number_of_grid_points()
                    << " grid points, but there are " << offsets.extent(0)
                    << " offsets.");
  constexpr size_t number_of_components =
      Variables<SrcTagsList>::number_of_independent_components;
  const auto dst_view = dst->view();
  const auto src_view = src.view();
  // Points fastest, so consecutive threads access consecutive memory
  Kokkos::parallel_for(
      "scatter_add",
      Kokkos::MDRangePolicy<
          Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>(
          exec, {0, 0}, {offsets.extent(0), number_of_components}),
      KOKKOS_LAMBDA(const size_t i, const size_t c) {
        ASSERT(offsets(i) < dst_view.extent(0),
               "Offset " << offsets(i) << " is out of bounds for "
                         << dst_view.extent(0) << " grid points.");
        dst_view(offsets(i), c) += src_view(i, c);
      });
}
/// @}

#endif  // SPECTRE_KOKKOS
