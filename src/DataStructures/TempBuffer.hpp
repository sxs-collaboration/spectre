// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <type_traits>

#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Variables.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"
#include "Utilities/TMPL.hpp"
#include "Utilities/TypeTraits/IsDeviceCapable.hpp"

/*!
 * \ingroup DataStructuresGroup
 * \brief A TempBuffer holds a set of `Tensor<DataType>`s, where
 * DataType is either a `DataVector` (or similar type) or a
 * fundamental type, in a way that minimizes allocations.
 *
 * The user gets references to Tensors inside of the TempBuffer using,
 * e.g., `auto& variable = get<Tag>(temp_buffer)`, where `Tag` is one
 * of the Tags in the `TagList`.
 *
 * If DataType is a DataVector or similar, than TempBuffer is a
 * Variables.  If DataType is a fundamental type, then TempBuffer is a
 * TaggedTuple.
 *
 */
template <typename TagList,
          bool is_fundamental = std::is_fundamental_v<
              typename tmpl::front<TagList>::type::value_type>>
struct TempBuffer;

template <typename TagList>
struct TempBuffer<TagList, true> : tuples::tagged_tuple_from_typelist<TagList> {
  KOKKOS_FUNCTION explicit TempBuffer(const size_t /*size*/)
      : tuples::tagged_tuple_from_typelist<TagList>::TaggedTuple() {}

  KOKKOS_FUNCTION static size_t number_of_grid_points() { return 1; }
};

template <typename TagList>
struct TempBuffer<TagList, false> : Variables<TagList> {
  using Variables<TagList>::Variables;
};

/// \cond
// The `TempBuffer` for fundamental types is a `TaggedTuple` which is
// device-capable, while a `Variables` would not be valid
template <template <typename...> class List, typename... Tags>
struct tt::is_device_capable<TempBuffer<List<Tags...>, true>>
    : std::bool_constant<tt::are_device_capable_v<typename Tags::type...>> {};
/// \endcond
