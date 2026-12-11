// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Domain/CoordinateMaps/CoordinateMap.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <pup.h>
#include <string>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/EagerMath/DeterminantAndInverse.hpp"
#include "DataStructures/Tensor/Identity.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/CoordinateMaps/CoordinateMapHelpers.hpp"
#include "Domain/CoordinateMaps/TimeDependentHelpers.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/MakeArray.hpp"
#include "Utilities/MakeWithValue.hpp"
#include "Utilities/PrettyType.hpp"
#include "Utilities/Serialization/CharmPupable.hpp"
#include "Utilities/TMPL.hpp"
#include "Utilities/Tuple.hpp"
#include "Utilities/TypeTraits/IsA.hpp"

/// \cond
namespace domain {
namespace CoordinateMap_detail {
template <size_t Dim, typename T>
using combined_coords_frame_velocity_jacs_t =
    decltype(std::declval<T>().coords_frame_velocity_jacobian(
        std::declval<gsl::not_null<std::array<DataVector, Dim>*>>(),
        std::declval<gsl::not_null<std::array<DataVector, Dim>*>>(),
        std::declval<
            gsl::not_null<tnsr::Ij<DataVector, Dim, Frame::NoFrame>*>>(),
        std::declval<const double>(),
        std::declval<const FunctionsOfTimeMap&>()));

template <size_t Dim, typename T, typename = std::void_t<>>
struct has_combined_coords_frame_velocity_jacs : std::false_type {};

template <size_t Dim, typename T>
struct has_combined_coords_frame_velocity_jacs<
    Dim, T, std::void_t<combined_coords_frame_velocity_jacs_t<Dim, T>>>
    : std::true_type {};

template <size_t Dim, typename T>
inline constexpr bool has_combined_coords_frame_velocity_jacs_v =
    has_combined_coords_frame_velocity_jacs<Dim, T>::value;
}  // namespace CoordinateMap_detail

template <typename SourceFrame, typename TargetFrame, typename... Maps>
CoordinateMap<SourceFrame, TargetFrame, Maps...>::CoordinateMap(Maps... maps)
    : maps_(std::move(maps)...),
      function_of_time_names_(CoordinateMap_detail::initialize_names(
          maps_, std::make_index_sequence<sizeof...(Maps)>{})) {}

namespace CoordinateMap_detail {
template <typename... Maps, size_t... Is>
bool is_identity_impl(const std::tuple<Maps...>& maps,
                      std::index_sequence<Is...> /*meta*/) {
  bool is_identity = true;
  const auto check_map_is_identity = [&is_identity, &maps](auto index) {
    if (is_identity) {
      is_identity = std::get<decltype(index)::value>(maps).is_identity();
    }
    return '0';
  };
  EXPAND_PACK_LEFT_TO_RIGHT(
      check_map_is_identity(std::integral_constant<size_t, Is>{}));
  return is_identity;
}
}  // namespace CoordinateMap_detail

template <typename SourceFrame, typename TargetFrame, typename... Maps>
bool CoordinateMap<SourceFrame, TargetFrame, Maps...>::is_identity() const {
  return CoordinateMap_detail::is_identity_impl(
      maps_, std::make_index_sequence<sizeof...(Maps)>{});
}

template <typename SourceFrame, typename TargetFrame, typename... Maps>
bool CoordinateMap<SourceFrame, TargetFrame,
                   Maps...>::inv_jacobian_is_time_dependent() const {
  return tmpl2::flat_any_v<
      domain::is_jacobian_time_dependent_t<Maps, double>::value...>;
}

template <typename SourceFrame, typename TargetFrame, typename... Maps>
bool CoordinateMap<SourceFrame, TargetFrame,
                   Maps...>::jacobian_is_time_dependent() const {
  return inv_jacobian_is_time_dependent();
}

template <typename SourceFrame, typename TargetFrame, typename... Maps>
void CoordinateMap<SourceFrame, TargetFrame, Maps...>::check_functions_of_time(
    [[maybe_unused]] const FunctionsOfTimeMap& functions_of_time) const {
// Even though an assert is already in debug mode, we also want to avoid the
// loop
#ifdef SPECTRE_DEBUG
  for (const std::string& name : function_of_time_names_) {
    ASSERT(functions_of_time.count(name) == 1,
           "The function of time '" << name
                                    << "' is not one of the known functions of "
                                       "time. The known functions of time are: "
                                    << keys_of(functions_of_time));
  }
#endif
}

template <typename SourceFrame, typename TargetFrame, typename... Maps>
template <typename T, size_t... Is>
tnsr::I<T, CoordinateMap<SourceFrame, TargetFrame, Maps...>::dim, TargetFrame>
CoordinateMap<SourceFrame, TargetFrame, Maps...>::call_impl(
    tnsr::I<T, dim, SourceFrame>&& source_point, const double time,
    const FunctionsOfTimeMap& functions_of_time,
    std::index_sequence<Is...> /*meta*/) const {
  check_functions_of_time(functions_of_time);
  std::array<T, dim> mapped_point = make_array<T, dim>(std::move(source_point));

  EXPAND_PACK_LEFT_TO_RIGHT([](const auto& the_map, std::array<T, dim>& point,
                               const double t,
                               const FunctionsOfTimeMap& funcs_of_time) {
    if constexpr (domain::is_map_time_dependent_t<decltype(the_map)>{}) {
      point = the_map(point, t, funcs_of_time);
    } else {
      (void)t;
      (void)funcs_of_time;
      if (LIKELY(not the_map.is_identity())) {
        point = the_map(point);
      }
    }
  }(std::get<Is>(maps_), mapped_point, time, functions_of_time));

  return tnsr::I<T, dim, TargetFrame>(std::move(mapped_point));
}

template <typename SourceFrame, typename TargetFrame, typename... Maps>
template <typename T, size_t... Is>
std::optional<tnsr::I<T, CoordinateMap<SourceFrame, TargetFrame, Maps...>::dim,
                      SourceFrame>>
CoordinateMap<SourceFrame, TargetFrame, Maps...>::inverse_impl(
    tnsr::I<T, dim, TargetFrame>&& target_point, const double time,
    const FunctionsOfTimeMap& functions_of_time,
    std::index_sequence<Is...> /*meta*/) const {
  check_functions_of_time(functions_of_time);
  std::optional<std::array<T, dim>> mapped_point(
      make_array<T, dim>(std::move(target_point)));

  EXPAND_PACK_LEFT_TO_RIGHT(
      [](const auto& the_map, std::optional<std::array<T, dim>>& point,
         const double t, const FunctionsOfTimeMap& funcs_of_time) {
        if constexpr (domain::is_map_time_dependent_t<decltype(the_map)>{}) {
          if (point.has_value()) {
            point = the_map.inverse(point.value(), t, funcs_of_time);
          }
        } else {
          (void)t;
          (void)funcs_of_time;
          if (point.has_value()) {
            if (LIKELY(not the_map.is_identity())) {
              point = the_map.inverse(point.value());
            }
          }
        }
        // this is the inverse function, so the iterator sequence below is
        // reversed
      }(std::get<sizeof...(Maps) - 1 - Is>(maps_), mapped_point, time,
        functions_of_time));

  return mapped_point
             ? tnsr::I<T, dim, SourceFrame>(std::move(mapped_point.value()))
             : std::optional<tnsr::I<T, dim, SourceFrame>>{};
}

namespace detail {
template <typename T, typename Map, size_t Dim>
void get_jacobian(
    const gsl::not_null<tnsr::Ij<T, Dim, Frame::NoFrame>*> no_frame_jac,
    const Map& the_map, const std::array<T, Dim>& point, const double /*t*/,
    const FunctionsOfTimeMap&
    /*funcs_of_time*/,
    std::false_type /*jacobian_is_time_dependent*/) {
  if (LIKELY(not the_map.is_identity())) {
    *no_frame_jac = the_map.jacobian(point);
  } else {
    *no_frame_jac = identity<Dim>(point[0]);
  }
}

template <typename T, typename Map, size_t Dim>
void get_jacobian(
    const gsl::not_null<tnsr::Ij<T, Dim, Frame::NoFrame>*> no_frame_jac,
    const Map& the_map, const std::array<T, Dim>& point, const double t,
    const FunctionsOfTimeMap& funcs_of_time,
    std::true_type /*jacobian_is_time_dependent*/) {
  *no_frame_jac = the_map.jacobian(point, t, funcs_of_time);
}

template <typename T, typename Map, size_t Dim>
void get_inv_jacobian(
    const gsl::not_null<tnsr::Ij<T, Dim, Frame::NoFrame>*> no_frame_inv_jac,
    const Map& the_map, const std::array<T, Dim>& point, const double /*t*/,
    const FunctionsOfTimeMap&
    /*funcs_of_time*/,
    std::false_type /*jacobian_is_time_dependent*/) {
  if (LIKELY(not the_map.is_identity())) {
    *no_frame_inv_jac = the_map.inv_jacobian(point);
  } else {
    *no_frame_inv_jac = identity<Dim>(point[0]);
  }
}

template <typename T, typename Map, size_t Dim>
void get_inv_jacobian(
    const gsl::not_null<tnsr::Ij<T, Dim, Frame::NoFrame>*> no_frame_inv_jac,
    const Map& the_map, const std::array<T, Dim>& point, const double t,
    const FunctionsOfTimeMap& funcs_of_time,
    std::true_type /*jacobian_is_time_dependent*/) {
  *no_frame_inv_jac = the_map.inv_jacobian(point, t, funcs_of_time);
}

template <typename T, size_t Dim, typename SourceFrame, typename TargetFrame>
void multiply_jacobian(
    const gsl::not_null<Jacobian<T, Dim, SourceFrame, TargetFrame>*> jac,
    const tnsr::Ij<T, Dim, Frame::NoFrame>& noframe_jac) {
  std::array<T, Dim> temp{};
  for (size_t source = 0; source < Dim; ++source) {
    for (size_t target = 0; target < Dim; ++target) {
      gsl::at(temp, target) = noframe_jac.get(target, 0) * jac->get(0, source);
      for (size_t dummy = 1; dummy < Dim; ++dummy) {
        gsl::at(temp, target) +=
            noframe_jac.get(target, dummy) * jac->get(dummy, source);
      }
    }
    for (size_t target = 0; target < Dim; ++target) {
      jac->get(target, source) = std::move(gsl::at(temp, target));
    }
  }
}

template <typename T, size_t Dim, typename SourceFrame, typename TargetFrame>
void multiply_inv_jacobian(
    const gsl::not_null<Jacobian<T, Dim, SourceFrame, TargetFrame>*> inv_jac,
    const tnsr::Ij<T, Dim, Frame::NoFrame>& noframe_inv_jac) {
  std::array<T, Dim> temp{};
  for (size_t source = 0; source < Dim; ++source) {
    for (size_t target = 0; target < Dim; ++target) {
      gsl::at(temp, target) =
          inv_jac->get(source, 0) * noframe_inv_jac.get(0, target);
      for (size_t dummy = 1; dummy < Dim; ++dummy) {
        gsl::at(temp, target) +=
            inv_jac->get(source, dummy) * noframe_inv_jac.get(dummy, target);
      }
    }
    for (size_t target = 0; target < Dim; ++target) {
      inv_jac->get(source, target) = std::move(gsl::at(temp, target));
    }
  }
}
}  // namespace detail

template <typename SourceFrame, typename TargetFrame, typename... Maps>
template <typename T>
auto CoordinateMap<SourceFrame, TargetFrame, Maps...>::inv_jacobian_impl(
    tnsr::I<T, dim, SourceFrame>&& source_point, const double time,
    const FunctionsOfTimeMap& functions_of_time) const
    -> InverseJacobian<T, dim, SourceFrame, TargetFrame> {
  check_functions_of_time(functions_of_time);
  std::array<T, dim> mapped_point = make_array<T, dim>(std::move(source_point));

  InverseJacobian<T, dim, SourceFrame, TargetFrame> inv_jac{};

  tuple_transform(maps_, [&inv_jac, &mapped_point, time, &functions_of_time](
                             const auto& map, auto index) {
    constexpr size_t count = decltype(index)::value;
    using Map = std::decay_t<decltype(map)>;

    tnsr::Ij<T, dim, Frame::NoFrame> noframe_inv_jac{};

    if (UNLIKELY(count == 0)) {
      ::domain::detail::get_inv_jacobian(
          make_not_null(&noframe_inv_jac), map, mapped_point, time,
          functions_of_time, domain::is_jacobian_time_dependent_t<Map, T>{});
      for (size_t source = 0; source < dim; ++source) {
        for (size_t target = 0; target < dim; ++target) {
          inv_jac.get(source, target) =
              std::move(noframe_inv_jac.get(source, target));
        }
      }
    } else if (LIKELY(not map.is_identity())) {
      ::domain::detail::get_inv_jacobian(
          make_not_null(&noframe_inv_jac), map, mapped_point, time,
          functions_of_time, domain::is_jacobian_time_dependent_t<Map, T>{});
      ::domain::detail::multiply_inv_jacobian(make_not_null(&inv_jac),
                                              noframe_inv_jac);
    }

    // Compute the source coordinates for the next map, only if we are not
    // the last map and the map is not the identity.
    if (not map.is_identity() and count + 1 != sizeof...(Maps)) {
      CoordinateMap_detail::apply_map(
          make_not_null(&mapped_point), map, time, functions_of_time,
          domain::is_map_time_dependent_t<decltype(map)>{});
    }
  });
  return inv_jac;
}

#ifdef SPECTRE_AUTODIFF
template <typename SourceFrame, typename TargetFrame, typename... Maps>
template <typename T>
auto CoordinateMap<SourceFrame, TargetFrame, Maps...>::inv_hessian_impl(
    tnsr::I<T, dim, SourceFrame>&& source_point,
    const ::InverseJacobian<T, dim, SourceFrame, TargetFrame>& inverse_jac,
    const double time, const FunctionsOfTimeMap& functions_of_time) const
    -> InverseHessian<T, dim, SourceFrame, TargetFrame> {
  // first compute hessian
  using BatchType = simd::batch<double>;
  using SecondOrderDual = autodiff::HigherOrderDual<2, BatchType>;
  using SecondOrderDualNum = autodiff::HigherOrderDual<2, double>;

  size_t num_pts = 1;
  size_t vec_end = 0;
  if constexpr (std::is_same_v<T, DataVector>) {
    num_pts = get<0>(source_point).size();
    vec_end = (num_pts / BatchType::size) * BatchType::size;
  }
  ::Hessian<T, dim, SourceFrame, TargetFrame> hessian{num_pts};
  ::InverseHessian<T, dim, SourceFrame, TargetFrame> inverse_hessian{num_pts};

  // manual vectorization with xsimd
  if constexpr (std::is_same_v<T, DataVector>) {
    for (size_t pts_index = 0; pts_index < vec_end;
         pts_index += BatchType::size) {
      tnsr::I<SecondOrderDual, dim, SourceFrame> dual_source_coords;

      for (size_t i = 0; i < dim; ++i) {
        for (size_t j = i; j < dim; ++j) {
          [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            ((get<Is>(dual_source_coords) =
                  BatchType::load_unaligned(
                    &(get<Is>(source_point))[pts_index])),
             ...);
          }(std::make_index_sequence<dim>{});

          // In forward mode, we use seed to initialize the variable
          // w.r.t. to which we want to differentiate. Seeding
          // both first and second order duals computes
          // second derivatives, which can be extracted by derivative<2>.
          // For minimal examples, see Test_Autodiff.cpp.
          autodiff::seed<1>(dual_source_coords.get(i), 1.0);
          autodiff::seed<2>(dual_source_coords.get(j), 1.0);

          const auto dual_target_coords =
              call_impl(std::move(dual_source_coords), time, functions_of_time,
                        std::make_index_sequence<sizeof...(Maps)>{});
          for (size_t k = 0; k < dim; ++k) {
            const auto deriv_kij =
                autodiff::derivative<2>(dual_target_coords.get(k));
            deriv_kij.store_unaligned(&hessian.get(k, i, j)[pts_index]);
          }
        }
      }
    }
  }
  // dealing with the tail
  for (size_t pts_index = vec_end; pts_index < num_pts; ++pts_index) {
    tnsr::I<SecondOrderDualNum, dim, SourceFrame> dual_source_coords;

    for (size_t i = 0; i < dim; ++i) {
      for (size_t j = i; j < dim; ++j) {
        if constexpr (std::is_same_v<T, double>) {
          [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            ((get<Is>(dual_source_coords) = get<Is>(source_point)), ...);
          }(std::make_index_sequence<dim>{});
        } else {
          [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            ((get<Is>(dual_source_coords) =
                  gsl::at(get<Is>(source_point), pts_index)),
             ...);
          }(std::make_index_sequence<dim>{});
        }

        autodiff::seed<1>(dual_source_coords.get(i), 1.0);
        autodiff::seed<2>(dual_source_coords.get(j), 1.0);

        const auto dual_target_coords =
            call_impl(std::move(dual_source_coords), time, functions_of_time,
                      std::make_index_sequence<sizeof...(Maps)>{});
        for (size_t k = 0; k < dim; ++k) {
          if constexpr (std::is_same_v<T, double>) {
            hessian.get(k, i, j) =
                autodiff::derivative<2>(dual_target_coords.get(k));
          } else {
            hessian.get(k, i, j)[pts_index] =
                autodiff::derivative<2>(dual_target_coords.get(k));
          }
        }
      }
    }
  }

  // piece together the inverse hessian from hessian and inverse jacobian
  ::tenex::evaluate<ti::I, ti::m, ti::n>(
      make_not_null(&inverse_hessian),
      -1.0 * inverse_jac(ti::I, ti::j) * inverse_jac(ti::K, ti::m) *
          inverse_jac(ti::L, ti::n) * hessian(ti::J, ti::k, ti::l));

  return inverse_hessian;
}
#endif  // SPECTRE_AUTODIFF

template <typename SourceFrame, typename TargetFrame, typename... Maps>
template <typename T>
auto CoordinateMap<SourceFrame, TargetFrame, Maps...>::jacobian_impl(
    tnsr::I<T, dim, SourceFrame>&& source_point, const double time,
    const FunctionsOfTimeMap& functions_of_time) const
    -> Jacobian<T, dim, SourceFrame, TargetFrame> {
  check_functions_of_time(functions_of_time);
  std::array<T, dim> mapped_point = make_array<T, dim>(std::move(source_point));
  Jacobian<T, dim, SourceFrame, TargetFrame> jac{};

  tuple_transform(maps_, [&jac, &mapped_point, time, &functions_of_time](
                             const auto& map, auto index) {
    constexpr size_t count = decltype(index)::value;
    using Map = std::decay_t<decltype(map)>;

    tnsr::Ij<T, dim, Frame::NoFrame> noframe_jac{};

    if (UNLIKELY(count == 0)) {
      ::domain::detail::get_jacobian(
          make_not_null(&noframe_jac), map, mapped_point, time,
          functions_of_time, domain::is_jacobian_time_dependent_t<Map, T>{});
      for (size_t target = 0; target < dim; ++target) {
        for (size_t source = 0; source < dim; ++source) {
          jac.get(target, source) = std::move(noframe_jac.get(target, source));
        }
      }
    } else if (LIKELY(not map.is_identity())) {
      ::domain::detail::get_jacobian(
          make_not_null(&noframe_jac), map, mapped_point, time,
          functions_of_time, domain::is_jacobian_time_dependent_t<Map, T>{});
      ::domain::detail::multiply_jacobian(make_not_null(&jac), noframe_jac);
    }

    // Compute the source coordinates for the next map, only if we are not
    // the last map and the map is not the identity.
    if (not map.is_identity() and count + 1 != sizeof...(Maps)) {
      CoordinateMap_detail::apply_map(
          make_not_null(&mapped_point), map, time, functions_of_time,
          domain::is_map_time_dependent_t<decltype(map)>{});
    }
  });
  return jac;
}

namespace detail {
template <typename T, size_t Dim>
struct MapDerivatives {
  tnsr::Ij<T, Dim, Frame::NoFrame> jacobian{};
  std::array<T, Dim> frame_velocity{};
};

// Evaluate the derivatives at the input point and advance the point in place.
template <typename Map, typename T, size_t Dim>
MapDerivatives<T, Dim> evaluate_map(
    const gsl::not_null<std::array<T, Dim>*> point, const Map& map,
    const double time, const FunctionsOfTimeMap& functions_of_time) {
  MapDerivatives<T, Dim> result{};
  if constexpr (CoordinateMap_detail::has_combined_coords_frame_velocity_jacs_v<
                    Dim, Map> and
                std::is_same_v<T, DataVector>) {
    map.coords_frame_velocity_jacobian(
        point, make_not_null(&result.frame_velocity),
        make_not_null(&result.jacobian), time, functions_of_time);
  } else {
    get_jacobian(make_not_null(&result.jacobian), map, *point, time,
                 functions_of_time, is_jacobian_time_dependent_t<Map, T>{});
    if constexpr (is_map_time_dependent_v<Map>) {
      result.frame_velocity =
          map.frame_velocity(*point, time, functions_of_time);
    }
    CoordinateMap_detail::apply_map(point, map, time, functions_of_time,
                                    is_map_time_dependent_t<Map>{});
  }
  return result;
}

// v_new = v_outer + J_outer v_inner. Reuse the outer map's velocity storage.
template <bool MapIsTimeDependent, typename T, size_t Dim, typename Frame>
void compose_frame_velocity(
    const gsl::not_null<tnsr::I<T, Dim, Frame>*> inner_velocity,
    const gsl::not_null<MapDerivatives<T, Dim>*> outer) {
  for (size_t i = 0; i < Dim; ++i) {
    auto& component = gsl::at(outer->frame_velocity, i);
    if constexpr (MapIsTimeDependent) {
      component += outer->jacobian.get(i, 0) * inner_velocity->get(0);
    } else {
      component = outer->jacobian.get(i, 0) * inner_velocity->get(0);
    }
    for (size_t k = 1; k < Dim; ++k) {
      component += outer->jacobian.get(i, k) * inner_velocity->get(k);
    }
  }
  *inner_velocity = tnsr::I<T, Dim, Frame>{std::move(outer->frame_velocity)};
}
}  // namespace detail

template <typename SourceFrame, typename TargetFrame, typename... Maps>
template <typename T>
auto CoordinateMap<SourceFrame, TargetFrame, Maps...>::
    coords_frame_velocity_jacobians_impl(
        tnsr::I<T, dim, SourceFrame> source_point, const double time,
        const FunctionsOfTimeMap& functions_of_time) const
    -> std::tuple<tnsr::I<T, dim, TargetFrame>,
                  InverseJacobian<T, dim, SourceFrame, TargetFrame>,
                  Jacobian<T, dim, SourceFrame, TargetFrame>,
                  tnsr::I<T, dim, TargetFrame>> {
  check_functions_of_time(functions_of_time);
  std::array<T, dim> mapped_point = make_array<T, dim>(std::move(source_point));
  Jacobian<T, dim, SourceFrame, TargetFrame> jac{};
  tnsr::I<T, dim, TargetFrame> frame_velocity{};

  tuple_transform(maps_, [&](const auto& map, auto index) {
    constexpr bool first_map = decltype(index)::value == 0;
    constexpr bool map_moves =
        is_map_time_dependent_v<std::decay_t<decltype(map)>>;
    // The first map is always evaluated because it initializes the Jacobian
    // and the frame velocity.
    //
    // WARNING: we have assumed that if the map is the identity the frame
    // velocity is also zero. That is, we do not optimize for the map being
    // instantaneously the identity.
    if (not first_map and map.is_identity()) {
      return;
    }
    auto outer = detail::evaluate_map(make_not_null(&mapped_point), map, time,
                                      functions_of_time);
    if constexpr (first_map) {
      std::move(outer.jacobian.begin(), outer.jacobian.end(), jac.begin());
      if constexpr (map_moves) {
        frame_velocity =
            tnsr::I<T, dim, TargetFrame>{std::move(outer.frame_velocity)};
      } else {
        frame_velocity =
            make_with_value<tnsr::I<T, dim, TargetFrame>>(mapped_point[0], 0.0);
      }
    } else {
      detail::multiply_jacobian(make_not_null(&jac), outer.jacobian);
      detail::compose_frame_velocity<map_moves>(make_not_null(&frame_velocity),
                                                make_not_null(&outer));
    }
  });
  return std::tuple<tnsr::I<T, dim, TargetFrame>,
                    InverseJacobian<T, dim, SourceFrame, TargetFrame>,
                    Jacobian<T, dim, SourceFrame, TargetFrame>,
                    tnsr::I<T, dim, TargetFrame>>{
      tnsr::I<T, dim, TargetFrame>(std::move(mapped_point)),
      determinant_and_inverse(jac).second, std::move(jac),
      std::move(frame_velocity)};
}

namespace detail {
// The analytic Hessians are optional for the individual maps. Requesting a
// Hessian that a map does not implement is a runtime error.
template <typename T, typename Map, size_t Dim>
tnsr::Ij<T, Dim, Frame::NoFrame> get_hessian_time_space(
    const Map& the_map, const std::array<T, Dim>& point, const double t,
    const FunctionsOfTimeMap& funcs_of_time) {
  if constexpr (requires {
                  the_map.hessian_time_space(point, t, funcs_of_time);
                }) {
    return the_map.hessian_time_space(point, t, funcs_of_time);
  } else {
    ERROR("The time-space Hessian is not implemented for the coordinate map "
          << pretty_type::get_name<Map>() << ".");
  }
}

template <typename T, typename Map, size_t Dim>
std::array<T, Dim> get_hessian_time_time(
    const Map& the_map, const std::array<T, Dim>& point, const double t,
    const FunctionsOfTimeMap& funcs_of_time) {
  if constexpr (requires {
                  the_map.hessian_time_time(point, t, funcs_of_time);
                }) {
    return the_map.hessian_time_time(point, t, funcs_of_time);
  } else {
    ERROR("The time-time Hessian is not implemented for the coordinate map "
          << pretty_type::get_name<Map>() << ".");
  }
}

template <typename T, typename Map, size_t Dim>
tnsr::Ijj<T, Dim, Frame::NoFrame> get_hessian_space_space(
    const Map& the_map, const std::array<T, Dim>& point, const double t,
    const FunctionsOfTimeMap& funcs_of_time) {
  if constexpr (requires {
                  the_map.hessian_space_space(point, t, funcs_of_time);
                }) {
    return the_map.hessian_space_space(point, t, funcs_of_time);
  } else if constexpr (requires { the_map.hessian_space_space(point); }) {
    return the_map.hessian_space_space(point);
  } else {
    ERROR("The space-space Hessian is not implemented for the coordinate map "
          << pretty_type::get_name<Map>()
          << ". It is needed for the space-space Hessian of the composition, "
             "and for the time Hessians if the map is applied after a "
             "time-dependent map.");
  }
}

// The component maps have no named intermediate frames. Carry their
// derivatives in NoFrame until the complete map's result is returned.
template <size_t Dim>
using MapJacobian = tnsr::Ij<DataVector, Dim, Frame::NoFrame>;
template <size_t Dim>
using MapVelocity = tnsr::I<DataVector, Dim, Frame::NoFrame>;
template <size_t Dim>
using MapHessian = tnsr::Ijj<DataVector, Dim, Frame::NoFrame>;

template <typename Map, size_t Dim>
MapJacobian<Dim> spatial_hessian_dot_velocity(
    const Map& map, const std::array<DataVector, Dim>& point, const double time,
    const FunctionsOfTimeMap& functions_of_time,
    const MapVelocity<Dim>& inner_velocity) {
  const auto spatial_hessian =
      get_hessian_space_space(map, point, time, functions_of_time);
  return tenex::evaluate<ti::I, ti::j>(spatial_hessian(ti::I, ti::j, ti::k) *
                                       inner_velocity(ti::K));
}

// Differentiate J_outer J_inner. An absent inner Jacobian is the identity.
template <typename Map, size_t Dim>
MapDerivatives<DataVector, Dim> compose_time_space_hessian(
    const gsl::not_null<MapJacobian<Dim>*> dt_inner_jacobian,
    const gsl::not_null<std::array<DataVector, Dim>*> point, const Map& map,
    const double time, const FunctionsOfTimeMap& functions_of_time,
    const std::optional<MapJacobian<Dim>>& inner_jacobian,
    const std::optional<MapVelocity<Dim>>& inner_velocity) {
  MapJacobian<Dim> dt_outer_jacobian{};
  if constexpr (is_map_time_dependent_v<Map>) {
    dt_outer_jacobian =
        get_hessian_time_space(map, *point, time, functions_of_time);
  }
  if (inner_velocity.has_value()) {
    // The total derivative along the input is A_outer + S_outer v_inner.
    auto advective_term = spatial_hessian_dot_velocity(
        map, *point, time, functions_of_time, *inner_velocity);
    if constexpr (is_map_time_dependent_v<Map>) {
      tenex::update<ti::I, ti::j>(
          make_not_null(&dt_outer_jacobian),
          dt_outer_jacobian(ti::I, ti::j) + advective_term(ti::I, ti::j));
    } else {
      dt_outer_jacobian = std::move(advective_term);
    }
  }

  auto outer = evaluate_map(point, map, time, functions_of_time);
  if (inner_velocity.has_value()) {
    ASSERT(inner_jacobian.has_value(),
           "The Jacobian of the preceding maps must be available when one of "
           "them is time dependent.");
    *dt_inner_jacobian = tenex::evaluate<ti::I, ti::j>(
        dt_outer_jacobian(ti::I, ti::k) * (*inner_jacobian)(ti::K, ti::j) +
        outer.jacobian(ti::I, ti::k) * (*dt_inner_jacobian)(ti::K, ti::j));
  } else if constexpr (is_map_time_dependent_v<Map>) {
    if (inner_jacobian.has_value()) {
      *dt_inner_jacobian = tenex::evaluate<ti::I, ti::j>(
          dt_outer_jacobian(ti::I, ti::k) * (*inner_jacobian)(ti::K, ti::j));
    } else {
      *dt_inner_jacobian = std::move(dt_outer_jacobian);
    }
  }
  return outer;
}

// a_new = a_outer + (2 A_outer + S_outer v_inner) v_inner + J_outer a_inner.
template <typename Map, size_t Dim>
MapDerivatives<DataVector, Dim> compose_time_time_hessian(
    const gsl::not_null<MapVelocity<Dim>*> inner_acceleration,
    const gsl::not_null<std::array<DataVector, Dim>*> point, const Map& map,
    const double time, const FunctionsOfTimeMap& functions_of_time,
    const std::optional<MapVelocity<Dim>>& inner_velocity) {
  MapVelocity<Dim> acceleration{};
  if constexpr (is_map_time_dependent_v<Map>) {
    acceleration = MapVelocity<Dim>{
        get_hessian_time_time(map, *point, time, functions_of_time)};
  }
  if (inner_velocity.has_value()) {
    const auto advective_term = spatial_hessian_dot_velocity(
        map, *point, time, functions_of_time, *inner_velocity);
    if constexpr (is_map_time_dependent_v<Map>) {
      const auto mixed_hessian =
          get_hessian_time_space(map, *point, time, functions_of_time);
      tenex::update<ti::I>(
          make_not_null(&acceleration),
          acceleration(ti::I) + (2.0 * mixed_hessian(ti::I, ti::k) +
                                 advective_term(ti::I, ti::k)) *
                                    (*inner_velocity)(ti::K));
    } else {
      tenex::evaluate<ti::I>(
          make_not_null(&acceleration),
          advective_term(ti::I, ti::k) * (*inner_velocity)(ti::K));
    }
  }

  auto outer = evaluate_map(point, map, time, functions_of_time);
  if (inner_velocity.has_value()) {
    tenex::update<ti::I>(
        make_not_null(&acceleration),
        acceleration(ti::I) +
            outer.jacobian(ti::I, ti::k) * (*inner_acceleration)(ti::K));
  }
  *inner_acceleration = std::move(acceleration);
  return outer;
}
}  // namespace detail

template <typename SourceFrame, typename TargetFrame, typename... Maps>
template <typename HessianType>
HessianType CoordinateMap<SourceFrame, TargetFrame, Maps...>::time_hessian_impl(
    tnsr::I<DataVector, dim, SourceFrame> source_point, const double time,
    const FunctionsOfTimeMap& functions_of_time) const {
  static_assert(
      std::is_same_v<HessianType,
                     Jacobian<DataVector, dim, SourceFrame, TargetFrame>> or
          std::is_same_v<HessianType, tnsr::I<DataVector, dim, TargetFrame>>,
      "HessianType must be the type of the time-space Hessian or of the "
      "time-time Hessian.");
  if constexpr (not(is_map_time_dependent_v<Maps> or ...)) {
    return make_with_value<HessianType>(get<0>(source_point), 0.0);
  } else {
    check_functions_of_time(functions_of_time);
    constexpr bool time_space =
        std::is_same_v<HessianType,
                       Jacobian<DataVector, dim, SourceFrame, TargetFrame>>;
    std::conditional_t<time_space, detail::MapJacobian<dim>,
                       detail::MapVelocity<dim>>
        hessian{};
    std::optional<detail::MapJacobian<dim>> inner_jacobian{};
    // A disengaged velocity means all preceding nonidentity maps are static.
    std::optional<detail::MapVelocity<dim>> inner_velocity{};
    auto point = make_array<DataVector, dim>(std::move(source_point));
    tuple_transform(maps_, [&](const auto& map, auto index) {
      // WARNING: as in coords_frame_velocity_jacobians_impl we have assumed
      // that a map that is the identity is the identity at all times, so
      // that its time derivatives vanish.
      if (map.is_identity()) {
        return;
      }
      constexpr bool has_next_map =
          decltype(index)::value + 1 < sizeof...(Maps);
      constexpr bool map_moves =
          is_map_time_dependent_v<std::decay_t<decltype(map)>>;
      // Both updates evaluate their Hessians at the incoming point before
      // evaluate_map advances it and supplies the first derivatives.
      auto outer = [&]() {
        if constexpr (time_space) {
          return detail::compose_time_space_hessian(
              make_not_null(&hessian), make_not_null(&point), map, time,
              functions_of_time, inner_jacobian, inner_velocity);
        } else {
          return detail::compose_time_time_hessian(
              make_not_null(&hessian), make_not_null(&point), map, time,
              functions_of_time, inner_velocity);
        }
      }();
      if (inner_velocity.has_value()) {
        if constexpr (has_next_map) {
          detail::compose_frame_velocity<map_moves>(
              make_not_null(&*inner_velocity), make_not_null(&outer));
        }
      } else if constexpr (map_moves) {
        inner_velocity.emplace(std::move(outer.frame_velocity));
      }
      if constexpr (time_space and has_next_map) {
        if (inner_jacobian.has_value()) {
          detail::multiply_jacobian(make_not_null(&*inner_jacobian),
                                    outer.jacobian);
        } else {
          inner_jacobian = std::move(outer.jacobian);
        }
      }
    });
    if (not inner_velocity.has_value()) {
      return make_with_value<HessianType>(point[0], 0.0);
    }
    HessianType result{};
    std::move(hessian.begin(), hessian.end(), result.begin());
    return result;
  }
}

template <typename SourceFrame, typename TargetFrame, typename... Maps>
auto CoordinateMap<SourceFrame, TargetFrame, Maps...>::hessian_space_space_impl(
    tnsr::I<DataVector, dim, SourceFrame> source_point, const double time,
    const FunctionsOfTimeMap& functions_of_time) const
    -> Hessian<DataVector, dim, SourceFrame, TargetFrame> {
  check_functions_of_time(functions_of_time);
  // Disengaged until the first map that is not the identity.
  std::optional<detail::MapHessian<dim>> inner_hessian{};
  // Only set if the Hessian is engaged and another map follows.
  detail::MapJacobian<dim> inner_jacobian{};
  auto point = make_array<DataVector, dim>(std::move(source_point));
  tuple_transform(maps_, [&](const auto& map, auto index) {
    if (map.is_identity()) {
      return;
    }
    using Map = std::decay_t<decltype(map)>;
    constexpr bool has_next_map = decltype(index)::value + 1 < sizeof...(Maps);
    auto outer_hessian =
        detail::get_hessian_space_space(map, point, time, functions_of_time);
    detail::MapJacobian<dim> outer_jacobian{};
    if (has_next_map or inner_hessian.has_value()) {
      detail::get_jacobian(make_not_null(&outer_jacobian), map, point, time,
                           functions_of_time,
                           is_jacobian_time_dependent_t<Map, DataVector>{});
    }
    if (inner_hessian.has_value()) {
      // S_new = J_outer S_inner + S_outer(J_inner, J_inner)
      detail::MapHessian<dim> composed_hessian{};
      tenex::evaluate<ti::I, ti::j, ti::k>(
          make_not_null(&composed_hessian),
          outer_jacobian(ti::I, ti::l) * (*inner_hessian)(ti::L, ti::j, ti::k) +
              outer_hessian(ti::I, ti::l, ti::m) *
                  inner_jacobian(ti::L, ti::j) * inner_jacobian(ti::M, ti::k));
      inner_hessian = std::move(composed_hessian);
      if constexpr (has_next_map) {
        detail::multiply_jacobian(make_not_null(&inner_jacobian),
                                  outer_jacobian);
      }
    } else {
      inner_hessian = std::move(outer_hessian);
      inner_jacobian = std::move(outer_jacobian);
    }
    if constexpr (has_next_map) {
      CoordinateMap_detail::apply_map(make_not_null(&point), map, time,
                                      functions_of_time,
                                      is_map_time_dependent_t<Map>{});
    }
  });
  if (not inner_hessian.has_value()) {
    return make_with_value<Hessian<DataVector, dim, SourceFrame, TargetFrame>>(
        point[0], 0.0);
  }
  Hessian<DataVector, dim, SourceFrame, TargetFrame> result{};
  std::move(inner_hessian->begin(), inner_hessian->end(), result.begin());
  return result;
}

template <typename SourceFrame, typename TargetFrame, typename... Maps>
template <size_t... Is>
auto CoordinateMap<SourceFrame, TargetFrame, Maps...>::get_to_grid_frame_impl(
    std::index_sequence<Is...> /*meta*/) const
    -> std::unique_ptr<CoordinateMapBase<SourceFrame, Frame::Grid, dim>> {
  return std::make_unique<CoordinateMap<SourceFrame, Frame::Grid, Maps...>>(
      std::get<Is>(maps_)...);
}

template <typename SourceFrame, typename TargetFrame, typename... Maps>
bool operator!=(const CoordinateMap<SourceFrame, TargetFrame, Maps...>& lhs,
                const CoordinateMap<SourceFrame, TargetFrame, Maps...>& rhs) {
  return not(lhs == rhs);
}

template <typename SourceFrame, typename TargetFrame, typename... Maps>
auto make_coordinate_map(Maps&&... maps)
    -> CoordinateMap<SourceFrame, TargetFrame, std::decay_t<Maps>...> {
  return CoordinateMap<SourceFrame, TargetFrame, std::decay_t<Maps>...>(
      std::forward<Maps>(maps)...);
}

template <typename SourceFrame, typename TargetFrame, typename... Maps>
auto make_coordinate_map_base(Maps&&... maps)
    -> std::unique_ptr<CoordinateMapBase<
        SourceFrame, TargetFrame,
        CoordinateMap<SourceFrame, TargetFrame, std::decay_t<Maps>...>::dim>> {
  return std::make_unique<
      CoordinateMap<SourceFrame, TargetFrame, std::decay_t<Maps>...>>(
      std::forward<Maps>(maps)...);
}

template <typename SourceFrame, typename TargetFrame, typename Arg0,
          typename... Args>
auto make_vector_coordinate_map_base(Arg0&& arg_0, Args&&... remaining_args)
    -> std::vector<std::unique_ptr<
        CoordinateMapBase<SourceFrame, TargetFrame, std::decay_t<Arg0>::dim>>> {
  std::vector<std::unique_ptr<
      CoordinateMapBase<SourceFrame, TargetFrame, std::decay_t<Arg0>::dim>>>
      return_vector;
  return_vector.reserve(sizeof...(Args) + 1);
  return_vector.emplace_back(make_coordinate_map_base<SourceFrame, TargetFrame>(
      std::forward<Arg0>(arg_0)));
  EXPAND_PACK_LEFT_TO_RIGHT(return_vector.emplace_back(
      make_coordinate_map_base<SourceFrame, TargetFrame>(
          std::forward<Args>(remaining_args))));
  return return_vector;
}

template <typename SourceFrame, typename TargetFrame, size_t Dim, typename Map,
          typename... Maps>
auto make_vector_coordinate_map_base(std::vector<Map> maps,
                                     const Maps&... remaining_maps)
    -> std::vector<
        std::unique_ptr<CoordinateMapBase<SourceFrame, TargetFrame, Dim>>> {
  std::vector<std::unique_ptr<CoordinateMapBase<SourceFrame, TargetFrame, Dim>>>
      return_vector;
  return_vector.reserve(sizeof...(Maps) + 1);
  for (auto& map : maps) {
    return_vector.emplace_back(
        make_coordinate_map_base<SourceFrame, TargetFrame>(std::move(map),
                                                           remaining_maps...));
  }
  return return_vector;
}

template <typename NewMap, typename SourceFrame, typename TargetFrame,
          typename... Maps, size_t... Is>
CoordinateMap<SourceFrame, TargetFrame, Maps..., NewMap> push_back_impl(
    CoordinateMap<SourceFrame, TargetFrame, Maps...>&& old_map, NewMap new_map,
    std::index_sequence<Is...> /*meta*/) {
  return CoordinateMap<SourceFrame, TargetFrame, Maps..., NewMap>{
      std::move(std::get<Is>(old_map.maps_))..., std::move(new_map)};
}

template <typename... NewMaps, typename SourceFrame, typename TargetFrame,
          typename... Maps, size_t... Is, size_t... Js>
CoordinateMap<SourceFrame, TargetFrame, Maps..., NewMaps...> push_back_impl(
    CoordinateMap<SourceFrame, TargetFrame, Maps...>&& old_map,
    CoordinateMap<SourceFrame, TargetFrame, NewMaps...> new_map,
    std::index_sequence<Is...> /*meta*/, std::index_sequence<Js...> /*meta*/) {
  return CoordinateMap<SourceFrame, TargetFrame, Maps..., NewMaps...>{
      std::move(std::get<Is>(old_map.maps_))...,
      std::move(std::get<Js>(new_map.maps_))...};
}

template <typename NewMap, typename SourceFrame, typename TargetFrame,
          typename... Maps, size_t... Is>
CoordinateMap<SourceFrame, TargetFrame, NewMap, Maps...> push_front_impl(
    CoordinateMap<SourceFrame, TargetFrame, Maps...>&& old_map, NewMap new_map,
    std::index_sequence<Is...> /*meta*/) {
  return CoordinateMap<SourceFrame, TargetFrame, Maps..., NewMap>{
      std::move(new_map), std::move(std::get<Is>(old_map.maps_))...};
}

template <typename SourceFrame, typename TargetFrame, typename... Maps,
          typename NewMap>
CoordinateMap<SourceFrame, TargetFrame, Maps..., NewMap> push_back(
    CoordinateMap<SourceFrame, TargetFrame, Maps...> old_map, NewMap new_map) {
  return push_back_impl(std::move(old_map), std::move(new_map),
                        std::make_index_sequence<sizeof...(Maps)>{});
}

template <typename SourceFrame, typename TargetFrame, typename... Maps,
          typename... NewMaps>
CoordinateMap<SourceFrame, TargetFrame, Maps..., NewMaps...> push_back(
    CoordinateMap<SourceFrame, TargetFrame, Maps...> old_map,
    CoordinateMap<SourceFrame, TargetFrame, NewMaps...> new_map) {
  return push_back_impl(std::move(old_map), std::move(new_map),
                        std::make_index_sequence<sizeof...(Maps)>{},
                        std::make_index_sequence<sizeof...(NewMaps)>{});
}

template <typename SourceFrame, typename TargetFrame, typename... Maps,
          typename NewMap>
CoordinateMap<SourceFrame, TargetFrame, NewMap, Maps...> push_front(
    CoordinateMap<SourceFrame, TargetFrame, Maps...> old_map, NewMap new_map) {
  return push_front_impl(std::move(old_map), std::move(new_map),
                         std::make_index_sequence<sizeof...(Maps)>{});
}

template <typename SourceFrame, typename TargetFrame, typename... Maps,
          typename... NewMaps>
CoordinateMap<SourceFrame, TargetFrame, NewMaps..., Maps...> push_front(
    CoordinateMap<SourceFrame, TargetFrame, Maps...> old_map,
    CoordinateMap<SourceFrame, TargetFrame, NewMaps...> new_map) {
  return push_back_impl(std::move(new_map), std::move(old_map),
                        std::make_index_sequence<sizeof...(NewMaps)>{},
                        std::make_index_sequence<sizeof...(Maps)>{});
}
}  // namespace domain
/// \endcond
