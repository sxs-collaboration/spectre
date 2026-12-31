// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <pup.h>
#include <random>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/EagerMath/DeterminantAndInverse.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/CoordinateMaps/Affine.hpp"
#include "Domain/CoordinateMaps/BulgedCube.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/DiscreteRotation.hpp"
#include "Domain/CoordinateMaps/EquatorialCompression.hpp"
#include "Domain/CoordinateMaps/Frustum.hpp"
#include "Domain/CoordinateMaps/Identity.hpp"
#include "Domain/CoordinateMaps/ProductMaps.hpp"
#include "Domain/CoordinateMaps/ProductMaps.tpp"
#include "Domain/CoordinateMaps/Rotation.hpp"
#include "Domain/CoordinateMaps/SpecialMobius.hpp"
#include "Domain/CoordinateMaps/TimeDependent/CubicScale.hpp"
#include "Domain/CoordinateMaps/TimeDependent/ProductMaps.hpp"
#include "Domain/CoordinateMaps/TimeDependent/ProductMaps.tpp"
#include "Domain/CoordinateMaps/TimeDependent/Rotation.hpp"
#include "Domain/CoordinateMaps/TimeDependent/Shape.hpp"
#include "Domain/CoordinateMaps/TimeDependent/Translation.hpp"
#include "Domain/CoordinateMaps/Wedge.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/FunctionsOfTime/PiecewisePolynomial.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/OrientationMap.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "Helpers/Domain/CoordinateMaps/TestMapHelpers.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/MakeArray.hpp"
#include "Utilities/MakeWithValue.hpp"
#include "Utilities/Serialization/Serialize.hpp"

namespace domain {
namespace {
#ifdef SPECTRE_AUTODIFF
// This test helper function computes the inverse Hessian by
// auto-differentiating through the inv_jacobian function, which gives the
// derivatives of inv_jacobian with respect to the source coordinates, i.e.
// \frac{\partial}{\partial\xi^k}\left(\frac{\partial\xi^i}{\partial
// x^j}\right). The inverse Hessian is then given by the chain rule
// \frac{\partial^2\xi^i}{\partial x^j \partial x^k} =
// \frac{\partial\xi^l}{\partial x^k} *
// \frac{\partial}{\partial\xi^l}\left(\frac{\partial\xi^i}{\partial
// x^j}\right).
template <size_t Dim, typename SourceFrame, typename TargetFrame = Frame::Grid,
          typename Map>
auto inv_hessian_helper(const Map& coordinate_map,
                        const tnsr::I<double, Dim, SourceFrame>& source_point)
    -> InverseHessian<double, Dim, SourceFrame, TargetFrame> {
  using SecondOrderDualNum = autodiff::HigherOrderDual<2, double>;

  const size_t num_pts = 1;

  InverseHessian<double, Dim, SourceFrame, TargetFrame> inverse_hessian{
      num_pts};

  for (size_t pts_index = 0; pts_index < num_pts; ++pts_index) {
    tnsr::I<SecondOrderDualNum, Dim, SourceFrame> dual_source_coords;

    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
      ((get<Is>(dual_source_coords) = get<Is>(source_point)), ...);
    }
    (std::make_index_sequence<Dim>{});

    for (size_t k = 0; k < Dim; ++k) {
      for (size_t i = 0; i < Dim; ++i) {
        for (size_t j = i; j < Dim; ++j) {
          double inv_hessian_kij{0.0};

          for (size_t l = 0; l < Dim; ++l) {
            autodiff::seed<1>(dual_source_coords.get(l), 1.0);
            for (size_t n = 1; n < Dim; ++n) {
              autodiff::seed<1>(dual_source_coords.get((l + n) % Dim), 0.0);
            }

            const auto dual_inverse_jac =
                coordinate_map.inv_jacobian(dual_source_coords);
            const auto inv_jac_lj = autodiff::val(dual_inverse_jac.get(l, j));
            const auto deriv_kli =
                autodiff::derivative<1>(dual_inverse_jac.get(k, i));
            inv_hessian_kij += inv_jac_lj * deriv_kli;
            inverse_hessian.get(k, i, j) = inv_hessian_kij;
          }
        }
      }
    }
  }

  return inverse_hessian;
}
#endif  // SPECTRE_AUTODIFF

template <typename Map1, typename Map2, typename DataType, size_t Dim>
auto compose_jacobians(const Map1& map1, const Map2& map2,
                       const std::array<DataType, Dim>& point) {
  const auto jac1 = map1.jacobian(point);
  const auto jac2 = map2.jacobian(map1(point));

  auto result = make_with_value<
      Jacobian<DataType, Dim, Frame::BlockLogical, Frame::Grid>>(point[0], 0.);
  for (size_t target = 0; target < Dim; ++target) {
    for (size_t source = 0; source < Dim; ++source) {
      for (size_t dummy = 0; dummy < Dim; ++dummy) {
        result.get(target, source) +=
            jac2.get(target, dummy) * jac1.get(dummy, source);
      }
    }
  }
  return result;
}

template <typename Map1, typename Map2, typename DataType, size_t Dim>
auto compose_inv_jacobians(const Map1& map1, const Map2& map2,
                           const std::array<DataType, Dim>& point) {
  const auto inv_jac1 = map1.inv_jacobian(point);
  const auto inv_jac2 = map2.inv_jacobian(map1(point));

  auto result = make_with_value<
      InverseJacobian<DataType, Dim, Frame::BlockLogical, Frame::Grid>>(
      point[0], 0.);
  for (size_t target = 0; target < Dim; ++target) {
    for (size_t source = 0; source < Dim; ++source) {
      for (size_t dummy = 0; dummy < Dim; ++dummy) {
        result.get(source, target) +=
            inv_jac1.get(source, dummy) * inv_jac2.get(dummy, target);
      }
    }
  }
  return result;
}

void test_single_coordinate_map() {
  INFO("Single coordinate map");
  using affine_map1d = CoordinateMaps::Affine;

  const auto affine1d = make_coordinate_map<Frame::BlockLogical, Frame::Grid>(
      affine_map1d{-1.0, 1.0, 2.0, 8.0});
  const auto affine1d_base_inertial =
      make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
          affine_map1d{-1.0, 1.0, 2.0, 8.0});
  const auto affine1d_base =
      make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
          affine_map1d{-1.0, 1.0, 2.0, 8.0});
  const auto affine1d_base_from_inertial =
      affine1d_base_inertial->get_to_grid_frame();
  const auto first_affine1d = affine_map1d{-1.0, 1.0, 2.0, 8.0};

  CHECK(affine1d == *affine1d_base);
  CHECK(*affine1d_base == affine1d);

  std::array<std::array<double, 1>, 4> coords1d{
      {{{0.1}}, {{-8.2}}, {{5.7}}, {{2.9}}}};

  const auto check_map_ptr = [](const auto& first_map, const auto& map,
                                const auto& map_base, const auto& local_coord,
                                const auto& local_source_points) {
    // coord is a std::array, and tuple_size<array> gets the size
    constexpr size_t dim =
        std::tuple_size<std::decay_t<decltype(local_coord)>>::value;
    CHECK((make_array<double, dim>((*map_base)(local_source_points))) ==
          first_map(local_coord));
    CHECK((make_array<double, dim>(
              map_base->inverse(tnsr::I<double, dim, Frame::Grid>{local_coord})
                  .value())) == first_map.inverse(local_coord).value());

    const auto expected_jac_no_frame = first_map.jacobian(local_coord);
    Jacobian<double, dim, Frame::BlockLogical, Frame::Grid>
        local_expected_jac{};
    REQUIRE(expected_jac_no_frame.size() == local_expected_jac.size());
    for (size_t i = 0; i < local_expected_jac.size(); ++i) {
      local_expected_jac[i] = expected_jac_no_frame[i];
    }
    CHECK_ITERABLE_APPROX(map_base->jacobian(local_source_points),
                          local_expected_jac);

    const auto expected_inv_jac_no_frame = first_map.inv_jacobian(local_coord);
    InverseJacobian<double, dim, Frame::BlockLogical, Frame::Grid>
        local_expected_inv_jac{};
    REQUIRE(expected_inv_jac_no_frame.size() == local_expected_inv_jac.size());
    for (size_t i = 0; i < local_expected_jac.size(); ++i) {
      local_expected_inv_jac[i] = expected_inv_jac_no_frame[i];
    }
    CHECK_ITERABLE_APPROX(map_base->inv_jacobian(local_source_points),
                          local_expected_inv_jac);

#ifdef SPECTRE_AUTODIFF
    const auto local_expected_inv_hessian = make_with_value<
        InverseHessian<double, dim, Frame::BlockLogical, Frame::Grid>>(
        get<0>(local_source_points), 0.0);
    CHECK_ITERABLE_APPROX(
        map_base->inv_hessian(local_source_points,
                              map_base->inv_jacobian(local_source_points)),
        local_expected_inv_hessian);
#endif  // SPECTRE_AUTODIFF

    const auto coords_jacs_velocity =
        map_base->coords_frame_velocity_jacobians(local_source_points);
    CHECK_ITERABLE_APPROX(std::get<0>(coords_jacs_velocity),
                          map(local_source_points));
    CHECK_ITERABLE_APPROX(std::get<1>(coords_jacs_velocity),
                          map.inv_jacobian(local_source_points));
    CHECK_ITERABLE_APPROX(std::get<2>(coords_jacs_velocity),
                          map.jacobian(local_source_points));
    CHECK_ITERABLE_APPROX(std::get<3>(coords_jacs_velocity),
                          (tnsr::I<double, dim, Frame::Grid>{0.0}));
  };

  for (const auto& coord : coords1d) {
    const tnsr::I<double, 1, Frame::BlockLogical> source_points{{{coord[0]}}};
    CHECK((make_array<double, 1>(affine1d(
              tnsr::I<double, 1, Frame::BlockLogical>{{{coord[0]}}}))) ==
          first_affine1d(coord));
    CHECK((make_array<double, 1>(
              affine1d.inverse(tnsr::I<double, 1, Frame::Grid>{{{coord[0]}}})
                  .value())) == first_affine1d.inverse(coord).value());

    CHECK(affine1d.jacobian(source_points).get(0, 0) ==
          first_affine1d.jacobian(coord).get(0, 0));

    CHECK(affine1d.inv_jacobian(source_points).get(0, 0) ==
          first_affine1d.inv_jacobian(coord).get(0, 0));

    check_map_ptr(first_affine1d, affine1d, affine1d_base, coord,
                  source_points);
    check_map_ptr(first_affine1d, affine1d, affine1d_base_from_inertial, coord,
                  source_points);
  }

  CHECK_FALSE(affine1d.is_identity());
  CHECK_FALSE(affine1d_base->is_identity());
  CHECK_FALSE(affine1d_base_from_inertial->is_identity());

  CHECK_FALSE(affine1d.inv_jacobian_is_time_dependent());
  CHECK_FALSE(affine1d.jacobian_is_time_dependent());
  CHECK_FALSE(affine1d_base->jacobian_is_time_dependent());
  CHECK_FALSE(affine1d_base->inv_jacobian_is_time_dependent());

  CHECK(affine1d.function_of_time_names().empty());
  CHECK(affine1d_base->function_of_time_names().empty());
  CHECK(affine1d_base_from_inertial->function_of_time_names().empty());

  using rotate2d = CoordinateMaps::Rotation<2>;

  const auto first_rotated2d = rotate2d{M_PI_4};
  const auto rotated2d =
      make_coordinate_map<Frame::BlockLogical, Frame::Grid>(first_rotated2d);
  const auto rotated2d_base =
      make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
          first_rotated2d);
  const auto rotated2d_base_inertial =
      make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
          first_rotated2d);
  const auto rotated2d_base_from_inertial =
      rotated2d_base_inertial->get_to_grid_frame();

  CHECK(rotated2d == *rotated2d_base);
  CHECK(*rotated2d_base == rotated2d);

  std::array<std::array<double, 2>, 4> coords2d{
      {{{0.1, 2.8}}, {{-8.2, 2.8}}, {{5.7, -4.9}}, {{2.9, 3.4}}}};

  for (const auto& coord : coords2d) {
    const tnsr::I<double, 2, Frame::BlockLogical> source_points{coord};

    CHECK((make_array<double, 2>(rotated2d(source_points))) ==
          first_rotated2d(coord));
    CHECK((make_array<double, 2>(
              rotated2d.inverse(tnsr::I<double, 2, Frame::Grid>{coord})
                  .value())) == first_rotated2d.inverse(coord).value());

    const auto expected_jac_inertial = first_rotated2d.jacobian(coord);
    Jacobian<double, 2, Frame::BlockLogical, Frame::Grid> expected_jac_grid{};
    REQUIRE(decltype(expected_jac_inertial)::size() ==
            decltype(expected_jac_grid)::size());
    for (size_t i = 0; i < decltype(expected_jac_inertial)::size(); ++i) {
      expected_jac_grid[i] = expected_jac_inertial[i];
    }
    CHECK(rotated2d.jacobian(source_points) == expected_jac_grid);

    const auto expected_inv_jac_inertial = first_rotated2d.inv_jacobian(coord);
    InverseJacobian<double, 2, Frame::BlockLogical, Frame::Grid>
        expected_inv_jac_grid{};
    REQUIRE(decltype(expected_inv_jac_inertial)::size() ==
            decltype(expected_inv_jac_grid)::size());
    for (size_t i = 0; i < decltype(expected_inv_jac_inertial)::size(); ++i) {
      expected_inv_jac_grid[i] = expected_inv_jac_inertial[i];
    }
    CHECK(rotated2d.inv_jacobian(source_points) == expected_inv_jac_grid);

    check_map_ptr(first_rotated2d, rotated2d, rotated2d_base, coord,
                  source_points);
    check_map_ptr(first_rotated2d, rotated2d, rotated2d_base_from_inertial,
                  coord, source_points);
  }

  CHECK_FALSE(rotated2d.is_identity());
  CHECK_FALSE(rotated2d_base->is_identity());
  CHECK_FALSE(rotated2d_base_from_inertial->is_identity());

  CHECK_FALSE(rotated2d.inv_jacobian_is_time_dependent());
  CHECK_FALSE(rotated2d.jacobian_is_time_dependent());
  CHECK_FALSE(rotated2d_base->jacobian_is_time_dependent());
  CHECK_FALSE(rotated2d_base->inv_jacobian_is_time_dependent());

  CHECK(rotated2d.function_of_time_names().empty());
  CHECK(rotated2d_base->function_of_time_names().empty());
  CHECK(rotated2d_base_from_inertial->function_of_time_names().empty());

  using rotate3d = CoordinateMaps::Rotation<3>;

  const auto first_rotated3d = rotate3d{M_PI_4, M_PI_4, M_PI_2};
  const auto rotated3d =
      make_coordinate_map<Frame::BlockLogical, Frame::Grid>(first_rotated3d);
  const auto rotated3d_base_inertial =
      make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
          first_rotated3d);
  const auto rotated3d_base =
      make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
          first_rotated3d);
  const auto rotated3d_base_from_inertial =
      rotated3d_base_inertial->get_to_grid_frame();

  CHECK(rotated3d == *rotated3d_base);
  CHECK(*rotated3d_base == rotated3d);

  std::array<std::array<double, 3>, 4> coords3d{{{{0.1, 2.8, 9.3}},
                                                 {{-8.2, 2.8, -9.7}},
                                                 {{5.7, -4.9, 8.1}},
                                                 {{2.9, 3.4, -7.8}}}};

  for (const auto& coord : coords3d) {
    const tnsr::I<double, 3, Frame::BlockLogical> source_points{
        {{coord[0], coord[1], coord[2]}}};

    CHECK((make_array<double, 3>(rotated3d(source_points))) ==
          first_rotated3d(coord));
    CHECK((make_array<double, 3>(rotated3d
                                     .inverse(tnsr::I<double, 3, Frame::Grid>{
                                         {{coord[0], coord[1], coord[2]}}})
                                     .value())) ==
          first_rotated3d.inverse(coord).value());

    const auto expected_jac_inertial = first_rotated3d.jacobian(coord);
    Jacobian<double, 3, Frame::BlockLogical, Frame::Grid> expected_jac_grid{};
    REQUIRE(decltype(expected_jac_inertial)::size() ==
            decltype(expected_jac_grid)::size());
    for (size_t i = 0; i < decltype(expected_jac_inertial)::size(); ++i) {
      expected_jac_grid[i] = expected_jac_inertial[i];
    }
    CHECK(rotated3d.jacobian(source_points) == expected_jac_grid);

    const auto expected_inv_jac_inertial = first_rotated3d.inv_jacobian(coord);
    InverseJacobian<double, 3, Frame::BlockLogical, Frame::Grid>
        expected_inv_jac_grid{};
    REQUIRE(decltype(expected_inv_jac_inertial)::size() ==
            decltype(expected_inv_jac_grid)::size());
    for (size_t i = 0; i < decltype(expected_inv_jac_inertial)::size(); ++i) {
      expected_inv_jac_grid[i] = expected_inv_jac_inertial[i];
    }
    CHECK(rotated3d.inv_jacobian(source_points) == expected_inv_jac_grid);

    check_map_ptr(first_rotated3d, rotated3d, rotated3d_base, coord,
                  source_points);
    check_map_ptr(first_rotated3d, rotated3d, rotated3d_base_from_inertial,
                  coord, source_points);
  }

  CHECK_FALSE(rotated3d.is_identity());
  CHECK_FALSE(rotated3d_base->is_identity());
  CHECK_FALSE(rotated3d_base_from_inertial->is_identity());

  CHECK_FALSE(rotated3d.inv_jacobian_is_time_dependent());
  CHECK_FALSE(rotated3d.jacobian_is_time_dependent());
  CHECK_FALSE(rotated3d_base->jacobian_is_time_dependent());
  CHECK_FALSE(rotated3d_base->inv_jacobian_is_time_dependent());

  CHECK(rotated3d.function_of_time_names().empty());
  CHECK(rotated3d_base->function_of_time_names().empty());
  CHECK(rotated3d_base_from_inertial->function_of_time_names().empty());
}

void test_coordinate_map_with_affine_map() {
  INFO("Coordinate map with affine map");
  using affine_map = CoordinateMaps::Affine;
  using affine_map_2d = CoordinateMaps::ProductOf2Maps<affine_map, affine_map>;
  using affine_map_3d =
      CoordinateMaps::ProductOf3Maps<affine_map, affine_map, affine_map>;

  constexpr size_t number_of_points_checked = 10;

  // Test 1D
  const auto map = make_coordinate_map<Frame::BlockLogical, Frame::Grid>(
      affine_map{-1.0, 1.0, 0.0, 2.3}, affine_map{0.0, 2.3, -0.5, 0.5});
  for (size_t i = 1; i < number_of_points_checked + 1; ++i) {
    const tnsr::I<double, 1, Frame::BlockLogical> source_points{2.0 / i + -1.0};
    CHECK((tnsr::I<double, 1, Frame::Grid>(1.0 / i + -0.5))[0] ==
          approx(map(source_points)[0]));
    CHECK((tnsr::I<double, 1, Frame::BlockLogical>(2.0 / i + -1.0))[0] ==
          approx(map.inverse(tnsr::I<double, 1, Frame::Grid>{1.0 / i + -0.5})
                     .value()[0]));

    const auto inv_jac = map.inv_jacobian(source_points);
    CHECK(approx(inv_jac.get(0, 0)) == 2.0);
    CHECK(approx(map.jacobian(source_points).get(0, 0)) == 0.5);
#ifdef SPECTRE_AUTODIFF
    CHECK(approx(map.inv_hessian(source_points, inv_jac).get(0, 0, 0)) == 0.0);
#endif  // SPECTRE_AUTODIFF

    const auto coords_jacs_velocity =
        map.coords_frame_velocity_jacobians(source_points);
    CHECK_ITERABLE_APPROX(std::get<0>(coords_jacs_velocity),
                          map(source_points));
    CHECK_ITERABLE_APPROX(std::get<1>(coords_jacs_velocity),
                          map.inv_jacobian(source_points));
    CHECK_ITERABLE_APPROX(std::get<2>(coords_jacs_velocity),
                          map.jacobian(source_points));
    CHECK_ITERABLE_APPROX(std::get<3>(coords_jacs_velocity),
                          (tnsr::I<double, 1, Frame::Grid>{0.0}));
  }

  // Test 2D
  const auto prod_map2d = make_coordinate_map<Frame::BlockLogical, Frame::Grid>(
      affine_map_2d{affine_map{-1.0, 1.0, 0.0, 2.0},
                    affine_map{0.0, 2.0, -0.5, 0.5}},
      affine_map_2d{affine_map{0.0, 2.0, 2.0, 6.0},
                    affine_map{-0.5, 0.5, 0.0, 8.0}});
  for (size_t i = 1; i < number_of_points_checked + 1; ++i) {
    const tnsr::I<double, 2, Frame::BlockLogical> source_points{
        {{-1.0 + 2.0 / i, 0.0 + 2.0 / i}}};
    const auto mapped_point = prod_map2d(source_points);
    const auto expected_mapped_point =
        tnsr::I<double, 2, Frame::Grid>{{{4.0 / i + 2.0, 8.0 / i + 0.0}}};
    CHECK(get<0>(expected_mapped_point) == approx(get<0>(mapped_point)));
    CHECK(get<1>(expected_mapped_point) == approx(get<1>(mapped_point)));

    const auto inv_mapped_point = prod_map2d
                                      .inverse(tnsr::I<double, 2, Frame::Grid>{
                                          {{4.0 / i + 2.0, 8.0 / i + 0.0}}})
                                      .value();
    const auto expected_inv_mapped_point =
        tnsr::I<double, 2, Frame::Grid>{{{-1.0 + 2.0 / i, 0.0 + 2.0 / i}}};
    CHECK(get<0>(expected_inv_mapped_point) ==
          approx(get<0>(inv_mapped_point)));
    CHECK(get<1>(expected_inv_mapped_point) ==
          approx(get<1>(inv_mapped_point)));

    const auto inv_jac = prod_map2d.inv_jacobian(source_points);
    CHECK(0.5 == approx(get<0, 0>(inv_jac)));
    CHECK(0.0 == approx(get<1, 0>(inv_jac)));
    CHECK(0.0 == approx(get<0, 1>(inv_jac)));
    CHECK(0.25 == approx(get<1, 1>(inv_jac)));

    const auto jac = prod_map2d.jacobian(source_points);
    CHECK(2.0 == approx(get<0, 0>(jac)));
    CHECK(0.0 == approx(get<1, 0>(jac)));
    CHECK(0.0 == approx(get<0, 1>(jac)));
    CHECK(4.0 == approx(get<1, 1>(jac)));

#ifdef SPECTRE_AUTODIFF
    auto inv_hessian = prod_map2d.inv_hessian(source_points, inv_jac);
    for (auto& component : inv_hessian) {
      CHECK(0.0 == approx(component));
    }
#endif  // SPECTRE_AUTODIFF

    const auto coords_jacs_velocity =
        prod_map2d.coords_frame_velocity_jacobians(source_points);
    CHECK_ITERABLE_APPROX(std::get<0>(coords_jacs_velocity),
                          prod_map2d(source_points));
    CHECK_ITERABLE_APPROX(std::get<1>(coords_jacs_velocity),
                          prod_map2d.inv_jacobian(source_points));
    CHECK_ITERABLE_APPROX(std::get<2>(coords_jacs_velocity),
                          prod_map2d.jacobian(source_points));
    CHECK_ITERABLE_APPROX(std::get<3>(coords_jacs_velocity),
                          (tnsr::I<double, 2, Frame::Grid>{0.0}));
  }

  // Test 3D
  const auto prod_map3d = make_coordinate_map<Frame::BlockLogical, Frame::Grid>(
      affine_map_3d{affine_map{-1.0, 1.0, 0.0, 2.0},
                    affine_map{0.0, 2.0, -0.5, 0.5},
                    affine_map{5.0, 7.0, -7.0, 7.0}},
      affine_map_3d{affine_map{0.0, 2.0, 2.0, 6.0},
                    affine_map{-0.5, 0.5, 0.0, 8.0},
                    affine_map{-7.0, 7.0, 3.0, 23.0}});

  for (size_t i = 1; i < number_of_points_checked + 1; ++i) {
    const tnsr::I<double, 3, Frame::BlockLogical> source_points{
        {{-1.0 + 2.0 / i, 0.0 + 2.0 / i, 5.0 + 2.0 / i}}};
    const auto mapped_point = prod_map3d(source_points);
    const auto expected_mapped_point = tnsr::I<double, 3, Frame::Grid>{
        {{4.0 / i + 2.0, 8.0 / i + 0.0, 3.0 + 20.0 / i}}};
    CHECK(get<0>(expected_mapped_point) == approx(get<0>(mapped_point)));
    CHECK(get<1>(expected_mapped_point) == approx(get<1>(mapped_point)));
    CHECK(get<2>(expected_mapped_point) == approx(get<2>(mapped_point)));

    const auto inv_mapped_point =
        prod_map3d
            .inverse(tnsr::I<double, 3, Frame::Grid>{
                {{4.0 / i + 2.0, 8.0 / i + 0.0, 3.0 + 20.0 / i}}})
            .value();
    const auto expected_inv_mapped_point = tnsr::I<double, 3, Frame::Grid>{
        {{-1.0 + 2.0 / i, 0.0 + 2.0 / i, 5.0 + 2.0 / i}}};
    CHECK(get<0>(expected_inv_mapped_point) ==
          approx(get<0>(inv_mapped_point)));
    CHECK(get<1>(expected_inv_mapped_point) ==
          approx(get<1>(inv_mapped_point)));
    CHECK(get<2>(expected_inv_mapped_point) ==
          approx(get<2>(inv_mapped_point)));

    const auto inv_jac = prod_map3d.inv_jacobian(source_points);
    CHECK(0.5 == approx(get<0, 0>(inv_jac)));
    CHECK(0.0 == approx(get<1, 0>(inv_jac)));
    CHECK(0.0 == approx(get<0, 1>(inv_jac)));
    CHECK(0.25 == approx(get<1, 1>(inv_jac)));
    CHECK(0.0 == approx(get<0, 2>(inv_jac)));
    CHECK(0.0 == approx(get<1, 2>(inv_jac)));
    CHECK(0.0 == approx(get<2, 0>(inv_jac)));
    CHECK(0.0 == approx(get<2, 1>(inv_jac)));
    CHECK(0.1 == approx(get<2, 2>(inv_jac)));

    const auto jac = prod_map3d.jacobian(source_points);
    CHECK(2.0 == approx(get<0, 0>(jac)));
    CHECK(0.0 == approx(get<1, 0>(jac)));
    CHECK(0.0 == approx(get<0, 1>(jac)));
    CHECK(4.0 == approx(get<1, 1>(jac)));
    CHECK(0.0 == approx(get<0, 2>(jac)));
    CHECK(0.0 == approx(get<1, 2>(jac)));
    CHECK(0.0 == approx(get<2, 0>(jac)));
    CHECK(0.0 == approx(get<2, 1>(jac)));
    CHECK(10.0 == approx(get<2, 2>(jac)));

#ifdef SPECTRE_AUTODIFF
    auto inv_hessian = prod_map3d.inv_hessian(source_points, inv_jac);
    for (auto& component : inv_hessian) {
      CHECK(0.0 == approx(component));
    }
#endif  // SPECTRE_AUTODIFF

    const auto coords_jacs_velocity =
        prod_map3d.coords_frame_velocity_jacobians(source_points);
    CHECK_ITERABLE_APPROX(std::get<0>(coords_jacs_velocity),
                          prod_map3d(source_points));
    CHECK_ITERABLE_APPROX(std::get<1>(coords_jacs_velocity),
                          prod_map3d.inv_jacobian(source_points));
    CHECK_ITERABLE_APPROX(std::get<2>(coords_jacs_velocity),
                          prod_map3d.jacobian(source_points));
    CHECK_ITERABLE_APPROX(std::get<3>(coords_jacs_velocity),
                          (tnsr::I<double, 3, Frame::Grid>{0.0}));
  }
}

void test_coordinate_map_with_rotation_map() {
  INFO("Coordinate map with rotation map");
  using rotate2d = CoordinateMaps::Rotation<2>;
  using rotate3d = CoordinateMaps::Rotation<3>;

  // No 1D test because it would just the be affine map test

  // Test 2D
  const auto double_rotated2d =
      make_coordinate_map<Frame::BlockLogical, Frame::Grid>(rotate2d{M_PI_4},
                                                            rotate2d{M_PI_2});
  const auto first_rotated2d = rotate2d{M_PI_4};
  const auto second_rotated2d = rotate2d{M_PI_2};

  std::array<std::array<double, 2>, 4> coords2d{
      {{{0.1, 2.8}}, {{-8.2, 2.8}}, {{5.7, -4.9}}, {{2.9, 3.4}}}};

  for (size_t i = 0; i < coords2d.size(); ++i) {
    INFO(i);
    const auto coord = gsl::at(coords2d, i);
    const tnsr::I<double, 2, Frame::BlockLogical> source_points{
        {{coord[0], coord[1]}}};

    CHECK((make_array<double, 2>(double_rotated2d(source_points))) ==
          second_rotated2d(first_rotated2d(coord)));
    CHECK((make_array<double, 2>(double_rotated2d
                                     .inverse(tnsr::I<double, 2, Frame::Grid>{
                                         {{coord[0], coord[1]}}})
                                     .value())) ==
          first_rotated2d.inverse(second_rotated2d.inverse(coord).value())
              .value());

    const auto jac = double_rotated2d.jacobian(source_points);
    const auto expected_jac = compose_jacobians(
        first_rotated2d, second_rotated2d, gsl::at(coords2d, i));
    CHECK_ITERABLE_APPROX(jac, expected_jac);

    const auto inv_jac = double_rotated2d.inv_jacobian(source_points);
    const auto expected_inv_jac = compose_inv_jacobians(
        first_rotated2d, second_rotated2d, gsl::at(coords2d, i));
    CHECK_ITERABLE_APPROX(inv_jac, expected_inv_jac);

#ifdef SPECTRE_AUTODIFF
    auto inv_hessian = double_rotated2d.inv_hessian(source_points, inv_jac);
    for (auto& component : inv_hessian) {
      CHECK(0.0 == approx(component));
    }
#endif  // SPECTRE_AUTODIFF

    const auto coords_jacs_velocity =
        double_rotated2d.coords_frame_velocity_jacobians(source_points);
    CHECK_ITERABLE_APPROX(std::get<0>(coords_jacs_velocity),
                          double_rotated2d(source_points));
    CHECK_ITERABLE_APPROX(std::get<1>(coords_jacs_velocity),
                          double_rotated2d.inv_jacobian(source_points));
    CHECK_ITERABLE_APPROX(std::get<2>(coords_jacs_velocity),
                          double_rotated2d.jacobian(source_points));
    CHECK_ITERABLE_APPROX(std::get<3>(coords_jacs_velocity),
                          (tnsr::I<double, 2, Frame::Grid>{0.0}));
  }

  // Test 3D
  const auto double_rotated3d =
      make_coordinate_map<Frame::BlockLogical, Frame::Grid>(
          rotate3d{M_PI_4, M_PI_4, M_PI_2}, rotate3d{M_PI_2, M_PI_4, M_PI_4});
  const auto first_rotated3d = rotate3d{M_PI_4, M_PI_4, M_PI_2};
  const auto second_rotated3d = rotate3d{M_PI_2, M_PI_4, M_PI_4};

  std::array<std::array<double, 3>, 4> coords3d{{{{0.1, 2.8, 9.3}},
                                                 {{-8.2, 2.8, -9.7}},
                                                 {{5.7, -4.9, 8.1}},
                                                 {{2.9, 3.4, -7.8}}}};

  for (size_t i = 0; i < coords3d.size(); ++i) {
    INFO(i);
    const auto coord = gsl::at(coords3d, i);
    const tnsr::I<double, 3, Frame::BlockLogical> source_points{
        {{coord[0], coord[1], coord[2]}}};

    CHECK((make_array<double, 3>(double_rotated3d(source_points))) ==
          second_rotated3d(first_rotated3d(coord)));
    CHECK((make_array<double, 3>(double_rotated3d
                                     .inverse(tnsr::I<double, 3, Frame::Grid>{
                                         {{coord[0], coord[1], coord[2]}}})
                                     .value())) ==
          first_rotated3d.inverse(second_rotated3d.inverse(coord).value())
              .value());

    const auto jac = double_rotated3d.jacobian(source_points);
    const auto expected_jac = compose_jacobians(
        first_rotated3d, second_rotated3d, gsl::at(coords3d, i));
    CHECK_ITERABLE_APPROX(jac, expected_jac);

    const auto inv_jac = double_rotated3d.inv_jacobian(source_points);
    const auto expected_inv_jac = compose_inv_jacobians(
        first_rotated3d, second_rotated3d, gsl::at(coords3d, i));
    CHECK_ITERABLE_APPROX(inv_jac, expected_inv_jac);

#ifdef SPECTRE_AUTODIFF
    auto inv_hessian = double_rotated3d.inv_hessian(source_points, inv_jac);
    for (auto& component : inv_hessian) {
      CHECK(0.0 == approx(component));
    }
#endif  // SPECTRE_AUTODIFF

    const auto coords_jacs_velocity =
        double_rotated3d.coords_frame_velocity_jacobians(source_points);
    CHECK_ITERABLE_APPROX(std::get<0>(coords_jacs_velocity),
                          double_rotated3d(source_points));
    CHECK_ITERABLE_APPROX(std::get<1>(coords_jacs_velocity),
                          double_rotated3d.inv_jacobian(source_points));
    CHECK_ITERABLE_APPROX(std::get<2>(coords_jacs_velocity),
                          double_rotated3d.jacobian(source_points));
    CHECK_ITERABLE_APPROX(std::get<3>(coords_jacs_velocity),
                          (tnsr::I<double, 3, Frame::Grid>{0.0}));
  }

  // Check inequivalence operator
  CHECK_FALSE(double_rotated3d != double_rotated3d);
  test_serialization(double_rotated3d);
}

void test_coordinate_map_with_rotation_map_datavector() {
  INFO("Coordinate map with rotation map datavector");
  using rotate2d = CoordinateMaps::Rotation<2>;
  using rotate3d = CoordinateMaps::Rotation<3>;

  // No 1D test because it would just the be affine map test

  // Test 2D
  {
    const auto double_rotated2d =
        make_coordinate_map<Frame::BlockLogical, Frame::Grid>(rotate2d{M_PI_4},
                                                              rotate2d{M_PI_2});
    const auto first_rotated2d = rotate2d{M_PI_4};
    const auto second_rotated2d = rotate2d{M_PI_2};

    const tnsr::I<DataVector, 2, Frame::BlockLogical> coords2d{
        {{DataVector{0.1, -8.2, 5.7, 2.9}, DataVector{2.8, 2.8, -4.9, 3.4}}}};
    const tnsr::I<DataVector, 2, Frame::Grid> coords2d_grid{
        {{DataVector{0.1, -8.2, 5.7, 2.9}, DataVector{2.8, 2.8, -4.9, 3.4}}}};
    const auto coords2d_array = make_array<DataVector, 2>(coords2d);

    CHECK((make_array<DataVector, 2>(double_rotated2d(coords2d))) ==
          second_rotated2d(first_rotated2d(coords2d_array)));

    const auto jac = double_rotated2d.jacobian(coords2d);
    const auto expected_jac =
        compose_jacobians(first_rotated2d, second_rotated2d, coords2d_array);
    CHECK_ITERABLE_APPROX(jac, expected_jac);

    const auto inv_jac = double_rotated2d.inv_jacobian(coords2d);
    const auto expected_inv_jac = compose_inv_jacobians(
        first_rotated2d, second_rotated2d, coords2d_array);
    CHECK_ITERABLE_APPROX(inv_jac, expected_inv_jac);

#ifdef SPECTRE_AUTODIFF
    const DataVector expected_zero{get<0>(coords2d).size(), 0.0};
    auto inv_hessian = double_rotated2d.inv_hessian(coords2d, inv_jac);
    for (auto& component : inv_hessian) {
      CHECK_ITERABLE_APPROX(component, expected_zero);
    }
#endif  // SPECTRE_AUTODIFF

    const auto coords_jacs_velocity =
        double_rotated2d.coords_frame_velocity_jacobians(coords2d);
    CHECK_ITERABLE_APPROX(std::get<0>(coords_jacs_velocity),
                          double_rotated2d(coords2d));
    CHECK_ITERABLE_APPROX(std::get<1>(coords_jacs_velocity),
                          double_rotated2d.inv_jacobian(coords2d));
    CHECK_ITERABLE_APPROX(std::get<2>(coords_jacs_velocity),
                          double_rotated2d.jacobian(coords2d));
    CHECK_ITERABLE_APPROX(std::get<3>(coords_jacs_velocity),
                          (tnsr::I<DataVector, 2, Frame::Grid>{
                              DataVector{coords2d.get(0).size(), 0.0}}));
  }

  // Test 3D
  {
    const auto first_rotated3d = rotate3d{M_PI_4, M_PI_4, M_PI_2};
    const auto second_rotated3d = rotate3d{M_PI_2, M_PI_4, M_PI_4};
    const auto double_rotated3d_full =
        make_coordinate_map<Frame::BlockLogical, Frame::Grid>(first_rotated3d,
                                                              second_rotated3d);
    const auto double_rotated3d_base =
        make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
            first_rotated3d, second_rotated3d);
    const auto& double_rotated3d = *double_rotated3d_base;

    CHECK(double_rotated3d_full == double_rotated3d);

    const auto different_rotated3d_base =
        make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
            second_rotated3d, first_rotated3d);
    CHECK(*different_rotated3d_base == *different_rotated3d_base);
    CHECK(*different_rotated3d_base != double_rotated3d);

    const tnsr::I<DataVector, 3, Frame::BlockLogical> coords3d{
        {{DataVector{0.1, -8.2, 5.7, 2.9}, DataVector{2.8, 2.8, -4.9, 3.4},
          DataVector{9.3, -9.7, 8.1, -7.8}}}};
    const tnsr::I<DataVector, 3, Frame::Grid> coords3d_grid{
        {{DataVector{0.1, -8.2, 5.7, 2.9}, DataVector{2.8, 2.8, -4.9, 3.4},
          DataVector{9.3, -9.7, 8.1, -7.8}}}};
    const auto coords3d_array = make_array<DataVector, 3>(coords3d);

    CHECK((make_array<DataVector, 3>(double_rotated3d(coords3d))) ==
          second_rotated3d(first_rotated3d(coords3d_array)));

    const auto jac = double_rotated3d.jacobian(coords3d);
    const auto expected_jac =
        compose_jacobians(first_rotated3d, second_rotated3d, coords3d_array);
    CHECK_ITERABLE_APPROX(jac, expected_jac);

    const auto inv_jac = double_rotated3d.inv_jacobian(coords3d);
    const auto expected_inv_jac = compose_inv_jacobians(
        first_rotated3d, second_rotated3d, coords3d_array);
    CHECK_ITERABLE_APPROX(inv_jac, expected_inv_jac);

#ifdef SPECTRE_AUTODIFF
    const DataVector expected_zero{get<0>(coords3d).size(), 0.0};
    auto inv_hessian = double_rotated3d.inv_hessian(coords3d, inv_jac);
    for (auto& component : inv_hessian) {
      CHECK_ITERABLE_APPROX(component, expected_zero);
    }
#endif  // SPECTRE_AUTODIFF

    // Check inequivalence operator
    CHECK_FALSE(double_rotated3d_full != double_rotated3d_full);
    test_serialization(double_rotated3d_full);

    const auto coords_jacs_velocity =
        double_rotated3d.coords_frame_velocity_jacobians(coords3d);
    CHECK_ITERABLE_APPROX(std::get<0>(coords_jacs_velocity),
                          double_rotated3d(coords3d));
    CHECK_ITERABLE_APPROX(std::get<1>(coords_jacs_velocity),
                          double_rotated3d.inv_jacobian(coords3d));
    CHECK_ITERABLE_APPROX(std::get<2>(coords_jacs_velocity),
                          double_rotated3d.jacobian(coords3d));
    CHECK_ITERABLE_APPROX(std::get<3>(coords_jacs_velocity),
                          (tnsr::I<DataVector, 3, Frame::Grid>{
                              DataVector{coords3d.get(0).size(), 0.0}}));
  }
}

void test_coordinate_map_with_rotation_wedge() {
  INFO("Coordinate map with rotation wedge");
  using Rotate = CoordinateMaps::Rotation<2>;
  using Wedge2D = CoordinateMaps::Wedge<2>;

  const auto first_map = Rotate(2.0);
  const auto second_map =
      Wedge2D(3.0, 7.0, 0.0, 1.0,
              OrientationMap<2>{std::array<Direction<2>, 2>{
                  {Direction<2>::lower_xi(), Direction<2>::lower_eta()}}},
              false);

  const auto composed_map =
      make_coordinate_map<Frame::BlockLogical, Frame::Grid>(first_map,
                                                            second_map);

  const std::array<double, 2> test_point_array{{0.1, 0.8}};
  const tnsr::I<double, 2, Frame::BlockLogical> test_point_vector(
      test_point_array);

  const auto mapped_point_array = second_map(first_map(test_point_array));
  const auto mapped_point_vector = composed_map(test_point_vector);
  CHECK((make_array<double, 2>(mapped_point_vector)) == mapped_point_array);

  const auto jac = composed_map.jacobian(test_point_vector);
  const auto expected_jac =
      compose_jacobians(first_map, second_map, test_point_array);
  CHECK_ITERABLE_APPROX(jac, expected_jac);

  const auto inv_jac = composed_map.inv_jacobian(test_point_vector);
  const auto expected_inv_jac =
      compose_inv_jacobians(first_map, second_map, test_point_array);
  CHECK_ITERABLE_APPROX(inv_jac, expected_inv_jac);

#ifdef SPECTRE_AUTODIFF
  const auto inv_hessian = composed_map.inv_hessian(test_point_vector, inv_jac);

  const auto alt_inv_hessian =
      inv_hessian_helper(composed_map, test_point_vector);

  CHECK_ITERABLE_APPROX(inv_hessian, alt_inv_hessian);
  for (auto& component : inv_hessian) {
    CHECK_FALSE(0.0 == approx(component));
  }
#endif  // SPECTRE_AUTODIFF

  const auto coords_jacs_velocity =
      composed_map.coords_frame_velocity_jacobians(test_point_vector);
  CHECK_ITERABLE_APPROX(std::get<0>(coords_jacs_velocity),
                        composed_map(test_point_vector));
  CHECK_ITERABLE_APPROX(std::get<1>(coords_jacs_velocity),
                        composed_map.inv_jacobian(test_point_vector));
  CHECK_ITERABLE_APPROX(std::get<2>(coords_jacs_velocity),
                        composed_map.jacobian(test_point_vector));
  CHECK_ITERABLE_APPROX(std::get<3>(coords_jacs_velocity),
                        (tnsr::I<double, 2, Frame::Grid>{0.0}));
}

void test_make_vector_coordinate_map_base() {
  INFO("Make vector coordinate map base");
  using Affine = CoordinateMaps::Affine;
  using Affine2D = CoordinateMaps::ProductOf2Maps<Affine, Affine>;

  const auto affine1d = make_coordinate_map<Frame::BlockLogical, Frame::Grid>(
      Affine{-1.0, 1.0, 2.0, 8.0});
  const auto affine1d_base =
      make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
          Affine{-1.0, 1.0, 2.0, 8.0});
  const auto vector_of_affine1d =
      make_vector_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
          Affine{-1.0, 1.0, 2.0, 8.0});

  CHECK(affine1d == *affine1d_base);
  CHECK(*affine1d_base == affine1d);
  CHECK(affine1d == *(vector_of_affine1d[0]));
  CHECK(*(vector_of_affine1d[0]) == affine1d);

  using Wedge2DMap = CoordinateMaps::Wedge<2>;
  const auto upper_xi_wedge =
      Wedge2DMap{1.0,
                 2.0,
                 0.0,
                 1.0,
                 OrientationMap<2>{std::array<Direction<2>, 2>{
                     {Direction<2>::upper_xi(), Direction<2>::upper_eta()}}},
                 true};
  const auto upper_eta_wedge =
      Wedge2DMap{1.0,
                 2.0,
                 0.0,
                 1.0,
                 OrientationMap<2>{std::array<Direction<2>, 2>{
                     {Direction<2>::upper_eta(), Direction<2>::lower_xi()}}},
                 true};
  const auto lower_xi_wedge =
      Wedge2DMap{1.0,
                 2.0,
                 0.0,
                 1.0,
                 OrientationMap<2>{std::array<Direction<2>, 2>{
                     {Direction<2>::lower_xi(), Direction<2>::lower_eta()}}},
                 true};
  const auto lower_eta_wedge =
      Wedge2DMap{1.0,
                 2.0,
                 0.0,
                 1.0,
                 OrientationMap<2>{std::array<Direction<2>, 2>{
                     {Direction<2>::lower_eta(), Direction<2>::upper_xi()}}},
                 true};
  const auto vector_of_wedges =
      make_vector_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
          Wedge2DMap{
              1.0, 2.0, 0.0, 1.0,
              OrientationMap<2>{std::array<Direction<2>, 2>{
                  {Direction<2>::upper_xi(), Direction<2>::upper_eta()}}},
              true},
          Wedge2DMap{
              1.0, 2.0, 0.0, 1.0,
              OrientationMap<2>{std::array<Direction<2>, 2>{
                  {Direction<2>::upper_eta(), Direction<2>::lower_xi()}}},
              true},
          Wedge2DMap{
              1.0, 2.0, 0.0, 1.0,
              OrientationMap<2>{std::array<Direction<2>, 2>{
                  {Direction<2>::lower_xi(), Direction<2>::lower_eta()}}},
              true},
          Wedge2DMap{
              1.0, 2.0, 0.0, 1.0,
              OrientationMap<2>{std::array<Direction<2>, 2>{
                  {Direction<2>::lower_eta(), Direction<2>::upper_xi()}}},
              true});

  CHECK(make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
            upper_xi_wedge) == *(vector_of_wedges[0]));
  CHECK(make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
            upper_eta_wedge) == *(vector_of_wedges[1]));
  CHECK(make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
            lower_xi_wedge) == *(vector_of_wedges[2]));
  CHECK(make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
            lower_eta_wedge) == *(vector_of_wedges[3]));
  CHECK(*make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            upper_xi_wedge) == *(vector_of_wedges[0]));
  CHECK(*make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            upper_eta_wedge) == *(vector_of_wedges[1]));
  CHECK(*make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            lower_xi_wedge) == *(vector_of_wedges[2]));
  CHECK(*make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            lower_eta_wedge) == *(vector_of_wedges[3]));

  const auto wedges = std::vector<Wedge2DMap>{upper_xi_wedge, upper_eta_wedge,
                                              lower_xi_wedge, lower_eta_wedge};
  const auto vector_of_wedges2 =
      make_vector_coordinate_map_base<Frame::BlockLogical, Frame::Inertial, 2>(
          wedges);
  CHECK(make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
            upper_xi_wedge) == *(vector_of_wedges2[0]));
  CHECK(make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
            upper_eta_wedge) == *(vector_of_wedges2[1]));
  CHECK(make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
            lower_xi_wedge) == *(vector_of_wedges2[2]));
  CHECK(make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
            lower_eta_wedge) == *(vector_of_wedges2[3]));
  CHECK(*make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            upper_xi_wedge) == *(vector_of_wedges2[0]));
  CHECK(*make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            upper_eta_wedge) == *(vector_of_wedges2[1]));
  CHECK(*make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            lower_xi_wedge) == *(vector_of_wedges2[2]));
  CHECK(*make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            lower_eta_wedge) == *(vector_of_wedges2[3]));

  const auto translation =
      Affine2D{Affine{-1.0, 1.0, -1.0, 1.0}, Affine{-1.0, 1.0, 0.0, 2.0}};
  const auto vector_of_translated_wedges =
      make_vector_coordinate_map_base<Frame::BlockLogical, Frame::Inertial, 2>(
          wedges, translation);

  const auto translated_upper_xi_wedge =
      make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
          Wedge2DMap{
              1.0, 2.0, 0.0, 1.0,
              OrientationMap<2>{std::array<Direction<2>, 2>{
                  {Direction<2>::upper_xi(), Direction<2>::upper_eta()}}},
              true},
          translation);
  const auto translated_upper_eta_wedge =
      make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
          Wedge2DMap{
              1.0, 2.0, 0.0, 1.0,
              OrientationMap<2>{std::array<Direction<2>, 2>{
                  {Direction<2>::upper_eta(), Direction<2>::lower_xi()}}},
              true},
          translation);
  const auto translated_lower_xi_wedge =
      make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
          Wedge2DMap{
              1.0, 2.0, 0.0, 1.0,
              OrientationMap<2>{std::array<Direction<2>, 2>{
                  {Direction<2>::lower_xi(), Direction<2>::lower_eta()}}},
              true},
          translation);
  const auto translated_lower_eta_wedge =
      make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
          Wedge2DMap{
              1.0, 2.0, 0.0, 1.0,
              OrientationMap<2>{std::array<Direction<2>, 2>{
                  {Direction<2>::lower_eta(), Direction<2>::upper_xi()}}},
              true},
          translation);
  const auto translated_upper_xi_wedge_base =
      make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
          Wedge2DMap{
              1.0, 2.0, 0.0, 1.0,
              OrientationMap<2>{std::array<Direction<2>, 2>{
                  {Direction<2>::upper_xi(), Direction<2>::upper_eta()}}},
              true},
          translation);
  const auto translated_upper_eta_wedge_base =
      make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
          Wedge2DMap{
              1.0, 2.0, 0.0, 1.0,
              OrientationMap<2>{std::array<Direction<2>, 2>{
                  {Direction<2>::upper_eta(), Direction<2>::lower_xi()}}},
              true},
          translation);
  const auto translated_lower_xi_wedge_base =
      make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
          Wedge2DMap{
              1.0, 2.0, 0.0, 1.0,
              OrientationMap<2>{std::array<Direction<2>, 2>{
                  {Direction<2>::lower_xi(), Direction<2>::lower_eta()}}},
              true},
          translation);
  const auto translated_lower_eta_wedge_base =
      make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
          Wedge2DMap{
              1.0, 2.0, 0.0, 1.0,
              OrientationMap<2>{std::array<Direction<2>, 2>{
                  {Direction<2>::lower_eta(), Direction<2>::upper_xi()}}},
              true},
          translation);

  CHECK(translated_upper_xi_wedge == *(vector_of_translated_wedges[0]));
  CHECK(translated_upper_eta_wedge == *(vector_of_translated_wedges[1]));
  CHECK(translated_lower_xi_wedge == *(vector_of_translated_wedges[2]));
  CHECK(translated_lower_eta_wedge == *(vector_of_translated_wedges[3]));
  CHECK(*translated_upper_xi_wedge_base == *(vector_of_translated_wedges[0]));
  CHECK(*translated_upper_eta_wedge_base == *(vector_of_translated_wedges[1]));
  CHECK(*translated_lower_xi_wedge_base == *(vector_of_translated_wedges[2]));
  CHECK(*translated_lower_eta_wedge_base == *(vector_of_translated_wedges[3]));
}

void test_coordinate_maps_are_identity() {
  INFO("Coordinate maps are identity");
  const auto giant_identity_map =
      make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
          CoordinateMaps::Identity<3>{},
          CoordinateMaps::BulgedCube{sqrt(3.0), 0.0, false},
          CoordinateMaps::DiscreteRotation<3>{
              OrientationMap<3>::create_aligned()},
          CoordinateMaps::EquatorialCompression{1.0},
          CoordinateMaps::Frustum{
              std::array<std::array<double, 2>, 4>{
                  {{{-1.0, -1.0}}, {{1.0, 1.0}}, {{-1.0, -1.0}}, {{1.0, 1.0}}}},
              -1.0, 1.0, OrientationMap<3>::create_aligned(), false},
          CoordinateMaps::ProductOf3Maps<CoordinateMaps::Affine,
                                         CoordinateMaps::Affine,
                                         CoordinateMaps::Affine>{
              CoordinateMaps::Affine{-1.0, 1.0, -1.0, 1.0},
              CoordinateMaps::Affine{-1.0, 1.0, -1.0, 1.0},
              CoordinateMaps::Affine{-1.0, 1.0, -1.0, 1.0}},
          CoordinateMaps::Rotation<3>{0.0, 0.0, 0.0},
          CoordinateMaps::SpecialMobius{0.0});
  const std::unique_ptr<
      CoordinateMapBase<Frame::BlockLogical, Frame::Inertial, 3>>
      giant_identity_map_base =
          std::make_unique<std::decay_t<decltype(giant_identity_map)>>(
              giant_identity_map);
  test_serialization(giant_identity_map);

  CHECK(giant_identity_map.is_identity());
  CHECK(giant_identity_map_base->is_identity());

  CHECK_FALSE(giant_identity_map.inv_jacobian_is_time_dependent());
  CHECK_FALSE(giant_identity_map.jacobian_is_time_dependent());
  CHECK_FALSE(giant_identity_map_base->inv_jacobian_is_time_dependent());
  CHECK_FALSE(giant_identity_map_base->jacobian_is_time_dependent());

  CHECK(giant_identity_map.function_of_time_names().empty());
  CHECK(giant_identity_map_base->function_of_time_names().empty());

  const auto wedge = make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
      CoordinateMaps::Wedge<3>(0.2, 4.0, 0.0, 1.0,
                               OrientationMap<3>::create_aligned(), true));
  const auto wedge_composed_with_giant_identity =
      make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
          CoordinateMaps::Wedge<3>(0.2, 4.0, 0.0, 1.0,
                                   OrientationMap<3>::create_aligned(), true),
          CoordinateMaps::Identity<3>{},
          CoordinateMaps::BulgedCube{sqrt(3.0), 0.0, false},
          CoordinateMaps::DiscreteRotation<3>{
              OrientationMap<3>::create_aligned()},
          CoordinateMaps::EquatorialCompression{1.0},
          CoordinateMaps::Frustum{
              std::array<std::array<double, 2>, 4>{
                  {{{-1.0, -1.0}}, {{1.0, 1.0}}, {{-1.0, -1.0}}, {{1.0, 1.0}}}},
              -1.0, 1.0, OrientationMap<3>::create_aligned(), false},
          CoordinateMaps::ProductOf3Maps<CoordinateMaps::Affine,
                                         CoordinateMaps::Affine,
                                         CoordinateMaps::Affine>{
              CoordinateMaps::Affine{-1.0, 1.0, -1.0, 1.0},
              CoordinateMaps::Affine{-1.0, 1.0, -1.0, 1.0},
              CoordinateMaps::Affine{-1.0, 1.0, -1.0, 1.0}},
          CoordinateMaps::Rotation<3>{0.0, 0.0, 0.0},
          CoordinateMaps::SpecialMobius{0.0});

  CHECK_FALSE(wedge.is_identity());
  CHECK_FALSE(wedge_composed_with_giant_identity.is_identity());

  CHECK_FALSE(wedge.inv_jacobian_is_time_dependent());
  CHECK_FALSE(wedge.jacobian_is_time_dependent());
  CHECK_FALSE(
      wedge_composed_with_giant_identity.inv_jacobian_is_time_dependent());
  CHECK_FALSE(wedge_composed_with_giant_identity.jacobian_is_time_dependent());

  for (size_t i = 1; i < 11; ++i) {
    const auto source_point = tnsr::I<double, 3, Frame::BlockLogical>{
        {{-1.0 + 2.0 / i, -1.0 + 2.0 / i, -1.0 + 2.0 / i}}};
    const auto mapped_point = tnsr::I<double, 3, Frame::Inertial>{
        {{-1.0 + 2.0 / i, -1.0 + 2.0 / i, -1.0 + 2.0 / i}}};
    CHECK(get<0>(mapped_point) == get<0>(giant_identity_map(source_point)));
    CHECK(get<1>(mapped_point) == get<1>(giant_identity_map(source_point)));
    CHECK(get<2>(mapped_point) == get<2>(giant_identity_map(source_point)));
    CHECK(get<0>(source_point) ==
          get<0>(giant_identity_map.inverse(mapped_point).value()));
    CHECK(get<1>(source_point) ==
          get<1>(giant_identity_map.inverse(mapped_point).value()));
    CHECK(get<2>(source_point) ==
          get<2>(giant_identity_map.inverse(mapped_point).value()));
    const auto wedge_mapped_point = wedge(source_point);
    CHECK(get<0>(wedge_mapped_point) ==
          get<0>(wedge_composed_with_giant_identity(source_point)));
    CHECK(get<1>(wedge_mapped_point) ==
          get<1>(wedge_composed_with_giant_identity(source_point)));
    CHECK(get<2>(wedge_mapped_point) ==
          get<2>(wedge_composed_with_giant_identity(source_point)));
    CHECK(get<0>(wedge.inverse(wedge_mapped_point).value()) ==
          get<0>(wedge_composed_with_giant_identity.inverse(wedge_mapped_point)
                     .value()));
    CHECK(get<1>(wedge.inverse(wedge_mapped_point).value()) ==
          get<1>(wedge_composed_with_giant_identity.inverse(wedge_mapped_point)
                     .value()));
    CHECK(get<2>(wedge.inverse(wedge_mapped_point).value()) ==
          get<2>(wedge_composed_with_giant_identity.inverse(wedge_mapped_point)
                     .value()));

    const auto inv_jac = giant_identity_map.inv_jacobian(source_point);
    CHECK(1.0 == approx(get<0, 0>(inv_jac)));
    CHECK(0.0 == approx(get<1, 0>(inv_jac)));
    CHECK(0.0 == approx(get<2, 0>(inv_jac)));
    CHECK(0.0 == approx(get<0, 1>(inv_jac)));
    CHECK(1.0 == approx(get<1, 1>(inv_jac)));
    CHECK(0.0 == approx(get<2, 1>(inv_jac)));
    CHECK(0.0 == approx(get<0, 2>(inv_jac)));
    CHECK(0.0 == approx(get<1, 2>(inv_jac)));
    CHECK(1.0 == approx(get<2, 2>(inv_jac)));
    const auto jac = giant_identity_map.jacobian(source_point);
    CHECK(1.0 == approx(get<0, 0>(jac)));
    CHECK(0.0 == approx(get<1, 0>(jac)));
    CHECK(0.0 == approx(get<2, 0>(jac)));
    CHECK(0.0 == approx(get<0, 1>(jac)));
    CHECK(1.0 == approx(get<1, 1>(jac)));
    CHECK(0.0 == approx(get<2, 1>(jac)));
    CHECK(0.0 == approx(get<0, 2>(jac)));
    CHECK(0.0 == approx(get<1, 2>(jac)));
    CHECK(1.0 == approx(get<2, 2>(jac)));

    const auto wedge_1_jac = wedge.jacobian(source_point);
    const auto wedge_2_jac =
        wedge_composed_with_giant_identity.jacobian(source_point);

    CHECK(get<0, 0>(wedge_1_jac) == get<0, 0>(wedge_2_jac));
    CHECK(get<1, 0>(wedge_1_jac) == get<1, 0>(wedge_2_jac));
    CHECK(get<2, 0>(wedge_1_jac) == get<2, 0>(wedge_2_jac));
    CHECK(get<0, 0>(wedge_1_jac) == get<0, 0>(wedge_2_jac));
    CHECK(get<1, 0>(wedge_1_jac) == get<1, 0>(wedge_2_jac));
    CHECK(get<2, 0>(wedge_1_jac) == get<2, 0>(wedge_2_jac));
    CHECK(get<0, 0>(wedge_1_jac) == get<0, 0>(wedge_2_jac));
    CHECK(get<1, 0>(wedge_1_jac) == get<1, 0>(wedge_2_jac));
    CHECK(get<2, 0>(wedge_1_jac) == get<2, 0>(wedge_2_jac));

    const auto wedge_1_jac_inv = wedge.inv_jacobian(source_point);
    const auto wedge_2_jac_inv =
        wedge_composed_with_giant_identity.inv_jacobian(source_point);
    CHECK(get<0, 0>(wedge_1_jac_inv) == get<0, 0>(wedge_2_jac_inv));
    CHECK(get<1, 0>(wedge_1_jac_inv) == get<1, 0>(wedge_2_jac_inv));
    CHECK(get<2, 0>(wedge_1_jac_inv) == get<2, 0>(wedge_2_jac_inv));
    CHECK(get<0, 0>(wedge_1_jac_inv) == get<0, 0>(wedge_2_jac_inv));
    CHECK(get<1, 0>(wedge_1_jac_inv) == get<1, 0>(wedge_2_jac_inv));
    CHECK(get<2, 0>(wedge_1_jac_inv) == get<2, 0>(wedge_2_jac_inv));
    CHECK(get<0, 0>(wedge_1_jac_inv) == get<0, 0>(wedge_2_jac_inv));
    CHECK(get<1, 0>(wedge_1_jac_inv) == get<1, 0>(wedge_2_jac_inv));
    CHECK(get<2, 0>(wedge_1_jac_inv) == get<2, 0>(wedge_2_jac_inv));

    const auto coords_jacs_velocity =
        wedge_composed_with_giant_identity.coords_frame_velocity_jacobians(
            source_point);
    CHECK_ITERABLE_APPROX(std::get<0>(coords_jacs_velocity),
                          wedge_composed_with_giant_identity(source_point));
    CHECK_ITERABLE_APPROX(
        std::get<1>(coords_jacs_velocity),
        wedge_composed_with_giant_identity.inv_jacobian(source_point));
    CHECK_ITERABLE_APPROX(
        std::get<2>(coords_jacs_velocity),
        wedge_composed_with_giant_identity.jacobian(source_point));
    CHECK_ITERABLE_APPROX(std::get<3>(coords_jacs_velocity),
                          (tnsr::I<double, 3, Frame::Inertial>{0.0}));
  }
}

void test_time_dependent_map() {
  INFO("Time dependent CoordinateMap");
  // define vars for FunctionOfTime::PiecewisePolynomial f(t) = t**2.
  const double initial_time = -1.;
  const double final_time = 4.4;
  constexpr size_t deriv_order = 3;

  const std::array<DataVector, deriv_order + 1> init_func{
      {{1.0}, {-2.0}, {2.0}, {0.0}}};
  using Polynomial = domain::FunctionsOfTime::PiecewisePolynomial<deriv_order>;
  std::unordered_map<std::string,
                     std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>>
      functions_of_time{};
  functions_of_time["Translation"] =
      std::make_unique<Polynomial>(initial_time, init_func, final_time);

  const CoordinateMaps::TimeDependent::Translation<1> trans_map{"Translation"};

  // affine(x) = 1.5 * x + 5.5
  domain::CoordinateMaps::Affine affine_map{-1., 1., 4., 7.};

  const auto time_dependent_map_first =
      make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(trans_map,
                                                                affine_map);
  const auto time_dependent_map_second =
      make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(affine_map,
                                                                trans_map);

  CHECK(time_dependent_map_first.inv_jacobian_is_time_dependent());
  CHECK(time_dependent_map_first.jacobian_is_time_dependent());
  CHECK(time_dependent_map_second.inv_jacobian_is_time_dependent());
  CHECK(time_dependent_map_second.jacobian_is_time_dependent());

  CHECK(time_dependent_map_first.function_of_time_names().count(
            "Translation") == 1);
  CHECK(time_dependent_map_second.function_of_time_names().count(
            "Translation") == 1);

  const tnsr::I<double, 1, Frame::BlockLogical> tnsr_double_logical{{{3.2}}};
  const tnsr::I<DataVector, 1, Frame::BlockLogical> tnsr_datavector_logical{
      DataVector{{-4.3, 10.1, -3.5}}};

  const tnsr::I<double, 1, Frame::Inertial> tnsr_double_inertial_1{{{39.34}}};
  const tnsr::I<double, 1, Frame::Inertial> tnsr_double_inertial_2{{{29.66}}};

  const tnsr::I<DataVector, 1, Frame::Inertial> tnsr_datavector_inertial_1{
      DataVector{28.09, 49.69, 29.29}};
  const tnsr::I<DataVector, 1, Frame::Inertial> tnsr_datavector_inertial_2{
      DataVector{18.41, 40.01, 19.61}};

  CHECK_ITERABLE_APPROX(time_dependent_map_first(tnsr_double_logical,
                                                 final_time, functions_of_time),
                        tnsr_double_inertial_1);

  CHECK_ITERABLE_APPROX(time_dependent_map_second(
                            tnsr_double_logical, final_time, functions_of_time),
                        tnsr_double_inertial_2);

  CHECK_ITERABLE_APPROX(time_dependent_map_first(tnsr_datavector_logical,
                                                 final_time, functions_of_time),
                        tnsr_datavector_inertial_1);
  CHECK_ITERABLE_APPROX(
      time_dependent_map_second(tnsr_datavector_logical, final_time,
                                functions_of_time),
      tnsr_datavector_inertial_2);

  CHECK_ITERABLE_APPROX(
      *(time_dependent_map_first.inverse(tnsr_double_inertial_1, final_time,
                                         functions_of_time)),
      tnsr_double_logical);
  CHECK_ITERABLE_APPROX(
      *(time_dependent_map_second.inverse(tnsr_double_inertial_2, final_time,
                                          functions_of_time)),
      tnsr_double_logical);

  CHECK(time_dependent_map_first
            .jacobian(tnsr_double_logical, final_time, functions_of_time)
            .get(0, 0) == 1.5);
  const auto inv_jac_double = time_dependent_map_first.inv_jacobian(
      tnsr_double_logical, final_time, functions_of_time);
  CHECK(inv_jac_double.get(0, 0) == 2. / 3.);
  CHECK_ITERABLE_APPROX(
      time_dependent_map_first
          .jacobian(tnsr_datavector_logical, final_time, functions_of_time)
          .get(0, 0),
      (DataVector{1.5, 1.5, 1.5}));
  const auto inv_jac_datavector = time_dependent_map_first.inv_jacobian(
      tnsr_datavector_logical, final_time, functions_of_time);
  CHECK_ITERABLE_APPROX(inv_jac_datavector.get(0, 0),
                        (DataVector{2. / 3., 2. / 3., 2. / 3.}));

  test_serialization(time_dependent_map_first);

  const auto serialized_map =
      serialize_and_deserialize(time_dependent_map_first);

  CHECK_ITERABLE_APPROX(
      serialized_map(tnsr_double_logical, final_time, functions_of_time),
      tnsr_double_inertial_1);

  CHECK_ITERABLE_APPROX(
      serialized_map(tnsr_datavector_logical, final_time, functions_of_time),
      tnsr_datavector_inertial_1);

  CHECK_ITERABLE_APPROX(
      *(serialized_map.inverse(tnsr_double_inertial_1, final_time,
                               functions_of_time)),
      tnsr_double_logical);

  CHECK(serialized_map
            .jacobian(tnsr_double_logical, final_time, functions_of_time)
            .get(0, 0) == 1.5);
  CHECK(serialized_map
            .inv_jacobian(tnsr_double_logical, final_time, functions_of_time)
            .get(0, 0) == 2. / 3.);
  CHECK_ITERABLE_APPROX(
      serialized_map
          .jacobian(tnsr_datavector_logical, final_time, functions_of_time)
          .get(0, 0),
      (DataVector{1.5, 1.5, 1.5}));
  CHECK_ITERABLE_APPROX(
      serialized_map
          .inv_jacobian(tnsr_datavector_logical, final_time, functions_of_time)
          .get(0, 0),
      (DataVector{2. / 3., 2. / 3., 2. / 3.}));

  {
    const auto coords_jacs_velocity =
        serialized_map.coords_frame_velocity_jacobians(
            tnsr_double_logical, final_time, functions_of_time);
    CHECK(std::get<0>(coords_jacs_velocity) ==
          serialized_map(tnsr_double_logical, final_time, functions_of_time));
    CHECK(std::get<1>(coords_jacs_velocity) ==
          serialized_map.inv_jacobian(tnsr_double_logical, final_time,
                                      functions_of_time));
    CHECK(std::get<2>(coords_jacs_velocity) ==
          serialized_map.jacobian(tnsr_double_logical, final_time,
                                  functions_of_time));
    const auto velocity =
        functions_of_time.at("Translation")->func_and_deriv(final_time)[1];
    // The 1.5 factor comes from the Jacobian
    CHECK_ITERABLE_APPROX(std::get<3>(coords_jacs_velocity),
                          (tnsr::I<double, 1, Frame::Inertial>{
                              1.5 * velocity[velocity.size() - 1]}));
  }
  {
    const auto coords_jacs_velocity =
        serialized_map.coords_frame_velocity_jacobians(
            tnsr_datavector_logical, final_time, functions_of_time);
    CHECK_ITERABLE_APPROX(
        std::get<0>(coords_jacs_velocity),
        serialized_map(tnsr_datavector_logical, final_time, functions_of_time));
    CHECK_ITERABLE_APPROX(
        std::get<1>(coords_jacs_velocity),
        serialized_map.inv_jacobian(tnsr_datavector_logical, final_time,
                                    functions_of_time));
    CHECK_ITERABLE_APPROX(
        std::get<2>(coords_jacs_velocity),
        serialized_map.jacobian(tnsr_datavector_logical, final_time,
                                functions_of_time));
    const auto velocity =
        functions_of_time.at("Translation")->func_and_deriv(final_time)[1];
    // The 1.5 factor comes from the Jacobian
    CHECK_ITERABLE_APPROX(std::get<3>(coords_jacs_velocity),
                          (tnsr::I<DataVector, 1, Frame::Inertial>{DataVector{
                              tnsr_datavector_logical.get(0).size(),
                              1.5 * velocity[velocity.size() - 1]}}));
  }
}

#ifdef SPECTRE_AUTODIFF
void test_time_dependent_map_for_hessian() {
  INFO("Time dependent CoordinateMap for hessian");
  // define vars for FunctionOfTime::PiecewisePolynomial f(t) = t**2.
  const double initial_time = -1.;
  const double final_time = 4.4;
  constexpr size_t deriv_order = 3;

  const std::array<DataVector, deriv_order + 1> init_func{
      {{1.0}, {-2.0}, {2.0}, {0.0}}};
  using Polynomial = domain::FunctionsOfTime::PiecewisePolynomial<deriv_order>;
  std::unordered_map<std::string,
                     std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>>
      functions_of_time{};
  functions_of_time["Rotation"] =
      std::make_unique<Polynomial>(initial_time, init_func, final_time);

  const CoordinateMaps::TimeDependent::Rotation<2> rot_map{"Rotation"};

  // affine(x) = x, affine(y) = y + 1
  using Affine = CoordinateMaps::Affine;
  using Affine2D = CoordinateMaps::ProductOf2Maps<CoordinateMaps::Affine,
                                                  CoordinateMaps::Affine>;
  const auto affine_map =
      Affine2D{Affine{-1.0, 1.0, -1.0, 1.0}, Affine{-1.0, 1.0, 0.0, 2.0}};

  const auto time_dependent_map_first =
      make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(rot_map,
                                                                affine_map);

  const tnsr::I<double, 2, Frame::BlockLogical> tnsr_double_logical{
      {{3.2, -4.3}}};
  const tnsr::I<DataVector, 2, Frame::BlockLogical> tnsr_datavector_logical{
      {{{0.1, -4.3, 10.0}, {1.2, 10.1, -3.5}}}};

  const auto inv_jac_double = time_dependent_map_first.inv_jacobian(
      tnsr_double_logical, final_time, functions_of_time);
  const auto inv_jac_datavector = time_dependent_map_first.inv_jacobian(
      tnsr_datavector_logical, final_time, functions_of_time);

  auto inv_hessian_double = time_dependent_map_first.inv_hessian(
      tnsr_double_logical, inv_jac_double, final_time, functions_of_time);
  for (const auto& component : inv_hessian_double) {
    CHECK(component == 0.0);
  }
  auto inv_hessian_datavector = time_dependent_map_first.inv_hessian(
      tnsr_datavector_logical, inv_jac_datavector, final_time,
      functions_of_time);
  for (const auto& component : inv_hessian_datavector) {
    CHECK_ITERABLE_APPROX(component, (DataVector{0.0, 0.0, 0.0}));
  }

  test_serialization(time_dependent_map_first);

  const auto serialized_map =
      serialize_and_deserialize(time_dependent_map_first);

  inv_hessian_double = serialized_map.inv_hessian(
      tnsr_double_logical, inv_jac_double, final_time, functions_of_time);
  for (const auto& component : inv_hessian_double) {
    CHECK(component == 0.0);
  }
  inv_hessian_datavector =
      serialized_map.inv_hessian(tnsr_datavector_logical, inv_jac_datavector,
                                 final_time, functions_of_time);
  for (const auto& component : inv_hessian_datavector) {
    CHECK_ITERABLE_APPROX(component, (DataVector{0.0, 0.0, 0.0}));
  }
}
#endif // SPECTRE_AUTODIFF

void test_push_back() {
  INFO("Coordinate map with affine map");
  using affine_map = CoordinateMaps::Affine;
  using affine_map_2d = CoordinateMaps::ProductOf2Maps<affine_map, affine_map>;
  using affine_map_3d =
      CoordinateMaps::ProductOf3Maps<affine_map, affine_map, affine_map>;

  const auto check_coord_map_push = [](const auto& first_map,
                                       const auto& second_map) {
    const auto first_coord_map =
        make_coordinate_map<Frame::BlockLogical, Frame::Grid>(first_map);
    const auto second_coord_map =
        make_coordinate_map<Frame::BlockLogical, Frame::Grid>(second_map);
    const auto composed_map =
        make_coordinate_map<Frame::BlockLogical, Frame::Grid>(first_map,
                                                              second_map);
    const auto composed_push_back_map = push_back(first_coord_map, second_map);
    const auto composed_push_front_map =
        push_front(second_coord_map, first_map);
    CHECK(composed_map == composed_push_back_map);
    CHECK(composed_map == composed_push_front_map);

    CHECK(composed_map == push_back(first_coord_map, second_coord_map));
    CHECK(composed_map == push_front(second_coord_map, first_coord_map));
  };

  // Test 1d
  check_coord_map_push(affine_map{-1.0, 1.0, 0.0, 2.3},
                       affine_map{0.0, 2.3, -0.5, 0.5});
  // Test 2d
  check_coord_map_push(affine_map_2d{affine_map{-1.0, 1.0, 0.0, 2.0},
                                     affine_map{0.0, 2.0, -0.5, 0.5}},
                       affine_map_2d{affine_map{0.0, 2.0, 2.0, 6.0},
                                     affine_map{-0.5, 0.5, 0.0, 8.0}});
  // Test 3d
  check_coord_map_push(affine_map_3d{affine_map{-1.0, 1.0, 0.0, 2.0},
                                     affine_map{0.0, 2.0, -0.5, 0.5},
                                     affine_map{5.0, 7.0, -7.0, 7.0}},
                       affine_map_3d{affine_map{0.0, 2.0, 2.0, 6.0},
                                     affine_map{-0.5, 0.5, 0.0, 8.0},
                                     affine_map{-7.0, 7.0, 3.0, 23.0}});
}

void test_jacobian_is_time_dependent() {
  using affine_map = CoordinateMaps::Affine;
  using cubic_scale_map = CoordinateMaps::TimeDependent::CubicScale<1>;
  using map_2d = CoordinateMaps::TimeDependent::ProductOf2Maps<affine_map,
                                                               cubic_scale_map>;
  using map_3d =
      CoordinateMaps::TimeDependent::ProductOf3Maps<affine_map, affine_map,
                                                    cubic_scale_map>;

  const auto coord_map_1 =
      make_coordinate_map<Frame::BlockLogical, Frame::Grid>(
          cubic_scale_map(10.0, "ExpansionA", "ExpansionB"));
  const auto coord_map_1_base =
      make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
          cubic_scale_map(10.0, "ExpansionA", "ExpansionB"));

  const auto coord_map_2 =
      make_coordinate_map<Frame::BlockLogical, Frame::Grid>(
          map_2d(affine_map(-1.0, 1.0, 2.0, 3.0),
                 cubic_scale_map(10.0, "ExpansionA", "ExpansionB")));
  const auto coord_map_2_base =
      make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
          map_2d(affine_map(-1.0, 1.0, 2.0, 3.0),
                 cubic_scale_map(10.0, "ExpansionA", "ExpansionB")));

  const auto coord_map_3 =
      make_coordinate_map<Frame::BlockLogical, Frame::Grid>(map_3d(
          affine_map(-1.0, 1.0, 2.0, 3.0), affine_map(-1.0, 1.0, 2.0, 3.0),
          cubic_scale_map(10.0, "ExpansionA", "ExpansionB")));
  const auto coord_map_3_base =
      make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(map_3d(
          affine_map(-1.0, 1.0, 2.0, 3.0), affine_map(-1.0, 1.0, 2.0, 3.0),
          cubic_scale_map(10.0, "ExpansionA", "ExpansionB")));

  CHECK(coord_map_1.inv_jacobian_is_time_dependent());
  CHECK(coord_map_1.jacobian_is_time_dependent());
  CHECK(coord_map_1_base->inv_jacobian_is_time_dependent());
  CHECK(coord_map_1_base->jacobian_is_time_dependent());

  CHECK(coord_map_2.inv_jacobian_is_time_dependent());
  CHECK(coord_map_2.jacobian_is_time_dependent());
  CHECK(coord_map_2_base->inv_jacobian_is_time_dependent());
  CHECK(coord_map_2_base->jacobian_is_time_dependent());

  CHECK(coord_map_3.inv_jacobian_is_time_dependent());
  CHECK(coord_map_3.jacobian_is_time_dependent());
  CHECK(coord_map_3_base->inv_jacobian_is_time_dependent());
  CHECK(coord_map_3_base->jacobian_is_time_dependent());
}

void test_coords_frame_velocity_jacobians() {
  using affine_map = CoordinateMaps::Affine;
  using trans_map = CoordinateMaps::TimeDependent::Translation<1>;
  using affine_map_2d = CoordinateMaps::ProductOf2Maps<affine_map, affine_map>;
  using trans_map_2d = CoordinateMaps::TimeDependent::Translation<2>;
  using affine_map_3d =
      CoordinateMaps::ProductOf3Maps<affine_map, affine_map, affine_map>;
  using trans_map_3d = CoordinateMaps::TimeDependent::Translation<3>;

  const double initial_time = 0.0;
  const double final_time = 2.0;
  const double time = 2.0;
  constexpr size_t deriv_order = 3;

  using Polynomial = domain::FunctionsOfTime::PiecewisePolynomial<deriv_order>;
  std::unordered_map<std::string,
                     std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>>
      functions_of_time{};
  functions_of_time["trans_1d"] = std::make_unique<Polynomial>(
      initial_time,
      std::array<DataVector, deriv_order + 1>{{{1.0}, {-2.0}, {0.0}, {0.0}}},
      final_time);
  functions_of_time["trans_2d"] = std::make_unique<Polynomial>(
      initial_time,
      std::array<DataVector, deriv_order + 1>{
          {{2, 1.0}, {-2.0, 3.0}, {2, 0.0}, {2, 0.0}}},
      final_time);
  functions_of_time["trans_3d"] = std::make_unique<Polynomial>(
      initial_time,
      std::array<DataVector, deriv_order + 1>{
          {{3, 1.0}, {-2.0, 3.0, 4.5}, {3, 0.0}, {3, 0.0}}},
      final_time);
  functions_of_time["ExpansionA"] = std::make_unique<Polynomial>(
      initial_time,
      std::array<DataVector, deriv_order + 1>{{{1.0}, {-0.01}, {0.0}, {0.0}}},
      final_time);
  functions_of_time["ExpansionB"] = std::make_unique<Polynomial>(
      initial_time,
      std::array<DataVector, deriv_order + 1>{{{1.0}, {0.0}, {0.0}, {0.0}}},
      final_time);

  const auto composed_map_1d =
      make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
          trans_map{"trans_1d"}, affine_map{-1.0, 1.0, 0.0, 2.3},
          trans_map{"trans_1d"});
  CHECK(std::get<3>(composed_map_1d.coords_frame_velocity_jacobians(
            tnsr::I<double, 1, Frame::BlockLogical>{0.5}, time,
            functions_of_time)) ==
        tnsr::I<double, 1, Frame::Inertial>{-2.0 + 1.15 * -2.0});
  CHECK(std::get<3>(composed_map_1d.coords_frame_velocity_jacobians(
            tnsr::I<DataVector, 1, Frame::BlockLogical>{
                DataVector{-0.5, 0.0, 0.5}},
            time, functions_of_time)) ==
        tnsr::I<DataVector, 1, Frame::Inertial>{3_st, -2.0 + 1.15 * -2.0});

  const auto composed_map_2d =
      make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
          trans_map_2d{"trans_2d"},
          affine_map_2d{affine_map{-1.0, 1.0, 0.0, 2.3},
                        affine_map{-1.0, 1.0, 1.0, 7.2}},
          trans_map_2d{"trans_2d"});
  CHECK(std::get<3>(composed_map_2d.coords_frame_velocity_jacobians(
            tnsr::I<double, 2, Frame::BlockLogical>{0.5}, time,
            functions_of_time)) ==
        tnsr::I<double, 2, Frame::Inertial>{
            {{-2.0 + 1.15 * -2.0, 3.0 + 3.1 * 3.0}}});
  CHECK(std::get<3>(composed_map_2d.coords_frame_velocity_jacobians(
            tnsr::I<DataVector, 2, Frame::BlockLogical>{
                DataVector{-0.5, 0.0, 0.5}},
            time, functions_of_time)) ==
        tnsr::I<DataVector, 2, Frame::Inertial>{
            {{DataVector{3_st, -2.0 + 1.15 * -2.0},
              DataVector{3_st, 3.0 + 3.1 * 3.0}}}});

  const trans_map_3d translation3d{"trans_3d"};
  const affine_map_3d affine3d{affine_map{-1.0, 1.0, 0.0, 2.3},
                               affine_map{-1.0, 1.0, 1.0, 7.2},
                               affine_map{-1.0, 1.0, -10.0, 7.2}};
  const CoordinateMaps::TimeDependent::CubicScale<3> cubic_scale{
      20.0, "ExpansionA", "ExpansionB"};
  const auto composed_map_3d =
      make_coordinate_map<Frame::BlockLogical, Frame::Inertial>(
          translation3d, affine3d, cubic_scale);
  {
    const std::array<double, 3> source_pt{{0.5, 0.25, -0.34}};
    const std::array<double, 3> source_pt_cubic_scale =
        affine3d(translation3d(source_pt, time, functions_of_time));
    const std::array<double, 3> velocity_affine_map_frame{
        {1.15 * -2.0, 3.1 * 3.0, 8.6 * 4.5}};
    const auto cubic_scale_jac =
        cubic_scale.jacobian(source_pt_cubic_scale, time, functions_of_time);
    const auto cubic_scale_velocity = cubic_scale.frame_velocity(
        source_pt_cubic_scale, time, functions_of_time);
    const tnsr::I<double, 3, Frame::Inertial> expected_velocity{
        {{cubic_scale_velocity[0] +
              cubic_scale_jac.get(0, 0) * velocity_affine_map_frame[0] +
              cubic_scale_jac.get(0, 1) * velocity_affine_map_frame[1] +
              cubic_scale_jac.get(0, 2) * velocity_affine_map_frame[2],
          cubic_scale_velocity[1] +
              cubic_scale_jac.get(1, 0) * velocity_affine_map_frame[0] +
              cubic_scale_jac.get(1, 1) * velocity_affine_map_frame[1] +
              cubic_scale_jac.get(1, 2) * velocity_affine_map_frame[2],
          cubic_scale_velocity[2] +
              cubic_scale_jac.get(2, 0) * velocity_affine_map_frame[0] +
              cubic_scale_jac.get(2, 1) * velocity_affine_map_frame[1] +
              cubic_scale_jac.get(2, 2) * velocity_affine_map_frame[2]}}};

    CHECK_ITERABLE_APPROX(
        (std::get<3>(composed_map_3d.coords_frame_velocity_jacobians(
            tnsr::I<double, 3, Frame::BlockLogical>{source_pt}, time,
            functions_of_time))),
        expected_velocity);
  }
  {
    MAKE_GENERATOR(generator);
    std::uniform_real_distribution<> dist(-1.0, 1.0);
    const auto source_pt = make_with_random_values<std::array<DataVector, 3>>(
        make_not_null(&generator), make_not_null(&dist), DataVector{5});
    const std::array<DataVector, 3> source_pt_cubic_scale =
        affine3d(translation3d(source_pt, time, functions_of_time));
    const std::array<DataVector, 3> velocity_affine_map_frame{
        {DataVector{5, 1.15} * -2.0, DataVector{5, 3.1} * 3.0,
         DataVector{5, 8.6} * 4.5}};
    const auto cubic_scale_jac =
        cubic_scale.jacobian(source_pt_cubic_scale, time, functions_of_time);
    const auto cubic_scale_velocity = cubic_scale.frame_velocity(
        source_pt_cubic_scale, time, functions_of_time);
    const tnsr::I<DataVector, 3, Frame::Inertial> expected_velocity{
        {{cubic_scale_velocity[0] +
              cubic_scale_jac.get(0, 0) * velocity_affine_map_frame[0] +
              cubic_scale_jac.get(0, 1) * velocity_affine_map_frame[1] +
              cubic_scale_jac.get(0, 2) * velocity_affine_map_frame[2],
          cubic_scale_velocity[1] +
              cubic_scale_jac.get(1, 0) * velocity_affine_map_frame[0] +
              cubic_scale_jac.get(1, 1) * velocity_affine_map_frame[1] +
              cubic_scale_jac.get(1, 2) * velocity_affine_map_frame[2],
          cubic_scale_velocity[2] +
              cubic_scale_jac.get(2, 0) * velocity_affine_map_frame[0] +
              cubic_scale_jac.get(2, 1) * velocity_affine_map_frame[1] +
              cubic_scale_jac.get(2, 2) * velocity_affine_map_frame[2]}}};
    CHECK(std::get<3>(composed_map_3d.coords_frame_velocity_jacobians(
              tnsr::I<DataVector, 3, Frame::BlockLogical>{source_pt}, time,
              functions_of_time)) == expected_velocity);
  }
}

// A map with dense Jacobians and Hessians to test the composition of the
// analytic Hessians:
//
//   xbar^i = x^i + f sin(K^i_j x^j)
//
// The amplitude f is the first component of a function of time if
// `TimeDependent` is `true`, and a constant otherwise. The time-space Hessian
// can be disabled to test that it is only requested when it is needed.
template <bool TimeDependent, bool HasTimeSpaceHessian = true>
class SineMap {
 public:
  static constexpr size_t dim = 3;
  static constexpr bool supports_autodiff{false};

  SineMap() = default;
  SineMap(std::string function_of_time_name, const double amplitude,
          const std::array<std::array<double, 3>, 3>& wave_vectors)
      : function_of_time_names_({std::move(function_of_time_name)}),
        amplitude_(amplitude),
        wave_vectors_(wave_vectors) {}

  template <typename T>
  std::array<T, 3> operator()(const std::array<T, 3>& source_coords,
                              const double time,
                              const FunctionsOfTimeMap& functions_of_time) const
    requires TimeDependent
  {
    return map(source_coords, amplitudes(time, functions_of_time)[0], 1.0);
  }
  template <typename T>
  std::array<T, 3> frame_velocity(
      const std::array<T, 3>& source_coords, const double time,
      const FunctionsOfTimeMap& functions_of_time) const
    requires TimeDependent
  {
    return map(source_coords, amplitudes(time, functions_of_time)[1], 0.0);
  }
  template <typename T>
  std::array<T, 3> hessian_time_time(
      const std::array<T, 3>& source_coords, const double time,
      const FunctionsOfTimeMap& functions_of_time) const
    requires TimeDependent
  {
    return map(source_coords, amplitudes(time, functions_of_time)[2], 0.0);
  }
  template <typename T>
  tnsr::Ij<T, 3, Frame::NoFrame> jacobian(
      const std::array<T, 3>& source_coords, const double time,
      const FunctionsOfTimeMap& functions_of_time) const
    requires TimeDependent
  {
    return jacobian(source_coords, amplitudes(time, functions_of_time)[0], 1.0);
  }
  template <typename T>
  tnsr::Ij<T, 3, Frame::NoFrame> hessian_time_space(
      const std::array<T, 3>& source_coords, const double time,
      const FunctionsOfTimeMap& functions_of_time) const
    requires(TimeDependent and HasTimeSpaceHessian)
  {
    return jacobian(source_coords, amplitudes(time, functions_of_time)[1], 0.0);
  }
  template <typename T>
  tnsr::Ij<T, 3, Frame::NoFrame> inv_jacobian(
      const std::array<T, 3>& source_coords, const double time,
      const FunctionsOfTimeMap& functions_of_time) const
    requires TimeDependent
  {
    return determinant_and_inverse(
               jacobian(source_coords, time, functions_of_time))
        .second;
  }
  template <typename T>
  tnsr::Ijj<T, 3, Frame::NoFrame> hessian_space_space(
      const std::array<T, 3>& source_coords, const double time,
      const FunctionsOfTimeMap& functions_of_time) const
    requires TimeDependent
  {
    return hessian_space_space(source_coords,
                               amplitudes(time, functions_of_time)[0]);
  }
  [[noreturn]] std::optional<std::array<double, 3>> inverse(
      const std::array<double, 3>& /*target_coords*/, const double /*time*/,
      const FunctionsOfTimeMap& /*functions_of_time*/) const
    requires TimeDependent
  {
    ERROR("The inverse of the SineMap is not implemented.");
  }
  const std::unordered_set<std::string>& function_of_time_names() const
    requires TimeDependent
  {
    return function_of_time_names_;
  }

  template <typename T>
  std::array<T, 3> operator()(const std::array<T, 3>& source_coords) const
    requires(not TimeDependent)
  {
    return map(source_coords, amplitude_, 1.0);
  }
  template <typename T>
  tnsr::Ij<T, 3, Frame::NoFrame> jacobian(
      const std::array<T, 3>& source_coords) const
    requires(not TimeDependent)
  {
    return jacobian(source_coords, amplitude_, 1.0);
  }
  template <typename T>
  tnsr::Ij<T, 3, Frame::NoFrame> inv_jacobian(
      const std::array<T, 3>& source_coords) const
    requires(not TimeDependent)
  {
    return determinant_and_inverse(jacobian(source_coords)).second;
  }
  template <typename T>
  tnsr::Ijj<T, 3, Frame::NoFrame> hessian_space_space(
      const std::array<T, 3>& source_coords) const
    requires(not TimeDependent)
  {
    return hessian_space_space(source_coords, amplitude_);
  }
  [[noreturn]] std::optional<std::array<double, 3>> inverse(
      const std::array<double, 3>& /*target_coords*/) const
    requires(not TimeDependent)
  {
    ERROR("The inverse of the SineMap is not implemented.");
  }

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p) {
    p | function_of_time_names_;
    p | amplitude_;
    p | wave_vectors_;
  }

  bool is_identity() const {
    return wave_vectors_ == decltype(wave_vectors_){};
  }

  friend bool operator==(const SineMap& lhs, const SineMap& rhs) = default;

 private:
  // The amplitude and its first two time derivatives
  std::array<double, 3> amplitudes(
      const double time, const FunctionsOfTimeMap& functions_of_time) const {
    const auto func_and_2_derivs =
        functions_of_time.at(*function_of_time_names_.begin())
            ->func_and_2_derivs(time);
    return {{func_and_2_derivs[0][0], func_and_2_derivs[1][0],
             func_and_2_derivs[2][0]}};
  }

  // K^i_j x^j
  template <typename T>
  std::array<T, 3> phases(const std::array<T, 3>& source_coords) const {
    std::array<T, 3> result{};
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(result, i) =
          gsl::at(gsl::at(wave_vectors_, i), 0) * source_coords[0] +
          gsl::at(gsl::at(wave_vectors_, i), 1) * source_coords[1] +
          gsl::at(gsl::at(wave_vectors_, i), 2) * source_coords[2];
    }
    return result;
  }

  // The map and its time derivatives are
  //   identity_coef * x^i + amplitude * sin(K^i_j x^j)
  // with the amplitude and its time derivatives, respectively.
  template <typename T>
  std::array<T, 3> map(const std::array<T, 3>& source_coords,
                       const double amplitude,
                       const double identity_coef) const {
    std::array<T, 3> result = phases(source_coords);
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(result, i) = identity_coef * gsl::at(source_coords, i) +
                           amplitude * sin(gsl::at(result, i));
    }
    return result;
  }

  // The Jacobian and its time derivative are
  //   identity_coef * delta^i_j + amplitude * K^i_j cos(K^i_k x^k)
  template <typename T>
  tnsr::Ij<T, 3, Frame::NoFrame> jacobian(const std::array<T, 3>& source_coords,
                                          const double amplitude,
                                          const double identity_coef) const {
    const std::array<T, 3> phase = phases(source_coords);
    tnsr::Ij<T, 3, Frame::NoFrame> result{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        result.get(i, j) = amplitude * gsl::at(gsl::at(wave_vectors_, i), j) *
                           cos(gsl::at(phase, i));
      }
      result.get(i, i) += identity_coef;
    }
    return result;
  }

  // The space-space Hessian is -amplitude * K^i_j K^i_k sin(K^i_m x^m)
  template <typename T>
  tnsr::Ijj<T, 3, Frame::NoFrame> hessian_space_space(
      const std::array<T, 3>& source_coords, const double amplitude) const {
    const std::array<T, 3> phase = phases(source_coords);
    tnsr::Ijj<T, 3, Frame::NoFrame> result{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        for (size_t k = j; k < 3; ++k) {
          result.get(i, j, k) =
              -amplitude * gsl::at(gsl::at(wave_vectors_, i), j) *
              gsl::at(gsl::at(wave_vectors_, i), k) * sin(gsl::at(phase, i));
        }
      }
    }
    return result;
  }

  std::unordered_set<std::string> function_of_time_names_{};
  double amplitude_{};
  std::array<std::array<double, 3>, 3> wave_vectors_{};
};

class SineMapWithCombinedCall : public SineMap<true> {
 public:
  using SineMap::SineMap;

  void coords_frame_velocity_jacobian(
      const gsl::not_null<std::array<DataVector, 3>*> point,
      const gsl::not_null<std::array<DataVector, 3>*> velocity,
      const gsl::not_null<tnsr::Ij<DataVector, 3, Frame::NoFrame>*> jac,
      const double time, const FunctionsOfTimeMap& functions_of_time) const {
    *velocity = frame_velocity(*point, time, functions_of_time);
    *jac = jacobian(*point, time, functions_of_time);
    *point = (*this)(*point, time, functions_of_time);
  }
};

// Checks the time-space and time-time Hessians of a composition of maps
// against sixth-order finite differences of the Jacobian and frame velocity
// of the composition.
template <typename SourceFrame, typename TargetFrame>
void check_time_hessians(
    const CoordinateMapBase<SourceFrame, TargetFrame, 3>& map,
    const std::array<DataVector, 3>& source_points, const double time,
    const FunctionsOfTimeMap& functions_of_time) {
  const Approx custom_approx = Approx::custom().epsilon(1.e-9).scale(1.0);
  const double delta = 1.e-4;
  const auto hessian_time_space =
      map.hessian_time_space(tnsr::I<DataVector, 3, SourceFrame>{source_points},
                             time, functions_of_time);
  const auto hessian_time_time =
      map.hessian_time_time(tnsr::I<DataVector, 3, SourceFrame>{source_points},
                            time, functions_of_time);
  for (size_t s = 0; s < source_points[0].size(); ++s) {
    const std::array<double, 3> source_point{
        {source_points[0][s], source_points[1][s], source_points[2][s]}};
    CAPTURE(source_point);

    // Returns the Jacobian followed by the frame velocity
    const auto jacobian_and_velocity =
        [&map, &source_point,
         &functions_of_time](const std::array<double, 1>& time_point) {
          const auto coords_velocity_jacobians =
              map.coords_frame_velocity_jacobians(
                  tnsr::I<double, 3, SourceFrame>{source_point}, time_point[0],
                  functions_of_time);
          std::array<double, 12> result{};
          for (size_t i = 0; i < 3; ++i) {
            for (size_t j = 0; j < 3; ++j) {
              gsl::at(result, 3 * i + j) =
                  std::get<2>(coords_velocity_jacobians).get(i, j);
            }
            gsl::at(result, 9 + i) =
                std::get<3>(coords_velocity_jacobians).get(i);
          }
          return result;
        };
    const auto dt_jacobian_and_velocity = numerical_derivative(
        jacobian_and_velocity, std::array<double, 1>{{time}}, 0, delta);
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        INFO("Time derivative of Jacobian. i: " << i << " j: " << j);
        CHECK(hessian_time_space.get(i, j)[s] ==
              custom_approx(gsl::at(dt_jacobian_and_velocity, 3 * i + j)));
      }
      INFO("Time derivative of frame velocity. i: " << i);
      CHECK(hessian_time_time.get(i)[s] ==
            custom_approx(gsl::at(dt_jacobian_and_velocity, 9 + i)));
    }

    const auto velocity = [&map, time, &functions_of_time](
                              const std::array<double, 3>& point) {
      const auto frame_velocity =
          std::get<3>(map.coords_frame_velocity_jacobians(
              tnsr::I<double, 3, SourceFrame>{point}, time, functions_of_time));
      return std::array<double, 3>{{get<0>(frame_velocity),
                                    get<1>(frame_velocity),
                                    get<2>(frame_velocity)}};
    };
    for (size_t j = 0; j < 3; ++j) {
      const auto deriv_velocity =
          numerical_derivative(velocity, source_point, j, delta);
      for (size_t i = 0; i < 3; ++i) {
        INFO("Spatial derivative of frame velocity. i: " << i << " j: " << j);
        CHECK(hessian_time_space.get(i, j)[s] ==
              custom_approx(gsl::at(deriv_velocity, i)));
      }
    }
  }
}

// Checks the space-space Hessian of a composition of maps against sixth-order
// finite differences of the Jacobian of the composition. All components of
// the derivative of the Jacobian are checked, also the ones that are related
// by the symmetry of the Hessian.
template <typename SourceFrame, typename TargetFrame>
void check_hessian_space_space(
    const CoordinateMapBase<SourceFrame, TargetFrame, 3>& map,
    const std::array<DataVector, 3>& source_points, const double time,
    const FunctionsOfTimeMap& functions_of_time) {
  const Approx custom_approx = Approx::custom().epsilon(1.e-9).scale(1.0);
  const double delta = 1.e-4;
  const auto hessian = map.hessian_space_space(
      tnsr::I<DataVector, 3, SourceFrame>{source_points}, time,
      functions_of_time);
  for (size_t s = 0; s < source_points[0].size(); ++s) {
    const std::array<double, 3> source_point{
        {source_points[0][s], source_points[1][s], source_points[2][s]}};
    CAPTURE(source_point);
    const auto jacobian =
        [&map, time, &functions_of_time](const std::array<double, 3>& point) {
          const auto jacobian_at_point = map.jacobian(
              tnsr::I<double, 3, SourceFrame>{point}, time, functions_of_time);
          std::array<double, 9> result{};
          for (size_t i = 0; i < 3; ++i) {
            for (size_t j = 0; j < 3; ++j) {
              gsl::at(result, 3 * i + j) = jacobian_at_point.get(i, j);
            }
          }
          return result;
        };
    for (size_t k = 0; k < 3; ++k) {
      const auto deriv_jacobian =
          numerical_derivative(jacobian, source_point, k, delta);
      for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
          INFO("Spatial derivative of Jacobian. i: " << i << " j: " << j
                                                     << " k: " << k);
          CHECK(hessian.get(i, j, k)[s] ==
                custom_approx(gsl::at(deriv_jacobian, 3 * i + j)));
        }
      }
    }
  }
}

void test_hessians() {
  INFO("Analytic Hessians");
  using Polynomial = domain::FunctionsOfTime::PiecewisePolynomial<2>;
  using Identity = CoordinateMaps::Identity<3>;
  using Affine = CoordinateMaps::Affine;
  using Affine3d = CoordinateMaps::ProductOf3Maps<Affine, Affine, Affine>;

  const double initial_time = 0.0;
  const double time = 1.3;
  FunctionsOfTimeMap functions_of_time{};
  functions_of_time["SineA"] = std::make_unique<Polynomial>(
      initial_time, std::array<DataVector, 3>{{{0.2}, {0.07}, {-0.03}}},
      std::numeric_limits<double>::infinity());
  functions_of_time["SineB"] = std::make_unique<Polynomial>(
      initial_time, std::array<DataVector, 3>{{{-0.15}, {0.05}, {0.04}}},
      std::numeric_limits<double>::infinity());
  functions_of_time["SineC"] = std::make_unique<Polynomial>(
      initial_time, std::array<DataVector, 3>{{{0.1}, {-0.06}, {0.02}}},
      std::numeric_limits<double>::infinity());
  functions_of_time["Rotation"] = std::make_unique<Polynomial>(
      initial_time, std::array<DataVector, 3>{{{0.0}, {0.1}, {0.0}}},
      std::numeric_limits<double>::infinity());

  // The sine maps have dense Jacobians and Hessians, so all terms of the
  // composition contribute
  const std::array<std::array<double, 3>, 3> wave_vectors_a{
      {{{0.9, -0.4, 0.3}}, {{0.2, 0.7, -0.5}}, {{-0.6, 0.3, 0.8}}}};
  const SineMap<true> sine_a{"SineA", 0.0, wave_vectors_a};
  const SineMapWithCombinedCall sine_b{
      "SineB",
      0.0,
      {{{{-0.5, 0.6, 0.4}}, {{0.7, 0.3, 0.2}}, {{0.1, -0.8, 0.5}}}}};
  const SineMap<true> sine_c{
      "SineC",
      0.0,
      {{{{0.3, 0.8, -0.2}}, {{-0.6, 0.1, 0.7}}, {{0.5, -0.4, 0.6}}}}};
  const SineMap<false> time_independent_sine{
      "", 0.25, {{{{0.4, 0.5, -0.7}}, {{-0.3, 0.6, 0.4}}, {{0.8, 0.2, 0.3}}}}};
  const Affine3d affine{Affine{-1.0, 1.0, -0.5, 1.0},
                        Affine{-1.0, 1.0, 0.2, 1.2},
                        Affine{-1.0, 1.0, -1.0, -0.3}};

  MAKE_GENERATOR(generator);
  std::uniform_real_distribution<> dist(-1.0, 1.0);
  const auto source_points = make_with_random_values<std::array<DataVector, 3>>(
      make_not_null(&generator), make_not_null(&dist), DataVector{5});

  {
    INFO("Hessians of the test map");
    const std::array<double, 3> source_point{
        {source_points[0][0], source_points[1][0], source_points[2][0]}};
    test_hessian_time_space(sine_a, source_point, time, functions_of_time);
    test_hessian_time_time(sine_a, source_point, time, functions_of_time);
    test_hessian_space_space(sine_a, source_point, time, functions_of_time);
    test_hessian_time_space(sine_a, source_points, time, functions_of_time);
    test_hessian_time_time(sine_a, source_points, time, functions_of_time);
    test_hessian_space_space(sine_a, source_points, time, functions_of_time);
  }
  {
    INFO("Single time-dependent map");
    check_time_hessians(
        make_coordinate_map<Frame::Grid, Frame::Inertial>(sine_a),
        source_points, time, functions_of_time);
  }
  {
    INFO("Two time-dependent maps");
    check_time_hessians(
        make_coordinate_map<Frame::Grid, Frame::Inertial>(sine_a, sine_b),
        source_points, time, functions_of_time);
    check_time_hessians(
        make_coordinate_map<Frame::Grid, Frame::Inertial>(sine_c, sine_a),
        source_points, time, functions_of_time);
  }
  {
    INFO("Three time-dependent maps");
    check_time_hessians(make_coordinate_map<Frame::Grid, Frame::Inertial>(
                            sine_a, sine_c, sine_b),
                        source_points, time, functions_of_time);
  }
  {
    INFO("Time-independent map before time-dependent maps");
    check_time_hessians(make_coordinate_map<Frame::Grid, Frame::Inertial>(
                            affine, sine_a, sine_c),
                        source_points, time, functions_of_time);
  }
  {
    INFO("Time-independent map after time-dependent maps");
    check_time_hessians(make_coordinate_map<Frame::Grid, Frame::Inertial>(
                            sine_a, time_independent_sine),
                        source_points, time, functions_of_time);
    check_time_hessians(make_coordinate_map<Frame::Grid, Frame::Inertial>(
                            time_independent_sine, sine_a,
                            time_independent_sine, sine_b, sine_c),
                        source_points, time, functions_of_time);
  }
  {
    INFO("Identity maps");
    check_time_hessians(make_coordinate_map<Frame::Grid, Frame::Inertial>(
                            Identity{}, sine_a, Identity{}, sine_c, Identity{}),
                        source_points, time, functions_of_time);
    // A map with zero wave vectors is the identity for all times. Neither
    // its mixed Hessian nor the following affine map's spatial Hessian is
    // needed.
    const SineMap<true, false> identity_sine{"SineA", 0.0, {}};
    check_time_hessians(make_coordinate_map<Frame::Grid, Frame::Inertial>(
                            identity_sine, affine),
                        source_points, time, functions_of_time);
  }
  {
    INFO("Time-independent maps");
    const auto map = make_coordinate_map<Frame::Grid, Frame::Inertial>(
        affine, time_independent_sine, Identity{});
    check_time_hessians(map, source_points, time, functions_of_time);
    const auto hessian_time_space = map.hessian_time_space(
        tnsr::I<DataVector, 3, Frame::Grid>{source_points});
    for (const auto& component : hessian_time_space) {
      CHECK(component == DataVector(5, 0.0));
    }
    const auto hessian_time_time = map.hessian_time_time(
        tnsr::I<DataVector, 3, Frame::Grid>{source_points});
    for (const auto& component : hessian_time_time) {
      CHECK(component == DataVector(5, 0.0));
    }
  }
  {
    INFO("Time-time Hessian without time-space Hessian of first moving map");
    // The time-time Hessian of the composition only needs the time-space
    // Hessian of a map if a map that is applied before it is time dependent
    const tnsr::I<DataVector, 3, Frame::Grid> points{source_points};
    const SineMap<true, false> sine_a_without_time_space{"SineA", 0.0,
                                                         wave_vectors_a};
    const auto check = [&points, &time, &functions_of_time](
                           const auto& map_without_time_space,
                           const auto& map_with_time_space) {
      CHECK_ITERABLE_APPROX(map_without_time_space.hessian_time_time(
                                points, time, functions_of_time),
                            map_with_time_space.hessian_time_time(
                                points, time, functions_of_time));
      CHECK_THROWS_WITH(
          map_without_time_space.hessian_time_space(points, time,
                                                    functions_of_time),
          Catch::Matchers::ContainsSubstring(
              "The time-space Hessian is not implemented for the coordinate "
              "map"));
    };
    check(make_coordinate_map<Frame::Grid, Frame::Inertial>(
              sine_a_without_time_space),
          make_coordinate_map<Frame::Grid, Frame::Inertial>(sine_a));
    check(make_coordinate_map<Frame::Grid, Frame::Inertial>(
              affine, sine_a_without_time_space, time_independent_sine, sine_b),
          make_coordinate_map<Frame::Grid, Frame::Inertial>(
              affine, sine_a, time_independent_sine, sine_b));
    // It is needed if the map is applied after a time-dependent map
    CHECK_THROWS_WITH(
        (make_coordinate_map<Frame::Grid, Frame::Inertial>(
             sine_b, sine_a_without_time_space)
             .hessian_time_time(points, time, functions_of_time)),
        Catch::Matchers::ContainsSubstring(
            "The time-space Hessian is not implemented for the coordinate "
            "map"));
  }
  {
    INFO("Maps without Hessians");
    const tnsr::I<DataVector, 3, Frame::Grid> points{source_points};
    // A time-dependent map that has no analytic Hessians
    const auto rotation = make_coordinate_map<Frame::Grid, Frame::Inertial>(
        CoordinateMaps::TimeDependent::Rotation<3>{"Rotation"});
    CHECK_THROWS_WITH(
        rotation.hessian_time_space(points, time, functions_of_time),
        Catch::Matchers::ContainsSubstring(
            "The time-space Hessian is not implemented for the coordinate "
            "map") and
            Catch::Matchers::ContainsSubstring("Rotation"));
    CHECK_THROWS_WITH(
        rotation.hessian_time_time(points, time, functions_of_time),
        Catch::Matchers::ContainsSubstring(
            "The time-time Hessian is not implemented for the coordinate "
            "map"));
    // A time-independent map that is applied after a time-dependent map needs
    // a space-space Hessian
    const auto sine_then_affine =
        make_coordinate_map<Frame::Grid, Frame::Inertial>(sine_a, affine);
    CHECK_THROWS_WITH(
        sine_then_affine.hessian_time_space(points, time, functions_of_time),
        Catch::Matchers::ContainsSubstring(
            "The space-space Hessian is not implemented for the coordinate "
            "map") and
            Catch::Matchers::ContainsSubstring("ProductOf3Maps"));
  }
  {
    INFO("Space-space Hessian");
    const auto check = [&source_points, &time,
                        &functions_of_time](const auto& map) {
      check_hessian_space_space(map, source_points, time, functions_of_time);
    };
    check(make_coordinate_map<Frame::Grid, Frame::Inertial>(sine_a));
    check(make_coordinate_map<Frame::Grid, Frame::Inertial>(sine_a, sine_b));
    check(make_coordinate_map<Frame::Grid, Frame::Inertial>(sine_a, sine_c,
                                                            sine_b));
    check(make_coordinate_map<Frame::Grid, Frame::Inertial>(
        time_independent_sine, sine_a, time_independent_sine, sine_b, sine_c));
    check(make_coordinate_map<Frame::Grid, Frame::Inertial>(
        Identity{}, sine_a, Identity{}, sine_c, Identity{}));
    // Unlike the time Hessians, the space-space Hessian of time-independent
    // maps does not vanish
    check_hessian_space_space(
        make_coordinate_map<Frame::Grid, Frame::Inertial>(
            time_independent_sine, Identity{}, time_independent_sine),
        source_points, std::numeric_limits<double>::signaling_NaN(), {});

    const tnsr::I<DataVector, 3, Frame::Grid> points{source_points};
    const SineMap<true> identity_sine{"SineA", 0.0, {}};
    const auto hessian_of_identity =
        make_coordinate_map<Frame::Grid, Frame::Inertial>(Identity{},
                                                          identity_sine)
            .hessian_space_space(points, time, functions_of_time);
    for (const auto& component : hessian_of_identity) {
      CHECK(component == DataVector(5, 0.0));
    }

    // All maps that are not the identity need a space-space Hessian, also if
    // none of the maps is time dependent
    for (const auto& map_without_hessian :
         {make_coordinate_map_base<Frame::Grid, Frame::Inertial>(affine),
          make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
              time_independent_sine, affine)}) {
      CHECK_THROWS_WITH(
          map_without_hessian->hessian_space_space(points),
          Catch::Matchers::ContainsSubstring(
              "The space-space Hessian is not implemented for the coordinate "
              "map") and
              Catch::Matchers::ContainsSubstring("ProductOf3Maps"));
    }
  }
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Domain.CoordinateMap", "[Domain][Unit]") {
  test_single_coordinate_map();
  test_coordinate_map_with_affine_map();
  test_coordinate_map_with_rotation_map();
  test_coordinate_map_with_rotation_map_datavector();
  test_coordinate_map_with_rotation_wedge();
  test_make_vector_coordinate_map_base();
  test_coordinate_maps_are_identity();
  test_time_dependent_map();
  #ifdef SPECTRE_AUTODIFF
  test_time_dependent_map_for_hessian();
  #endif
  test_push_back();
  test_jacobian_is_time_dependent();
  test_coords_frame_velocity_jacobians();
  test_hessians();
  static_assert(CoordinateMap_detail::has_combined_coords_frame_velocity_jacs_v<
                3, domain::CoordinateMaps::TimeDependent::Shape>);
  static_assert(
      not CoordinateMap_detail::has_combined_coords_frame_velocity_jacs_v<
          3, domain::CoordinateMaps::TimeDependent::Translation<3>>);
}
}  // namespace domain
