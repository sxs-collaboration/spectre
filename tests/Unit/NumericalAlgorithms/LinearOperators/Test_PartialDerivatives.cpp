// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <pup.h>
#include <random>
#include <string>
#include <type_traits>

#include "DataStructures/ApplyMatrices.hpp"
#include "DataStructures/ComplexDataVector.hpp"
#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/DataBox/TagName.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/IndexIterator.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Tags/TempTensor.hpp"
#include "DataStructures/Tensor/IndexType.hpp"
#include "DataStructures/Tensor/Metafunctions.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "DataStructures/VariablesTag.hpp"
#include "Domain/CoordinateMaps/Affine.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/DiscreteRotation.hpp"
#include "Domain/CoordinateMaps/Identity.hpp"
#include "Domain/CoordinateMaps/PolarToCartesian.hpp"
#include "Domain/CoordinateMaps/ProductMaps.hpp"
#include "Domain/CoordinateMaps/ProductMaps.tpp"
#include "Domain/CoordinateMaps/SphericalToCartesianPfaffian.hpp"
#include "Domain/Creators/Tags/FunctionsOfTime.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DgSubcell/Tags/ActiveGrid.hpp"
#include "Evolution/DgSubcell/Tags/Coordinates.hpp"
#include "Evolution/DgSubcell/Tags/ObserverCoordinates.hpp"
#include "Evolution/DgSubcell/Tags/ObserverMesh.hpp"
#include "Evolution/DiscontinuousGalerkin/NumberOfSubcellPoints.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/DataBox/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "Helpers/NumericalAlgorithms/Spectral/DiskTestFunctions.hpp"
#include "Helpers/NumericalAlgorithms/SphericalHarmonics/YlmTestFunctions.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivatives.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivatives.tpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/BasisFunctions/Fourier.hpp"
#include "NumericalAlgorithms/Spectral/BasisFunctions/Zernike.hpp"
#include "NumericalAlgorithms/Spectral/CollocationPoints.hpp"
#include "NumericalAlgorithms/Spectral/DifferentiationMatrix.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/MaximumNumberOfPoints.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/MinimumNumberOfPoints.hpp"
#include "NumericalAlgorithms/Spectral/ParityFromSymmetry.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/RealSphericalHarmonics.hpp"
#include "Time/Tags/Time.hpp"
#include "Utilities/CloneUniquePtrs.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/MakeArray.hpp"
#include "Utilities/TMPL.hpp"

namespace {
using Affine = domain::CoordinateMaps::Affine;
using Affine2D = domain::CoordinateMaps::ProductOf2Maps<Affine, Affine>;
using Affine3D = domain::CoordinateMaps::ProductOf3Maps<Affine, Affine, Affine>;

template <typename DataType, size_t Dim, class Frame = ::Frame::Grid>
struct Var1 : db::SimpleTag {
  using type = tnsr::i<DataType, Dim, Frame>;
  static auto f(const std::array<size_t, Dim>& coeffs,
                const tnsr::I<DataVector, Dim, Frame>& x) {
    tnsr::i<DataType, Dim, Frame> result(x.begin()->size(), 0.);
    for (size_t i = 0; i < Dim; ++i) {
      result.get(i) = (i + 2);
      for (size_t d = 0; d < Dim; ++d) {
        result.get(i) *= pow(x.get(d), gsl::at(coeffs, d));
      }
    }
    // Set the imaginary part
    if constexpr (std::is_same_v<DataType, ComplexDataVector>) {
      for (size_t i = 0; i < Dim; ++i) {
        ComplexDataVector imaginary_part(x.begin()->size(), 0.);
        imaginary_part = std::complex<double>(0., static_cast<double>(i) + 3);
        for (size_t d = 0; d < Dim; ++d) {
          imaginary_part *=
              (static_cast<double>(d) + 2) * pow(x.get(d), gsl::at(coeffs, d));
        }
        result.get(i) += imaginary_part;
      }
    }
    return result;
  }
  static auto df(const std::array<size_t, Dim>& coeffs,
                 const tnsr::I<DataVector, Dim, Frame>& x) {
    tnsr::ij<DataType, Dim, Frame> result(x.begin()->size(), 0.);
    for (size_t i = 0; i < Dim; ++i) {
      for (size_t j = 0; j < Dim; ++j) {
        result.get(i, j) = (j + 2);
        for (size_t d = 0; d < Dim; ++d) {
          if (d == i) {
            if (0 == gsl::at(coeffs, d)) {
              result.get(i, j) = 0.;
            } else {
              result.get(i, j) *=
                  gsl::at(coeffs, d) * pow(x.get(d), gsl::at(coeffs, d) - 1);
            }
          } else {
            result.get(i, j) *= pow(x.get(d), gsl::at(coeffs, d));
          }
        }
      }
    }
    // Set the imaginary part
    if constexpr (std::is_same_v<DataType, ComplexDataVector>) {
      for (size_t i = 0; i < Dim; ++i) {
        for (size_t j = 0; j < Dim; ++j) {
          ComplexDataVector imaginary_part(x.begin()->size(), 0.);
          imaginary_part = std::complex<double>(0., static_cast<double>(j) + 3);
          for (size_t d = 0; d < Dim; ++d) {
            if (d == i) {
              if (0 == gsl::at(coeffs, d)) {
                imaginary_part = 0.;
              } else {
                imaginary_part *= (static_cast<double>(d) + 2) *
                                  gsl::at(coeffs, d) *
                                  pow(x.get(d), gsl::at(coeffs, d) - 1);
              }
            } else {
              imaginary_part *= (static_cast<double>(d) + 2) *
                                pow(x.get(d), gsl::at(coeffs, d));
            }
          }
          result.get(i, j) += imaginary_part;
        }
      }
    }
    return result;
  }
};

template <typename DataType>
struct Var2 : db::SimpleTag {
  using type = Scalar<DataType>;
  template <size_t Dim, class Frame>
  static auto f(const std::array<size_t, Dim>& coeffs,
                const tnsr::I<DataVector, Dim, Frame>& x) {
    Scalar<DataType> result(x.begin()->size(), 1.);
    for (size_t d = 0; d < Dim; ++d) {
      result.get() *= pow(x.get(d), gsl::at(coeffs, d));
    }
    return result;
  }
  template <size_t Dim, class Frame>
  static auto df(const std::array<size_t, Dim>& coeffs,
                 const tnsr::I<DataVector, Dim, Frame>& x) {
    tnsr::i<DataType, Dim, Frame> result(x.begin()->size(), 1.);
    for (size_t i = 0; i < Dim; ++i) {
      for (size_t d = 0; d < Dim; ++d) {
        if (d == i) {
          if (0 == gsl::at(coeffs, d)) {
            result.get(i) = 0.0;
          } else {
            result.get(i) *=
                gsl::at(coeffs, d) * pow(x.get(d), gsl::at(coeffs, d) - 1);
          }
        } else {
          result.get(i) *= pow(x.get(d), gsl::at(coeffs, d));
        }
      }
    }
    return result;
  }
};

template <typename DataType, size_t Dim>
using two_vars = tmpl::list<Var1<DataType, Dim>, Var2<DataType>>;

template <typename DataType, size_t Dim>
using one_var = tmpl::list<Var1<DataType, Dim>>;

template <typename DataType>
using scalar_var = tmpl::list<Var2<DataType>>;

template <typename GradientTags, typename VariableTags, size_t Dim>
void test_logical_partial_derivative_per_tensor(
    const std::array<Variables<GradientTags>, Dim>& du,
    const Variables<VariableTags>& u, const Mesh<Dim>& mesh) {
  using VectorType = typename Variables<VariableTags>::vector_type;
  using ValueType = typename Variables<VariableTags>::value_type;
  tmpl::for_each<GradientTags>([&du, &mesh, &u](auto gradient_tag_v) {
    using gradient_tag = tmpl::type_from<decltype(gradient_tag_v)>;
    const auto single_du =
        logical_partial_derivative(get<gradient_tag>(u), mesh);
    for (size_t storage_index = 0; storage_index < get<gradient_tag>(u).size();
         ++storage_index) {
      for (size_t d = 0; d < Dim; ++d) {
        const auto deriv_tensor_index =
            prepend(get<gradient_tag>(u).get_tensor_index(storage_index), d);
        CHECK_ITERABLE_APPROX(single_du.get(deriv_tensor_index),
                              get<gradient_tag>(gsl::at(du, d))[storage_index]);
      }
    }
    std::decay_t<decltype(single_du)> single_du_not_null{};
    VectorType buffer{mesh.number_of_grid_points()};
    gsl::span<ValueType> buffer_view{buffer.data(), buffer.size()};
    logical_partial_derivative(make_not_null(&single_du_not_null),
                               make_not_null(&buffer_view),
                               get<gradient_tag>(u), mesh);
    CHECK_ITERABLE_APPROX(single_du_not_null, single_du);

    // Check we can do derivatives when the components of `u` aren't contiguous
    // in memory.
    // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
    std::decay_t<decltype(get<gradient_tag>(u))> non_contiguous_u =
        get<gradient_tag>(u);
    const auto non_contiguous_single_du =
        logical_partial_derivative(get<gradient_tag>(u), mesh);
    CHECK_ITERABLE_APPROX(non_contiguous_single_du, single_du);
  });
}

template <typename GradientTags, typename VariableTags, size_t Dim,
          typename DerivativeFrame>
void test_partial_derivative_per_tensor(
    const Variables<GradientTags>& du, const Variables<VariableTags>& u,
    const Mesh<Dim>& mesh,
    const InverseJacobian<DataVector, Dim, Frame::ElementLogical,
                          DerivativeFrame>& inverse_jacobian) {
  tmpl::for_each<GradientTags>(
      [&du, &mesh, &u, &inverse_jacobian](auto gradient_tag_v) {
        using gradient_tag = tmpl::type_from<decltype(gradient_tag_v)>;
        using var_tag = typename gradient_tag::tag;

        const auto single_du =
            partial_derivative(get<var_tag>(u), mesh, inverse_jacobian);

        Approx local_approx = Approx::custom().epsilon(1e-10).scale(1.0);
        CHECK_ITERABLE_CUSTOM_APPROX(single_du, get<gradient_tag>(du),
                                     local_approx);

        // Check we can do derivatives when the components of `u` aren't
        // contiguous in memory.
        // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
        const auto non_contiguous_u = get<var_tag>(u);
        const auto non_contiguous_single_du =
            partial_derivative(non_contiguous_u, mesh, inverse_jacobian);
        CHECK_ITERABLE_APPROX(non_contiguous_single_du, single_du);
      });
}

template <typename VariableTags, typename GradientTags = VariableTags>
void test_logical_partial_derivatives_1d(const Mesh<1>& mesh) {
  const size_t number_of_grid_points = mesh.number_of_grid_points();
  const DataVector& xi = Spectral::collocation_points(mesh.slice_through(0));
  Variables<VariableTags> u(number_of_grid_points);
  Variables<GradientTags> du_expected(number_of_grid_points);
  for (size_t a = 0; a < mesh.extents(0); ++a) {
    for (size_t n = 0; n < u.number_of_independent_components; ++n) {
      for (size_t s = 0; s < number_of_grid_points; ++s) {
        u.data()[s + n * number_of_grid_points]  // NOLINT
            = static_cast<double>(n + 1) * pow(xi[s], static_cast<double>(a));
      }
    }
    // Generate expected data
    for (size_t n = 0;
         n < Variables<GradientTags>::number_of_independent_components; ++n) {
      for (size_t s = 0; s < number_of_grid_points; ++s) {
        du_expected.data()[s + n * number_of_grid_points] =
            (0 == a ? 0.0
                    : static_cast<double>(a * (n + 1)) *
                          pow(xi[s], static_cast<double>(a - 1)));
      }
    }
    CHECK_VARIABLES_APPROX(
        (logical_partial_derivatives<GradientTags>(u, mesh)[0]), du_expected);
    std::array<Variables<GradientTags>, 1> du{};
    logical_partial_derivatives(make_not_null(&du), u, mesh);
    CHECK_VARIABLES_APPROX(du[0], du_expected);
    // We've checked that du is correct, now test that taking derivatives of
    // individual tensors gets the matching result.
    test_logical_partial_derivative_per_tensor(du, u, mesh);
  }
}

template <typename VariableTags, typename GradientTags = VariableTags>
void test_logical_partial_derivatives_2d(const Mesh<2>& mesh) {
  const size_t number_of_grid_points = mesh.number_of_grid_points();
  const DataVector& xi = Spectral::collocation_points(mesh.slice_through(0));
  const DataVector& eta = Spectral::collocation_points(mesh.slice_through(1));
  Variables<VariableTags> u(mesh.number_of_grid_points());
  std::array<Variables<GradientTags>, 2> du_expected{};
  du_expected[0].initialize(mesh.number_of_grid_points());
  du_expected[1].initialize(mesh.number_of_grid_points());
  const size_t a = mesh.extents(0) - 1;
  const size_t b = mesh.extents(1) - 1;
  for (size_t n = 0; n < u.number_of_independent_components; ++n) {
    for (IndexIterator<2> ii(mesh.extents()); ii; ++ii) {
      u.data()[ii.collapsed_index() + n * number_of_grid_points] =  // NOLINT
          static_cast<double>(n + 1) *
          pow(xi[ii()[0]], static_cast<double>(a)) *
          pow(eta[ii()[1]], static_cast<double>(b));
    }
  }
  // Generate expected data
  for (size_t n = 0;
       n < Variables<GradientTags>::number_of_independent_components; ++n) {
    for (IndexIterator<2> ii(mesh.extents()); ii; ++ii) {
      du_expected[0].data()[ii.collapsed_index() + n * number_of_grid_points] =
          (0 == a ? 0.0
                  : static_cast<double>(a * (n + 1)) *
                        pow(xi[ii()[0]], static_cast<double>(a - 1)) *
                        pow(eta[ii()[1]], static_cast<double>(b)));
      du_expected[1].data()[ii.collapsed_index() + n * number_of_grid_points] =
          (0 == b ? 0.0
                  : static_cast<double>(b * (n + 1)) *
                        pow(xi[ii()[0]], static_cast<double>(a)) *
                        pow(eta[ii()[1]],
                            static_cast<double>(static_cast<double>(b - 1))));
    }
  }
  const auto du = logical_partial_derivatives<GradientTags>(u, mesh);
  CHECK_VARIABLES_APPROX(du[0], du_expected[0]);
  CHECK_VARIABLES_APPROX(du[1], du_expected[1]);
  // We've checked that du is correct, now test that taking derivatives of
  // individual tensors gets the matching result.
  test_logical_partial_derivative_per_tensor(du, u, mesh);
}

template <typename VariableTags, typename GradientTags = VariableTags>
void test_logical_partial_derivatives_3d(const Mesh<3>& mesh) {
  const size_t number_of_grid_points = mesh.number_of_grid_points();
  const DataVector& xi = Spectral::collocation_points(mesh.slice_through(0));
  const DataVector& eta = Spectral::collocation_points(mesh.slice_through(1));
  const DataVector& zeta = Spectral::collocation_points(mesh.slice_through(2));
  Variables<VariableTags> u(number_of_grid_points);
  std::array<Variables<GradientTags>, 3> du_expected{};
  du_expected[0].initialize(number_of_grid_points);
  du_expected[1].initialize(number_of_grid_points);
  du_expected[2].initialize(number_of_grid_points);
  const size_t a = mesh.extents(0) - 1;
  const size_t b = mesh.extents(1) - 1;
  const size_t c = mesh.extents(2) - 1;
  for (size_t n = 0; n < u.number_of_independent_components; ++n) {
    for (IndexIterator<3> ii(mesh.extents()); ii; ++ii) {
      u.data()[ii.collapsed_index() + n * number_of_grid_points] =  // NOLINT
          static_cast<double>(n + 1) *
          pow(xi[ii()[0]], static_cast<double>(a)) *
          pow(eta[ii()[1]], static_cast<double>(b)) *
          pow(zeta[ii()[2]], static_cast<double>(c));
    }
  }
  // Generate expected data
  for (size_t n = 0;
       n < Variables<GradientTags>::number_of_independent_components; ++n) {
    for (IndexIterator<3> ii(mesh.extents()); ii; ++ii) {
      du_expected[0].data()[ii.collapsed_index() + n * number_of_grid_points] =
          (0 == a ? 0.0
                  : static_cast<double>(a * (n + 1)) *
                        pow(xi[ii()[0]], static_cast<double>(a - 1)) *
                        pow(eta[ii()[1]], static_cast<double>(b)) *
                        pow(zeta[ii()[2]], static_cast<double>(c)));
      du_expected[1].data()[ii.collapsed_index() + n * number_of_grid_points] =
          (0 == b ? 0.0
                  : static_cast<double>(b * (n + 1)) *
                        pow(xi[ii()[0]], static_cast<double>(a)) *
                        pow(eta[ii()[1]], static_cast<double>(b - 1)) *
                        pow(zeta[ii()[2]], static_cast<double>(c)));
      du_expected[2].data()[ii.collapsed_index() + n * number_of_grid_points] =
          (0 == c ? 0.0
                  : static_cast<double>(c * (n + 1)) *
                        pow(xi[ii()[0]], static_cast<double>(a)) *
                        pow(eta[ii()[1]], static_cast<double>(b)) *
                        pow(zeta[ii()[2]], static_cast<double>(c - 1)));
    }
  }
  const auto du = logical_partial_derivatives<GradientTags>(u, mesh);
  CHECK_VARIABLES_APPROX(du[0], du_expected[0]);
  CHECK_VARIABLES_APPROX(du[1], du_expected[1]);
  CHECK_VARIABLES_APPROX(du[2], du_expected[2]);
  // We've checked that du is correct, now test that taking derivatives of
  // individual tensors gets the matching result.
  test_logical_partial_derivative_per_tensor(du, u, mesh);
}

template <size_t l, int m, typename VariableTags,
          typename GradientTags = VariableTags>
void test_logical_partial_derivatives_spherical_shell(const size_t n_r,
                                                      const size_t L) {
  const Mesh<3> mesh{
      {n_r, L + 1, 2 * L + 1},
      {Spectral::Basis::Legendre, Spectral::Basis::SphericalHarmonic,
       Spectral::Basis::SphericalHarmonic},
      {Spectral::Quadrature::Gauss, Spectral::Quadrature::Gauss,
       Spectral::Quadrature::Equiangular}};
  const auto x = logical_coordinates(mesh);
  const DataVector r = x[0] + 2.0;
  const size_t number_of_grid_points = mesh.number_of_grid_points();
  const YlmTestFunctions::Ylm<l, m> y_lm{n_r, L, L};
  Variables<VariableTags> u{number_of_grid_points};
  for (size_t n = 0; n < u.number_of_independent_components; ++n) {
    DataVector component_ref(u.data() + n * number_of_grid_points,
                             number_of_grid_points);
    component_ref = (1.0 + static_cast<double>(n)) *
                    pow(r, -1.0 + static_cast<double>(n_r)) * y_lm.f();
  }
  std::array<Variables<GradientTags>, 3> du_expected{};
  du_expected[0].initialize(number_of_grid_points);
  du_expected[1].initialize(number_of_grid_points);
  du_expected[2].initialize(number_of_grid_points);
  for (size_t n = 0;
       n < Variables<GradientTags>::number_of_independent_components; ++n) {
    DataVector du_dxi_ref(du_expected[0].data() + n * number_of_grid_points,
                          number_of_grid_points);
    if (n_r == 1) {
      du_dxi_ref = 0.0;
    } else {
      du_dxi_ref = (-1.0 + static_cast<double>(n_r)) *
                   (1.0 + static_cast<double>(n)) *
                   pow(r, -2.0 + static_cast<double>(n_r)) * y_lm.f();
    }
    DataVector du_dth_ref(du_expected[1].data() + n * number_of_grid_points,
                          number_of_grid_points);
    du_dth_ref = (1.0 + static_cast<double>(n)) *
                 pow(r, -1.0 + static_cast<double>(n_r)) * y_lm.df_dth();
    DataVector du_dph_ref(du_expected[2].data() + n * number_of_grid_points,
                          number_of_grid_points);
    du_dph_ref = (1.0 + static_cast<double>(n)) *
                 pow(r, -1.0 + static_cast<double>(n_r)) * y_lm.df_dph();
  }
  const auto du = logical_partial_derivatives<GradientTags>(u, mesh);
  Approx local_approx = Approx::custom().epsilon(1.0e-13).scale(1.0);
  CHECK_VARIABLES_CUSTOM_APPROX(du[0], du_expected[0], local_approx);
  CHECK_VARIABLES_CUSTOM_APPROX(du[1], du_expected[1], local_approx);
  CHECK_VARIABLES_CUSTOM_APPROX(du[2], du_expected[2], local_approx);
  // We've checked that du is correct, now test that taking derivatives of
  // individual tensors gets the matching result.
  test_logical_partial_derivative_per_tensor(du, u, mesh);
}

template <size_t l, int m, typename VariableTags,
          typename GradientTags = VariableTags>
void test_logical_partial_derivatives_ball(const size_t n_r, const size_t L) {
  constexpr size_t l_val = l;
  constexpr int m_val = m;
  CAPTURE(l_val);
  CAPTURE(m_val);
  CAPTURE(n_r);
  CAPTURE(L);
  const Mesh<3> mesh{
      {n_r, L + 1, 2 * L + 1},
      {Spectral::Basis::ZernikeB3, Spectral::Basis::ZernikeB3,
       Spectral::Basis::ZernikeB3},
      {Spectral::Quadrature::GaussRadauUpper, Spectral::Quadrature::Gauss,
       Spectral::Quadrature::Equiangular}};
  const auto x = logical_coordinates(mesh);
  // Radial coordinate: ZernikeB3 logical coord xi in [-1,1] maps to r in [0,1]
  const DataVector r = 0.5 * (get<0>(x) + 1.0);
  const size_t number_of_grid_points = mesh.number_of_grid_points();
  // Ylm uses the same angular grid (SPHEREPACK) regardless of radial basis
  const YlmTestFunctions::Ylm<l, m> y_lm{n_r, L, L};

  // Use r^l + r^{l+2} when the higher mode fits in the basis.
  // r^{l+2} is in the ZernikeB3 even(odd)-parity basis with n_r points when
  // 2*n_r > l+2, exercising beyond the first column of D_even / D_odd.
  const bool has_higher_radial_mode = 2 * n_r > l + 2;
  DataVector radial_f = pow(r, static_cast<double>(l));
  DataVector d_radial_f(number_of_grid_points, 0.0);
  if (l > 0) {
    d_radial_f = static_cast<double>(l) * pow(r, static_cast<double>(l) - 1.0);
  }
  if (has_higher_radial_mode) {
    radial_f += pow(r, static_cast<double>(l + 2));
    d_radial_f +=
        static_cast<double>(l + 2) * pow(r, static_cast<double>(l + 1));
  }

  Variables<VariableTags> u{number_of_grid_points};
  for (size_t n = 0; n < u.number_of_independent_components; ++n) {
    DataVector component_ref(u.data() + n * number_of_grid_points,
                             number_of_grid_points);
    component_ref = (1.0 + static_cast<double>(n)) * radial_f * y_lm.f();
  }
  std::array<Variables<GradientTags>, 3> du_expected{};
  du_expected[0].initialize(number_of_grid_points);
  du_expected[1].initialize(number_of_grid_points);
  du_expected[2].initialize(number_of_grid_points);
  for (size_t n = 0;
       n < Variables<GradientTags>::number_of_independent_components; ++n) {
    DataVector du_dxi_ref(du_expected[0].data() + n * number_of_grid_points,
                          number_of_grid_points);
    // d/dxi = (dr/dxi) * d/dr = 0.5 * d/dr; d_radial_f encodes both terms.
    du_dxi_ref = 0.5 * (1.0 + static_cast<double>(n)) * d_radial_f * y_lm.f();
    DataVector du_dth_ref(du_expected[1].data() + n * number_of_grid_points,
                          number_of_grid_points);
    du_dth_ref = (1.0 + static_cast<double>(n)) * radial_f * y_lm.df_dth();
    DataVector du_dph_ref(du_expected[2].data() + n * number_of_grid_points,
                          number_of_grid_points);
    du_dph_ref = (1.0 + static_cast<double>(n)) * radial_f * y_lm.df_dph();
  }
  const auto du = logical_partial_derivatives<GradientTags>(u, mesh);
  const Approx local_approx = Approx::custom().epsilon(1.0e-13).scale(1.0);
  CHECK_VARIABLES_CUSTOM_APPROX(du[0], du_expected[0], local_approx);
  CHECK_VARIABLES_CUSTOM_APPROX(du[1], du_expected[1], local_approx);
  CHECK_VARIABLES_CUSTOM_APPROX(du[2], du_expected[2], local_approx);
  test_logical_partial_derivative_per_tensor(du, u, mesh);
}

// Test with a function that has non-zero contributions from both even-l and
// odd-l spectral modes simultaneously. This exercises the gather/scatter logic
// that partitions modes by parity
template <typename VariableTags, typename GradientTags = VariableTags>
void test_logical_partial_derivatives_ball_mixed_parity(const size_t n_r,
                                                        const size_t L) {
  ASSERT(L > 2, "n_x^2 derivative not representable");
  CAPTURE(n_r);
  CAPTURE(L);
  const Mesh<3> mesh{
      {n_r, L + 1, 2 * L + 1},
      {Spectral::Basis::ZernikeB3, Spectral::Basis::ZernikeB3,
       Spectral::Basis::ZernikeB3},
      {Spectral::Quadrature::GaussRadauUpper, Spectral::Quadrature::Gauss,
       Spectral::Quadrature::Equiangular}};
  const auto x = logical_coordinates(mesh);
  const DataVector r = 0.5 * (get<0>(x) + 1.0);
  const size_t number_of_grid_points = mesh.number_of_grid_points();
  const DataVector& theta = get<1>(x);
  const DataVector& phi = get<2>(x);

  // f_even = n_x^2: even total degree, l=0 and l=2 modes.
  // f_odd  = n_x  : odd total degree, pure l=1 mode.
  const YlmTestFunctions::ProductOfPolynomials f_even{2, 0, 0};
  const YlmTestFunctions::ProductOfPolynomials f_odd{1, 0, 0};
  const DataVector fe = f_even(theta, phi);
  const DataVector fo = f_odd(theta, phi);
  const DataVector fe_dth = f_even.df_dth(theta, phi);
  const DataVector fo_dth = f_odd.df_dth(theta, phi);
  // logical_partial_derivatives stores the Pfaffian
  // (1 / sin \theta) \partial f / \partial \phi in the \phi slot (SPHEREPACK
  // convention), not the partial derivative itself.
  // ProductOfPolynomials::df_dph() returns the partial derivative, so we
  // manually add in the Pfaffians
  const DataVector fe_pfaff_dph = -2.0 * sin(theta) * cos(phi) * sin(phi);
  const DataVector fo_pfaff_dph = -sin(phi);

  Variables<VariableTags> u{number_of_grid_points};
  for (size_t n = 0; n < u.number_of_independent_components; ++n) {
    DataVector component_ref(u.data() + n * number_of_grid_points,
                             number_of_grid_points);
    component_ref = (1.0 + static_cast<double>(n)) * (r * r * fe + r * fo);
  }
  std::array<Variables<GradientTags>, 3> du_expected{};
  du_expected[0].initialize(number_of_grid_points);
  du_expected[1].initialize(number_of_grid_points);
  du_expected[2].initialize(number_of_grid_points);
  for (size_t n = 0;
       n < Variables<GradientTags>::number_of_independent_components; ++n) {
    const double cn = 1.0 + static_cast<double>(n);
    DataVector du_dxi_ref(du_expected[0].data() + n * number_of_grid_points,
                          number_of_grid_points);
    // d/dxi = 0.5 * d/dr: d(r^2 fe + r fo)/dr = 2r*fe + fo
    du_dxi_ref = cn * 0.5 * (2.0 * r * fe + fo);
    DataVector du_dth_ref(du_expected[1].data() + n * number_of_grid_points,
                          number_of_grid_points);
    du_dth_ref = cn * (r * r * fe_dth + r * fo_dth);
    DataVector du_dph_ref(du_expected[2].data() + n * number_of_grid_points,
                          number_of_grid_points);
    du_dph_ref = cn * (r * r * fe_pfaff_dph + r * fo_pfaff_dph);
  }
  const auto du = logical_partial_derivatives<GradientTags>(u, mesh);
  const Approx local_approx = Approx::custom().epsilon(1.0e-13).scale(1.0);
  CHECK_VARIABLES_CUSTOM_APPROX(du[0], du_expected[0], local_approx);
  CHECK_VARIABLES_CUSTOM_APPROX(du[1], du_expected[1], local_approx);
  CHECK_VARIABLES_CUSTOM_APPROX(du[2], du_expected[2], local_approx);
  test_logical_partial_derivative_per_tensor(du, u, mesh);
}

template <typename VariableTags, typename GradientTags = VariableTags>
void test_logical_partial_derivatives_disk(const size_t n_r,
                                           const size_t n_phi) {
  CAPTURE(n_r);
  CAPTURE(n_phi);
  const Mesh<2> mesh{{n_r, n_phi},
                     {Spectral::Basis::ZernikeB2, Spectral::Basis::ZernikeB2},
                     {Spectral::Quadrature::GaussRadauUpper,
                      Spectral::Quadrature::Equiangular}};
  const auto x = logical_coordinates(mesh);
  const DataVector r = 0.5 * (x[0] + 1.0);
  const DataVector& phi = x[1];
  const size_t number_of_grid_points = mesh.number_of_grid_points();
  const size_t k_max = n_phi / 2;
  const size_t pow_nx = k_max / 2;
  const size_t pow_ny = k_max - pow_nx;
  const DiskTestFunctions::ProductOfPolynomials f1{pow_nx, pow_ny};
  const DiskTestFunctions::ProductOfPolynomials f2{
      pow_nx > 0 ? pow_nx - 1 : pow_nx, pow_ny};
  const DiskTestFunctions::ProductOfPolynomials f3{
      pow_nx, pow_ny > 0 ? pow_ny - 1 : pow_ny};
  Variables<VariableTags> u{number_of_grid_points};
  for (size_t n = 0; n < u.number_of_independent_components; ++n) {
    DataVector component_ref(u.data() + n * number_of_grid_points,
                             number_of_grid_points);
    switch (n % 3) {
      case 0:
        component_ref = f1(r, phi);
        break;
      case 1:
        component_ref = f2(r, phi);
        break;
      case 2:
        component_ref = f3(r, phi);
        break;
      default:
        ERROR("Cannot get here");
    }
  }
  std::array<Variables<GradientTags>, 2> du_expected{};
  du_expected[0].initialize(number_of_grid_points);
  du_expected[1].initialize(number_of_grid_points);
  for (size_t n = 0;
       n < Variables<GradientTags>::number_of_independent_components; ++n) {
    DataVector du_dr_ref(du_expected[0].data() + n * number_of_grid_points,
                         number_of_grid_points);
    DataVector du_dph_ref(du_expected[1].data() + n * number_of_grid_points,
                          number_of_grid_points);
    // radial derivative factor of 1/2 from the fact that we provided an
    // affine map to get from logical [-1,1] to actual logical [0,1]
    // coordinates. This is correctly handled by the jacobian factor when
    // one calls partial_derivatives()
    switch (n % 3) {
      case 0:
        du_dr_ref = 0.5 * f1.df_dr(r, phi);
        du_dph_ref = f1.df_dph(r, phi);
        break;
      case 1:
        du_dr_ref = 0.5 * f2.df_dr(r, phi);
        du_dph_ref = f2.df_dph(r, phi);
        break;
      case 2:
        du_dr_ref = 0.5 * f3.df_dr(r, phi);
        du_dph_ref = f3.df_dph(r, phi);
        break;
      default:
        ERROR("Cannot get here");
    }
  }
  const auto du = logical_partial_derivatives<GradientTags>(u, mesh);
  const Approx local_approx = Approx::custom().epsilon(1.0e-13).scale(1.0);
  CHECK_VARIABLES_CUSTOM_APPROX(du[0], du_expected[0], local_approx);
  CHECK_VARIABLES_CUSTOM_APPROX(du[1], du_expected[1], local_approx);
  // We've checked that du is correct, now test that taking derivatives of
  // individual tensors gets the matching result.
  test_logical_partial_derivative_per_tensor(du, u, mesh);
}

template <typename VariableTags, typename GradientTags = VariableTags>
void test_logical_partial_derivatives_half_annulus(const size_t n_r,
                                                   const size_t n_phi) {
  CAPTURE(n_r);
  CAPTURE(n_phi);
  const Mesh<2> mesh{
      {n_r, n_phi},
      {Spectral::Basis::Legendre, Spectral::Basis::HalfFourier},
      {Spectral::Quadrature::GaussLobatto, Spectral::Quadrature::Equiangular}};
  const auto x = logical_coordinates(mesh);
  const DataVector& r = x[0];
  const DataVector& phi = x[1];
  const size_t num_grid_points = mesh.number_of_grid_points();

  const auto max_radial_pow = static_cast<double>(n_r - 1);
  const DataVector xi_a = pow(r, max_radial_pow);
  const DataVector d_xi_a = max_radial_pow == 0
                                ? DataVector(num_grid_points, 0.0)
                                : max_radial_pow * pow(r, max_radial_pow - 1.0);

  // Determine per-component phi-parity at compile time from tensor symmetries.
  // HalfFourier uses IncludeZ=true (rotation by pi about y: both x and z flip).
  constexpr size_t n_comp =
      Variables<VariableTags>::number_of_independent_components;
  constexpr auto parity_info =
      Spectral::compute_parity_list<VariableTags, true>();
  constexpr auto parity_run_lengths = std::get<0>(parity_info);
  std::array<Spectral::Parity, n_comp> component_parity{};
  {
    size_t ic = 0;
    bool is_even = true;
    for (const auto seg_size : parity_run_lengths) {
      if (seg_size == 0) {
        if (is_even) {
          is_even = false;
          continue;
        } else {
          break;
        }
      }
      for (size_t k = 0; k < seg_size; ++k, ++ic) {
        gsl::at(component_parity, ic) =
            is_even ? Spectral::Parity::Even : Spectral::Parity::Odd;
      }
      is_even = not is_even;
    }
  }

  Variables<VariableTags> u{num_grid_points};
  for (size_t ic = 0; ic < n_comp; ++ic) {
    DataVector comp(u.data() + ic * num_grid_points, num_grid_points);
    if (gsl::at(component_parity, ic) == Spectral::Parity::Odd) {
      comp = xi_a * sin(phi);
    } else {
      comp = xi_a * cos(phi);
    }
  }

  std::array<Variables<GradientTags>, 2> du_expected{};
  du_expected[0].initialize(num_grid_points);
  du_expected[1].initialize(num_grid_points);

  constexpr size_t n_grad_comp =
      Variables<GradientTags>::number_of_independent_components;
  for (size_t ic = 0; ic < n_grad_comp; ++ic) {
    DataVector du_dr(du_expected[0].data() + ic * num_grid_points,
                     num_grid_points);
    DataVector du_dphi(du_expected[1].data() + ic * num_grid_points,
                       num_grid_points);
    if (gsl::at(component_parity, ic) == Spectral::Parity::Odd) {
      du_dr = d_xi_a * sin(phi);
      du_dphi = xi_a * cos(phi);
    } else {
      du_dr = d_xi_a * cos(phi);
      du_dphi = -xi_a * sin(phi);
    }
  }

  const auto du = logical_partial_derivatives<GradientTags>(u, mesh);
  const Approx local_approx = Approx::custom().epsilon(1.0e-13).scale(1.0);
  CHECK_VARIABLES_CUSTOM_APPROX(du[0], du_expected[0], local_approx);
  CHECK_VARIABLES_CUSTOM_APPROX(du[1], du_expected[1], local_approx);
  // We've checked that du is correct, now test that taking derivatives of
  // individual tensors gets the matching result.
  test_logical_partial_derivative_per_tensor(du, u, mesh);
}

template <typename VariableTags, typename GradientTags = VariableTags>
void test_logical_partial_derivatives_cylinder(const size_t n_r,
                                               const size_t n_phi,
                                               const size_t n_z) {
  CAPTURE(n_r);
  CAPTURE(n_phi);
  CAPTURE(n_z);
  const Mesh<3> mesh{
      {n_r, n_phi, n_z},
      {Spectral::Basis::ZernikeB2, Spectral::Basis::ZernikeB2,
       Spectral::Basis::Legendre},
      {Spectral::Quadrature::GaussRadauUpper, Spectral::Quadrature::Equiangular,
       Spectral::Quadrature::GaussLobatto}};
  const auto x = logical_coordinates(mesh);
  const DataVector r = 0.5 * (x[0] + 1.0);
  const DataVector& phi = x[1];
  const DataVector& z = x[2];
  const size_t number_of_grid_points = mesh.number_of_grid_points();
  const size_t k_max = n_phi / 2;
  const size_t pow_nx = k_max / 2;
  const size_t pow_ny = k_max - pow_nx;
  const DiskTestFunctions::ProductOfPolynomials f{pow_nx, pow_ny};
  Variables<VariableTags> u{number_of_grid_points};
  for (size_t n = 0; n < u.number_of_independent_components; ++n) {
    DataVector component_ref(u.data() + n * number_of_grid_points,
                             number_of_grid_points);
    component_ref = (1.0 + static_cast<double>(n)) *
                    pow(z, -1.0 + static_cast<double>(n_z)) * f(r, phi);
  }
  std::array<Variables<GradientTags>, 3> du_expected{};
  du_expected[0].initialize(number_of_grid_points);
  du_expected[1].initialize(number_of_grid_points);
  du_expected[2].initialize(number_of_grid_points);
  for (size_t n = 0;
       n < Variables<GradientTags>::number_of_independent_components; ++n) {
    DataVector du_dr_ref(du_expected[0].data() + n * number_of_grid_points,
                         number_of_grid_points);
    // radial derivative factor of 1/2 from the fact that we provided an
    // affine map to get from logical [-1,1] to actual logical [0,1]
    // coordinates. This is correctly handled by the jacobian factor when
    // one calls partial_derivatives()
    du_dr_ref = 0.5 * (1.0 + static_cast<double>(n)) *
                pow(z, -1.0 + static_cast<double>(n_z)) * f.df_dr(r, phi);
    DataVector du_dph_ref(du_expected[1].data() + n * number_of_grid_points,
                          number_of_grid_points);
    du_dph_ref = (1.0 + static_cast<double>(n)) *
                 pow(z, -1.0 + static_cast<double>(n_z)) * f.df_dph(r, phi);
    DataVector du_dzeta_ref(du_expected[2].data() + n * number_of_grid_points,
                            number_of_grid_points);
    if (n_z == 1) {
      du_dzeta_ref = 0.0;
    } else {
      du_dzeta_ref = (-1.0 + static_cast<double>(n_z)) *
                     (1.0 + static_cast<double>(n)) *
                     pow(z, -2.0 + static_cast<double>(n_z)) * f(r, phi);
    }
  }
  const auto du = logical_partial_derivatives<GradientTags>(u, mesh);
  const Approx local_approx = Approx::custom().epsilon(1.0e-13).scale(1.0);
  CHECK_VARIABLES_CUSTOM_APPROX(du[0], du_expected[0], local_approx);
  CHECK_VARIABLES_CUSTOM_APPROX(du[1], du_expected[1], local_approx);
  CHECK_VARIABLES_CUSTOM_APPROX(du[2], du_expected[2], local_approx);
  // We've checked that du is correct, now test that taking derivatives of
  // individual tensors gets the matching result.
  test_logical_partial_derivative_per_tensor(du, u, mesh);
}

template <typename VariableTags, typename GradientTags = VariableTags>
void test_partial_derivatives_1d(const Mesh<1>& mesh) {
  const size_t number_of_grid_points = mesh.number_of_grid_points();
  const Affine x_map{-1.0, 1.0, -0.3, 0.7};
  const auto map_1d =
      domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
          Affine{x_map});
  const auto x = map_1d(logical_coordinates(mesh));
  const InverseJacobian<DataVector, 1, Frame::ElementLogical, Frame::Grid>
      inverse_jacobian(number_of_grid_points, 2.0);

  Variables<VariableTags> u(number_of_grid_points);
  Variables<
      db::wrap_tags_in<Tags::deriv, GradientTags, tmpl::size_t<1>, Frame::Grid>>
      expected_du(number_of_grid_points);
  Approx local_approx = Approx::custom().epsilon(1e-10).scale(1.0);
  for (size_t a = 0; a < mesh.extents(0); ++a) {
    CAPTURE(a);
    tmpl::for_each<VariableTags>([&a, &x, &u](auto tag) {
      using Tag = tmpl::type_from<decltype(tag)>;
      get<Tag>(u) = Tag::f({{a}}, x);
    });
    tmpl::for_each<GradientTags>([&a, &x, &expected_du](auto tag) {
      using Tag = typename decltype(tag)::type;
      using DerivativeTag = Tags::deriv<Tag, tmpl::size_t<1>, Frame::Grid>;
      get<DerivativeTag>(expected_du) = Tag::df({{a}}, x);
    });

    CHECK_VARIABLES_CUSTOM_APPROX(
        (partial_derivatives<GradientTags>(u, mesh, inverse_jacobian)),
        expected_du, local_approx);
    using vars_type =
        decltype(partial_derivatives<GradientTags>(u, mesh, inverse_jacobian));
    vars_type du{};
    partial_derivatives(make_not_null(&du), u, mesh, inverse_jacobian);
    CHECK_VARIABLES_CUSTOM_APPROX(du, expected_du, local_approx);
    partial_derivatives(make_not_null(&du),
                        logical_partial_derivatives<GradientTags>(u, mesh),
                        inverse_jacobian);
    CHECK_VARIABLES_CUSTOM_APPROX(du, expected_du, local_approx);
    // We've checked that du is correct, now test that taking derivatives of
    // individual tensors gets the matching result.
    test_partial_derivative_per_tensor(expected_du, u, mesh, inverse_jacobian);
  }
}

template <typename VariableTags, typename GradientTags = VariableTags>
void test_partial_derivatives_2d(const Mesh<2>& mesh) {
  const size_t number_of_grid_points = mesh.number_of_grid_points();
  const auto prod_map2d =
      domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
          Affine2D{Affine{-1.0, 1.0, -0.3, 0.7}, Affine{-1.0, 1.0, 0.3, 0.55}});
  const auto x = prod_map2d(logical_coordinates(mesh));
  InverseJacobian<DataVector, 2, Frame::ElementLogical, Frame::Grid>
      inverse_jacobian(number_of_grid_points, 0.0);
  inverse_jacobian.get(0, 0) = 2.0;
  inverse_jacobian.get(1, 1) = 8.0;

  Variables<VariableTags> u(number_of_grid_points);
  Variables<
      db::wrap_tags_in<Tags::deriv, GradientTags, tmpl::size_t<2>, Frame::Grid>>
      expected_du(number_of_grid_points);
  Approx local_approx = Approx::custom().epsilon(1e-10).scale(1.0);
  for (size_t a = 0; a < mesh.extents(0); ++a) {
    for (size_t b = 0; b < mesh.extents(1); ++b) {
      tmpl::for_each<VariableTags>([&a, &b, &x, &u](auto tag) {
        using Tag = typename decltype(tag)::type;
        get<Tag>(u) = Tag::f({{a, b}}, x);
      });
      tmpl::for_each<GradientTags>([&a, &b, &x, &expected_du](auto tag) {
        using Tag = typename decltype(tag)::type;
        using DerivativeTag = Tags::deriv<Tag, tmpl::size_t<2>, Frame::Grid>;
        get<DerivativeTag>(expected_du) = Tag::df({{a, b}}, x);
      });

      CHECK_VARIABLES_CUSTOM_APPROX(
          (partial_derivatives<GradientTags>(u, mesh, inverse_jacobian)),
          expected_du, local_approx);
      using vars_type = decltype(partial_derivatives<GradientTags>(
          u, mesh, inverse_jacobian));
      vars_type du{};
      partial_derivatives(make_not_null(&du), u, mesh, inverse_jacobian);
      CHECK_VARIABLES_CUSTOM_APPROX(du, expected_du, local_approx);

      vars_type du_with_logical{};
      partial_derivatives(make_not_null(&du_with_logical),
                          logical_partial_derivatives<GradientTags>(u, mesh),
                          inverse_jacobian);
      CHECK_VARIABLES_CUSTOM_APPROX(du_with_logical, expected_du, local_approx);

      // We've checked that du is correct, now test that taking derivatives of
      // individual tensors gets the matching result.
      test_partial_derivative_per_tensor(du, u, mesh, inverse_jacobian);
    }
  }
}

template <typename VariableTags, typename GradientTags = VariableTags>
void test_partial_derivatives_3d(const Mesh<3>& mesh) {
  const size_t number_of_grid_points = mesh.number_of_grid_points();
  const auto prod_map3d =
      domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
          Affine3D{Affine{-1.0, 1.0, -0.3, 0.7}, Affine{-1.0, 1.0, 0.3, 0.55},
                   Affine{-1.0, 1.0, 2.3, 2.8}});
  const auto x = prod_map3d(logical_coordinates(mesh));
  InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Grid>
      inverse_jacobian(number_of_grid_points, 0.0);
  inverse_jacobian.get(0, 0) = 2.0;
  inverse_jacobian.get(1, 1) = 8.0;
  inverse_jacobian.get(2, 2) = 4.0;

  Variables<VariableTags> u(number_of_grid_points);
  Variables<
      db::wrap_tags_in<Tags::deriv, GradientTags, tmpl::size_t<3>, Frame::Grid>>
      expected_du(number_of_grid_points);
  Approx local_approx = Approx::custom().epsilon(1e-9).scale(1.0);
  for (size_t a = 0; a < mesh.extents(0) / 2; ++a) {
    for (size_t b = 0; b < mesh.extents(1) / 2; ++b) {
      for (size_t c = 0; c < mesh.extents(2) / 2; ++c) {
        tmpl::for_each<VariableTags>([&a, &b, &c, &x, &u](auto tag) {
          using Tag = typename decltype(tag)::type;
          get<Tag>(u) = Tag::f({{a, b, c}}, x);
        });
        tmpl::for_each<GradientTags>([&a, &b, &c, &x, &expected_du](auto tag) {
          using Tag = typename decltype(tag)::type;
          using DerivativeTag = Tags::deriv<Tag, tmpl::size_t<3>, Frame::Grid>;
          get<DerivativeTag>(expected_du) = Tag::df({{a, b, c}}, x);
        });

        CHECK_VARIABLES_CUSTOM_APPROX(
            (partial_derivatives<GradientTags>(u, mesh, inverse_jacobian)),
            expected_du, local_approx);
        using vars_type = decltype(partial_derivatives<GradientTags>(
            u, mesh, inverse_jacobian));
        vars_type du{};
        partial_derivatives(make_not_null(&du), u, mesh, inverse_jacobian);
        CHECK_VARIABLES_CUSTOM_APPROX(du, expected_du, local_approx);

        vars_type du_with_logical{};
        partial_derivatives(make_not_null(&du_with_logical),
                            logical_partial_derivatives<GradientTags>(u, mesh),
                            inverse_jacobian);
        CHECK_VARIABLES_CUSTOM_APPROX(du_with_logical, expected_du,
                                      local_approx);

        // We've checked that du is correct, now test that taking derivatives of
        // individual tensors gets the matching result.
        test_partial_derivative_per_tensor(du, u, mesh, inverse_jacobian);
      }
    }
  }
}

template <typename VariableTags, typename GradientTags = VariableTags>
void test_partial_derivatives_spherical_shell() {
  const size_t L = 4;
  const size_t n_r = 4;
  const Mesh<3> mesh{
      {n_r, L + 1, 2 * L + 1},
      {Spectral::Basis::Legendre, Spectral::Basis::SphericalHarmonic,
       Spectral::Basis::SphericalHarmonic},
      {Spectral::Quadrature::Gauss, Spectral::Quadrature::Gauss,
       Spectral::Quadrature::Equiangular}};
  const size_t number_of_grid_points = mesh.number_of_grid_points();
  const auto prod_map3d =
      domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
          domain::CoordinateMaps::ProductOf2Maps<
              Affine, domain::CoordinateMaps::Identity<2>>{
              Affine{-1.0, 1.0, 1.0, 1.5},
              domain::CoordinateMaps::Identity<2>{}},
          domain::CoordinateMaps::SphericalToCartesianPfaffian{});
  const auto xi = logical_coordinates(mesh);
  const auto x = prod_map3d(xi);
  const InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Grid>
      inverse_jacobian = prod_map3d.inv_jacobian(xi);

  Variables<VariableTags> u(number_of_grid_points);
  Variables<
      db::wrap_tags_in<Tags::deriv, GradientTags, tmpl::size_t<3>, Frame::Grid>>
      expected_du(number_of_grid_points);
  Approx local_approx = Approx::custom().epsilon(1e-13).scale(1.0);
  for (size_t a = 0; a < L; ++a) {
    CAPTURE(a);
    for (size_t b = 0; b < L - a; ++b) {
      CAPTURE(b);
      for (size_t c = 0; c < L - a - b; ++c) {
        CAPTURE(c);
        tmpl::for_each<VariableTags>([&a, &b, &c, &x, &u](auto tag) {
          using Tag = typename decltype(tag)::type;
          get<Tag>(u) = Tag::f({{a, b, c}}, x);
        });
        tmpl::for_each<GradientTags>([&a, &b, &c, &x, &expected_du](auto tag) {
          using Tag = typename decltype(tag)::type;
          using DerivativeTag = Tags::deriv<Tag, tmpl::size_t<3>, Frame::Grid>;
          get<DerivativeTag>(expected_du) = Tag::df({{a, b, c}}, x);
        });

        CHECK_VARIABLES_CUSTOM_APPROX(
            (partial_derivatives<GradientTags>(u, mesh, inverse_jacobian)),
            expected_du, local_approx);
        using vars_type = decltype(partial_derivatives<GradientTags>(
            u, mesh, inverse_jacobian));
        vars_type du{};
        partial_derivatives(make_not_null(&du), u, mesh, inverse_jacobian);
        CHECK_VARIABLES_CUSTOM_APPROX(du, expected_du, local_approx);

        vars_type du_with_logical{};
        partial_derivatives(make_not_null(&du_with_logical),
                            logical_partial_derivatives<GradientTags>(u, mesh),
                            inverse_jacobian);
        CHECK_VARIABLES_CUSTOM_APPROX(du_with_logical, expected_du,
                                      local_approx);

        // We've checked that du is correct, now test that taking derivatives of
        // individual tensors gets the matching result.
        test_partial_derivative_per_tensor(du, u, mesh, inverse_jacobian);
      }
    }
  }
}

template <typename VariableTags, typename GradientTags = VariableTags>
void test_partial_derivatives_ball() {
  const size_t L = 4;
  const size_t n_r = 3;
  const Mesh<3> mesh{
      {n_r, L + 1, 2 * L + 1},
      {Spectral::Basis::ZernikeB3, Spectral::Basis::ZernikeB3,
       Spectral::Basis::ZernikeB3},
      {Spectral::Quadrature::GaussRadauUpper, Spectral::Quadrature::Gauss,
       Spectral::Quadrature::Equiangular}};
  const size_t number_of_grid_points = mesh.number_of_grid_points();
  const auto prod_map3d =
      domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
          domain::CoordinateMaps::ProductOf2Maps<
              Affine, domain::CoordinateMaps::Identity<2>>{
              Affine{-1.0, 1.0, 0.0, 0.75},
              domain::CoordinateMaps::Identity<2>{}},
          domain::CoordinateMaps::SphericalToCartesianPfaffian{});
  const auto xi = logical_coordinates(mesh);
  const auto x = prod_map3d(xi);
  const InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Grid>
      inverse_jacobian = prod_map3d.inv_jacobian(xi);

  Variables<VariableTags> u(number_of_grid_points);
  Variables<
      db::wrap_tags_in<Tags::deriv, GradientTags, tmpl::size_t<3>, Frame::Grid>>
      expected_du(number_of_grid_points);
  const Approx local_approx = Approx::custom().epsilon(1e-13).scale(1.0);
  for (size_t a = 0; a < L; ++a) {
    CAPTURE(a);
    for (size_t b = 0; b < L - a; ++b) {
      CAPTURE(b);
      for (size_t c = 0; c < L - a - b; ++c) {
        CAPTURE(c);
        tmpl::for_each<VariableTags>([&a, &b, &c, &x, &u](auto tag) {
          using Tag = typename decltype(tag)::type;
          get<Tag>(u) = Tag::f({{a, b, c}}, x);
        });
        tmpl::for_each<GradientTags>([&a, &b, &c, &x, &expected_du](auto tag) {
          using Tag = typename decltype(tag)::type;
          using DerivativeTag = Tags::deriv<Tag, tmpl::size_t<3>, Frame::Grid>;
          get<DerivativeTag>(expected_du) = Tag::df({{a, b, c}}, x);
        });

        CHECK_VARIABLES_CUSTOM_APPROX(
            (partial_derivatives<GradientTags>(u, mesh, inverse_jacobian)),
            expected_du, local_approx);
        using vars_type = decltype(partial_derivatives<GradientTags>(
            u, mesh, inverse_jacobian));
        vars_type du{};
        partial_derivatives(make_not_null(&du), u, mesh, inverse_jacobian);
        CHECK_VARIABLES_CUSTOM_APPROX(du, expected_du, local_approx);

        vars_type du_with_logical{};
        partial_derivatives(make_not_null(&du_with_logical),
                            logical_partial_derivatives<GradientTags>(u, mesh),
                            inverse_jacobian);
        CHECK_VARIABLES_CUSTOM_APPROX(du_with_logical, expected_du,
                                      local_approx);

        // We've checked that du is correct, now test that taking derivatives of
        // individual tensors gets the matching result.
        test_partial_derivative_per_tensor(du, u, mesh, inverse_jacobian);
      }
    }
  }
}

template <typename VariableTags, typename GradientTags = VariableTags>
void test_partial_derivatives_disk() {
  const size_t n_r = 3;
  const size_t n_phi = 9;
  const size_t M = n_phi / 2;
  const Mesh<2> mesh{{n_r, n_phi},
                     {Spectral::Basis::ZernikeB2, Spectral::Basis::ZernikeB2},
                     {Spectral::Quadrature::GaussRadauUpper,
                      Spectral::Quadrature::Equiangular}};

  const size_t number_of_grid_points = mesh.number_of_grid_points();
  const auto prod_map2d =
      domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
          domain::CoordinateMaps::ProductOf2Maps<
              Affine, domain::CoordinateMaps::Identity<1>>{
              Affine{-1.0, 1.0, 0.0, 1.5},
              domain::CoordinateMaps::Identity<1>{}},
          domain::CoordinateMaps::PolarToCartesian{});
  const auto xi = logical_coordinates(mesh);
  auto x = prod_map2d(xi);
  const InverseJacobian<DataVector, 2, Frame::ElementLogical, Frame::Grid>
      inverse_jacobian = prod_map2d.inv_jacobian(xi);

  Variables<VariableTags> u(number_of_grid_points);
  Variables<
      db::wrap_tags_in<Tags::deriv, GradientTags, tmpl::size_t<2>, Frame::Grid>>
      expected_du(number_of_grid_points);
  const Approx local_approx = Approx::custom().epsilon(1e-13).scale(1.0);
  for (size_t a = 0; a <= M; ++a) {
    CAPTURE(a);
    for (size_t b = 0; b <= M - a; ++b) {
      CAPTURE(b);
      tmpl::for_each<VariableTags>(
          [&a, &b, &x, &u]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
            get<Tag>(u) = Tag::f({{a, b}}, x);
          });
      tmpl::for_each<GradientTags>([&a, &b, &x, &expected_du]<typename Tag>(
                                       tmpl::type_<Tag> /*meta*/) {
        using DerivativeTag = Tags::deriv<Tag, tmpl::size_t<2>, Frame::Grid>;
        get<DerivativeTag>(expected_du) = Tag::df({{a, b}}, x);
      });

      CHECK_VARIABLES_CUSTOM_APPROX(
          (partial_derivatives<GradientTags>(u, mesh, inverse_jacobian)),
          expected_du, local_approx);

      using vars_type = decltype(partial_derivatives<GradientTags>(
          u, mesh, inverse_jacobian));
      vars_type du{};
      partial_derivatives(make_not_null(&du), u, mesh, inverse_jacobian);
      CHECK_VARIABLES_CUSTOM_APPROX(du, expected_du, local_approx);

      vars_type du_with_logical{};
      partial_derivatives(make_not_null(&du_with_logical),
                          logical_partial_derivatives<GradientTags>(u, mesh),
                          inverse_jacobian);
      CHECK_VARIABLES_CUSTOM_APPROX(du_with_logical, expected_du, local_approx);

      // We've checked that du is correct, now test that taking derivatives of
      // individual tensors gets the matching result.
      test_partial_derivative_per_tensor(du, u, mesh, inverse_jacobian);
    }
  }
}

template <typename VariableTags, typename GradientTags = VariableTags>
void test_partial_derivatives_cylinder() {
  const size_t n_r = 3;
  const size_t n_phi = 9;
  const size_t n_z = 4;
  const size_t M = n_phi / 2;
  const Mesh<3> mesh{
      {n_r, n_phi, n_z},
      {Spectral::Basis::ZernikeB2, Spectral::Basis::ZernikeB2,
       Spectral::Basis::Legendre},
      {Spectral::Quadrature::GaussRadauUpper, Spectral::Quadrature::Equiangular,
       Spectral::Quadrature::GaussLobatto}};
  const size_t number_of_grid_points = mesh.number_of_grid_points();
  const auto prod_map3d =
      domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
          domain::CoordinateMaps::ProductOf3Maps<
              Affine, domain::CoordinateMaps::Identity<1>, Affine>{
              Affine{-1.0, 1.0, 0.0, 2.5},
              domain::CoordinateMaps::Identity<1>{},
              Affine{-1.0, 1.0, -2.0, 2.0}},
          domain::CoordinateMaps::ProductOf2Maps<
              domain::CoordinateMaps::PolarToCartesian,
              domain::CoordinateMaps::Identity<1>>{
              domain::CoordinateMaps::PolarToCartesian{},
              domain::CoordinateMaps::Identity<1>{}});
  const auto xi = logical_coordinates(mesh);
  auto x = prod_map3d(xi);
  const InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Grid>
      inverse_jacobian = prod_map3d.inv_jacobian(xi);

  Variables<VariableTags> u(number_of_grid_points);
  Variables<
      db::wrap_tags_in<Tags::deriv, GradientTags, tmpl::size_t<3>, Frame::Grid>>
      expected_du(number_of_grid_points);
  const Approx local_approx = Approx::custom().epsilon(5e-13).scale(1.0);
  for (size_t a = 0; a <= M; ++a) {
    CAPTURE(a);
    for (size_t b = 0; b < M - a; ++b) {
      CAPTURE(b);
      for (size_t c = 0; c < n_z; ++c) {
        CAPTURE(c);
        tmpl::for_each<VariableTags>(
            [&a, &b, &c, &x, &u]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
              get<Tag>(u) = Tag::f({{a, b, c}}, x);
            });
        tmpl::for_each<GradientTags>([&a, &b, &c, &x,
                                      &expected_du]<typename Tag>(
                                         tmpl::type_<Tag> /*meta*/) {
          using DerivativeTag = Tags::deriv<Tag, tmpl::size_t<3>, Frame::Grid>;
          get<DerivativeTag>(expected_du) = Tag::df({{a, b, c}}, x);
        });

        CHECK_VARIABLES_CUSTOM_APPROX(
            (partial_derivatives<GradientTags>(u, mesh, inverse_jacobian)),
            expected_du, local_approx);

        using vars_type = decltype(partial_derivatives<GradientTags>(
            u, mesh, inverse_jacobian));
        vars_type du{};
        partial_derivatives(make_not_null(&du), u, mesh, inverse_jacobian);
        CHECK_VARIABLES_CUSTOM_APPROX(du, expected_du, local_approx);

        vars_type du_with_logical{};
        partial_derivatives(make_not_null(&du_with_logical),
                            logical_partial_derivatives<GradientTags>(u, mesh),
                            inverse_jacobian);
        CHECK_VARIABLES_CUSTOM_APPROX(du_with_logical, expected_du,
                                      local_approx);

        // We've checked that du is correct, now test that taking derivatives of
        // individual tensors gets the matching result.
        test_partial_derivative_per_tensor(du, u, mesh, inverse_jacobian);
      }
    }
  }
}

template <typename VariableTags, typename GradientTags = VariableTags>
void test_partial_derivatives_hollow_cylinder() {
  const size_t n_r = 4;
  const size_t n_ph = 9;
  const size_t n_z = 5;
  const size_t M = std::min(n_r, n_ph / 2);
  const Mesh<3> mesh{
      {n_r, n_ph, n_z},
      {Spectral::Basis::Legendre, Spectral::Basis::Fourier,
       Spectral::Basis::Legendre},
      {Spectral::Quadrature::GaussLobatto, Spectral::Quadrature::Equiangular,
       Spectral::Quadrature::GaussLobatto}};

  const size_t number_of_grid_points = mesh.number_of_grid_points();
  const auto prod_map3d =
      domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
          domain::CoordinateMaps::ProductOf3Maps<
              Affine, domain::CoordinateMaps::Identity<1>, Affine>{
              Affine{-1.0, 1.0, 1.5, 3.0},
              domain::CoordinateMaps::Identity<1>{},
              Affine{-1.0, 1.0, -2.0, 1.0}},
          domain::CoordinateMaps::ProductOf2Maps<
              domain::CoordinateMaps::PolarToCartesian,
              domain::CoordinateMaps::Identity<1>>{
              domain::CoordinateMaps::PolarToCartesian{},
              domain::CoordinateMaps::Identity<1>{}});
  const auto xi = logical_coordinates(mesh);
  auto x = prod_map3d(xi);
  const InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Grid>
      inverse_jacobian = prod_map3d.inv_jacobian(xi);

  Variables<VariableTags> u(number_of_grid_points);
  Variables<
      db::wrap_tags_in<Tags::deriv, GradientTags, tmpl::size_t<3>, Frame::Grid>>
      expected_du(number_of_grid_points);
  const Approx local_approx = Approx::custom().epsilon(5e-12).scale(1.0);
  for (size_t a = 0; a <= M; ++a) {
    CAPTURE(a);
    for (size_t b = 0; b < M - a; ++b) {
      CAPTURE(b);
      for (size_t c = 0; c < n_z; ++c) {
        CAPTURE(c);
        tmpl::for_each<VariableTags>(
            [&a, &b, &c, &x, &u]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
              get<Tag>(u) = Tag::f({{a, b, c}}, x);
            });
        tmpl::for_each<GradientTags>([&a, &b, &c, &x,
                                      &expected_du]<typename Tag>(
                                         tmpl::type_<Tag> /*meta*/) {
          using DerivativeTag = Tags::deriv<Tag, tmpl::size_t<3>, Frame::Grid>;
          get<DerivativeTag>(expected_du) = Tag::df({{a, b, c}}, x);
        });

        CHECK_VARIABLES_CUSTOM_APPROX(
            (partial_derivatives<GradientTags>(u, mesh, inverse_jacobian)),
            expected_du, local_approx);

        using vars_type = decltype(partial_derivatives<GradientTags>(
            u, mesh, inverse_jacobian));
        vars_type du{};
        partial_derivatives(make_not_null(&du), u, mesh, inverse_jacobian);
        CHECK_VARIABLES_CUSTOM_APPROX(du, expected_du, local_approx);

        vars_type du_with_logical{};
        partial_derivatives(make_not_null(&du_with_logical),
                            logical_partial_derivatives<GradientTags>(u, mesh),
                            inverse_jacobian);
        CHECK_VARIABLES_CUSTOM_APPROX(du_with_logical, expected_du,
                                      local_approx);

        // We've checked that du is correct, now test that taking derivatives of
        // individual tensors gets the matching result.
        test_partial_derivative_per_tensor(du, u, mesh, inverse_jacobian);
      }
    }
  }
}

template <bool Spherical>
DataVector cartoon_func(const tnsr::I<DataVector, 3, Frame::Grid>& coords) {
  if constexpr (Spherical) {
    // a radial function, f(r) = f(x) because the computational domain is the x
    // axis
    return 0.01 * pow(get<0>(coords), 4) + 0.3 * pow(get<0>(coords), 3) -
           0.1 * pow(get<0>(coords), 2) - 2.0 * get<0>(coords) - 1.5;
  } else {
    // an axially symmetric function about the y axis,
    // f(\sqrt{x^2 + z^2}, y) = f(x, y) because the computational domain is the
    // x-y plane
    return square(get<1>(coords)) + square(get<0>(coords)) * get<1>(coords);
  }
}

template <bool Spherical>
DataVector cartoon_dfunc(size_t deriv_index,
                         const tnsr::I<DataVector, 3, Frame::Grid>& coords) {
  if constexpr (Spherical) {
    if (deriv_index == 0) {
      return 0.04 * pow(get<0>(coords), 3) + 0.9 * pow(get<0>(coords), 2) -
             0.2 * get<0>(coords) - 2.0;
    } else {
      return {get<0>(coords).size(), 0.0};
    }
  } else {
    if (deriv_index == 0) {
      return 2.0 * get<0>(coords) * get<1>(coords);
    } else if (deriv_index == 1) {
      return 2.0 * get<1>(coords) + square(get<0>(coords));
    } else {
      return {get<0>(coords).size(), 0.0};
    }
  }
}

template <bool Spherical>
void test_cartoon_partial_derivatives(const double x_start,
                                      const bool test_half_fourier = false) {
  Mesh<3> mesh;
  tnsr::I<DataVector, 3, Frame::Grid> coords;
  InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Grid>
      inv_jacobian;

  using Identity1D = domain::CoordinateMaps::Identity<1>;
  const Identity1D identity_cartoon_map;

  if constexpr (Spherical) {
    // spherical  symmetry
    const size_t num_grid_pts = 8;
    const double x_end = 4.0;

    mesh = Mesh<3>{{{num_grid_pts, 1, 1}},
                   {{Spectral::Basis::Legendre, Spectral::Basis::Cartoon,
                     Spectral::Basis::Cartoon}},
                   {{Spectral::Quadrature::GaussLobatto,
                     Spectral::Quadrature::SphericalSymmetry,
                     Spectral::Quadrature::SphericalSymmetry}}};

    const Affine affine_x_map(-1.0, 1.0, x_start, x_end);

    using Cartoon_map_combination =
        domain::CoordinateMaps::ProductOf3Maps<Affine, Identity1D, Identity1D>;
    const domain::CoordinateMap<Frame::ElementLogical, Frame::Grid,
                                Cartoon_map_combination>
        map{{affine_x_map, identity_cartoon_map, identity_cartoon_map}};
    inv_jacobian = map.inv_jacobian(logical_coordinates(mesh));
    coords = map(logical_coordinates(mesh));
  } else {
    // axial symmetry
    const size_t num_x_grid_pts = 7;
    const double x_end = 3.25;
    const size_t num_y_grid_pts = 6;
    const size_t num_phi_grid_pts = 11;
    const double y_start = -2.5;
    const double y_end = 4.0;

    mesh =
        test_half_fourier
            ? Mesh<3>{{{num_x_grid_pts, num_phi_grid_pts, 1}},
                      {{Spectral::Basis::Legendre, Spectral::Basis::HalfFourier,
                        Spectral::Basis::Cartoon}},
                      {{Spectral::Quadrature::GaussLobatto,
                        Spectral::Quadrature::Equiangular,
                        Spectral::Quadrature::AxialSymmetry}}}
            : Mesh<3>{{{num_x_grid_pts, num_y_grid_pts, 1}},
                      {{Spectral::Basis::Legendre, Spectral::Basis::Legendre,
                        Spectral::Basis::Cartoon}},
                      {{Spectral::Quadrature::GaussLobatto,
                        Spectral::Quadrature::GaussLobatto,
                        Spectral::Quadrature::AxialSymmetry}}};

    const Affine affine_x_map(-1.0, 1.0, x_start, x_end);
    const Affine affine_y_map(-1.0, 1.0, y_start, y_end);

    if (test_half_fourier) {
      using Cartoon_map_combination =
          domain::CoordinateMaps::ProductOf3Maps<Affine, Identity1D,
                                                 Identity1D>;
      // HalfFourier parity (phi -> -phi) must match the cartoon x -> -x
      // parity, so x  must be odd under phi -> -phi. We need to rotate the
      // coordinates so the cartoon symmetry axis x=0 lies at the HalfFourier
      // boundaries phi = 0, pi
      const auto map =
          domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
              Cartoon_map_combination{affine_x_map, identity_cartoon_map,
                                      identity_cartoon_map},
              domain::CoordinateMaps::ProductOf2Maps<
                  domain::CoordinateMaps::PolarToCartesian,
                  domain::CoordinateMaps::Identity<1>>{
                  domain::CoordinateMaps::PolarToCartesian{},
                  domain::CoordinateMaps::Identity<1>{}},
              domain::CoordinateMaps::ProductOf2Maps<
                  domain::CoordinateMaps::DiscreteRotation<2>,
                  domain::CoordinateMaps::Identity<1>>{
                  domain::CoordinateMaps::DiscreteRotation<2>{OrientationMap<2>{
                      std::array<Direction<2>, 2>{Direction<2>::upper_eta(),
                                                  Direction<2>::lower_xi()}}},
                  domain::CoordinateMaps::Identity<1>{}});

      inv_jacobian = map.inv_jacobian(logical_coordinates(mesh));
      coords = map(logical_coordinates(mesh));
    } else {
      using Cartoon_map_combination =
          domain::CoordinateMaps::ProductOf3Maps<Affine, Affine, Identity1D>;
      const domain::CoordinateMap<Frame::ElementLogical, Frame::Grid,
                                  Cartoon_map_combination>
          map{{affine_x_map, affine_y_map, identity_cartoon_map}};
      inv_jacobian = map.inv_jacobian(logical_coordinates(mesh));
      coords = map(logical_coordinates(mesh));
    }
  }

  using Tempabc =
      ::Tags::TempTensor<0, tnsr::abc<DataVector, 3, Frame::Inertial>>;

  using VarTags =
      tmpl::list<::Tags::TempScalar<0>, ::Tags::Tempa<0, 3, Frame::Inertial>,
                 ::Tags::TempA<0, 3, Frame::Inertial>,
                 ::Tags::TempAb<0, 3, Frame::Inertial>,
                 ::Tags::Tempab<0, 3, Frame::Inertial>, Tempabc>;

  Variables<VarTags> vars{mesh.number_of_grid_points()};

  using d_VarTags =
      tmpl::transform<VarTags, tmpl::bind<::Tags::deriv, tmpl::_1,
                                          tmpl::size_t<3>, Frame::Grid>>;

  Variables<d_VarTags> expected_d_vars{mesh.number_of_grid_points()};

  // Here we create "prefactors", which serve to fill out our tensors by being
  // multiplied by our cartoon_func(), which themselves make our tensors have
  // some nontrivial spatial derivative
  // The point of these prefactors is to ensure the tensors respect the
  // symmetry of the spacetime: it is not sufficient that each component
  // follows the symmetry, rather the entire tensor must satisfy
  // \mathcal{L}_\xi (tensor) = 0. Each rank has its own form of prefactor
  Variables<VarTags> prefactor_vars{mesh.number_of_grid_points()};

  using TempiA =
      ::Tags::TempTensor<0, tnsr::iA<DataVector, 3, Frame::Inertial>>;
  using TempiAb =
      ::Tags::TempTensor<0, tnsr::iAb<DataVector, 3, Frame::Inertial>>;
  using Tempiab =
      ::Tags::TempTensor<0, tnsr::iab<DataVector, 3, Frame::Inertial>>;
  using Tempiabc =
      ::Tags::TempTensor<0, TensorMetafunctions::prepend_spatial_index<
                                tnsr::abc<DataVector, 3, Frame::Inertial>, 3,
                                UpLo::Lo, Frame::Inertial>>;

  // prepending a spatial index to VarTags (= PrefactorVarTags if it existed)
  using d_PrefactorVarTags = tmpl::list<::Tags::Tempi<0, 3, Frame::Inertial>,
                                        ::Tags::Tempia<0, 3, Frame::Inertial>,
                                        TempiA, TempiAb, Tempiab, Tempiabc>;

  Variables<d_PrefactorVarTags> d_prefactor_vars{mesh.number_of_grid_points()};

  const size_t dv_size = get<0>(coords).size();

  // in the following, the time component of the indices is arbitrarily taken
  // to be 1
  auto& scalar = get<::Tags::TempScalar<0>>(prefactor_vars);
  auto& d_scalar = get<::Tags::Tempi<0, 3>>(d_prefactor_vars);
  // scalar, doing nothing
  scalar.get() = DataVector(dv_size, 1.0);
  // \partial_i of 1 is zero
  for (size_t i = 0; i < index_dim<0>(d_scalar); ++i) {
    d_scalar.get(i) = DataVector(dv_size, 0.0);
  }

  auto& one_form = get<::Tags::Tempa<0, 3>>(prefactor_vars);
  auto& d_one_form = get<::Tags::Tempia<0, 3>>(d_prefactor_vars);
  auto& vector = get<::Tags::TempA<0, 3>>(prefactor_vars);
  auto& d_vector = get<TempiA>(d_prefactor_vars);
  if constexpr (Spherical) {
    // spherical case, vector/one form, using x^a
    get<0>(vector) = get<0>(one_form) = DataVector(dv_size, 1.0);
    for (size_t i = 1; i < index_dim<0>(vector); ++i) {
      vector.get(i) = one_form.get(i) = coords.get(i - 1);
    }
    // partial_i of x_a is \delta_ia
    for (size_t i = 0; i < index_dim<0>(d_vector); ++i) {
      for (size_t a = 0; a < index_dim<1>(d_vector); ++a) {
        if ((i + 1) == a and a != 0) {
          d_vector.get(i, a) = d_one_form.get(i, a) = DataVector(dv_size, 1.0);
        } else {
          d_vector.get(i, a) = d_one_form.get(i, a) = DataVector(dv_size, 0.0);
        }
      }
    }
  } else {
    // axial case, vector/one form, using x^a = (0, -z, 0, x) (pure rotation)
    get<0>(vector) = get<0>(one_form) = DataVector(dv_size, 0.0);
    get<1>(vector) = get<1>(one_form) = -1.0 * coords.get(2);
    get<2>(vector) = get<2>(one_form) = DataVector(dv_size, 0.0);
    get<3>(vector) = get<3>(one_form) = get<0>(coords);

    // \partial_i of x_a is (0, -1 * \delta_i2, 0, \delta_i0)
    for (size_t i = 0; i < index_dim<0>(d_vector); ++i) {
      for (size_t a = 0; a < index_dim<1>(d_vector); ++a) {
        if (i == 2 and a == 1) {
          d_vector.get(i, a) = d_one_form.get(i, a) = DataVector(dv_size, -1.0);
        } else if (i == 0 and a == 3) {
          d_vector.get(i, a) = d_one_form.get(i, a) = DataVector(dv_size, 1.0);
        } else {
          d_vector.get(i, a) = d_one_form.get(i, a) = DataVector(dv_size, 0.0);
        }
      }
    }
  }

  auto& mixed = get<::Tags::TempAb<0, 3>>(prefactor_vars);
  auto& d_mixed = get<TempiAb>(d_prefactor_vars);
  auto& rank2 = get<::Tags::Tempab<0, 3>>(prefactor_vars);
  auto& d_rank2 = get<Tempiab>(d_prefactor_vars);
  // filling space with (essenially) projector to tangent space of sphere
  // P_ab = \delta_ab + x_a x_b
  // can have arbitrary function in from of each term, not doing here
  // (the real projector is \delta_ij - x_i x_j / r^2)
  for (size_t a = 0; a < index_dim<0>(rank2); ++a) {
    for (size_t b = 0; b < index_dim<1>(rank2); ++b) {
      if (a == 0 and b == 0) {
        mixed.get(a, b) = rank2.get(a, b) = DataVector(dv_size, 1.0);
      } else if (a == 0) {
        mixed.get(a, b) = rank2.get(a, b) = coords.get(b - 1);
      } else if (b == 0) {
        mixed.get(a, b) = rank2.get(a, b) = coords.get(a - 1);
      } else {
        if (a == b) {
          mixed.get(a, b) = rank2.get(a, b) =
              DataVector(dv_size, 1.0) + coords.get(a - 1) * coords.get(b - 1);
        } else {
          mixed.get(a, b) = rank2.get(a, b) =
              coords.get(a - 1) * coords.get(b - 1);
        }
      }
    }
  }
  // \partial_i of (\delta_ab + x_a x_b) is (x_a \delta_ib + x_b \delta_ia)
  for (size_t i = 0; i < index_dim<0>(d_rank2); ++i) {
    for (size_t a = 0; a < index_dim<1>(d_rank2); ++a) {
      for (size_t b = 0; b < index_dim<2>(d_rank2); ++b) {
        d_mixed.get(i, a, b) = d_rank2.get(i, a, b) = DataVector(dv_size, 0.0);
        if ((i + 1) == b) {
          if (a == 0) {
            d_mixed.get(i, a, b) += 1.0;
            d_rank2.get(i, a, b) += 1.0;
          } else {
            d_mixed.get(i, a, b) += coords.get(a - 1);
            d_rank2.get(i, a, b) += coords.get(a - 1);
          }
        }
        if ((i + 1) == a) {
          if (b == 0) {
            d_mixed.get(i, a, b) += 1.0;
            d_rank2.get(i, a, b) += 1.0;
          } else {
            d_mixed.get(i, a, b) += coords.get(b - 1);
            d_rank2.get(i, a, b) += coords.get(b - 1);
          }
        }
      }
    }
  }

  auto& rank3 = get<Tempabc>(prefactor_vars);
  auto& d_rank3 = get<Tempiabc>(d_prefactor_vars);
  // Rank 3 is important because of \Phi_iab, the spatial derivative of the
  // metric, which though not a tensor mathematically still must obey
  // \mathcal{L}_\xi \Phi_{iab} = 0
  // Using the form
  // x_a x_b x_c + \delta_ab x_c + \delta_ac x_b + \delta_bc x_a
  for (size_t a = 0; a < index_dim<0>(rank3); ++a) {
    for (size_t b = 0; b < index_dim<1>(rank3); ++b) {
      for (size_t c = 0; c < index_dim<2>(rank3); ++c) {
        rank3.get(a, b, c) =
            (a == 0 ? DataVector(dv_size, 1.0) : coords.get(a - 1)) *
            (b == 0 ? DataVector(dv_size, 1.0) : coords.get(b - 1)) *
            (c == 0 ? DataVector(dv_size, 1.0) : coords.get(c - 1));
        if (a == b) {
          rank3.get(a, b, c) +=
              (c == 0 ? DataVector(dv_size, 1.0) : coords.get(c - 1));
        }
        if (a == c) {
          rank3.get(a, b, c) +=
              (b == 0 ? DataVector(dv_size, 1.0) : coords.get(b - 1));
        }
        if (b == c) {
          rank3.get(a, b, c) +=
              (a == 0 ? DataVector(dv_size, 1.0) : coords.get(a - 1));
        }
      }
    }
  }
  // \partial_i of (x_a x_b x_c + \delta_ab x_c + \delta_ac x_b + \delta_bc x_a)
  // is \delta_ia x_b x_c + \delta_ib x_a x_c + \delta_ic x_a x_b +
  //   \delta_ab \delta_ic + \delta_ac \delta_ib + \delta_bc \delta_ia
  for (size_t i = 0; i < index_dim<0>(d_rank3); ++i) {
    for (size_t a = 0; a < index_dim<1>(d_rank3); ++a) {
      for (size_t b = 0; b < index_dim<2>(d_rank3); ++b) {
        for (size_t c = 0; c < index_dim<3>(d_rank3); ++c) {
          d_rank3.get(i, a, b, c) = DataVector(dv_size, 0.0);
          if ((i + 1) == a) {
            d_rank3.get(i, a, b, c) +=
                (b == 0 ? DataVector(dv_size, 1.0) : coords.get(b - 1)) *
                (c == 0 ? DataVector(dv_size, 1.0) : coords.get(c - 1));
          }
          if ((i + 1) == b) {
            d_rank3.get(i, a, b, c) +=
                (a == 0 ? DataVector(dv_size, 1.0) : coords.get(a - 1)) *
                (c == 0 ? DataVector(dv_size, 1.0) : coords.get(c - 1));
          }
          if ((i + 1) == c) {
            d_rank3.get(i, a, b, c) +=
                (a == 0 ? DataVector(dv_size, 1.0) : coords.get(a - 1)) *
                (b == 0 ? DataVector(dv_size, 1.0) : coords.get(b - 1));
          }
          if (a == b and (i + 1) == c) {
            d_rank3.get(i, a, b, c) += 1.0;
          }
          if (a == c and (i + 1) == b) {
            d_rank3.get(i, a, b, c) += 1.0;
          }
          if (b == c and (i + 1) == a) {
            d_rank3.get(i, a, b, c) += 1.0;
          }
        }
      }
    }
  }

  tmpl::for_each<VarTags>([&vars, &prefactor_vars, &expected_d_vars,
                           &d_prefactor_vars, &coords]<typename tensor_tag>(
                              tmpl::type_<tensor_tag> /*meta*/) {
    auto& tensor = get<tensor_tag>(vars);
    const auto& prefactor_tensor = get<tensor_tag>(prefactor_vars);
    using deriv_tag = tmpl::apply<
        tmpl::bind<::Tags::deriv, tmpl::_1, tmpl::size_t<3>, Frame::Grid>,
        tensor_tag>;
    auto& d_tensor = get<deriv_tag>(expected_d_vars);
    const auto& d_prefactor_tensor =
        get<tmpl::at<d_PrefactorVarTags, tmpl::index_of<VarTags, tensor_tag>>>(
            d_prefactor_vars);

    for (size_t storage_index = 0; storage_index < tensor.size();
         ++storage_index) {
      tensor[storage_index] =
          prefactor_tensor[storage_index] * cartoon_func<Spherical>(coords);

      const auto input_index = tensor.get_tensor_index(storage_index);
      for (size_t deriv_index = 0; deriv_index < 3; ++deriv_index) {
        const auto output_index = prepend(input_index, size_t{deriv_index});

        d_tensor.get(output_index) =
            prefactor_tensor.get(input_index) *
                cartoon_dfunc<Spherical>(deriv_index, coords) +
            cartoon_func<Spherical>(coords) *
                d_prefactor_tensor.get(output_index);
      }
    }
  });

  const auto to_inertial =
      domain::CoordinateMap<Frame::Grid, Frame::Inertial,
                            domain::CoordinateMaps::Identity<3>>{};
  Variables<d_VarTags> d_vars{mesh.number_of_grid_points()};
  cartoon_partial_derivatives(make_not_null(&d_vars), vars, mesh, inv_jacobian,
                              to_inertial(coords));
  // `d_vars` holds our partial derivatives we want to test against the truth
  const Approx local_approx = Approx::custom().epsilon(1e-10).scale(1.0);
  CHECK_VARIABLES_CUSTOM_APPROX(d_vars, expected_d_vars, local_approx);
}

void test_cartoon_partial_derivative_and_choosers() {
  // here, "chooser" means the partial_derivative()/parital_derivatives()
  // functions that take inertial_coords and then pick the appropriate
  // cartoon/non-cartoon implementation
  // Testing partial_derivatives chooser, i.e. verifying it calls the correct
  // underlying implemenation (unfortunately a lot of set up code)
  // With cartoon basis
  using Identity1D = domain::CoordinateMaps::Identity<1>;
  const Identity1D identity_cartoon_map;

  const Mesh<3> mesh_cartoon{
      {{8, 1, 1}},
      {{Spectral::Basis::Legendre, Spectral::Basis::Cartoon,
        Spectral::Basis::Cartoon}},
      {{Spectral::Quadrature::GaussLobatto,
        Spectral::Quadrature::SphericalSymmetry,
        Spectral::Quadrature::SphericalSymmetry}}};

  const Affine affine_x_map(-1.0, 1.0, 1.0, 4.0);

  using Cartoon_map_combination =
      domain::CoordinateMaps::ProductOf3Maps<Affine, Identity1D, Identity1D>;
  const domain::CoordinateMap<Frame::ElementLogical, Frame::Grid,
                              Cartoon_map_combination>
      map{{affine_x_map, identity_cartoon_map, identity_cartoon_map}};
  const auto inv_jacobian = map.inv_jacobian(logical_coordinates(mesh_cartoon));
  const auto coords = map(logical_coordinates(mesh_cartoon));

  Scalar<DataVector> tnsr_cartoon{};
  get<>(tnsr_cartoon) = cartoon_func<true>(coords);
  TensorMetafunctions::prepend_spatial_index<Scalar<DataVector>, 3, UpLo::Lo,
                                             Frame::Grid>
      expected_d_tnsr_cartoon{};
  for (size_t i = 0; i < index_dim<0>(expected_d_tnsr_cartoon); ++i) {
    expected_d_tnsr_cartoon.get(i) = cartoon_dfunc<true>(i, coords);
  }

  const auto to_inertial =
      domain::CoordinateMap<Frame::Grid, Frame::Inertial,
                            domain::CoordinateMaps::Identity<3>>{};
  TensorMetafunctions::prepend_spatial_index<Scalar<DataVector>, 3, UpLo::Lo,
                                             Frame::Grid>
      d_tnsr_cartoon{};
  using u_type = Scalar<DataVector>;
  using du_type =
      TensorMetafunctions::prepend_spatial_index<u_type, 3, UpLo::Lo,
                                                 Frame::Grid>;
  using CartoonTags = ::Tags::convert_to_temp_tensors<tmpl::list<u_type>, 0>;
  using d_CartoonTags = ::Tags::convert_to_temp_tensors<tmpl::list<du_type>, 0>;
  Variables<CartoonTags> u_cartoon{mesh_cartoon.number_of_grid_points()};
  get<tmpl::front<CartoonTags>>(u_cartoon) = tnsr_cartoon;
  Variables<d_CartoonTags> d_u_cartoon{mesh_cartoon.number_of_grid_points()};
  partial_derivatives(make_not_null(&d_u_cartoon), u_cartoon, mesh_cartoon,
                      inv_jacobian, to_inertial(coords));
  Variables<d_CartoonTags> expected_d_u_cartoon{
      mesh_cartoon.number_of_grid_points()};
  get<tmpl::front<d_CartoonTags>>(expected_d_u_cartoon) =
      expected_d_tnsr_cartoon;
  const Approx local_approx = Approx::custom().epsilon(1e-10).scale(1.0);
  CHECK_VARIABLES_CUSTOM_APPROX(d_u_cartoon, expected_d_u_cartoon,
                                local_approx);

  // With non-cartoon basis
  const Mesh<3> mesh_lgl{{{3, 4, 5}},
                         Spectral::Basis::Legendre,
                         Spectral::Quadrature::GaussLobatto};
  using VariableTags = two_vars<DataVector, 3>;
  using GradientTags = two_vars<DataVector, 3>;
  const size_t number_of_grid_points_lgl = mesh_lgl.number_of_grid_points();
  const auto prod_map_lgl =
      domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
          Affine3D{Affine{-1.0, 1.0, -0.3, 0.7}, Affine{-1.0, 1.0, 0.3, 0.55},
                   Affine{-1.0, 1.0, 2.3, 2.8}});
  const auto x = prod_map_lgl(logical_coordinates(mesh_lgl));
  InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Grid>
      inv_jacobian_lgl(number_of_grid_points_lgl, 0.0);
  inv_jacobian_lgl.get(0, 0) = 2.0;
  inv_jacobian_lgl.get(1, 1) = 8.0;
  inv_jacobian_lgl.get(2, 2) = 4.0;

  Variables<VariableTags> u_lgl(number_of_grid_points_lgl);
  Variables<
      db::wrap_tags_in<Tags::deriv, GradientTags, tmpl::size_t<3>, Frame::Grid>>
      expected_d_u_lgl(number_of_grid_points_lgl);
  for (size_t a = 0; a < mesh_lgl.extents(0) / 2; ++a) {
    for (size_t b = 0; b < mesh_lgl.extents(1) / 2; ++b) {
      for (size_t c = 0; c < mesh_lgl.extents(2) / 2; ++c) {
        tmpl::for_each<VariableTags>([&a, &b, &c, &x, &u_lgl](auto tag) {
          using Tag = typename decltype(tag)::type;
          get<Tag>(u_lgl) = Tag::f({{a, b, c}}, x);
        });
        tmpl::for_each<GradientTags>([&a, &b, &c, &x,
                                      &expected_d_u_lgl](auto tag) {
          using Tag = typename decltype(tag)::type;
          using DerivativeTag = Tags::deriv<Tag, tmpl::size_t<3>, Frame::Grid>;
          get<DerivativeTag>(expected_d_u_lgl) = Tag::df({{a, b, c}}, x);
        });

        using vars_type = decltype(partial_derivatives<GradientTags>(
            u_lgl, mesh_lgl, inv_jacobian_lgl));
        vars_type d_u_lgl{};
        partial_derivatives(make_not_null(&d_u_lgl), u_lgl, mesh_lgl,
                            inv_jacobian_lgl, to_inertial(x));
        CHECK_VARIABLES_CUSTOM_APPROX(d_u_lgl, expected_d_u_lgl, local_approx);
      }
    }
  }
  // Testing cartoon_partial_derivative() through associated choosers
  // With Cartoon basis
  partial_derivative(make_not_null(&d_tnsr_cartoon), tnsr_cartoon, mesh_cartoon,
                     inv_jacobian, to_inertial(coords));
  CHECK_ITERABLE_CUSTOM_APPROX(d_tnsr_cartoon, expected_d_tnsr_cartoon,
                               local_approx);

  d_tnsr_cartoon = partial_derivative(tnsr_cartoon, mesh_cartoon, inv_jacobian,
                                      to_inertial(coords));
  CHECK_ITERABLE_CUSTOM_APPROX(d_tnsr_cartoon, expected_d_tnsr_cartoon,
                               local_approx);

  // With non-cartoon basis
  auto& tnsr_lgl = get<tmpl::front<VariableTags>>(u_lgl);
  using d_tnsr_lgl_tag =
      Tags::deriv<tmpl::front<GradientTags>, tmpl::size_t<3>, Frame::Grid>;
  d_tnsr_lgl_tag::type d_tnsr_lgl{};
  auto& expected_d_tnsr_lgl = get<d_tnsr_lgl_tag>(expected_d_u_lgl);
  partial_derivative(make_not_null(&d_tnsr_lgl), tnsr_lgl, mesh_lgl,
                     inv_jacobian_lgl, to_inertial(x));
  CHECK_ITERABLE_CUSTOM_APPROX(d_tnsr_lgl, expected_d_tnsr_lgl, local_approx);

  d_tnsr_lgl = partial_derivative(tnsr_lgl, mesh_lgl, inv_jacobian_lgl,
                                  to_inertial(coords));
  CHECK_ITERABLE_CUSTOM_APPROX(d_tnsr_lgl, expected_d_tnsr_lgl, local_approx);
}

template <typename VariableTags, typename GradientTags = VariableTags>
void test_logical_partial_derivatives_zernikeb1_1d(const size_t n_r) {
  CAPTURE(n_r);
  const Mesh<1> mesh{n_r, Spectral::Basis::ZernikeB1,
                     Spectral::Quadrature::GaussRadauUpper};

  const size_t number_of_grid_points = mesh.number_of_grid_points();
  const DataVector radius =
      0.5 * (Spectral::collocation_points(mesh.slice_through(0)) + 1.0);

  // Get the parity information from the existing framework
  constexpr auto parity_info = Spectral::compute_parity_list<VariableTags>();
  const auto parity_list = std::get<0>(parity_info);

  Variables<VariableTags> u(number_of_grid_points);
  Variables<GradientTags> du_expected(number_of_grid_points);

  // Fill tensor components according to their parity requirements
  // Each component gets a different power based on its parity
  size_t component_index = 0;
  bool current_parity_is_even = true;
  size_t parity_list_index = 0;
  size_t even_power_counter = 0;
  size_t odd_power_counter = 1;          // Start with r^1 for odd components
  std::vector<size_t> component_powers;  // Store powers for derivatives later

  const auto need_to_switch_parity = [component_index, &parity_list,
                                      parity_list_index]() {
    return component_index >= gsl::at(parity_list, parity_list_index) and
           parity_list_index < parity_list.size() - 1 and
           gsl::at(parity_list, parity_list_index + 1) > 0;
  };

  tmpl::for_each<VariableTags>([&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
    auto& tensor = get<Tag>(u);

    for (size_t i = 0; i < tensor.size(); ++i) {
      // Check if we need to switch parity based on the parity list
      if (need_to_switch_parity()) {
        component_index = 0;
        ++parity_list_index;
        current_parity_is_even = not current_parity_is_even;
      }

      // Choose power based on component parity, incrementing for each component
      size_t power{};
      if (current_parity_is_even) {
        power = even_power_counter;
        even_power_counter += 2;
      } else {
        power = odd_power_counter;
        odd_power_counter += 2;
      }
      component_powers.push_back(power);

      tensor[i] = pow(radius, static_cast<double>(power));
      ++component_index;
    }
  });

  // Compute expected derivatives
  component_index = 0;
  parity_list_index = 0;
  size_t power_index = 0;

  tmpl::for_each<GradientTags>([&]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
    auto& deriv_tensor = get<Tag>(du_expected);

    for (size_t i = 0; i < deriv_tensor.size(); ++i) {
      if (need_to_switch_parity()) {
        component_index = 0;
        ++parity_list_index;
      }

      const size_t power = component_powers[power_index++];

      // Compute analytical derivative: d/dxi(r^n) = dr/dxi * n * r^(n-1)
      // where dr/dxi = 0.5 (from radius = 0.5*(xi + 1))
      if (power == 0) {
        deriv_tensor[i] = 0.0;
      } else {
        deriv_tensor[i] = 0.5 * static_cast<double>(power) *
                          pow(radius, static_cast<double>(power - 1));
      }
      ++component_index;
    }
  });

  // Compute actual derivatives
  const auto du = logical_partial_derivatives<GradientTags>(u, mesh);

  const Approx local_approx = Approx::custom().epsilon(1.0e-12).scale(1.0);
  CHECK_VARIABLES_CUSTOM_APPROX(du[0], du_expected, local_approx);
}

template <bool Spherical, typename VariableTags,
          typename GradientTags = VariableTags>
void test_partial_derivatives_zernikeb1_cartoon(const size_t n_x) {
  CAPTURE(n_x, Spherical);

  Mesh<3> mesh;
  tnsr::I<DataVector, 3, Frame::Grid> coords;
  InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Grid>
      inv_jacobian;

  using Identity1D = domain::CoordinateMaps::Identity<1>;
  const Identity1D identity_cartoon_map;

  if constexpr (Spherical) {
    // Spherical symmetry: ZernikeB1 + Cartoon + Cartoon
    mesh = Mesh<3>{{{n_x, 1, 1}},
                   {{Spectral::Basis::ZernikeB1, Spectral::Basis::Cartoon,
                     Spectral::Basis::Cartoon}},
                   {{Spectral::Quadrature::GaussRadauUpper,
                     Spectral::Quadrature::SphericalSymmetry,
                     Spectral::Quadrature::SphericalSymmetry}}};

    const Affine affine_x_map(-1.0, 1.0, 0.0, 2.0);
    using Cartoon_map_combination =
        domain::CoordinateMaps::ProductOf3Maps<Affine, Identity1D, Identity1D>;
    const domain::CoordinateMap<Frame::ElementLogical, Frame::Grid,
                                Cartoon_map_combination>
        map{{affine_x_map, identity_cartoon_map, identity_cartoon_map}};
    inv_jacobian = map.inv_jacobian(logical_coordinates(mesh));
    coords = map(logical_coordinates(mesh));
  } else {
    // Axial symmetry: ZernikeB1 + Legendre + Cartoon
    mesh = Mesh<3>{{{n_x, 5, 1}},
                   {{Spectral::Basis::ZernikeB1, Spectral::Basis::Legendre,
                     Spectral::Basis::Cartoon}},
                   {{Spectral::Quadrature::GaussRadauUpper,
                     Spectral::Quadrature::GaussLobatto,
                     Spectral::Quadrature::AxialSymmetry}}};

    const Affine affine_x_map(-1.0, 1.0, 0.0, 2.0);
    const Affine affine_y_map(-1.0, 1.0, -1.5, 2.0);
    using Cartoon_map_combination =
        domain::CoordinateMaps::ProductOf3Maps<Affine, Affine, Identity1D>;
    const domain::CoordinateMap<Frame::ElementLogical, Frame::Grid,
                                Cartoon_map_combination>
        map{{affine_x_map, affine_y_map, identity_cartoon_map}};
    inv_jacobian = map.inv_jacobian(logical_coordinates(mesh));
    coords = map(logical_coordinates(mesh));
  }

  const size_t number_of_grid_points = mesh.number_of_grid_points();

  using d_VarTags =
      tmpl::transform<GradientTags, tmpl::bind<::Tags::deriv, tmpl::_1,
                                               tmpl::size_t<3>, Frame::Grid>>;

  Variables<VariableTags> vars{number_of_grid_points};
  Variables<d_VarTags> expected_d_vars{number_of_grid_points};

  const DataVector& x_coord = get<0>(coords);
  const DataVector& y_coord = get<1>(coords);
  const DataVector& z_coord = get<2>(coords);

  const DataVector r_coord =
      sqrt(x_coord * x_coord + y_coord * y_coord + z_coord * z_coord);

  // Fill tensors with test functions that respect ZernikeB1 parity
  // Use f(r) = r^2 which has even parity (good for ZernikeB1)
  // For vectors, multiply by coordinate prefactors that respect cartoon
  // symmetry
  tmpl::for_each<VariableTags>(
      [&vars, &r_coord, &x_coord, &y_coord, &z_coord,
       &number_of_grid_points]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
        using TensorType = typename Tag::type;
        auto& tensor = get<Tag>(vars);

        if constexpr (TensorType::rank() == 0) {
          // Scalar: f(r) = r^2 (even parity)
          tensor.get() = r_coord * r_coord;
          (void)x_coord;
          (void)y_coord;
          (void)number_of_grid_points;
        } else if constexpr (TensorType::rank() == 1) {
          // Vector: multiply by coordinate prefactors
          if constexpr (TensorType::index_dim(0) == 4) {
            // Spacetime vector
            if constexpr (Spherical) {
              // Spherical case: (1, x, y, z) * r^2
              get<0>(tensor) = r_coord * r_coord;
              get<1>(tensor) = x_coord * r_coord * r_coord;
              get<2>(tensor) = y_coord * r_coord * r_coord;
              get<3>(tensor) = z_coord * r_coord * r_coord;
            } else {
              // Axial case: (1, x, 1, z) * r^2 - matches spatial pattern with
              // time component
              get<0>(tensor) = r_coord * r_coord;
              get<1>(tensor) = x_coord * r_coord * r_coord;
              get<2>(tensor) = r_coord * r_coord;
              get<3>(tensor) = z_coord * r_coord * r_coord;
            }
          } else {
            // Spatial vector (3 components)
            if constexpr (Spherical) {
              // Spherical case: (x, y, z) * r^2
              get<0>(tensor) = x_coord * r_coord * r_coord;
              get<1>(tensor) = y_coord * r_coord * r_coord;
              get<2>(tensor) = z_coord * r_coord * r_coord;
            } else {
              // Axial case, we need: (odd, even, odd) components
              get<0>(tensor) = x_coord * r_coord * r_coord;
              get<1>(tensor) = r_coord * r_coord;
              get<2>(tensor) = z_coord * r_coord * r_coord;
            }
          }
        } else {
          ERROR("Higher rank tensors not yet supported in this test");
        }
      });

  // Compute expected derivatives analytically for the test functions
  tmpl::for_each<GradientTags>(
      [&expected_d_vars, &r_coord, &number_of_grid_points, &x_coord, &y_coord,
       &z_coord]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
        using TensorType = typename Tag::type;
        using DerivTag = ::Tags::deriv<Tag, tmpl::size_t<3>, Frame::Grid>;
        auto& d_tensor = get<DerivTag>(expected_d_vars);

        if constexpr (TensorType::rank() == 0) {
          // Scalar: f(r) = r^2, so df/dx_i = 2r * dr/dx_i = 2r * x_i/r = 2*x_i
          for (size_t deriv_dir = 0; deriv_dir < 3; ++deriv_dir) {
            if (deriv_dir == 0) {
              d_tensor.get(deriv_dir) = 2.0 * x_coord;
            } else if (deriv_dir == 1) {
              d_tensor.get(deriv_dir) = 2.0 * y_coord;
            } else {
              d_tensor.get(deriv_dir) = 2.0 * z_coord;
            }
          }
        } else if constexpr (TensorType::rank() == 1) {
          // Vector: components are prefactor * r^2
          // d(prefactor * r^2)/dx_i = d(prefactor)/dx_i * r^2 + prefactor *
          // d(r^2)/dx_i where d(r^2)/dx_i = 2*x_i
          for (size_t component_index = 0; component_index < TensorType::size();
               ++component_index) {
            const auto tensor_index =
                TensorType::get_tensor_index(component_index);

            for (size_t deriv_dir = 0; deriv_dir < 3; ++deriv_dir) {
              const auto deriv_tensor_index = prepend(tensor_index, deriv_dir);

              // Get prefactor and its derivative
              DataVector prefactor(number_of_grid_points, 1.0);
              DataVector prefactor_deriv(number_of_grid_points, 0.0);

              const auto deriv_of_coord = [number_of_grid_points](
                                              const size_t coord_index,
                                              const size_t deriv_index) {
                return DataVector(number_of_grid_points,
                                  deriv_index == coord_index ? 1.0 : 0.0);
              };

              if constexpr (TensorType::index_dim(0) == 4) {
                // Spacetime vector
                if constexpr (Spherical) {
                  if (gsl::at(tensor_index, 0) == 0) {
                    prefactor = DataVector(number_of_grid_points, 1.0);
                    prefactor_deriv = DataVector(number_of_grid_points, 0.0);
                  } else if (gsl::at(tensor_index, 0) == 1) {
                    prefactor = x_coord;
                    prefactor_deriv = deriv_of_coord(0, deriv_dir);
                  } else if (gsl::at(tensor_index, 0) == 2) {
                    prefactor = y_coord;
                    prefactor_deriv = deriv_of_coord(1, deriv_dir);
                  } else {
                    prefactor = z_coord;
                    prefactor_deriv = deriv_of_coord(2, deriv_dir);
                  }
                } else {
                  // Axial case: (1, x, 1, z) * r^2
                  if (gsl::at(tensor_index, 0) == 0 or
                      gsl::at(tensor_index, 0) == 2) {
                    prefactor = DataVector(number_of_grid_points, 1.0);
                    prefactor_deriv = DataVector(number_of_grid_points, 0.0);
                  } else if (gsl::at(tensor_index, 0) == 1) {
                    prefactor = x_coord;
                    prefactor_deriv = deriv_of_coord(0, deriv_dir);
                  } else {
                    prefactor = z_coord;
                    prefactor_deriv = deriv_of_coord(2, deriv_dir);
                  }
                }
              } else {
                // Spatial vector (3 components)
                if constexpr (Spherical) {
                  if (gsl::at(tensor_index, 0) == 0) {
                    prefactor = x_coord;
                    prefactor_deriv = deriv_of_coord(0, deriv_dir);
                  } else if (gsl::at(tensor_index, 0) == 1) {
                    prefactor = y_coord;
                    prefactor_deriv = deriv_of_coord(1, deriv_dir);
                  } else {
                    prefactor = z_coord;
                    prefactor_deriv = deriv_of_coord(2, deriv_dir);
                  }
                } else {
                  // Axial case: (x, 1, z) * r^2
                  if (gsl::at(tensor_index, 0) == 0) {
                    prefactor = x_coord;
                    prefactor_deriv = deriv_of_coord(0, deriv_dir);
                  } else if (gsl::at(tensor_index, 0) == 1) {
                    prefactor = DataVector(number_of_grid_points, 1.0);
                    prefactor_deriv = DataVector(number_of_grid_points, 0.0);
                  } else {
                    prefactor = z_coord;
                    prefactor_deriv = deriv_of_coord(2, deriv_dir);
                  }
                }
              }
              // Apply product rule: d(prefactor * r^2)/dx_i = d(prefactor)/dx_i
              // * r^2 + prefactor * d(r^2)/dx_i
              DataVector r_squared_deriv(number_of_grid_points);
              if (deriv_dir == 0) {
                r_squared_deriv = 2.0 * x_coord;
              } else if (deriv_dir == 1) {
                r_squared_deriv = 2.0 * y_coord;
              } else {
                r_squared_deriv = 2.0 * z_coord;
              }
              d_tensor.get(deriv_tensor_index) =
                  prefactor_deriv * (r_coord * r_coord) +
                  prefactor * r_squared_deriv;
            }
          }
        } else {
          ERROR("Higher rank tensors not yet supported in this test");
        }
      });

  const auto to_inertial =
      domain::CoordinateMap<Frame::Grid, Frame::Inertial,
                            domain::CoordinateMaps::Identity<3>>{};

  Variables<d_VarTags> computed_d_vars{number_of_grid_points};
  cartoon_partial_derivatives(make_not_null(&computed_d_vars), vars, mesh,
                              inv_jacobian, to_inertial(coords));

  const Approx local_approx = Approx::custom().epsilon(1e-12).scale(1.0);
  CHECK_VARIABLES_CUSTOM_APPROX(computed_d_vars, expected_d_vars, local_approx);
}

// Compares the fixed-size fast-path kernels (used automatically by
// `logical_partial_derivatives` and `partial_derivatives` for
// Legendre/Chebyshev meshes with all extents in [2, 20]) against the generic
// dgemm+transpose pipeline, via `apply_matrices`, on random data for every
// extent the kernels are instantiated for. The two implementations sum in a
// different order, so agreement is to roundoff rather than bitwise.
template <size_t Dim>
void test_fast_path_vs_generic() {
  MAKE_GENERATOR(gen);
  std::uniform_real_distribution<double> dist{-1.0, 1.0};
  using vars_tags = two_vars<DataVector, Dim>;
  constexpr size_t number_of_components =
      Variables<vars_tags>::number_of_independent_components;
  // The two implementations compute identical sums in different orders, so
  // their difference is pure roundoff, but it does not shrink with
  // resolution: the differentiation-matrix entries grow like N^2 and the
  // sums cancel wherever the derivative is small compared to N^2 |u|, so
  // the worst relative difference observed on random data is ~1e-12 (and
  // compilers contract FMAs differently, moving it around). The tolerance
  // sits a couple of orders above that noise floor and many orders below
  // the O(1) error a genuine indexing or dispatch bug would produce.
  const Approx local_approx = Approx::custom().epsilon(1e-10).scale(1.0);
  for (size_t extent = 2; extent <= 20; ++extent) {
    std::array<size_t, Dim> extents{};
    extents[0] = extent;
    if constexpr (Dim > 1) {
      extents[1] = extent == 20 ? 20 : extent + 1;
    }
    if constexpr (Dim > 2) {
      extents[2] = extent == 2 ? 2 : extent - 1;
    }
    const Mesh<Dim> mesh{extents, Spectral::Basis::Legendre,
                         Spectral::Quadrature::GaussLobatto};
    const size_t number_of_grid_points = mesh.number_of_grid_points();
    Variables<vars_tags> u{number_of_grid_points};
    fill_with_random_values(make_not_null(&u), make_not_null(&gen),
                            make_not_null(&dist));
    InverseJacobian<DataVector, Dim, Frame::ElementLogical, Frame::Grid>
        inverse_jacobian{number_of_grid_points};
    fill_with_random_values(make_not_null(&inverse_jacobian),
                            make_not_null(&gen), make_not_null(&dist));

    // Reference logical derivatives from the generic infrastructure; empty
    // matrices act as the identity in apply_matrices.
    std::array<Variables<vars_tags>, Dim> expected_logical{};
    for (size_t d = 0; d < Dim; ++d) {
      gsl::at(expected_logical, d).initialize(number_of_grid_points);
      std::array<Matrix, Dim> matrices{};
      gsl::at(matrices, d) =
          Spectral::differentiation_matrix(mesh.slice_through(d));
      apply_matrices(make_not_null(&gsl::at(expected_logical, d)), matrices, u,
                     mesh.extents());
    }
    const auto logical_derivs = logical_partial_derivatives<vars_tags>(u, mesh);
    for (size_t d = 0; d < Dim; ++d) {
      CHECK_VARIABLES_CUSTOM_APPROX(gsl::at(logical_derivs, d),
                                    gsl::at(expected_logical, d), local_approx);
    }

    // Reference full derivatives: contract the reference logical derivatives
    // with the inverse Jacobian.
    using deriv_tags = db::wrap_tags_in<Tags::deriv, vars_tags,
                                        tmpl::size_t<Dim>, Frame::Grid>;
    Variables<deriv_tags> expected_du{number_of_grid_points};
    for (size_t c = 0; c < number_of_components; ++c) {
      for (size_t i = 0; i < Dim; ++i) {
        DataVector expected_component{
            // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
            expected_du.data() + ((c * Dim + i) * number_of_grid_points),
            number_of_grid_points};
        expected_component = 0.0;
        for (size_t d = 0; d < Dim; ++d) {
          const DataVector logical_component{
              // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
              gsl::at(expected_logical, d).data() + (c * number_of_grid_points),
              number_of_grid_points};
          expected_component += inverse_jacobian.get(d, i) * logical_component;
        }
      }
    }
    const auto du = partial_derivatives<vars_tags>(u, mesh, inverse_jacobian);
    CHECK_VARIABLES_CUSTOM_APPROX(du, expected_du, local_approx);
  }
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Numerical.LinearOperators.PartialDerivs.FastPath",
                  "[NumericalAlgorithms][LinearOperators][Unit]") {
  test_fast_path_vs_generic<1>();
  test_fast_path_vs_generic<2>();
  test_fast_path_vs_generic<3>();
}

// [[Timeout, 60]]
SPECTRE_TEST_CASE("Unit.Numerical.LinearOperators.LogicalDerivs",
                  "[NumericalAlgorithms][LinearOperators][Unit]") {
  constexpr size_t min_points =
      Spectral::minimum_number_of_points<Spectral::Basis::Legendre,
                                         Spectral::Quadrature::GaussLobatto>;
  constexpr size_t max_points =
      Spectral::maximum_number_of_points<Spectral::Basis::Legendre,
                                         Spectral::Quadrature::GaussLobatto> /
      2;
  for (size_t n0 = min_points; n0 <= max_points; ++n0) {
    // To keep test time reasonable we don't check all possible values.
    if (n0 > 6 and n0 != max_points) {
      continue;
    }
    const Mesh<1> mesh_1d{n0, Spectral::Basis::Legendre,
                          Spectral::Quadrature::GaussLobatto};
    test_logical_partial_derivatives_1d<two_vars<DataVector, 1>>(mesh_1d);
    test_logical_partial_derivatives_1d<two_vars<DataVector, 1>,
                                        one_var<DataVector, 1>>(mesh_1d);
    test_logical_partial_derivatives_1d<two_vars<ComplexDataVector, 1>>(
        mesh_1d);
    test_logical_partial_derivatives_1d<two_vars<ComplexDataVector, 1>,
                                        one_var<ComplexDataVector, 1>>(mesh_1d);
    for (size_t n1 = min_points; n1 <= max_points; ++n1) {
      // To keep test time reasonable we don't check all possible values.
      if (n1 > 6 and n1 != max_points) {
        continue;
      }
      const Mesh<2> mesh_2d{{{n0, n1}},
                            Spectral::Basis::Legendre,
                            Spectral::Quadrature::GaussLobatto};
      test_logical_partial_derivatives_2d<two_vars<DataVector, 2>>(mesh_2d);
      test_logical_partial_derivatives_2d<two_vars<DataVector, 2>,
                                          one_var<DataVector, 2>>(mesh_2d);
      test_logical_partial_derivatives_2d<two_vars<ComplexDataVector, 2>>(
          mesh_2d);
      test_logical_partial_derivatives_2d<two_vars<ComplexDataVector, 2>,
                                          one_var<ComplexDataVector, 2>>(
          mesh_2d);
      for (size_t n2 = min_points; n2 <= max_points; ++n2) {
        // To keep test time reasonable we don't check all possible values.
        if (n2 > 6 and n2 != max_points) {
          continue;
        }
        const Mesh<3> mesh_3d{{{n0, n1, n2}},
                              Spectral::Basis::Legendre,
                              Spectral::Quadrature::GaussLobatto};
        test_logical_partial_derivatives_3d<two_vars<DataVector, 3>>(mesh_3d);
        test_logical_partial_derivatives_3d<two_vars<DataVector, 3>,
                                            one_var<DataVector, 3>>(mesh_3d);
        test_logical_partial_derivatives_3d<two_vars<ComplexDataVector, 3>>(
            mesh_3d);
        test_logical_partial_derivatives_3d<two_vars<ComplexDataVector, 3>,
                                            one_var<ComplexDataVector, 3>>(
            mesh_3d);
      }
    }
  }
  for (size_t n_r = 1; n_r < 5; ++n_r) {
    for (size_t L = 2; L < 5; ++L) {
      test_logical_partial_derivatives_spherical_shell<0, 0,
                                                       two_vars<DataVector, 3>>(
          n_r, L);
      test_logical_partial_derivatives_spherical_shell<1, 0,
                                                       two_vars<DataVector, 3>>(
          n_r, L);
      test_logical_partial_derivatives_spherical_shell<1, 1,
                                                       two_vars<DataVector, 3>>(
          n_r, L);
      test_logical_partial_derivatives_spherical_shell<1, -1,
                                                       two_vars<DataVector, 3>>(
          n_r, L);
      if (L > 2) {
        test_logical_partial_derivatives_spherical_shell<
            2, 0, two_vars<DataVector, 3>>(n_r, L);
        test_logical_partial_derivatives_spherical_shell<
            2, 1, two_vars<DataVector, 3>>(n_r, L);
        test_logical_partial_derivatives_spherical_shell<
            2, -1, two_vars<DataVector, 3>>(n_r, L);
        test_logical_partial_derivatives_spherical_shell<
            2, 2, two_vars<DataVector, 3>>(n_r, L);
        test_logical_partial_derivatives_spherical_shell<
            2, -2, two_vars<DataVector, 3>>(n_r, L);
      }
    }
  }
  for (size_t n_r = 2; n_r < 5; ++n_r) {
    for (size_t L = 2; L < 5; ++L) {
      if (L >= 2 * n_r - 1) {
        continue;
      }
      test_logical_partial_derivatives_ball<0, 0, two_vars<DataVector, 3>>(n_r,
                                                                           L);
      test_logical_partial_derivatives_ball<1, 0, two_vars<DataVector, 3>>(n_r,
                                                                           L);
      test_logical_partial_derivatives_ball<1, 1, two_vars<DataVector, 3>>(n_r,
                                                                           L);
      test_logical_partial_derivatives_ball<1, -1, two_vars<DataVector, 3>>(n_r,
                                                                            L);
      if (L > 2) {
        test_logical_partial_derivatives_ball<2, 0, two_vars<DataVector, 3>>(
            n_r, L);
        test_logical_partial_derivatives_ball<2, 1, two_vars<DataVector, 3>>(
            n_r, L);
        test_logical_partial_derivatives_ball<2, -1, two_vars<DataVector, 3>>(
            n_r, L);
        test_logical_partial_derivatives_ball<2, 2, two_vars<DataVector, 3>>(
            n_r, L);
        test_logical_partial_derivatives_ball<2, -2, two_vars<DataVector, 3>>(
            n_r, L);
      }
      // Mixed-parity test: exercises both D_even and D_odd simultaneously.
      // f_even = n_x^2 has degree 2; its gradient involves l=3 SH modes, so
      // L > 2 is required for exact representability.
      if (L > 2) {
        test_logical_partial_derivatives_ball_mixed_parity<
            two_vars<DataVector, 3>>(n_r, L);
      }
    }
  }
  for (size_t n_r = 2; n_r < 9; ++n_r) {
    for (size_t n_phi = 3; n_phi < 15; n_phi += 2) {
      // Restrictions enforced in the logical derivative
      if (n_phi / 2 <= 2 * n_r - 2) {
        test_logical_partial_derivatives_disk<two_vars<DataVector, 2>>(n_r,
                                                                       n_phi);
        for (size_t n_zeta = 2; n_zeta < 8; ++n_zeta) {
          test_logical_partial_derivatives_cylinder<two_vars<DataVector, 3>>(
              n_r, n_phi, n_zeta);
        }
      }
    }
  }
  for (size_t n_r = 2; n_r <= 5; ++n_r) {
    for (size_t n_phi = 3; n_phi <= 7; n_phi += 2) {
      test_logical_partial_derivatives_half_annulus<two_vars<DataVector, 2>>(
          n_r, n_phi);
    }
  }
#ifdef SPECTRE_DEBUG
  CHECK_THROWS_WITH(
      (test_logical_partial_derivatives_disk<two_vars<DataVector, 2>>(2, 7)),
      Catch::Matchers::ContainsSubstring(
          "Zernike & Fourier on a disk have angular resolution limited by "));
  CHECK_THROWS_WITH(
      (test_logical_partial_derivatives_disk<two_vars<DataVector, 2>>(2, 4)),
      Catch::Matchers::ContainsSubstring(
          "Fourier with an even number of grid points can be unstable due "));
  CHECK_THROWS_WITH(
      (test_logical_partial_derivatives_cylinder<two_vars<DataVector, 3>>(2, 7,
                                                                          3)),
      Catch::Matchers::ContainsSubstring(
          "Zernike & Fourier on a disk have angular resolution limited by "));
  CHECK_THROWS_WITH(
      (test_logical_partial_derivatives_cylinder<two_vars<DataVector, 3>>(2, 4,
                                                                          3)),
      Catch::Matchers::ContainsSubstring(
          "Fourier with an even number of grid points can be unstable due "));
  CHECK_THROWS_WITH(
      (test_logical_partial_derivatives_ball<0, 0, two_vars<DataVector, 3>>(2,
                                                                            4)),
      Catch::Matchers::ContainsSubstring(
          "ZernikeB3 radial resolution is insufficient"));
  CHECK_THROWS_WITH(
      (test_logical_partial_derivatives_half_annulus<two_vars<DataVector, 2>>(
          2, 4)),
      Catch::Matchers::ContainsSubstring(
          "HalfFourier must have an odd number of gridpoints "));
#endif  // SPECTRE_DEBUG

  for (size_t n_r = 3; n_r <= 8; ++n_r) {
    test_logical_partial_derivatives_zernikeb1_1d<two_vars<DataVector, 1>>(n_r);
    test_logical_partial_derivatives_zernikeb1_1d<two_vars<DataVector, 1>,
                                                  one_var<DataVector, 1>>(n_r);
    test_logical_partial_derivatives_zernikeb1_1d<scalar_var<DataVector>>(n_r);
  }
}

// [[Timeout, 120]]
SPECTRE_TEST_CASE("Unit.Numerical.LinearOperators.PartialDerivs",
                  "[NumericalAlgorithms][LinearOperators][Unit]") {
  test_partial_derivatives_spherical_shell<two_vars<DataVector, 3>>();
  test_partial_derivatives_spherical_shell<two_vars<DataVector, 3>,
                                           one_var<DataVector, 3>>();
  test_partial_derivatives_ball<two_vars<DataVector, 3>>();
  test_partial_derivatives_ball<two_vars<DataVector, 3>,
                                one_var<DataVector, 3>>();
  test_partial_derivatives_disk<two_vars<DataVector, 2>>();
  test_partial_derivatives_disk<two_vars<DataVector, 2>,
                                one_var<DataVector, 2>>();
  test_partial_derivatives_cylinder<two_vars<DataVector, 3>>();
  test_partial_derivatives_cylinder<two_vars<DataVector, 3>,
                                    one_var<DataVector, 3>>();
  test_partial_derivatives_hollow_cylinder<two_vars<DataVector, 3>>();
  test_partial_derivatives_hollow_cylinder<two_vars<DataVector, 3>,
                                           one_var<DataVector, 3>>();
  const size_t n0 =
      Spectral::maximum_number_of_points<Spectral::Basis::Legendre,
                                         Spectral::Quadrature::GaussLobatto> /
      2;
  const size_t n1 =
      Spectral::maximum_number_of_points<Spectral::Basis::Legendre,
                                         Spectral::Quadrature::GaussLobatto> /
          2 +
      1;
  const size_t n2 =
      Spectral::maximum_number_of_points<Spectral::Basis::Legendre,
                                         Spectral::Quadrature::GaussLobatto> /
          2 -
      1;
  const Mesh<1> mesh_1d{n0, Spectral::Basis::Legendre,
                        Spectral::Quadrature::GaussLobatto};
  test_partial_derivatives_1d<two_vars<DataVector, 1>>(mesh_1d);
  test_partial_derivatives_1d<two_vars<DataVector, 1>, one_var<DataVector, 1>>(
      mesh_1d);
  test_partial_derivatives_1d<two_vars<ComplexDataVector, 1>>(mesh_1d);
  const Mesh<2> mesh_2d{{{n0, n1}},
                        Spectral::Basis::Legendre,
                        Spectral::Quadrature::GaussLobatto};
  test_partial_derivatives_2d<two_vars<DataVector, 2>>(mesh_2d);
  test_partial_derivatives_2d<two_vars<DataVector, 2>, one_var<DataVector, 2>>(
      mesh_2d);
  test_partial_derivatives_2d<two_vars<ComplexDataVector, 2>,
                              one_var<ComplexDataVector, 2>>(mesh_2d);
  const Mesh<3> mesh_3d{{{n0, n1, n2}},
                        Spectral::Basis::Legendre,
                        Spectral::Quadrature::GaussLobatto};
  test_partial_derivatives_3d<two_vars<DataVector, 3>>(mesh_3d);
  test_partial_derivatives_3d<two_vars<DataVector, 3>, one_var<DataVector, 3>>(
      mesh_3d);
  test_partial_derivatives_3d<two_vars<ComplexDataVector, 3>,
                              one_var<ComplexDataVector, 3>>(mesh_3d);

  test_cartoon_partial_derivatives<true>(0.0);
  test_cartoon_partial_derivatives<false>(0.0);
  // testing without L'Hopital
  test_cartoon_partial_derivatives<true>(1.0);
  test_cartoon_partial_derivatives<false>(1.0);
  // testing with HalfFourier basis
  test_cartoon_partial_derivatives<false>(1.0, true);

  test_cartoon_partial_derivative_and_choosers();

  using spacetime_vector = ::Tags::Tempa<0, 3>;
  using three_vars =
      tmpl::list<spacetime_vector, ::Tags::Tempi<0, 3>, ::Tags::TempScalar<0>>;
  for (size_t n_r = 3; n_r <= 6; ++n_r) {
    test_partial_derivatives_zernikeb1_cartoon<true, three_vars>(n_r);
    test_partial_derivatives_zernikeb1_cartoon<true, three_vars,
                                               tmpl::list<spacetime_vector>>(
        n_r);
    test_partial_derivatives_zernikeb1_cartoon<false, three_vars>(n_r);
    test_partial_derivatives_zernikeb1_cartoon<false, three_vars,
                                               tmpl::list<spacetime_vector>>(
        n_r);
  }

  TestHelpers::db::test_prefix_tag<
      Tags::deriv<Var1<DataVector, 3>, tmpl::size_t<3>, Frame::Grid>>(
      "deriv(Var1)");
  TestHelpers::db::test_prefix_tag<
      Tags::spacetime_deriv<Var1<DataVector, 3>, tmpl::size_t<3>, Frame::Grid>>(
      "spacetime_deriv(Var1)");

  BENCHMARK_ADVANCED("Partial derivatives")
  (Catch::Benchmark::Chronometer meter) {
    const Mesh<3> mesh{4, Spectral::Basis::Legendre,
                       Spectral::Quadrature::GaussLobatto};
    const Affine map1d(-1.0, 1.0, -1.0, 1.0);
    const domain::CoordinateMap<Frame::ElementLogical, Frame::Grid, Affine3D>
        map(Affine3D{map1d, map1d, map1d});
    const auto inv_jacobian = map.inv_jacobian(logical_coordinates(mesh));
    const Variables<tmpl::list<Var1<DataVector, 3>, Var2<DataVector>>> u{
        mesh.number_of_grid_points(), 0.0};
    Variables<tmpl::list<
        ::Tags::deriv<Var1<DataVector, 3>, tmpl::size_t<3>, Frame::Grid>,
        ::Tags::deriv<Var2<DataVector>, tmpl::size_t<3>, Frame::Grid>>>
        du{mesh.number_of_grid_points()};
    meter.measure([&du, &u, &mesh, &inv_jacobian]() {
      partial_derivatives(make_not_null(&du), u, mesh, inv_jacobian);
    });
  };

  BENCHMARK_ADVANCED("Partial derivatives complex")
  (Catch::Benchmark::Chronometer meter) {
    const Mesh<3> mesh{4, Spectral::Basis::Legendre,
                       Spectral::Quadrature::GaussLobatto};
    const Affine map1d(-1.0, 1.0, -1.0, 1.0);
    const domain::CoordinateMap<Frame::ElementLogical, Frame::Grid, Affine3D>
        map(Affine3D{map1d, map1d, map1d});
    const auto inv_jacobian = map.inv_jacobian(logical_coordinates(mesh));
    const Variables<
        tmpl::list<Var1<ComplexDataVector, 3>, Var2<ComplexDataVector>>>
        u{mesh.number_of_grid_points(), 0.0};
    Variables<tmpl::list<
        ::Tags::deriv<Var1<ComplexDataVector, 3>, tmpl::size_t<3>, Frame::Grid>,
        ::Tags::deriv<Var2<ComplexDataVector>, tmpl::size_t<3>, Frame::Grid>>>
        du{mesh.number_of_grid_points()};
    meter.measure([&du, &u, &mesh, &inv_jacobian]() {
      partial_derivatives(make_not_null(&du), u, mesh, inv_jacobian);
    });
  };
}

namespace {
template <class MapType>
struct MapTag : db::SimpleTag {
  static constexpr size_t dim = MapType::dim;
  using target_frame = typename MapType::target_frame;
  using source_frame = typename MapType::source_frame;

  using type = MapType;
};

template <typename Tag>
struct SomePrefix : db::PrefixTag, db::SimpleTag {
  using type = typename Tag::type;
  using tag = Tag;
  static std::string name() {
    return "SomePrefix(" + db::tag_name<Tag>() + ")";
  }
};

template <size_t Dim, typename T>
void test_partial_derivatives_compute_item(
    const std::array<size_t, Dim> extents_array, const T& map) {
  using vars_tags = tmpl::list<Var1<DataVector, Dim>, Var2<DataVector>>;
  using map_tag = MapTag<std::decay_t<decltype(map)>>;

  using inv_jac_tag = domain::Tags::InverseJacobianCompute<
      map_tag, typename domain::Tags::LogicalCoordinates<Dim>::base>;
  using deriv_tag =
      Tags::DerivCompute<Tags::Variables<vars_tags>, domain::Tags::Mesh<Dim>,
                         typename inv_jac_tag::base>;
  using prefixed_variables_tag =
      db::add_tag_prefix<SomePrefix, Tags::Variables<vars_tags>>;
  using deriv_prefixed_tag =
      Tags::DerivCompute<prefixed_variables_tag, domain::Tags::Mesh<Dim>,
                         typename inv_jac_tag::base,
                         tmpl::list<SomePrefix<Var1<DataVector, Dim>>>>;

  TestHelpers::db::test_compute_tag<deriv_tag>(
      "Variables(deriv(Var1),deriv(Var2))");

  const std::array<size_t, Dim> array_to_functions{extents_array -
                                                   make_array<Dim>(size_t{1})};
  const Mesh<Dim> mesh{extents_array, Spectral::Basis::Legendre,
                       Spectral::Quadrature::GaussLobatto};
  const size_t num_grid_points = mesh.number_of_grid_points();
  Variables<vars_tags> u(num_grid_points);
  Variables<
      db::wrap_tags_in<Tags::deriv, vars_tags, tmpl::size_t<Dim>, Frame::Grid>>
      expected_du(num_grid_points);
  const auto x_logical = logical_coordinates(mesh);
  const auto x = map(logical_coordinates(mesh));

  tmpl::for_each<vars_tags>([&array_to_functions, &x, &u](auto tag) {
    using Tag = tmpl::type_from<decltype(tag)>;
    get<Tag>(u) = Tag::f(array_to_functions, x);
  });
  typename prefixed_variables_tag::type prefixed_vars(u);

  tmpl::for_each<vars_tags>([&array_to_functions, &x, &expected_du](auto tag) {
    using Tag = typename decltype(tag)::type;
    using DerivativeTag = Tags::deriv<Tag, tmpl::size_t<Dim>, Frame::Grid>;
    get<DerivativeTag>(expected_du) = Tag::df(array_to_functions, x);
  });

  auto box = db::create<
      db::AddSimpleTags<domain::Tags::Mesh<Dim>, Tags::Variables<vars_tags>,
                        prefixed_variables_tag, map_tag>,
      db::AddComputeTags<domain::Tags::LogicalCoordinates<Dim>, inv_jac_tag,
                         deriv_tag, deriv_prefixed_tag>>(mesh, u, prefixed_vars,
                                                         map);

  const auto& du = db::get<typename deriv_tag::base>(box);

  for (size_t n = 0; n < du.size(); ++n) {
    // clang-tidy: pointer arithmetic
    CHECK(du.data()[n] == approx(expected_du.data()[n]));  // NOLINT
  }

  // Test prefixes are handled correctly
  const auto& du_prefixed_vars = get<db::add_tag_prefix<
      Tags::deriv,
      db::add_tag_prefix<SomePrefix,
                         Tags::Variables<tmpl::list<Var1<DataVector, Dim>>>>,
      tmpl::size_t<Dim>, Frame::Grid>>(box);
  const auto& du_prefixed =
      get<Tags::deriv<SomePrefix<Var1<DataVector, Dim>>, tmpl::size_t<Dim>,
                      Frame::Grid>>(du_prefixed_vars);
  const auto& expected_du_prefixed =
      get<Tags::deriv<Var1<DataVector, Dim>, tmpl::size_t<Dim>, Frame::Grid>>(
          expected_du);
  CHECK_ITERABLE_APPROX(du_prefixed, expected_du_prefixed);
}

template <size_t Dim, typename T>
void test_partial_derivatives_tensor_compute_item(
    const std::array<size_t, Dim> extents_array, const T& map) {
  using tensor_tag = Var1<DataVector, Dim, Frame::Inertial>;
  using mesh_tag = evolution::dg::subcell::Tags::ObserverMeshCompute<Dim>;
  using inv_jac_tag =
      evolution::dg::subcell::Tags::ObserverInverseJacobianCompute<
          Dim, Frame::ElementLogical, Frame::Inertial>;
  using deriv_tensor_tag =
      Tags::DerivTensorCompute<tensor_tag, typename inv_jac_tag::base,
                               typename mesh_tag::base>;

  const std::array<size_t, Dim> array_to_functions{extents_array -
                                                   make_array<Dim>(size_t{1})};
  const Mesh<Dim> dg_mesh{extents_array, Spectral::Basis::Legendre,
                          Spectral::Quadrature::GaussLobatto};

  const auto dg_x_logical = logical_coordinates(dg_mesh);
  // NOLINTNEXTLINE(misc-const-correctness) - false positive - object is moved
  ElementMap<Dim, Frame::Grid> element_map{ElementId<Dim>{0}, map.get_clone()};

  const std::unordered_map<
      std::string, std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>>
      functions_of_time{};
  const auto grid_to_inertial_map =
      domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
          domain::CoordinateMaps::Identity<Dim>{});
  const double time = 1.3;
  const auto dg_x =
      (*grid_to_inertial_map)(element_map(logical_coordinates(dg_mesh)));

  const auto dg_u = tensor_tag::f(array_to_functions, dg_x);
  const auto dg_expected_du = tensor_tag::df(array_to_functions, dg_x);

  auto box = db::create<
      db::AddSimpleTags<domain::Tags::ElementMap<Dim, Frame::Grid>,
                        domain::CoordinateMaps::Tags::CoordinateMap<
                            Dim, Frame::Grid, Frame::Inertial>,
                        domain::Tags::FunctionsOfTimeInitialize, ::Tags::Time,
                        ::domain::Tags::Mesh<Dim>,
                        evolution::dg::subcell::Tags::ActiveGrid, tensor_tag,
                        evolution::dg::Tags::NumberOfSubcellPointsCoefficients>,
      db::AddComputeTags<
          domain::Tags::LogicalCoordinates<Dim>,
          domain::Tags::MappedCoordinates<
              domain::Tags::ElementMap<Dim, Frame::Grid>,
              domain::Tags::Coordinates<Dim, Frame::ElementLogical>>,
          domain::Tags::CoordinatesMeshVelocityAndJacobiansCompute<
              domain::CoordinateMaps::Tags::CoordinateMap<Dim, Frame::Grid,
                                                          Frame::Inertial>>,
          domain::Tags::InertialFromGridCoordinatesCompute<Dim>,
          evolution::dg::subcell::Tags::MeshCompute<Dim>,
          evolution::dg::subcell::Tags::LogicalCoordinatesCompute<Dim>,
          evolution::dg::subcell::Tags::ObserverMeshCompute<Dim>,
          domain::Tags::MappedCoordinates<
              domain::Tags::ElementMap<Dim, Frame::Grid>,
              evolution::dg::subcell::Tags::Coordinates<Dim,
                                                        Frame::ElementLogical>,
              evolution::dg::subcell::Tags::Coordinates>,
          evolution::dg::subcell::Tags::InertialCoordinatesCompute<
              ::domain::CoordinateMaps::Tags::CoordinateMap<Dim, Frame::Grid,
                                                            Frame::Inertial>>,
          evolution::dg::subcell::Tags::ObserverCoordinatesCompute<
              Dim, Frame::ElementLogical>,
          evolution::dg::subcell::Tags::ObserverCoordinatesCompute<
              Dim, Frame::Inertial>,
          evolution::dg::subcell::Tags::ObserverInverseJacobianCompute<
              Dim, Frame::ElementLogical, Frame::Inertial>,
          deriv_tensor_tag>>(
      std::move(element_map), grid_to_inertial_map->get_clone(),
      clone_unique_ptrs(functions_of_time), time, dg_mesh,
      evolution::dg::subcell::ActiveGrid::Dg, dg_u,
      evolution::dg::auto_number_of_subcell_points_coefficients);

  const auto& dg_du = db::get<typename deriv_tensor_tag::base>(box);

  for (size_t n = 0; n < dg_du.size(); ++n) {
    CHECK_ITERABLE_APPROX(dg_du[n], dg_expected_du[n]);
  }

  db::mutate<evolution::dg::subcell::Tags::ActiveGrid>(
      [](const auto active_grid_ptr) {
        *active_grid_ptr = evolution::dg::subcell::ActiveGrid::Subcell;
      },
      make_not_null(&box));
  const auto& sc_x =
      db::get<Events::Tags::ObserverCoordinates<Dim, Frame::Inertial>>(box);
  CAPTURE(dg_x);
  CAPTURE(sc_x);
  CAPTURE(Dim);
  CAPTURE(extents_array);
  const auto sc_u = tensor_tag::f(make_array<Dim>(size_t{1}), sc_x);
  db::mutate<tensor_tag>([&sc_u](const auto tensor_ptr) { *tensor_ptr = sc_u; },
                         make_not_null(&box));
  const auto sc_expected_du = tensor_tag::df(make_array<Dim>(size_t{1}), sc_x);
  const auto& sc_du = db::get<typename deriv_tensor_tag::base>(box);
  const Approx local_approx = Approx::custom().epsilon(1e-12).scale(1.0);
  for (size_t n = 0; n < sc_du.size(); ++n) {
    CHECK_ITERABLE_CUSTOM_APPROX(sc_du[n], sc_expected_du[n], local_approx);
  }
}

template <size_t CompDim, size_t Dim, typename T, Requires<Dim == 3> = nullptr>
void test_cartoon_partial_derivatives_compute_item(
    const std::array<size_t, Dim> extents_array, const T& map) {
  using vars_tags =
      tmpl::list<::Tags::TempScalar<0>, ::Tags::TempA<0, Dim, Frame::Inertial>>;
  using map_tag = MapTag<std::decay_t<decltype(map)>>;
  using inv_jac_tag = domain::Tags::InverseJacobianCompute<
      map_tag, domain::Tags::LogicalCoordinates<Dim>>;
  using deriv_tag =
      Tags::DerivCompute<Tags::Variables<vars_tags>, domain::Tags::Mesh<Dim>,
                         inv_jac_tag,
                         typename Tags::Variables<vars_tags>::type::tags_list,
                         domain::Tags::Coordinates<Dim, Frame::Inertial>>;
  using prefixed_variables_tag =
      db::add_tag_prefix<SomePrefix, Tags::Variables<vars_tags>>;
  using deriv_prefixed_tag =
      Tags::DerivCompute<prefixed_variables_tag, domain::Tags::Mesh<Dim>,
                         inv_jac_tag,
                         tmpl::list<SomePrefix<::Tags::TempScalar<0>>>,
                         domain::Tags::Coordinates<Dim, Frame::Inertial>>;

  TestHelpers::db::test_compute_tag<deriv_tag>(
      "Variables(deriv(TempTensor0),deriv(TempTensor0))");

  const auto pad_at_end = []<typename ElemType>(const ElemType default_val,
                                                const ElemType padding_val) {
    std::array<ElemType, Dim> arr{};
    for (size_t i = 0; i < Dim; ++i) {
      gsl::at(arr, i) = i < CompDim ? default_val : padding_val;
    }
    return arr;
  };
  const Mesh<Dim> mesh{
      extents_array,
      pad_at_end(Spectral::Basis::Legendre, Spectral::Basis::Cartoon),
      pad_at_end(Spectral::Quadrature::GaussLobatto,
                 CompDim == 1 ? Spectral::Quadrature::SphericalSymmetry
                              : Spectral::Quadrature::AxialSymmetry)};
  const size_t num_grid_points = mesh.number_of_grid_points();
  Variables<vars_tags> u(num_grid_points);
  Variables<
      db::wrap_tags_in<Tags::deriv, vars_tags, tmpl::size_t<Dim>, Frame::Grid>>
      expected_du(num_grid_points);
  const auto x_logical = logical_coordinates(mesh);
  const auto x = map(logical_coordinates(mesh));

  // setting Tensors to allowed symmetry values (easiest to just set to our
  // coordinates)
  auto& scalar = get<::Tags::TempScalar<0>>(u);
  get<>(scalar) = cartoon_func<CompDim == 1>(x);

  auto& vector = get<::Tags::TempA<0, 3>>(u);
  get<0>(vector) = 1.0 * cartoon_func<CompDim == 1>(x);
  get<1>(vector) = get<0>(x) * cartoon_func<CompDim == 1>(x);
  get<2>(vector) = get<1>(x) * cartoon_func<CompDim == 1>(x);
  get<3>(vector) = get<2>(x) * cartoon_func<CompDim == 1>(x);

  typename prefixed_variables_tag::type prefixed_vars(u);

  auto& d_scalar =
      get<Tags::deriv<::Tags::TempScalar<0>, tmpl::size_t<Dim>, Frame::Grid>>(
          expected_du);
  for (size_t i = 0; i < index_dim<0>(d_scalar); ++i) {
    d_scalar.get(i) = cartoon_dfunc<CompDim == 1>(i, x);
  }

  auto& d_vector =
      get<Tags::deriv<::Tags::TempA<0, Dim>, tmpl::size_t<Dim>, Frame::Grid>>(
          expected_du);
  for (size_t i = 0; i < index_dim<0>(d_vector); ++i) {
    for (size_t a = 0; a < index_dim<1>(d_vector); ++a) {
      if ((i + 1) == a) {
        d_vector.get(i, a) = cartoon_func<CompDim == 1>(x);
      } else {
        d_vector.get(i, a) = DataVector(num_grid_points, 0.0);
      }
      d_vector.get(i, a) +=
          (a == 0 ? DataVector(num_grid_points, 1.0) : x.get(a - 1)) *
          cartoon_dfunc<CompDim == 1>(i, x);
    }
  }

  const auto to_inertial =
      domain::CoordinateMap<Frame::Grid, Frame::Inertial,
                            domain::CoordinateMaps::Identity<3>>{};
  auto box = db::create<
      db::AddSimpleTags<domain::Tags::Mesh<Dim>, Tags::Variables<vars_tags>,
                        prefixed_variables_tag, map_tag,
                        domain::Tags::Coordinates<Dim, Frame::Inertial>>,
      db::AddComputeTags<domain::Tags::LogicalCoordinates<Dim>, inv_jac_tag,
                         deriv_tag, deriv_prefixed_tag>>(mesh, u, prefixed_vars,
                                                         map, to_inertial(x));

  const auto& du = db::get<deriv_tag>(box);

  for (size_t n = 0; n < du.size(); ++n) {
    // clang-tidy: pointer arithmetic
    CHECK(du.data()[n] == approx(expected_du.data()[n]));  // NOLINT
  }

  // Test prefixes are handled correctly
  const auto& du_prefixed_vars = get<db::add_tag_prefix<
      Tags::deriv,
      db::add_tag_prefix<SomePrefix,
                         Tags::Variables<tmpl::list<::Tags::TempScalar<0>>>>,
      tmpl::size_t<Dim>, Frame::Grid>>(box);
  const auto& du_prefixed =
      get<Tags::deriv<SomePrefix<::Tags::TempScalar<0>>, tmpl::size_t<Dim>,
                      Frame::Grid>>(du_prefixed_vars);
  const auto& expected_du_prefixed =
      get<Tags::deriv<::Tags::TempScalar<0>, tmpl::size_t<Dim>, Frame::Grid>>(
          expected_du);
  CHECK_ITERABLE_APPROX(du_prefixed, expected_du_prefixed);
}

template <size_t CompDim, typename T>
void test_cartoon_partial_derivatives_tensor_compute_item(
    const std::array<size_t, 3> extents_array, const T& map) {
  using tensor_tag = ::Tags::TempA<0, 3, Frame::Grid>;
  using map_tag = MapTag<std::decay_t<decltype(map)>>;
  using inv_jac_tag =
      domain::Tags::InverseJacobianCompute<map_tag,
                                           domain::Tags::LogicalCoordinates<3>>;
  using deriv_tensor_tag =
      Tags::DerivTensorCompute<tensor_tag, inv_jac_tag, domain::Tags::Mesh<3>,
                               domain::Tags::Coordinates<3, Frame::Inertial>>;

  const auto pad_at_end = []<typename ElemType>(const ElemType default_val,
                                                const ElemType padding_val) {
    std::array<ElemType, 3> arr{};
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(arr, i) = i < CompDim ? default_val : padding_val;
    }
    return arr;
  };
  const Mesh<3> mesh{
      extents_array,
      pad_at_end(Spectral::Basis::Legendre, Spectral::Basis::Cartoon),
      pad_at_end(Spectral::Quadrature::GaussLobatto,
                 CompDim == 1 ? Spectral::Quadrature::SphericalSymmetry
                              : Spectral::Quadrature::AxialSymmetry)};
  const size_t num_grid_points = mesh.number_of_grid_points();
  const auto x = map(logical_coordinates(mesh));

  // Filling with x^a (not testing internal cartoon derivative logic here)
  typename tensor_tag::type u(num_grid_points);
  get<0>(u) = cartoon_func<CompDim == 1>(x);
  get<1>(u) = get<0>(x) * cartoon_func<CompDim == 1>(x);
  get<2>(u) = get<1>(x) * cartoon_func<CompDim == 1>(x);
  get<3>(u) = get<2>(x) * cartoon_func<CompDim == 1>(x);

  TensorMetafunctions::prepend_spatial_index<typename tensor_tag::type, 3,
                                             UpLo::Lo, Frame::Grid>
      expected_du(num_grid_points);
  for (size_t i = 0; i < index_dim<0>(expected_du); ++i) {
    for (size_t a = 0; a < index_dim<1>(expected_du); ++a) {
      if ((i + 1) == a) {
        expected_du.get(i, a) = cartoon_func<CompDim == 1>(x);
      } else {
        expected_du.get(i, a) = DataVector(num_grid_points, 0.0);
      }
      expected_du.get(i, a) +=
          (a == 0 ? DataVector(num_grid_points, 1.0) : x.get(a - 1)) *
          cartoon_dfunc<CompDim == 1>(i, x);
    }
  }

  const auto to_inertial =
      domain::CoordinateMap<Frame::Grid, Frame::Inertial,
                            domain::CoordinateMaps::Identity<3>>{};
  auto box = db::create<
      db::AddSimpleTags<domain::Tags::Mesh<3>, tensor_tag, map_tag,
                        domain::Tags::Coordinates<3, Frame::Inertial>>,
      db::AddComputeTags<domain::Tags::LogicalCoordinates<3>, inv_jac_tag,
                         deriv_tensor_tag>>(mesh, u, map, to_inertial(x));

  const auto& du = db::get<typename deriv_tensor_tag::base>(box);

  CHECK_ITERABLE_APPROX(du, expected_du);
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Numerical.LinearOperators.PartialDerivs.ComputeItems",
                  "[NumericalAlgorithms][LinearOperators][Unit]") {
  Index<3> max_extents{10, 10, 5};

  for (size_t a = 1; a < max_extents[0]; ++a) {
    test_partial_derivatives_compute_item(
        std::array<size_t, 1>{{a + 1}},
        domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
            Affine{-1.0, 1.0, -0.3, 0.7}));
    for (size_t b = 1; b < max_extents[1]; ++b) {
      test_partial_derivatives_compute_item(
          std::array<size_t, 2>{{a + 1, b + 1}},
          domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
              Affine2D{Affine{-1.0, 1.0, -0.3, 0.7},
                       Affine{-1.0, 1.0, 0.3, 0.55}}));
      for (size_t c = 1; a < max_extents[0] / 2 and b < max_extents[1] / 2 and
                         c < max_extents[2];
           ++c) {
        test_partial_derivatives_compute_item(
            std::array<size_t, 3>{{a + 1, b + 1, c + 1}},
            domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
                Affine3D{Affine{-1.0, 1.0, -0.3, 0.7},
                         Affine{-1.0, 1.0, 0.3, 0.55},
                         Affine{-1.0, 1.0, 2.3, 2.8}}));
      }
    }
  }
  using Identity1D = domain::CoordinateMaps::Identity<1>;
  test_cartoon_partial_derivatives_compute_item<1>(
      std::array<size_t, 3>{{8, 1, 1}},
      domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
          domain::CoordinateMaps::ProductOf3Maps<Affine, Identity1D,
                                                 Identity1D>{
              Affine{-1.0, 1.0, 0.0, 0.7}, Identity1D{}, Identity1D{}}));
  test_cartoon_partial_derivatives_compute_item<2>(
      std::array<size_t, 3>{{6, 7, 1}},
      domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
          domain::CoordinateMaps::ProductOf3Maps<Affine, Affine, Identity1D>{
              Affine{-1.0, 1.0, 0.0, 0.7}, Affine{-1.0, 1.0, 0.3, 0.55},
              Identity1D{}}));
  test_cartoon_partial_derivatives_tensor_compute_item<1>(
      std::array<size_t, 3>{{8, 1, 1}},
      domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
          domain::CoordinateMaps::ProductOf3Maps<Affine, Identity1D,
                                                 Identity1D>{
              Affine{-1.0, 1.0, 0.0, 0.7}, Identity1D{}, Identity1D{}}));
  test_cartoon_partial_derivatives_tensor_compute_item<2>(
      std::array<size_t, 3>{{6, 7, 1}},
      domain::make_coordinate_map<Frame::ElementLogical, Frame::Grid>(
          domain::CoordinateMaps::ProductOf3Maps<Affine, Affine, Identity1D>{
              Affine{-1.0, 1.0, 0.0, 0.7}, Affine{-1.0, 1.0, 0.3, 0.55},
              Identity1D{}}));
  for (size_t a = 1; a < max_extents[0]; ++a) {
    test_partial_derivatives_tensor_compute_item(
        std::array<size_t, 1>{{a + 1}},
        domain::make_coordinate_map<Frame::BlockLogical, Frame::Grid>(
            Affine{-1.0, 1.0, -0.3, 0.7}));
    for (size_t b = 1; b < max_extents[1]; ++b) {
      test_partial_derivatives_tensor_compute_item(
          std::array<size_t, 2>{{a + 1, b + 1}},
          domain::make_coordinate_map<Frame::BlockLogical, Frame::Grid>(
              Affine2D{Affine{-1.0, 1.0, -0.3, 0.7},
                       Affine{-1.0, 1.0, 0.3, 0.55}}));
      for (size_t c = 1; a < max_extents[0] / 2 and b < max_extents[1] / 2 and
                         c < max_extents[2];
           ++c) {
        test_partial_derivatives_tensor_compute_item(
            std::array<size_t, 3>{{a + 1, b + 1, c + 1}},
            domain::make_coordinate_map<Frame::BlockLogical, Frame::Grid>(
                Affine3D{Affine{-1.0, 1.0, -0.3, 0.7},
                         Affine{-1.0, 1.0, 0.3, 0.55},
                         Affine{-1.0, 1.0, 2.3, 2.8}}));
      }
    }
  }
}
