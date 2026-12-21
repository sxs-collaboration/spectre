// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "PointwiseFunctions/AnalyticSolutions/RelativisticEuler/Tov.hpp"

// Need Boost MultiArray because it is used internally by ODEINT
#include "DataStructures/BoostMultiArray.hpp"

#include <algorithm>
#include <array>
#include <boost/numeric/odeint.hpp>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <numbers>
#include <ostream>
#include <pup.h>
#include <string>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "NumericalAlgorithms/RootFinding/TOMS748.hpp"
#include "Options/Options.hpp"
#include "Options/ParseOptions.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"
#include "PointwiseFunctions/Hydro/SpecificEnthalpy.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ContainerHelpers.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/MakeWithValue.hpp"

namespace RelativisticEuler::Solutions {
std::ostream& operator<<(std::ostream& os, const TovCoordinates coords) {
  switch (coords) {
    case TovCoordinates::Schwarzschild:
      return os << "Schwarzschild";
    case TovCoordinates::Isotropic:
      return os << "Isotropic";
    case TovCoordinates::Harmonic:
      return os << "Harmonic";
    default:
      ERROR("Unknown TovCoordinates");
  }
}
}  // namespace RelativisticEuler::Solutions

template <>
RelativisticEuler::Solutions::TovCoordinates
Options::create_from_yaml<RelativisticEuler::Solutions::TovCoordinates>::create<
    void>(const Options::Option& options) {
  const auto type_read = options.parse_as<std::string>();
  if ("Schwarzschild" == type_read) {
    return RelativisticEuler::Solutions::TovCoordinates::Schwarzschild;
  } else if ("Isotropic" == type_read) {
    return RelativisticEuler::Solutions::TovCoordinates::Isotropic;
  } else if ("Harmonic" == type_read) {
    return RelativisticEuler::Solutions::TovCoordinates::Harmonic;
  }
  PARSE_ERROR(
      options.context(),
      "Failed to convert '"
          << type_read
          << "' to RelativisticEuler::Solutions::TovCoordinates. Must be "
             "'Schwarzschild', 'Isotropic', or 'Harmonic'.");
}

namespace RelativisticEuler::Solutions {
namespace tov_detail {
namespace {
// At x >= 4 the terms of the series decrease by at least a factor 16, so the
// series converges to machine precision in at most ~14 terms.
constexpr double legendre_q1_series_threshold = 4.0;
constexpr size_t legendre_q1_max_series_terms = 30;
}  // namespace

double legendre_q1(const double x) {
  ASSERT(x > 1.0, "Q_1(x) is only implemented for x > 1, but x = " << x);
  if (x < legendre_q1_series_threshold) {
    return x * std::atanh(1.0 / x) - 1.0;
  }
  const double one_over_x_squared = 1.0 / square(x);
  double power = one_over_x_squared;
  double result = 0.0;
  for (size_t k = 1; k <= legendre_q1_max_series_terms; ++k) {
    const double term = power / (2.0 * static_cast<double>(k) + 1.0);
    result += term;
    if (term < std::numeric_limits<double>::epsilon() * result) {
      break;
    }
    power *= one_over_x_squared;
  }
  return result;
}

double deriv_legendre_q1(const double x) {
  ASSERT(x > 1.0, "Q_1'(x) is only implemented for x > 1, but x = " << x);
  if (x < legendre_q1_series_threshold) {
    return std::atanh(1.0 / x) - x / ((x - 1.0) * (x + 1.0));
  }
  const double one_over_x_squared = 1.0 / square(x);
  double power = one_over_x_squared / x;
  double result = 0.0;
  for (size_t k = 1; k <= legendre_q1_max_series_terms; ++k) {
    const double two_k = 2.0 * static_cast<double>(k);
    const double term = two_k * power / (two_k + 1.0);
    result += term;
    if (term < std::numeric_limits<double>::epsilon() * result) {
      break;
    }
    power *= one_over_x_squared;
  }
  return -result;
}
}  // namespace tov_detail

namespace {

// In Schwarzschild coords we integrate u=r^2 and v=m/r (2 vars), in
// isotropic coords we also integrate ln(psi) (3 vars), and in harmonic coords
// we additionally integrate w=dln(rbar)/dln(r) (4 vars).
template <TovCoordinates CoordSystem>
constexpr size_t num_tov_vars() {
  if constexpr (CoordSystem == TovCoordinates::Schwarzschild) {
    return 2;
  } else if constexpr (CoordSystem == TovCoordinates::Isotropic) {
    return 3;
  } else {
    return 4;
  }
}

template <TovCoordinates CoordSystem>
using TovVars = std::array<double, num_tov_vars<CoordSystem>()>;

template <TovCoordinates CoordSystem>
void lindblom_rhs(
    const gsl::not_null<TovVars<CoordSystem>*> dvars,
    const TovVars<CoordSystem>& vars, const double log_enthalpy,
    const EquationsOfState::EquationOfState<true, 1>& equation_of_state) {
  const double& radius_squared = vars[0];
  const double& mass_over_radius = vars[1];
  double& d_radius_squared = (*dvars)[0];
  double& d_mass_over_radius = (*dvars)[1];
  const double specific_enthalpy = std::exp(log_enthalpy);
  const double rest_mass_density =
      specific_enthalpy == 1.0
          ? 0.0
          : get(equation_of_state.rest_mass_density_from_enthalpy(
                Scalar<double>{specific_enthalpy}));
  const double pressure = specific_enthalpy == 1.0
                              ? 0.0
                              : get(equation_of_state.pressure_from_density(
                                    Scalar<double>{rest_mass_density}));
  const double energy_density =
      specific_enthalpy * rest_mass_density - pressure;

  // At the center of the star: (u,v) = (0,0)
  if (UNLIKELY((radius_squared < 1.0e-20) and (mass_over_radius < 1.0e-20))) {
    d_radius_squared =
        -3.0 / (2.0 * std::numbers::pi * (energy_density + 3.0 * pressure));
    d_mass_over_radius =
        -2.0 * energy_density / (energy_density + 3.0 * pressure);
    if constexpr (CoordSystem == TovCoordinates::Isotropic) {
      double& d_log_conformal_factor = (*dvars)[2];
      d_log_conformal_factor = -0.25 * d_mass_over_radius;
    } else if constexpr (CoordSystem == TovCoordinates::Harmonic) {
      // Near the center w = 1 + w_1 r^2 with
      // w_1 = 4 pi / 15 (5 rho_c - 3 p_c). Combined with the series expansion
      // of u(ln(h)) this gives the limits of the right-hand sides.
      double& d_log_conformal_factor = (*dvars)[2];
      double& d_dlog_harmonic_radius = (*dvars)[3];
      d_log_conformal_factor = (5.0 * energy_density - 3.0 * pressure) /
                               (10.0 * (energy_density + 3.0 * pressure));
      d_dlog_harmonic_radius = -4.0 * d_log_conformal_factor;
    }
  } else {
    const double one_minus_two_m_over_r = 1.0 - 2.0 * mass_over_radius;
    const double denominator =
        4.0 * std::numbers::pi * radius_squared * pressure + mass_over_radius;
    const double common_factor = one_minus_two_m_over_r / denominator;
    d_radius_squared = -2.0 * radius_squared * common_factor;
    d_mass_over_radius =
        -(4.0 * std::numbers::pi * radius_squared * energy_density -
          mass_over_radius) *
        common_factor;
    if constexpr (CoordSystem == TovCoordinates::Isotropic) {
      double& d_log_conformal_factor = (*dvars)[2];
      d_log_conformal_factor = sqrt(one_minus_two_m_over_r) /
                               (1.0 + sqrt(one_minus_two_m_over_r)) *
                               mass_over_radius / denominator;
    } else if constexpr (CoordSystem == TovCoordinates::Harmonic) {
      const double& dlog_harmonic_radius = vars[3];
      double& d_log_conformal_factor = (*dvars)[2];
      double& d_dlog_harmonic_radius = (*dvars)[3];
      d_log_conformal_factor =
          0.5 * (dlog_harmonic_radius - 1.0) * common_factor;
      d_dlog_harmonic_radius =
          -(2.0 -
            (1.0 + 4.0 * std::numbers::pi * radius_squared *
                       (pressure - energy_density)) *
                dlog_harmonic_radius -
            one_minus_two_m_over_r * square(dlog_harmonic_radius)) /
          denominator;
    }
  }
}

template <TovCoordinates CoordSystem>
class IntegralObserver {
 public:
  void operator()(const TovVars<CoordSystem>& vars,
                  const double current_log_enthalpy) {
    radius.push_back(std::sqrt(vars[0]));
    mass_over_radius.push_back(vars[1]);
    if constexpr (CoordSystem != TovCoordinates::Schwarzschild) {
      conformal_factor.push_back(exp(vars[2]));
    }
    if constexpr (CoordSystem == TovCoordinates::Harmonic) {
      dlog_harmonic_radius_dlog_areal_radius.push_back(vars[3]);
    }
    log_enthalpy.push_back(current_log_enthalpy);
  }
  std::vector<double> radius;
  std::vector<double> mass_over_radius;
  std::vector<double> conformal_factor;
  std::vector<double> dlog_harmonic_radius_dlog_areal_radius;
  std::vector<double> log_enthalpy;
};

}  // namespace

template <TovCoordinates CoordSystem>
void TovSolution::integrate(
    const EquationsOfState::EquationOfState<true, 1>& equation_of_state,
    const double central_mass_density,
    const double log_enthalpy_at_outer_radius, const double absolute_tolerance,
    const double relative_tolerance) {
  using Vars = TovVars<CoordSystem>;
  Vars vars{};
  // Initial integration variables at the center of the star
  vars[0] = 0.;  // u = r^2 = 0
  vars[1] = 0.;  // v = m / r = 0
  if constexpr (CoordSystem != TovCoordinates::Schwarzschild) {
    vars[2] = 0.;  // ln(psi) = 0 (rescaled later)
  }
  if constexpr (CoordSystem == TovCoordinates::Harmonic) {
    vars[3] = 1.;  // w = dln(rbar)/dln(r) = 1 (regular at the center)
  }
  Vars dvars{};
  const Scalar<double> central_specific_internal_energy =
      equation_of_state.specific_internal_energy_from_density(
          Scalar<double>{central_mass_density});
  const Scalar<double> central_pressure =
      equation_of_state.pressure_from_density(
          Scalar<double>{central_mass_density});
  const double central_log_enthalpy =
      std::log(get(hydro::relativistic_specific_enthalpy(
          Scalar<double>{central_mass_density},
          central_specific_internal_energy, central_pressure)));
  lindblom_rhs<CoordSystem>(make_not_null(&dvars), vars, central_log_enthalpy,
                            equation_of_state);
  double initial_step = std::numeric_limits<double>::max();
  for (const double dvar : dvars) {
    initial_step = std::min(initial_step, std::abs(1.0 / dvar));
  }
  initial_step *= -1.0;
  using StateDopri5 = boost::numeric::odeint::runge_kutta_dopri5<Vars>;
  boost::numeric::odeint::dense_output_runge_kutta<
      boost::numeric::odeint::controlled_runge_kutta<StateDopri5>>
      dopri5 = make_dense_output(absolute_tolerance, relative_tolerance,
                                 StateDopri5{});
  IntegralObserver<CoordSystem> observer{};
  boost::numeric::odeint::integrate_adaptive(
      dopri5,
      [&equation_of_state](const Vars& local_vars, Vars& local_dvars,
                           const double local_enthalpy) {
        return lindblom_rhs<CoordSystem>(&local_dvars, local_vars,
                                         local_enthalpy, equation_of_state);
      },
      vars, central_log_enthalpy, log_enthalpy_at_outer_radius, initial_step,
      std::ref(observer));
  outer_radius_ = observer.radius.back();
  outer_areal_radius_ = outer_radius_;
  const double total_mass_over_radius = observer.mass_over_radius.back();
  total_mass_ = total_mass_over_radius * outer_radius_;
  injection_energy_ = sqrt(1. - 2. * total_mass_ / outer_radius_);

  if constexpr (CoordSystem == TovCoordinates::Isotropic) {
    // Transform outer radius to isotropic
    const double outer_areal_radius = outer_radius_;
    outer_radius_ = 0.5 * (outer_areal_radius - total_mass_ +
                           sqrt(square(outer_areal_radius) -
                                2. * total_mass_ * outer_areal_radius));

    // Match conformal factor to exterior solution
    const double outer_conformal_factor =
        1.0 + 0.5 * total_mass_ / outer_radius_;
    const double matching_constant =
        outer_conformal_factor / observer.conformal_factor.back();
    const size_t num_points = observer.radius.size();
    for (size_t i = 0; i < num_points; ++i) {
      observer.conformal_factor[i] *= matching_constant;
      // Transform observed radius to isotropic, so we use the isotropic radius
      // for all interpolations below
      observer.radius[i] /= square(observer.conformal_factor[i]);
      // The interpolation is not safe otherwise
    }
    observer.radius.back() = outer_radius_;
    conformal_factor_interpolant_ =
        intrp::CubicSpline(observer.radius, observer.conformal_factor);
  } else if constexpr (CoordSystem == TovCoordinates::Harmonic) {
    // Match w = dln(rbar)/dln(r) to the exterior solution
    // rbar = r - M + B Q_1(r/M - 1) to determine the constant B
    const double outer_dlog_harmonic_radius =
        observer.dlog_harmonic_radius_dlog_areal_radius.back();
    const double outer_legendre_arg = outer_areal_radius_ / total_mass_ - 1.0;
    const double outer_legendre_q1 =
        tov_detail::legendre_q1(outer_legendre_arg);
    harmonic_exterior_constant_ =
        (outer_dlog_harmonic_radius * (outer_areal_radius_ - total_mass_) -
         outer_areal_radius_) /
        (outer_areal_radius_ *
             tov_detail::deriv_legendre_q1(outer_legendre_arg) / total_mass_ -
         outer_dlog_harmonic_radius * outer_legendre_q1);
    // Transform outer radius to harmonic
    outer_radius_ = outer_areal_radius_ - total_mass_ +
                    harmonic_exterior_constant_ * outer_legendre_q1;

    // Match conformal factor to exterior solution so that rbar is continuous
    const double outer_conformal_factor =
        sqrt(outer_areal_radius_ / outer_radius_);
    const double matching_constant =
        outer_conformal_factor / observer.conformal_factor.back();
    const size_t num_points = observer.radius.size();
    for (size_t i = 0; i < num_points; ++i) {
      observer.conformal_factor[i] *= matching_constant;
      // Transform observed radius to harmonic, so we use the harmonic radius
      // for all interpolations below
      observer.radius[i] /= square(observer.conformal_factor[i]);
    }
    // Avoid roundoff so the interpolants cover the full outer radius
    observer.radius.back() = outer_radius_;
    conformal_factor_interpolant_ =
        intrp::CubicSpline(observer.radius, observer.conformal_factor);
    dlog_harmonic_radius_dlog_areal_radius_interpolant_ = intrp::CubicSpline(
        observer.radius, observer.dlog_harmonic_radius_dlog_areal_radius);
  }

  mass_over_radius_interpolant_ =
      intrp::CubicSpline(observer.radius, observer.mass_over_radius);
  // log_enthalpy(radius) is almost linear so an interpolant of order 3
  // maximizes precision
  log_enthalpy_interpolant_ =
      intrp::CubicSpline(observer.radius, observer.log_enthalpy);
}

TovSolution::TovSolution(
    const EquationsOfState::EquationOfState<true, 1>& equation_of_state,
    const double central_mass_density, const TovCoordinates coordinate_system,
    const double log_enthalpy_at_outer_radius, const double absolute_tolerance,
    const double relative_tolerance)
    : coordinate_system_(coordinate_system) {
  switch (coordinate_system_) {
    case TovCoordinates::Schwarzschild:
      integrate<TovCoordinates::Schwarzschild>(
          equation_of_state, central_mass_density, log_enthalpy_at_outer_radius,
          absolute_tolerance, relative_tolerance);
      break;
    case TovCoordinates::Isotropic:
      integrate<TovCoordinates::Isotropic>(
          equation_of_state, central_mass_density, log_enthalpy_at_outer_radius,
          absolute_tolerance, relative_tolerance);
      break;
    case TovCoordinates::Harmonic:
      integrate<TovCoordinates::Harmonic>(
          equation_of_state, central_mass_density, log_enthalpy_at_outer_radius,
          absolute_tolerance, relative_tolerance);
      break;
    default:
      ERROR("Unknown TovCoordinates: " << coordinate_system_);
  }
}

template <typename DataType>
DataType TovSolution::mass_over_radius(const DataType& r) const {
  // Possible optimization: Support DataVector in intrp::BarycentricRational
  auto result = make_with_value<DataType>(r, 0.);
  for (size_t i = 0; i < get_size(r); ++i) {
    ASSERT(
        get_element(r, i) >= 0.0 and get_element(r, i) <= outer_radius_,
        "Invalid radius: " << r << " not in [0.0, " << outer_radius_ << "]\n");
    get_element(result, i) = mass_over_radius_interpolant_(get_element(r, i));
  }
  return result;
}

template <typename DataType>
DataType TovSolution::log_specific_enthalpy(const DataType& r) const {
  // Possible optimization: Support DataVector in intrp::BarycentricRational
  auto result = make_with_value<DataType>(r, 0.);
  for (size_t i = 0; i < get_size(r); ++i) {
    ASSERT(
        get_element(r, i) >= 0.0 and get_element(r, i) <= outer_radius_,
        "Invalid radius: " << r << " not in [0.0, " << outer_radius_ << "]\n");
    get_element(result, i) = log_enthalpy_interpolant_(get_element(r, i));
  }
  return result;
}

template <typename DataType>
DataType TovSolution::conformal_factor(const DataType& r) const {
  ASSERT(coordinate_system_ == TovCoordinates::Isotropic or
             coordinate_system_ == TovCoordinates::Harmonic,
         "The conformal factor is computed only for isotropic or harmonic "
         "coordinates, but the coordinate system is "
             << coordinate_system_);
  // Possible optimization: Support DataVector in intrp::BarycentricRational
  auto result = make_with_value<DataType>(r, 0.);
  for (size_t i = 0; i < get_size(r); ++i) {
    ASSERT(
        get_element(r, i) >= 0.0 and get_element(r, i) <= outer_radius_,
        "Invalid radius: " << r << " not in [0.0, " << outer_radius_ << "]\n");
    get_element(result, i) = conformal_factor_interpolant_(get_element(r, i));
  }
  return result;
}

template <typename DataType>
DataType TovSolution::dlog_harmonic_radius_dlog_areal_radius(
    const DataType& r) const {
  ASSERT(coordinate_system_ == TovCoordinates::Harmonic,
         "The quantity dln(rbar)/dln(r) is computed only for harmonic "
         "coordinates, but the coordinate system is "
             << coordinate_system_);
  // Possible optimization: Support DataVector in intrp::BarycentricRational
  auto result = make_with_value<DataType>(r, 0.);
  for (size_t i = 0; i < get_size(r); ++i) {
    ASSERT(
        get_element(r, i) >= 0.0 and get_element(r, i) <= outer_radius_,
        "Invalid radius: " << r << " not in [0.0, " << outer_radius_ << "]\n");
    get_element(result, i) =
        dlog_harmonic_radius_dlog_areal_radius_interpolant_(get_element(r, i));
  }
  return result;
}

double TovSolution::harmonic_exterior_constant() const {
  ASSERT(coordinate_system_ == TovCoordinates::Harmonic,
         "The harmonic exterior constant is computed only for harmonic "
         "coordinates, but the coordinate system is "
             << coordinate_system_);
  return harmonic_exterior_constant_;
}

template <typename DataType>
DataType TovSolution::harmonic_radius_in_exterior(
    const DataType& areal_radius) const {
  ASSERT(coordinate_system_ == TovCoordinates::Harmonic,
         "The harmonic radius is available only for harmonic coordinates, "
         "but the coordinate system is "
             << coordinate_system_);
  auto result = make_with_value<DataType>(areal_radius, 0.);
  for (size_t i = 0; i < get_size(areal_radius); ++i) {
    const double local_areal_radius = get_element(areal_radius, i);
    // Allow for roundoff error in the areal radius at the surface of the star
    ASSERT(
        local_areal_radius >= (1.0 - 1.0e-12) * outer_areal_radius_,
        "Invalid areal radius: " << local_areal_radius
                                 << " is smaller than the outer areal radius "
                                 << outer_areal_radius_);
    get_element(result, i) =
        local_areal_radius - total_mass_ +
        harmonic_exterior_constant_ *
            tov_detail::legendre_q1(local_areal_radius / total_mass_ - 1.0);
  }
  return result;
}

template <typename DataType>
DataType TovSolution::dr_harmonic_radius_in_exterior(
    const DataType& areal_radius) const {
  ASSERT(coordinate_system_ == TovCoordinates::Harmonic,
         "The harmonic radius is available only for harmonic coordinates, "
         "but the coordinate system is "
             << coordinate_system_);
  auto result = make_with_value<DataType>(areal_radius, 0.);
  for (size_t i = 0; i < get_size(areal_radius); ++i) {
    const double local_areal_radius = get_element(areal_radius, i);
    // Allow for roundoff error in the areal radius at the surface of the star
    ASSERT(
        local_areal_radius >= (1.0 - 1.0e-12) * outer_areal_radius_,
        "Invalid areal radius: " << local_areal_radius
                                 << " is smaller than the outer areal radius "
                                 << outer_areal_radius_);
    get_element(result, i) =
        1.0 + harmonic_exterior_constant_ / total_mass_ *
                  tov_detail::deriv_legendre_q1(
                      local_areal_radius / total_mass_ - 1.0);
  }
  return result;
}

template <typename DataType>
DataType TovSolution::areal_radius_in_exterior(
    const DataType& harmonic_radius) const {
  ASSERT(coordinate_system_ == TovCoordinates::Harmonic,
         "The areal radius from the harmonic radius is available only for "
         "harmonic coordinates, but the coordinate system is "
             << coordinate_system_);
  auto result = make_with_value<DataType>(harmonic_radius, 0.);
  // The harmonic radius is rbar = r - M + B Q_1(r/M - 1), where Q_1 is
  // positive and decreasing, so the areal radius is bracketed by
  // rbar + M -+ |B| Q_1(R/M - 1), and it is no smaller than the outer areal
  // radius R. We widen the bounds slightly to protect against roundoff.
  const double max_offset =
      std::abs(harmonic_exterior_constant_) *
      tov_detail::legendre_q1(outer_areal_radius_ / total_mass_ - 1.0);
  for (size_t i = 0; i < get_size(harmonic_radius); ++i) {
    const double local_harmonic_radius = get_element(harmonic_radius, i);
    // Allow for roundoff error in the harmonic radius at the surface of the
    // star
    ASSERT(local_harmonic_radius >= (1.0 - 1.0e-12) * outer_radius_,
           "Invalid harmonic radius: " << local_harmonic_radius
                                       << " is smaller than the outer radius "
                                       << outer_radius_);
    if (local_harmonic_radius <= outer_radius_) {
      get_element(result, i) = outer_areal_radius_;
      continue;
    }
    const double lower_bound = std::max(
        outer_areal_radius_,
        (1.0 - 1.0e-10) * (local_harmonic_radius + total_mass_ - max_offset));
    const double upper_bound =
        (1.0 + 1.0e-10) * (local_harmonic_radius + total_mass_ + max_offset);
    get_element(result, i) =
        RootFinder::toms748(
            [this, &local_harmonic_radius](const double local_areal_radius) {
              return harmonic_radius_in_exterior(local_areal_radius) -
                     local_harmonic_radius;
            },
            lower_bound, upper_bound, 0.0, 1.0e-15)
            .value();
  }
  return result;
}

void TovSolution::pup(PUP::er& p) {  // NOLINT
  p | coordinate_system_;
  p | outer_radius_;
  p | total_mass_;
  p | injection_energy_;
  p | mass_over_radius_interpolant_;
  p | log_enthalpy_interpolant_;
  if (coordinate_system_ == TovCoordinates::Isotropic or
      coordinate_system_ == TovCoordinates::Harmonic) {
    p | conformal_factor_interpolant_;
  }
  if (coordinate_system_ == TovCoordinates::Harmonic) {
    p | outer_areal_radius_;
    p | harmonic_exterior_constant_;
    p | dlog_harmonic_radius_dlog_areal_radius_interpolant_;
  }
}

#define DTYPE(data) BOOST_PP_TUPLE_ELEM(0, data)

#define INSTANTIATE(_, data)                                                \
  template DTYPE(data) TovSolution::mass_over_radius(const DTYPE(data) & r) \
      const;                                                                \
  template DTYPE(data)                                                      \
      TovSolution::log_specific_enthalpy(const DTYPE(data) & r) const;      \
  template DTYPE(data) TovSolution::conformal_factor(const DTYPE(data) & r) \
      const;                                                                \
  template DTYPE(data) TovSolution::dlog_harmonic_radius_dlog_areal_radius( \
      const DTYPE(data) & r) const;                                         \
  template DTYPE(data) TovSolution::harmonic_radius_in_exterior(            \
      const DTYPE(data) & areal_radius) const;                              \
  template DTYPE(data) TovSolution::dr_harmonic_radius_in_exterior(         \
      const DTYPE(data) & areal_radius) const;                              \
  template DTYPE(data) TovSolution::areal_radius_in_exterior(               \
      const DTYPE(data) & harmonic_radius) const;

GENERATE_INSTANTIATIONS(INSTANTIATE, (double, DataVector))

#undef DTYPE

}  // namespace RelativisticEuler::Solutions
