// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <limits>
#include <ostream>

#include "NumericalAlgorithms/Interpolation/CubicSpline.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"

/// \cond
namespace Options {
struct Option;
template <typename T>
struct create_from_yaml;
}  // namespace Options
namespace PUP {
class er;
}  // namespace PUP
/// \endcond

namespace RelativisticEuler::Solutions {

/// Radial coordinate of a TOV solution.
enum class TovCoordinates {
  /// Areal radial coordinate, in which the exterior TOV solution coincides with
  /// the Schwarzschild metric in standard Schwarzschild coordinates.
  Schwarzschild,
  /// Isotropic radial coordinate, in which the spatial metric is conformally
  /// flat.
  Isotropic,
  /// Harmonic radial coordinate, in which the Cartesian coordinates
  /// \f$x^i = \bar{r} n^i\f$ together with the static time coordinate satisfy
  /// \f$\Box x^a = 0\f$ (vanishing gauge source functions in the generalized
  /// harmonic formulation).
  Harmonic
};

std::ostream& operator<<(std::ostream& os, TovCoordinates coords);

}  // namespace RelativisticEuler::Solutions

template <>
struct Options::create_from_yaml<RelativisticEuler::Solutions::TovCoordinates> {
  template <typename Metavariables>
  static RelativisticEuler::Solutions::TovCoordinates create(
      const Options::Option& options) {
    return create<void>(options);
  }
};

template <>
RelativisticEuler::Solutions::TovCoordinates
Options::create_from_yaml<RelativisticEuler::Solutions::TovCoordinates>::create<
    void>(const Options::Option& options);

namespace RelativisticEuler::Solutions {

namespace tov_detail {
/*!
 * \brief The Legendre function of the second kind
 * \f$Q_1(x) = x\,\mathrm{artanh}(1/x) - 1\f$ for \f$x > 1\f$.
 *
 * For large \f$x\f$ the closed form suffers from cancellation, so we sum the
 * series \f$Q_1(x) = \sum_{k=1}^\infty x^{-2k} / (2k+1)\f$ for \f$x \geq 4\f$.
 */
double legendre_q1(double x);

/*!
 * \brief The derivative
 * \f$Q_1'(x) = \mathrm{artanh}(1/x) - x / (x^2 - 1)\f$ of the Legendre
 * function of the second kind for \f$x > 1\f$.
 *
 * For large \f$x\f$ the closed form suffers from cancellation, so we sum the
 * series \f$Q_1'(x) = -\sum_{k=1}^\infty 2k\,x^{-2k-1} / (2k+1)\f$ for
 * \f$x \geq 4\f$.
 */
double deriv_legendre_q1(double x);
}  // namespace tov_detail

/*!
 * \brief TOV solver based on Lindblom's method
 *
 * Uses Lindblom's method of integrating the TOV equations from
 * \cite Lindblom1998dp .
 *
 * Instead of integrating the interior mass \f$m(r)\f$ and pressure \f$p(r)\f$,
 * Lindblom introduces the variables \f$u=r^2\f$ and \f$v=m/r\f$. Then, the TOV
 * equations are integrated with the log of the specific enthalpy as the
 * independent variable, \f$\ln(h)\f$, from the center of the star where
 * \f$h(r=0) = h_c\f$ to its surface \f$h(r=R) = 1\f$. The ODEs being solved are
 * Eq. (A2) and (A3) in \cite Lindblom1998dp :
 *
 * \f{align}
 * \frac{\mathrm{d}u}{\mathrm{d}\ln{h}} &= \frac{-2u (1 - 2v)}{4\pi u p + v} \\
 * \frac{\mathrm{d}v}{\mathrm{d}\ln{h}} &=
 *   -(1 - 2v) \frac{4\pi u \rho - v}{4\pi u p + v}
 * \f}
 *
 * Note that Lindblom's paper labels the independent variable as \f$h\f$.
 * However the \f$h\f$ in Lindblom's paper is **not** the specific enthalpy but
 * its logarithm, \f$\ln(h)\f$.
 *
 * The ODEs are solved numerically when this class is constructed, and the
 * quantities \f$m(r)/r\f$ and \f$\ln(h)\f$ are interpolated and exposed as
 * member functions. With these quantities the metric can be constructed as:
 *
 * \f{equation}
 * \mathrm{d}s^2 = -\alpha^2 \mathrm{d}t^2 + (1 - 2m/r)^{-1} \mathrm{d}r^2
 *   + r^2 \mathrm{d}\Omega^2
 * \f}
 *
 * where the lapse is
 *
 * \f{equation}
 * \alpha(r < R) = \mathcal{E} / h = \alpha(r=R) / h
 * \text{,}
 * \f}
 *
 * with the conserved `injection_energy()` \f$\mathcal{E}\f$, such that the
 * lapse matches the exterior Schwarzschild solution:
 *
 * \f{equation}
 * \alpha(r \geq R) = \sqrt{1 - \frac{2M}{r}}
 * \f}
 *
 * \par Isotropic radial coordinate
 * This class also supports transforming to an isotropic radial coordinate. When
 * you pass `RelativisticEuler::Solutions::TovCoordinates::Isotropic` to the
 * constructor, an additional ODE is integrated alongside the TOV equations to
 * determine the conformal factor
 *
 * \f{equation}
 * \psi^2 = \frac{r}{\bar{r}}
 * \f}
 *
 * where \f$r\f$ is the areal (Schwarzschild) radius and \f$\bar{r}\f$ is the
 * isotropic radius. The additional ODE is:
 *
 * \f{equation}
 * \frac{\mathrm{d}\ln(\psi)}{\mathrm{d}\ln{h}} =
 *   \frac{\sqrt{1 - 2v}}{1 + \sqrt{1 - 2v}} \frac{v}{4\pi u p + v}
 * \f}
 *
 * In isotropic coordinates, the spatial metric is conformally flat:
 *
 * \f{equation}
 * \mathrm{d}s^2 = -\alpha^2 \mathrm{d}t^2 + \psi^4 (\mathrm{d}\bar{r}^2 +
 *   \bar{r}^2 \mathrm{d}\Omega^2)
 * \f}
 *
 * When isotropic coordinates are selected, radii returned by member functions
 * or taken as arguments are isotropic. An exception is `mass_over_radius()`,
 * which always returns the quantity \f$m / r\f$ because that is the quantity
 * stored internally and hence most numerically precise. See
 * `mass_over_radius()` for details.
 *
 * \par Harmonic radial coordinate
 * When you pass `RelativisticEuler::Solutions::TovCoordinates::Harmonic` to the
 * constructor, the radial coordinate \f$\bar{r}\f$ is chosen such that the
 * Cartesian coordinates \f$x^i = \bar{r}\,n^i\f$ (with the unit radial vector
 * \f$n^i\f$) and the static time coordinate \f$t\f$ satisfy
 * \f$\Box x^a = 0\f$. Since the metric is static, \f$\Box t = 0\f$ holds
 * automatically, and the condition on the spatial coordinates reduces to the
 * linear ODE
 *
 * \f{equation}
 * \frac{\mathrm{d}}{\mathrm{d}r}\left[\alpha\, r^2 \sqrt{1 - 2m/r}\,
 *   \frac{\mathrm{d}\bar{r}}{\mathrm{d}r}\right]
 *   = \frac{2 \alpha \bar{r}}{\sqrt{1 - 2m/r}}
 * \f}
 *
 * for the harmonic radius \f$\bar{r}(r)\f$ as a function of the areal radius
 * \f$r\f$. We integrate it in terms of the logarithmic derivative
 * \f$w = \mathrm{d}\ln\bar{r}/\mathrm{d}\ln r\f$ and the conformal factor
 * \f$\psi = \sqrt{r / \bar{r}}\f$ (defined as in isotropic coordinates). The
 * additional ODEs integrated alongside the TOV equations are
 *
 * \f{align}
 * \frac{\mathrm{d}\ln(\psi)}{\mathrm{d}\ln{h}} &=
 *   \frac{(w - 1) (1 - 2v)}{2 (4\pi u p + v)} \\
 * \frac{\mathrm{d}w}{\mathrm{d}\ln{h}} &=
 *   -\frac{2 - \left[1 + 4\pi u (p - \rho)\right] w - (1 - 2v) w^2}
 *   {4\pi u p + v}
 * \text{,}
 * \f}
 *
 * with \f$w = 1\f$ at the center of the star, which selects the solution that
 * is regular at the center. Outside the star the general solution of the ODE
 * that satisfies \f$\bar{r}/r \rightarrow 1\f$ for \f$r\rightarrow\infty\f$ is
 *
 * \f{equation}
 * \bar{r} = r - M + B\,Q_1\left(\frac{r}{M} - 1\right)
 * \text{,}
 * \f}
 *
 * where \f$Q_1(x) = x\,\mathrm{artanh}(1/x) - 1\f$ is the Legendre function of
 * the second kind and \f$M\f$ is the total mass. The constant \f$B\f$ (see
 * `harmonic_exterior_constant()`) is determined by continuity of \f$w\f$ at
 * the surface of the star, and the interior conformal factor is then rescaled
 * so that \f$\bar{r}\f$ is continuous as well. In general \f$B \neq 0\f$, so
 * the exterior of the star is _not_ the Schwarzschild metric in the standard
 * harmonic coordinates \f$\bar{r} = r - M\f$. The line element in harmonic
 * coordinates is
 *
 * \f{equation}
 * \mathrm{d}s^2 = -\alpha^2 \mathrm{d}t^2
 *   + \frac{\psi^4}{(1 - 2m/r) w^2} \mathrm{d}\bar{r}^2
 *   + \psi^4 \bar{r}^2 \mathrm{d}\Omega^2
 * \text{.}
 * \f}
 *
 * When harmonic coordinates are selected, radii returned by member functions
 * or taken as arguments are harmonic, except for `mass_over_radius()` (see
 * above) and the functions that explicitly take or return an areal radius.
 */
class TovSolution {
 public:
  TovSolution(
      const EquationsOfState::EquationOfState<true, 1>& equation_of_state,
      double central_mass_density,
      const TovCoordinates coordinate_system = TovCoordinates::Schwarzschild,
      double log_enthalpy_at_outer_radius = 0.0,
      double absolute_tolerance = 1.e-18, double relative_tolerance = 1.0e-14);

  TovSolution() = default;
  TovSolution(const TovSolution& /*rhs*/) = default;
  TovSolution& operator=(const TovSolution& /*rhs*/) = default;
  TovSolution(TovSolution&& /*rhs*/) = default;
  TovSolution& operator=(TovSolution&& /*rhs*/) = default;
  ~TovSolution() = default;

  /// The type of radial coordinate.
  ///
  /// \see RelativisticEuler::Solutions::TovCoordinates
  TovCoordinates coordinate_system() const { return coordinate_system_; }

  /// \brief The outer radius of the solution.
  ///
  /// This is the outer radius in the specified `coordinate_system()`, i.e.,
  /// areal, isotropic, or harmonic.
  ///
  /// \note This is the radius at which `log_specific_enthalpy` is equal
  /// to the value of `log_enthalpy_at_outer_radius` that was given when
  /// constructing this TovSolution
  double outer_radius() const { return outer_radius_; }

  /// The total mass \f$m(R)\f$, where \f$R\f$ is the outer radius.
  double total_mass() const { return total_mass_; }

  /*!
   * \brief The injection energy \f$\mathcal{E}=\alpha(r=R)=\sqrt{1-2M/R}\f$.
   *
   * The injection energy of the TOV solution is
   *
   * \f{equation}
   * \mathcal{E} = -h k^a u_a = h \alpha
   * \text{,}
   * \f}
   *
   * where \f$\boldsymbol{k} = \partial_t\f$ is a Killing vector of the static
   * solution, \f$h\f$ is the specific enthalpy, \f$u_a\f$ is the fluid
   * four-velocity, and \f$\alpha\f$ is the lapse (see, e.g., Eqs. (2.19) and
   * (4.2) in \cite Moldenhauer2014yaa). Since the TOV solution is static, the
   * injection energy is conserved not only along stream lines but throughout
   * the star,
   *
   * \f{equation}
   * \nabla_a \mathcal{E} = 0
   * \text{.}
   * \f}
   *
   * Therefore,
   *
   * \f{equation}
   * \mathcal{E} = \alpha(r=R) = \sqrt{1 - 2M/R}
   * \f}
   *
   * by evaluating the injection energy at the outer (areal) radius \f$R\f$,
   * where \f$h=1\f$ and where we match the lapse to the outer Schwarzschild
   * solution. The conservation also implies
   *
   * \f{equation}
   * \alpha = \mathcal{E} / h
   * \f}
   *
   * throughout the star.
   */
  double injection_energy() const { return injection_energy_; }

  /// \brief The mass inside the given radius over the areal radius,
  /// \f$\frac{m(r)}{r}\f$
  ///
  /// The argument to this function is the radius in the `coordinate_system()`,
  /// i.e., areal (Schwarzschild), isotropic, or harmonic radius. The
  /// denominator \f$r\f$ in the return value is always the areal
  /// (Schwarzschild) radius. You can use the conformal factor
  /// \f$\psi=\sqrt{r / \bar{r}}\f$ returned by the `conformal_factor()`
  /// function to obtain the mass over the isotropic or harmonic radius, or the
  /// mass alone. The reason for this choice is that we represent the solution
  /// internally as the mass over the areal radius, so this is the most
  /// numerically precise quantity from which other quantities can be derived.
  ///
  /// \note `r` should be non-negative and not greater than `outer_radius()`.
  template <typename DataType>
  DataType mass_over_radius(const DataType& r) const;

  /// \brief The log of the specific enthalpy at the given radius
  ///
  /// \note `r` should be non-negative and not greater than `outer_radius()`
  template <typename DataType>
  DataType log_specific_enthalpy(const DataType& r) const;

  /// \brief The conformal factor \f$\psi=\sqrt{r / \bar{r}}\f$.
  ///
  /// The conformal factor is computed only when the `coordinate_system()` is
  /// `RelativisticEuler::Solutions::TovCoordinates::Isotropic` or
  /// `RelativisticEuler::Solutions::TovCoordinates::Harmonic`. Otherwise, it is
  /// an error to call this function.
  ///
  /// \note `r` should be non-negative and not greater than `outer_radius()`
  template <typename DataType>
  DataType conformal_factor(const DataType& r) const;

  /// \brief The logarithmic derivative of the harmonic radius \f$\bar{r}\f$
  /// with respect to the areal radius \f$r\f$,
  /// \f$w = \mathrm{d}\ln\bar{r} / \mathrm{d}\ln r\f$.
  ///
  /// The argument is the harmonic radius. This quantity is computed only when
  /// the `coordinate_system()` is
  /// `RelativisticEuler::Solutions::TovCoordinates::Harmonic`. Otherwise, it is
  /// an error to call this function.
  ///
  /// \note `r` should be non-negative and not greater than `outer_radius()`
  template <typename DataType>
  DataType dlog_harmonic_radius_dlog_areal_radius(const DataType& r) const;

  /*!
   * \brief The constant \f$B\f$ in the exterior solution
   * \f$\bar{r} = r - M + B\,Q_1(r/M - 1)\f$ for the harmonic radius.
   *
   * It is determined by continuity of
   * \f$w = \mathrm{d}\ln\bar{r} / \mathrm{d}\ln r\f$ at the outer radius:
   *
   * \f{equation}
   * B = \frac{w_s (R - M) - R}{R\,Q_1'(x_s)/M - w_s Q_1(x_s)}
   * \text{,}
   * \f}
   *
   * where \f$R\f$ is the outer areal radius, \f$x_s = R/M - 1\f$, and
   * \f$w_s\f$ is the value of \f$w\f$ at the outer radius obtained by
   * integrating from the center of the star. Only available when the
   * `coordinate_system()` is
   * `RelativisticEuler::Solutions::TovCoordinates::Harmonic`.
   */
  double harmonic_exterior_constant() const;

  /// \brief The harmonic radius
  /// \f$\bar{r} = r - M + B\,Q_1(r/M - 1)\f$ outside the star as a function of
  /// the areal radius \f$r\f$.
  ///
  /// Only available when the `coordinate_system()` is
  /// `RelativisticEuler::Solutions::TovCoordinates::Harmonic`.
  ///
  /// \note The areal radius should not be smaller than the outer areal radius
  /// \f$\psi^2(\bar{R}) \bar{R}\f$, where \f$\bar{R}\f$ is the
  /// `outer_radius()`.
  template <typename DataType>
  DataType harmonic_radius_in_exterior(const DataType& areal_radius) const;

  /// \brief The derivative
  /// \f$\mathrm{d}\bar{r}/\mathrm{d}r = 1 + \frac{B}{M} Q_1'(r/M - 1)\f$ of the
  /// harmonic radius with respect to the areal radius outside the star.
  ///
  /// Only available when the `coordinate_system()` is
  /// `RelativisticEuler::Solutions::TovCoordinates::Harmonic`.
  ///
  /// \note The areal radius should not be smaller than the outer areal radius.
  template <typename DataType>
  DataType dr_harmonic_radius_in_exterior(const DataType& areal_radius) const;

  /// \brief The areal radius \f$r\f$ outside the star as a function of the
  /// harmonic radius \f$\bar{r}\f$.
  ///
  /// This inverts `harmonic_radius_in_exterior()` numerically. Only available
  /// when the `coordinate_system()` is
  /// `RelativisticEuler::Solutions::TovCoordinates::Harmonic`.
  ///
  /// \note The harmonic radius should not be smaller than `outer_radius()`.
  template <typename DataType>
  DataType areal_radius_in_exterior(const DataType& harmonic_radius) const;

  const intrp::CubicSpline& mass_over_radius_interpolant() const {
    return mass_over_radius_interpolant_;
  }
  const intrp::CubicSpline& log_specific_enthalpy_interpolant() const {
    return log_enthalpy_interpolant_;
  }
  const intrp::CubicSpline& conformal_factor_interpolant() const {
    return conformal_factor_interpolant_;
  }
  /// The interpolant of \f$w = \mathrm{d}\ln\bar{r}/\mathrm{d}\ln r\f$ as a
  /// function of the harmonic radius \f$\bar{r}\f$ in the interior of the
  /// star. Only available in harmonic coordinates.
  const intrp::CubicSpline& dlog_harmonic_radius_dlog_areal_radius_interpolant()
      const {
    return dlog_harmonic_radius_dlog_areal_radius_interpolant_;
  }

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);

 private:
  template <TovCoordinates CoordSystem>
  void integrate(
      const EquationsOfState::EquationOfState<true, 1>& equation_of_state,
      const double central_mass_density,
      const double log_enthalpy_at_outer_radius,
      const double absolute_tolerance, const double relative_tolerance);

  TovCoordinates coordinate_system_{};
  double outer_radius_{std::numeric_limits<double>::signaling_NaN()};
  double total_mass_{std::numeric_limits<double>::signaling_NaN()};
  double injection_energy_{std::numeric_limits<double>::signaling_NaN()};
  double outer_areal_radius_{std::numeric_limits<double>::signaling_NaN()};
  double harmonic_exterior_constant_{
      std::numeric_limits<double>::signaling_NaN()};
  intrp::CubicSpline mass_over_radius_interpolant_;
  intrp::CubicSpline log_enthalpy_interpolant_;
  intrp::CubicSpline conformal_factor_interpolant_;
  intrp::CubicSpline dlog_harmonic_radius_dlog_areal_radius_interpolant_;
};

}  // namespace RelativisticEuler::Solutions
