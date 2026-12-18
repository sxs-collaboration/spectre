// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <limits>
#include <memory>
#include <optional>

#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Evolution/BoundaryCorrection.hpp"
#include "Evolution/Systems/GrMhd/ValenciaDivClean/Tags.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "Options/String.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/EquationsOfState/EquationOfState.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Serialization/CharmPupable.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
class DataVector;
namespace gsl {
template <typename T>
class not_null;
}  // namespace gsl
namespace PUP {
class er;
}  // namespace PUP
/// \endcond

namespace grmhd::ValenciaDivClean::BoundaryCorrections {
/*!
 * \brief An HLL Riemann solver
 *
 * Let \f$U\f$ be the evolved variable, \f$F^i\f$ the flux, and \f$n_i\f$ be the
 * outward directed unit normal to the interface. Denoting \f$F := n_i F^i\f$,
 * the HLL boundary correction is \cite Harten1983
 *
 * \f{align*}
 * G_\text{HLL} = \frac{\lambda_\text{max} F_\text{int} +
 * \lambda_\text{min} F_\text{ext}}{\lambda_\text{max} - \lambda_\text{min}}
 * - \frac{\lambda_\text{min}\lambda_\text{max}}{\lambda_\text{max} -
 *   \lambda_\text{min}} \left(U_\text{int} - U_\text{ext}\right)
 * \f}
 *
 * where "int" and "ext" stand for interior and exterior.
 * \f$\lambda_\text{min}\f$ and \f$\lambda_\text{max}\f$ are defined as
 *
 * \f{align*}
 * \lambda_\text{min} &=
 * \text{min}\left(\lambda^{-}_\text{int},-\lambda^{+}_\text{ext}, 0\right) \\
 * \lambda_\text{max} &=
 * \text{max}\left(\lambda^{+}_\text{int},-\lambda^{-}_\text{ext}, 0\right)
 * \f}
 *
 * where \f$\lambda^{+}\f$ (\f$\lambda^{-}\f$) is the largest characteristic
 * speed in the outgoing (ingoing) direction. Note the minus signs in front of
 * \f$\lambda^{\pm}_\text{ext}\f$, which is because an outgoing speed w.r.t. the
 * neighboring element is an ingoing speed w.r.t. the local element, and vice
 * versa. Similarly, the \f$F_{\text{ext}}\f$ term in \f$G_\text{HLL}\f$ has a
 * positive sign because the outward directed normal of the neighboring element
 * has the opposite sign, i.e. \f$n_i^{\text{ext}}=-n_i^{\text{int}}\f$.
 *
 * The divergence cleaning field \f$\tilde{\Phi}\f$ and the normal part of the
 * magnetic field, \f$n_i \tilde{B}^i\f$, form a separate pair. Their normal
 * fluxes depend only on each other, and their waves travel at the divergence
 * cleaning speed, which this system sets to the speed of light. With a
 * magnetic field, their bounds are the light speeds
 * \f$\pm\alpha - \beta^i n_i\f$, and each of the two groups of variables gets
 * its own \f$\lambda_\text{min}\f$ and \f$\lambda_\text{max}\f$. The fastest
 * waves of all other variables are the fast-magnetosonic waves. Their speed in
 * the fluid frame is greatest for waves moving perpendicular to the magnetic
 * field. We use this greatest speed, \f$a\f$, for waves in every direction.
 * That is, in the fluid frame we replace the exact dispersion relation, which
 * depends on the direction of the wave, by \f$\omega^2 = a^2 k^2\f$. This
 * approximation is from \cite Gammie2003 (Sec. 3.2, Eq. (28)), and it gives
 * bounds on the fast-magnetosonic speeds. For a wave front moving along the
 * face normal \f$n_i\f$ with speed \f$\Lambda\f$ and unit wave number, both as
 * measured by an Eulerian observer, the frequency and wave number in the fluid
 * frame are \f$\omega = W\left(\Lambda - v_n\right)\f$ and
 * \f$k^2 = 1 - \Lambda^2 + W^2\left(\Lambda - v_n\right)^2\f$, so the
 * dispersion relation is a quadratic equation for \f$\Lambda\f$,
 *
 * \f{align*}
 * \left(1 - v^2 a^2\right)\Lambda^2 - 2 v_n\left(1 - a^2\right)\Lambda +
 * v_n^2\left(1 - a^2\right) - a^2\left(1 - v^2\right) = 0.
 * \f}
 *
 * Its two roots give the bounds,
 *
 * \f{align*}
 * \lambda^{\pm} = \alpha\Lambda^{\pm} - \beta_n = \frac{\alpha}{1 - v^2 a^2}
 *   \left[v_n\left(1 - a^2\right) \pm \sqrt{a^2\left(1 - v^2\right)\left(1 -
 *   v^2 a^2 - v_n^2\left(1 - a^2\right)\right)}\right] - \beta_n,
 * \f}
 *
 * where
 *
 * \f{align*}
 * a^2 &= c_s^2 + v_A^2 \left(1 - c_s^2\right), \\
 * v_A^2 &= \frac{b^2}{b^2 + \rho h}, \\
 * b^2 &= \frac{\gamma_{ij} B^i B^j}{W^2} + \left(\gamma_{ij} B^i v^j\right)^2.
 * \f}
 *
 * Here \f$c_s\f$ is the sound speed, \f$v_A\f$ the Alfvén speed, \f$b^2\f$ the
 * square of the magnetic field in the fluid frame,
 * \f$B^i = \tilde{B}^i / \sqrt{\gamma}\f$ the magnetic field measured by an
 * Eulerian observer, \f$\rho h\f$ the enthalpy density, \f$W\f$ the Lorentz
 * factor, \f$\alpha\f$ the lapse, \f$\beta_n = \beta^i n_i\f$,
 * \f$v_n = v^i n_i\f$ and \f$v^2 = \gamma_{ij} v^i v^j\f$.
 *
 * Without a magnetic field, \f$a = c_s\f$, and \f$\lambda^\pm\f$ are the
 * hydro speeds. A side where the magnitude of \f$\tilde{B}^i\f$ never exceeds
 * `MagneticFieldMagnitudeForHydro` provides the hydro speeds for all
 * variables, including the divergence cleaning pair. At points where the rest
 * mass density is at most `LightSpeedDensityCutoff`, a side provides the
 * light speeds for all variables.
 *
 * The same bounds are \f$\lambda_2\f$ and \f$\lambda_8\f$ of
 * `grmhd::ValenciaDivClean::characteristic_speeds_approximate_mhd()`. They are
 * not taken from that function, because it takes the specific internal energy,
 * while the data on the face has the temperature. With a tabulated equation of
 * state, the function would have to find the temperature again from the energy
 * with a root find at every point, which is expensive. So we compute them here
 * from the temperature, in the same way as the hydro speeds, with the inputs
 * clamped to physical ranges.
 *
 * On a face with a magnetic field, the normal part of the field belongs to the
 * divergence cleaning pair, so the field is split into its normal part, which
 * uses the light-speed bounds, and its tangential part, which uses the
 * fast-magnetosonic bounds:
 *
 * \f{align*}
 * G\left(\tilde{B}^i\right) = G_\text{light}\left(m_j \tilde{B}^j\right)
 *   \frac{m^i}{m_k m^k} + G_\text{fast}\left(\tilde{B}^i - m_j \tilde{B}^j
 *   \frac{m^i}{m_k m^k}\right).
 * \f}
 *
 * Here \f$G(X)\f$ is the correction \f$G_\text{HLL}\f$ above for a variable
 * \f$X\f$ and its normal flux, and \f$G_\text{light}\f$ and \f$G_\text{fast}\f$
 * use the light-speed and the fast-magnetosonic bounds. The covector
 * \f$m_i = \left(n_i^\text{int} - n_i^\text{ext}\right) / 2\f$ averages the
 * two sides' unit normals, the exterior one with its sign reversed, and
 * \f$m^i\f$ averages the two normal vectors in the same way. The two normals
 * are opposite only up to interpolation, and using their average keeps the
 * correction antisymmetric when the two sides are exchanged.
 *
 * \note
 * - In the strong form the `dg_boundary_terms` function returns
 *   \f$G - F_\text{int}\f$
 * - For either \f$\lambda_\text{min} = 0\f$ or \f$\lambda_\text{max} = 0\f$
 *   (i.e. all characteristics move in the same direction) the HLL boundary
 *   correction reduces to pure upwinding.
 * - Some references use \f$S\f$ instead of \f$\lambda\f$ for the
 *   signal/characteristic speeds
 */
class Hll final : public evolution::BoundaryCorrection {
 public:
  /// @{
  /// The estimated wave-speed bounds of this side, used by the HLL flux.
  /// - `LargestOutgoingCharSpeed` and `LargestIngoingCharSpeed` are used for
  ///   the divergence cleaning pair and, except in the hydro case below, are
  ///   the light speeds \f$\pm\alpha - \beta^i n_i\f$.
  /// - `FastOutgoingCharSpeed` and `FastIngoingCharSpeed` are used for all
  ///   other variables and bound the fast-magnetosonic speeds.
  ///
  /// The two pairs are the same in two cases.
  /// - Atmosphere: at points where the rest mass density is at most
  ///   `LightSpeedDensityCutoff`, both are the light speeds.
  /// - Hydro: on a face where the magnitude of \f$\tilde{B}^i\f$ never exceeds
  ///   `MagneticFieldMagnitudeForHydro`, both are the hydro speeds at all
  ///   points outside the atmosphere.
  struct LargestOutgoingCharSpeed : db::SimpleTag {
    using type = Scalar<DataVector>;
  };
  struct LargestIngoingCharSpeed : db::SimpleTag {
    using type = Scalar<DataVector>;
  };
  struct FastOutgoingCharSpeed : db::SimpleTag {
    using type = Scalar<DataVector>;
  };
  struct FastIngoingCharSpeed : db::SimpleTag {
    using type = Scalar<DataVector>;
  };
  /// @}
  /// @{
  /// The unit normal covector and vector of this side; `dg_boundary_terms`
  /// splits the magnetic field along the average of the two sides' normals.
  struct InterfaceUnitNormal : db::SimpleTag {
    using type = tnsr::i<DataVector, 3, Frame::Inertial>;
  };
  struct InterfaceUnitNormalVector : db::SimpleTag {
    using type = tnsr::I<DataVector, 3, Frame::Inertial>;
  };
  /// @}

  struct MagneticFieldMagnitudeForHydro {
    static constexpr Options::String help = {
        "When the magnetic field is below this value we use the hydro "
        "characteristic speeds."};
    using type = double;
  };
  struct LightSpeedDensityCutoff {
    static constexpr Options::String help = {
        "When the density is below this value we just use the light speed for "
        "the characteristic speeds."};
    using type = double;
  };
  using options =
      tmpl::list<MagneticFieldMagnitudeForHydro, LightSpeedDensityCutoff>;
  static constexpr Options::String help = {
      "Computes the HLL boundary correction term for the GRMHD system."};

  Hll() = default;
  Hll(const Hll&) = default;
  Hll& operator=(const Hll&) = default;
  Hll(Hll&&) = default;
  Hll& operator=(Hll&&) = default;
  ~Hll() override = default;

  Hll(double magnetic_field_magnitude_for_hydro,
      double light_speed_density_cutoff);

  /// \cond
  explicit Hll(CkMigrateMessage* /*unused*/);
  using PUP::able::register_constructor;
  WRAPPED_PUPable_decl_template(Hll);  // NOLINT
  /// \endcond
  void pup(PUP::er& p) override;  // NOLINT

  std::unique_ptr<BoundaryCorrection> get_clone() const override;

  using dg_package_field_tags =
      tmpl::list<Tags::TildeD, Tags::TildeYe, Tags::TildeTau,
                 Tags::TildeS<Frame::Inertial>, Tags::TildeB<Frame::Inertial>,
                 Tags::TildePhi, ::Tags::NormalDotFlux<Tags::TildeD>,
                 ::Tags::NormalDotFlux<Tags::TildeYe>,
                 ::Tags::NormalDotFlux<Tags::TildeTau>,
                 ::Tags::NormalDotFlux<Tags::TildeS<Frame::Inertial>>,
                 ::Tags::NormalDotFlux<Tags::TildeB<Frame::Inertial>>,
                 ::Tags::NormalDotFlux<Tags::TildePhi>,
                 LargestOutgoingCharSpeed, LargestIngoingCharSpeed,
                 FastOutgoingCharSpeed, FastIngoingCharSpeed,
                 InterfaceUnitNormal, InterfaceUnitNormalVector>;
  using dg_package_data_temporary_tags = tmpl::list<
      gr::Tags::Lapse<DataVector>, gr::Tags::Shift<DataVector, 3>,
      hydro::Tags::SpatialVelocityOneForm<DataVector, 3, Frame::Inertial>,
      gr::Tags::SpatialMetric<DataVector, 3>>;
  using dg_package_data_primitive_tags =
      tmpl::list<hydro::Tags::RestMassDensity<DataVector>,
                 hydro::Tags::ElectronFraction<DataVector>,
                 hydro::Tags::Temperature<DataVector>,
                 hydro::Tags::SpatialVelocity<DataVector, 3>>;
  using dg_package_data_volume_tags =
      tmpl::list<hydro::Tags::GrmhdEquationOfState>;
  using dg_boundary_terms_volume_tags = tmpl::list<>;

  double dg_package_data(
      gsl::not_null<Scalar<DataVector>*> packaged_tilde_d,
      gsl::not_null<Scalar<DataVector>*> packaged_tilde_ye,
      gsl::not_null<Scalar<DataVector>*> packaged_tilde_tau,
      gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*> packaged_tilde_s,
      gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*> packaged_tilde_b,
      gsl::not_null<Scalar<DataVector>*> packaged_tilde_phi,
      gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_flux_tilde_d,
      gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_flux_tilde_ye,
      gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_flux_tilde_tau,
      gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*>
          packaged_normal_dot_flux_tilde_s,
      gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*>
          packaged_normal_dot_flux_tilde_b,
      gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_flux_tilde_phi,
      gsl::not_null<Scalar<DataVector>*> packaged_largest_outgoing_char_speed,
      gsl::not_null<Scalar<DataVector>*> packaged_largest_ingoing_char_speed,
      gsl::not_null<Scalar<DataVector>*> packaged_fast_outgoing_char_speed,
      gsl::not_null<Scalar<DataVector>*> packaged_fast_ingoing_char_speed,
      gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*>
          packaged_interface_unit_normal,
      gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*>
          packaged_interface_unit_normal_vector,

      const Scalar<DataVector>& tilde_d, const Scalar<DataVector>& tilde_ye,
      const Scalar<DataVector>& tilde_tau,
      const tnsr::i<DataVector, 3, Frame::Inertial>& tilde_s,
      const tnsr::I<DataVector, 3, Frame::Inertial>& tilde_b,
      const Scalar<DataVector>& tilde_phi,

      const tnsr::I<DataVector, 3, Frame::Inertial>& flux_tilde_d,
      const tnsr::I<DataVector, 3, Frame::Inertial>& flux_tilde_ye,
      const tnsr::I<DataVector, 3, Frame::Inertial>& flux_tilde_tau,
      const tnsr::Ij<DataVector, 3, Frame::Inertial>& flux_tilde_s,
      const tnsr::IJ<DataVector, 3, Frame::Inertial>& flux_tilde_b,
      const tnsr::I<DataVector, 3, Frame::Inertial>& flux_tilde_phi,

      const Scalar<DataVector>& lapse,
      const tnsr::I<DataVector, 3, Frame::Inertial>& shift,
      const tnsr::i<DataVector, 3, Frame::Inertial>& spatial_velocity_one_form,
      const tnsr::ii<DataVector, 3, Frame::Inertial>& spatial_metric,

      const Scalar<DataVector>& rest_mass_density,
      const Scalar<DataVector>& electron_fraction,
      const Scalar<DataVector>& temperature,
      const tnsr::I<DataVector, 3, Frame::Inertial>& spatial_velocity,

      const tnsr::i<DataVector, 3, Frame::Inertial>& normal_covector,
      const tnsr::I<DataVector, 3, Frame::Inertial>& normal_vector,
      const std::optional<tnsr::I<DataVector, 3, Frame::Inertial>>&
      /*mesh_velocity*/,
      const std::optional<Scalar<DataVector>>& normal_dot_mesh_velocity,
      const EquationsOfState::EquationOfState<true, 3>& equation_of_state)
      const;

  static void dg_boundary_terms(
      gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_d,
      gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_ye,
      gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_tau,
      gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*>
          boundary_correction_tilde_s,
      gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*>
          boundary_correction_tilde_b,
      gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_phi,
      const Scalar<DataVector>& tilde_d_int,
      const Scalar<DataVector>& tilde_ye_int,
      const Scalar<DataVector>& tilde_tau_int,
      const tnsr::i<DataVector, 3, Frame::Inertial>& tilde_s_int,
      const tnsr::I<DataVector, 3, Frame::Inertial>& tilde_b_int,
      const Scalar<DataVector>& tilde_phi_int,
      const Scalar<DataVector>& normal_dot_flux_tilde_d_int,
      const Scalar<DataVector>& normal_dot_flux_tilde_ye_int,
      const Scalar<DataVector>& normal_dot_flux_tilde_tau_int,
      const tnsr::i<DataVector, 3, Frame::Inertial>&
          normal_dot_flux_tilde_s_int,
      const tnsr::I<DataVector, 3, Frame::Inertial>&
          normal_dot_flux_tilde_b_int,
      const Scalar<DataVector>& normal_dot_flux_tilde_phi_int,
      const Scalar<DataVector>& largest_outgoing_char_speed_int,
      const Scalar<DataVector>& largest_ingoing_char_speed_int,
      const Scalar<DataVector>& fast_outgoing_char_speed_int,
      const Scalar<DataVector>& fast_ingoing_char_speed_int,
      const tnsr::i<DataVector, 3, Frame::Inertial>& interface_unit_normal_int,
      const tnsr::I<DataVector, 3, Frame::Inertial>&
          interface_unit_normal_vector_int,
      const Scalar<DataVector>& tilde_d_ext,
      const Scalar<DataVector>& tilde_ye_ext,
      const Scalar<DataVector>& tilde_tau_ext,
      const tnsr::i<DataVector, 3, Frame::Inertial>& tilde_s_ext,
      const tnsr::I<DataVector, 3, Frame::Inertial>& tilde_b_ext,
      const Scalar<DataVector>& tilde_phi_ext,
      const Scalar<DataVector>& normal_dot_flux_tilde_d_ext,
      const Scalar<DataVector>& normal_dot_flux_tilde_ye_ext,
      const Scalar<DataVector>& normal_dot_flux_tilde_tau_ext,
      const tnsr::i<DataVector, 3, Frame::Inertial>&
          normal_dot_flux_tilde_s_ext,
      const tnsr::I<DataVector, 3, Frame::Inertial>&
          normal_dot_flux_tilde_b_ext,
      const Scalar<DataVector>& normal_dot_flux_tilde_phi_ext,
      const Scalar<DataVector>& largest_outgoing_char_speed_ext,
      const Scalar<DataVector>& largest_ingoing_char_speed_ext,
      const Scalar<DataVector>& fast_outgoing_char_speed_ext,
      const Scalar<DataVector>& fast_ingoing_char_speed_ext,
      const tnsr::i<DataVector, 3, Frame::Inertial>& interface_unit_normal_ext,
      const tnsr::I<DataVector, 3, Frame::Inertial>&
          interface_unit_normal_vector_ext,
      dg::Formulation dg_formulation);

 private:
  friend bool operator==(const Hll& lhs, const Hll& rhs);

  double magnetic_field_magnitude_for_hydro_{
      std::numeric_limits<double>::signaling_NaN()};
  double light_speed_density_cutoff_{
      std::numeric_limits<double>::signaling_NaN()};
};
bool operator!=(const Hll& lhs, const Hll& rhs);
}  // namespace grmhd::ValenciaDivClean::BoundaryCorrections
