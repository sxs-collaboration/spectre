// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "DataStructures/Tensor/IndexType.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/Hydro/Tags.hpp"
#include "Utilities/Gsl.hpp"

namespace hydro {

/*!
 * \brief The total mass-energy density measured by a normal observer, $E = n_a
 * n_b T^{ab}$
 *
 * This quantity sources the gravitational field equations in the 3+1
 * decomposition (see Eq. (2.138) in \cite BaumgarteShapiro).
 *
 * Perfect fluid contribution (Eq. (5.33) in \cite BaumgarteShapiro):
 *
 * \begin{equation}
 *   E_\mathrm{fluid} = \rho h W^2 - p
 * \end{equation}
 *
 * Magnetic field contribution (Eq. (5.152) in \cite BaumgarteShapiro):
 *
 * \begin{equation}
 *   E_\mathrm{em} = b^2 \left(W^2 - \frac{1}{2}\right) - (\alpha b^t)^2
 * \end{equation}
 *
 * where $\alpha b^t = W B^k v_k$.
 *
 * \param result Output buffer. Will be resized if needed.
 * \param rest_mass_density $\rho$
 * \param specific_enthalpy $h$
 * \param pressure $p$
 * \param lorentz_factor $W$
 * \param magnetic_field_dot_spatial_velocity $B^k v_k$
 * \param comoving_magnetic_field_squared $b^2$
 *
 * \see gr::Tags::EnergyDensity
 */
template <typename DataType>
void energy_density(gsl::not_null<Scalar<DataType>*> result,
                    const Scalar<DataType>& rest_mass_density,
                    const Scalar<DataType>& specific_enthalpy,
                    const Scalar<DataType>& pressure,
                    const Scalar<DataType>& lorentz_factor,
                    const Scalar<DataType>& magnetic_field_dot_spatial_velocity,
                    const Scalar<DataType>& comoving_magnetic_field_squared);

/*!
 * \brief The spatial momentum density $S^i = -\gamma^{ij} n^a T_{aj}$
 *
 * This quantity sources the gravitational field equations in the 3+1
 * decomposition (see Eq. (2.138) in \cite BaumgarteShapiro).
 *
 * Perfect fluid contribution (Eq. (5.34) in \cite BaumgarteShapiro):
 *
 * \begin{equation}
 *   S^i_\mathrm{fluid} = \rho h W^2 v^i
 * \end{equation}
 *
 * Magnetic field contribution (Eq. (5.153) in \cite BaumgarteShapiro):
 *
 * \begin{equation}
 *   S^i_\mathrm{em} = b^2 W^2 v^i - \alpha b^t \gamma^{ij} b_j
 * \end{equation}
 *
 * where $\alpha b^t \gamma^{ij} b_j = B^k v_k B^i + (B^k v_k)^2 W^2 v^i$.
 *
 * \param result Output buffer. Will be resized if needed.
 * \param rest_mass_density $\rho$
 * \param specific_enthalpy $h$
 * \param spatial_velocity $v^i$
 * \param lorentz_factor $W$
 * \param magnetic_field $B^i$
 * \param magnetic_field_dot_spatial_velocity $B^k v_k$
 * \param comoving_magnetic_field_squared $b^2$
 *
 * \see gr::Tags::MomentumDensity
 */
template <typename DataType>
void momentum_density(
    gsl::not_null<tnsr::I<DataType, 3>*> result,
    const Scalar<DataType>& rest_mass_density,
    const Scalar<DataType>& specific_enthalpy,
    const tnsr::I<DataType, 3>& spatial_velocity,
    const Scalar<DataType>& lorentz_factor,
    const tnsr::I<DataType, 3>& magnetic_field,
    const Scalar<DataType>& magnetic_field_dot_spatial_velocity,
    const Scalar<DataType>& comoving_magnetic_field_squared);

/*!
 * \brief Spatial momentum density evaluated directly from the spatial metric.
 *
 * Uses \f$S^i = \rho h W^2 v^i + B_j(v^i B^j - v^j B^i)\f$.
 * Evaluating the antisymmetric products before contracting with the magnetic
 * field avoids cancellation of the fluid contribution when the magnetic
 * field and velocity are nearly parallel. The Lorentz factor must correspond
 * to the supplied spatial velocity.
 */
template <typename DataType>
void momentum_density_from_metric(gsl::not_null<tnsr::I<DataType, 3>*> result,
                                  const Scalar<DataType>& rest_mass_density,
                                  const Scalar<DataType>& specific_enthalpy,
                                  const tnsr::I<DataType, 3>& spatial_velocity,
                                  const Scalar<DataType>& lorentz_factor,
                                  const tnsr::I<DataType, 3>& magnetic_field,
                                  const tnsr::ii<DataType, 3>& spatial_metric);

/*!
 * \brief The trace of the spatial stress tensor, $S =
 * \gamma^{ij}\gamma_{ia}\gamma_{jb}T^{ab}$
 *
 * This quantity sources the gravitational field equations in the 3+1
 * decomposition (see Eq. (2.138) in \cite BaumgarteShapiro).
 *
 * Perfect fluid contribution (Eq. (5.36) in \cite BaumgarteShapiro):
 *
 * \begin{equation}
 *   S_\mathrm{fluid} = 3 p + \rho h (W^2 - 1)
 * \end{equation}
 *
 * The kinetic term is evaluated as \f$\rho h W^2 v^2\f$ to avoid
 * cancellation in \f$W^2 - 1\f$ at small velocities. The supplied Lorentz
 * factor and squared velocity must describe the same physical state.
 *
 * Magnetic field contribution (Eq. (5.155) in \cite BaumgarteShapiro):
 *
 * \begin{equation}
 *   S_\mathrm{em} = b^2 (W^2 v^2 + \frac{3}{2}) - \gamma^{ij} b_i b_j
 * \end{equation}
 *
 * where $\gamma^{ij} b_i b_j = b^2 + (B^k v_k)^2 (W^2 v^2 + 1)$.
 *
 * \param result Output buffer. Will be resized if needed.
 * \param rest_mass_density $\rho$
 * \param specific_enthalpy $h$
 * \param pressure $p$
 * \param spatial_velocity_squared $v^2 = \gamma_{ij} v^i v^j$
 * \param lorentz_factor $W$
 * \param magnetic_field_dot_spatial_velocity $B^k v_k$
 * \param comoving_magnetic_field_squared $b^2$
 *
 * \see gr::Tags::StressTrace
 */
template <typename DataType>
void stress_trace(gsl::not_null<Scalar<DataType>*> result,
                  const Scalar<DataType>& rest_mass_density,
                  const Scalar<DataType>& specific_enthalpy,
                  const Scalar<DataType>& pressure,
                  const Scalar<DataType>& spatial_velocity_squared,
                  const Scalar<DataType>& lorentz_factor,
                  const Scalar<DataType>& magnetic_field_dot_spatial_velocity,
                  const Scalar<DataType>& comoving_magnetic_field_squared);

/*!
 * \brief Stress Energy Tensor, $T^{ab}=
 * (\rho h)^{*} u^a u ^b + p^{*} g^{ab} - b^{a} b^{b}$,
 *
 * where $(\rho h)^{*} = \rho h + b^{2}$ and $p^{*} = p + b^{2}/2$
 * are the enthalpy density and fluid pressure augmented by contributions of
 * magnetic pressure $p_{mag}$ = b^{2}/2, respectively.
 *
 * $b$ refers to magnetic field measured in the comoving frame of the fluid
 * $b^{a} = ^{*}F^{ab} u_{b}$.
 */
template <typename DataType>
void stress_energy_tensor(
    gsl::not_null<tnsr::AA<DataType, 3>*> result,
    const Scalar<DataType>& rest_mass_density,
    const Scalar<DataType>& specific_internal_energy,
    const Scalar<DataType>& pressure, const Scalar<DataType>& lorentz_factor,
    const Scalar<DataType>& lapse,
    const Scalar<DataType>& comoving_magnetic_field_magnitude,
    const tnsr::I<DataType, 3>& spatial_velocity,
    const tnsr::I<DataType, 3>& shift,
    const tnsr::I<DataType, 3>& magnetic_field,
    const tnsr::ii<DataType, 3>& spatial_metric,
    const tnsr::II<DataType, 3>& inverse_spatial_metric);

namespace Tags {
/// Compute item for the stress-energy tensor, \f$T^{ab}\f$.
///
/// Can be retrieved using hydro::Tags::StressEnergy
template <typename DataType>
struct StressEnergyCompute : StressEnergy<DataType, 3>, db::ComputeTag {
  using argument_tags = tmpl::list<
      hydro::Tags::RestMassDensity<DataType>,
      hydro::Tags::SpecificInternalEnergy<DataType>,
      hydro::Tags::Pressure<DataType>, hydro::Tags::LorentzFactor<DataType>,
      gr::Tags::Lapse<DataType>,
      hydro::Tags::ComovingMagneticFieldMagnitude<DataType>,
      hydro::Tags::SpatialVelocity<DataType, 3>, gr::Tags::Shift<DataType, 3>,
      hydro::Tags::MagneticField<DataType, 3>,
      gr::Tags::SpatialMetric<DataType, 3>,
      gr::Tags::InverseSpatialMetric<DataType, 3>>;

  using return_type = tnsr::AA<DataType, 3>;

  static constexpr auto function = static_cast<void (*)(
      gsl::not_null<tnsr::AA<DataType, 3>*>, const Scalar<DataType>&,
      const Scalar<DataType>&, const Scalar<DataType>&, const Scalar<DataType>&,
      const Scalar<DataType>&, const Scalar<DataType>&,
      const tnsr::I<DataType, 3>&, const tnsr::I<DataType, 3>&,
      const tnsr::I<DataType, 3>&, const tnsr::ii<DataType, 3>&,
      const tnsr::II<DataType, 3>&)>(&stress_energy_tensor);

  using base = StressEnergy<DataType, 3>;
};
}  // namespace Tags
}  // namespace hydro
