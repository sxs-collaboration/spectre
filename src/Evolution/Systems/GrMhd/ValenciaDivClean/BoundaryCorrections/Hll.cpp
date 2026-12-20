// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GrMhd/ValenciaDivClean/BoundaryCorrections/Hll.hpp"

#include <algorithm>
#include <cmath>
#include <pup.h>

#include <memory>
#include <optional>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tags/TempTensor.hpp"
#include "DataStructures/Tensor/EagerMath/DeterminantAndInverse.hpp"
#include "DataStructures/Tensor/EagerMath/DotProduct.hpp"
#include "DataStructures/Tensor/EagerMath/Magnitude.hpp"
#include "DataStructures/Tensor/EagerMath/RaiseOrLowerIndex.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/NormalDotFlux.hpp"
#include "PointwiseFunctions/Hydro/SoundSpeedSquared.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ErrorHandling/CaptureForError.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"

namespace grmhd::ValenciaDivClean::BoundaryCorrections {
Hll::Hll(const double magnetic_field_magnitude_for_hydro,
         const double light_speed_density_cutoff)
    : magnetic_field_magnitude_for_hydro_(magnetic_field_magnitude_for_hydro),
      light_speed_density_cutoff_(light_speed_density_cutoff) {}

Hll::Hll(CkMigrateMessage* /*unused*/) {}

std::unique_ptr<evolution::BoundaryCorrection> Hll::get_clone() const {
  return std::make_unique<Hll>(*this);
}

void Hll::pup(PUP::er& p) {
  BoundaryCorrection::pup(p);
  p | magnetic_field_magnitude_for_hydro_;
  p | light_speed_density_cutoff_;
}

double Hll::dg_package_data(
    const gsl::not_null<Scalar<DataVector>*> packaged_tilde_d,
    const gsl::not_null<Scalar<DataVector>*> packaged_tilde_ye,
    const gsl::not_null<Scalar<DataVector>*> packaged_tilde_tau,
    const gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*>
        packaged_tilde_s,
    const gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*>
        packaged_tilde_b,
    const gsl::not_null<Scalar<DataVector>*> packaged_tilde_phi,
    const gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_flux_tilde_d,
    const gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_flux_tilde_ye,
    const gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_flux_tilde_tau,
    const gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*>
        packaged_normal_dot_flux_tilde_s,
    const gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*>
        packaged_normal_dot_flux_tilde_b,
    const gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_flux_tilde_phi,
    const gsl::not_null<Scalar<DataVector>*>
        packaged_largest_outgoing_char_speed,
    const gsl::not_null<Scalar<DataVector>*>
        packaged_largest_ingoing_char_speed,
    const gsl::not_null<Scalar<DataVector>*> packaged_fast_outgoing_char_speed,
    const gsl::not_null<Scalar<DataVector>*> packaged_fast_ingoing_char_speed,
    const gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*>
        packaged_interface_unit_normal,
    const gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*>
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
    const tnsr::I<DataVector, 3, Frame::Inertial>& /*normal_vector*/,
    const std::optional<tnsr::I<DataVector, 3, Frame::Inertial>>&
    /*mesh_velocity*/,
    const std::optional<Scalar<DataVector>>& normal_dot_mesh_velocity,
    const EquationsOfState::EquationOfState<true, 3>& equation_of_state) const {
  const bool has_b_field =
      max(get(magnitude(tilde_b))) > magnetic_field_magnitude_for_hydro_;
  {
    Scalar<DataVector> shift_dot_normal = tilde_d;
    dot_product(make_not_null(&shift_dot_normal), shift, normal_covector);

    // Initialize characteristic speeds to light speed
    // (default choice)
    get(*packaged_largest_outgoing_char_speed) =
        get(lapse) - get(shift_dot_normal);
    get(*packaged_largest_ingoing_char_speed) =
        -get(lapse) - get(shift_dot_normal);

    if (not has_b_field and
        (max(get(rest_mass_density)) > light_speed_density_cutoff_)) {
      // Since we have no magnetic field (and we have grid points not in the
      // atmosphere), we can reduce the char speeds to the hydro speeds only.
      // This makes the scheme less dissipative.
      //
      // Calculate sound speed squared
      const size_t num_points = get(rest_mass_density).size();
      Variables<tmpl::list<::Tags::TempScalar<0>, ::Tags::TempScalar<1>,
                           ::Tags::TempScalar<2>, ::Tags::TempScalar<3>,
                           ::Tags::TempScalar<4>, ::Tags::TempScalar<5>,
                           ::Tags::TempScalar<6>>>
          temp_buffer{num_points};
      auto& v_dot_normal = get<::Tags::TempScalar<0>>(temp_buffer);
      auto& v_squared = get<::Tags::TempScalar<1>>(temp_buffer);
      auto& discriminant = get(get<::Tags::TempScalar<2>>(temp_buffer));
      auto& one_minus_v2_cs2 = get<::Tags::TempScalar<3>>(temp_buffer);
      auto& one_minus_cs2 = get<::Tags::TempScalar<4>>(temp_buffer);
      auto& lapse_over_one_minus_v2_cs2 =
          get<::Tags::TempScalar<5>>(temp_buffer);
      auto& v_dot_normal_times_one_minus_cs2 =
          get<::Tags::TempScalar<6>>(temp_buffer);

      const Scalar<DataVector> sound_speed_squared{
          clamp(get(equation_of_state
                        .sound_speed_squared_from_density_and_temperature(
                            rest_mass_density, temperature, electron_fraction)),
                0.0, 1.0)};

      // Compute v_dot_normal, v^i n_i
      dot_product(make_not_null(&v_dot_normal), spatial_velocity,
                  normal_covector);

      // Compute v^2=v^i v_i
      dot_product(make_not_null(&v_squared), spatial_velocity,
                  spatial_velocity_one_form);
      get(v_squared) = clamp(get(v_squared), 0.0, 1.0 - 1.0e-8);

      // Calculate characteristic speeds in inertial frame
      //
      // Ideally we'd use the Lorentz factor instead of 1-v^2, but I (Nils
      // Deppe) don't have the bandwidth to change this right now.
      get(one_minus_v2_cs2) = 1.0 - get(v_squared) * get(sound_speed_squared);
      get(one_minus_cs2) = 1.0 - get(sound_speed_squared);
      discriminant =
          get(sound_speed_squared) * (1.0 - get(v_squared)) *
          (get(one_minus_v2_cs2) -
           get(v_dot_normal) * get(v_dot_normal) * get(one_minus_cs2));
      discriminant = max(discriminant, 0.0);
      discriminant = sqrt(discriminant);

      get(lapse_over_one_minus_v2_cs2) = get(lapse) / get(one_minus_v2_cs2);
      get(v_dot_normal_times_one_minus_cs2) =
          get(v_dot_normal) * get(one_minus_cs2);

      for (size_t i = 0; i < num_points; ++i) {
        if (get(rest_mass_density)[i] > light_speed_density_cutoff_) {
          get(*packaged_largest_outgoing_char_speed)[i] =
              get(lapse_over_one_minus_v2_cs2)[i] *
                  (get(v_dot_normal_times_one_minus_cs2)[i] + discriminant[i]) -
              get(shift_dot_normal)[i];
          get(*packaged_largest_ingoing_char_speed)[i] =
              get(lapse_over_one_minus_v2_cs2)[i] *
                  (get(v_dot_normal_times_one_minus_cs2)[i] - discriminant[i]) -
              get(shift_dot_normal)[i];
        }
      }
    }

    // Correct for mesh velocity
    if (normal_dot_mesh_velocity.has_value()) {
      get(*packaged_largest_outgoing_char_speed) -=
          get(*normal_dot_mesh_velocity);
      get(*packaged_largest_ingoing_char_speed) -=
          get(*normal_dot_mesh_velocity);
    }
  }

  // The normal vector is raised with this side's spatial metric, because the
  // FD faces provide only the covector.
  const size_t num_points = get(rest_mass_density).size();
  Variables<
      tmpl::list<::Tags::TempScalar<0>, ::Tags::TempII<0, 3, Frame::Inertial>>>
      metric_buffer{num_points};
  auto& det_spatial_metric = get<::Tags::TempScalar<0>>(metric_buffer);
  auto& inv_spatial_metric =
      get<::Tags::TempII<0, 3, Frame::Inertial>>(metric_buffer);
  determinant_and_inverse(make_not_null(&det_spatial_metric),
                          make_not_null(&inv_spatial_metric), spatial_metric);
  *packaged_interface_unit_normal = normal_covector;
  raise_or_lower_index(packaged_interface_unit_normal_vector, normal_covector,
                       inv_spatial_metric);

  // Compute bounds on the fast-magnetosonic speeds of this side, with its
  // own lapse, shift and spatial metric (see the class documentation). All
  // variables but the divergence cleaning pair use them, combined with the
  // neighbor's by the same two-sided min/max in dg_boundary_terms. Without a
  // magnetic field they are copies of the largest speeds packaged above. With
  // a magnetic field they are the hydro speeds with c_s replaced by a:
  //   lambda^pm = alpha / (1 - v^2 a^2) [v_n (1 - a^2)
  //               pm sqrt(a^2 (1 - v^2) (1 - v^2 a^2 - v_n^2 (1 - a^2)))]
  //               - beta_n,
  //   a^2 = c_s^2 + v_A^2 (1 - c_s^2),   v_A^2 = b^2 / (b^2 + rho h).
  *packaged_fast_outgoing_char_speed = *packaged_largest_outgoing_char_speed;
  *packaged_fast_ingoing_char_speed = *packaged_largest_ingoing_char_speed;
  // A face with no point above the cutoff keeps the light speeds.
  if (has_b_field and
      max(get(rest_mass_density)) > light_speed_density_cutoff_) {
    Variables<tmpl::list<
        ::Tags::TempScalar<0>, ::Tags::TempScalar<1>, ::Tags::TempScalar<2>,
        ::Tags::TempScalar<3>, ::Tags::TempScalar<4>, ::Tags::TempScalar<5>,
        ::Tags::TempScalar<6>, ::Tags::TempScalar<7>, ::Tags::TempScalar<8>,
        ::Tags::TempScalar<9>, ::Tags::TempScalar<10>, ::Tags::TempScalar<11>,
        ::Tags::TempScalar<12>, ::Tags::TempScalar<13>, ::Tags::TempScalar<14>>>
        temp_buffer{num_points};
    auto& v_dot_normal = get<::Tags::TempScalar<0>>(temp_buffer);
    auto& v_squared = get<::Tags::TempScalar<1>>(temp_buffer);
    auto& det_times_b_squared = get<::Tags::TempScalar<2>>(temp_buffer);
    auto& b_dot_v = get<::Tags::TempScalar<3>>(temp_buffer);
    auto& shift_dot_normal = get<::Tags::TempScalar<4>>(temp_buffer);
    auto& det_times_rho_h = get(get<::Tags::TempScalar<5>>(temp_buffer));
    auto& alfven_speed_squared = get(get<::Tags::TempScalar<6>>(temp_buffer));
    auto& one_minus_alfven_speed_squared =
        get(get<::Tags::TempScalar<7>>(temp_buffer));
    auto& a_squared = get(get<::Tags::TempScalar<8>>(temp_buffer));
    auto& one_minus_a_squared = get(get<::Tags::TempScalar<9>>(temp_buffer));
    auto& one_minus_v2_a2 = get(get<::Tags::TempScalar<10>>(temp_buffer));
    auto& lapse_over_one_minus_v2_a2 =
        get(get<::Tags::TempScalar<11>>(temp_buffer));
    auto& v_dot_normal_times_one_minus_a2 =
        get(get<::Tags::TempScalar<12>>(temp_buffer));
    auto& discriminant = get(get<::Tags::TempScalar<13>>(temp_buffer));
    auto& sound_speed_squared = get(get<::Tags::TempScalar<14>>(temp_buffer));

    // v^2 and c_s^2 are clamped as in the hydro branch above, so a face state
    // with v^2 >= 1 or an unphysical sound speed cannot trap.
    dot_product(make_not_null(&v_dot_normal), spatial_velocity,
                normal_covector);
    dot_product(make_not_null(&v_squared), spatial_velocity,
                spatial_velocity_one_form);
    get(v_squared) = clamp(get(v_squared), 0.0, 1.0 - 1.0e-8);

    // Compute gamma b^2 and gamma rho h, with gamma = det(gamma_ij). Since
    // b^2 = B^2 / W^2 + (B^i v_i)^2 with B^i = tilde_B^i / sqrt(gamma) and
    // 1 / W^2 = 1 - v^2, gamma b^2 needs neither a square root nor a
    // division, and gamma cancels in v_A^2.
    dot_product(make_not_null(&det_times_b_squared), tilde_b, tilde_b,
                spatial_metric);
    dot_product(make_not_null(&b_dot_v), tilde_b, spatial_velocity_one_form);
    get(det_times_b_squared) =
        get(det_times_b_squared) * (1.0 - get(v_squared)) +
        square(get(b_dot_v));
    const Scalar<DataVector> specific_internal_energy =
        equation_of_state.specific_internal_energy_from_density_and_temperature(
            rest_mass_density, temperature, electron_fraction);
    const Scalar<DataVector> pressure =
        equation_of_state.pressure_from_density_and_temperature(
            rest_mass_density, temperature, electron_fraction);
    det_times_rho_h =
        (get(rest_mass_density) * (1.0 + get(specific_internal_energy)) +
         get(pressure)) *
        get(det_spatial_metric);

    // Compute v_A^2, and 1 - v_A^2 as rho h / (b^2 + rho h). Where the field
    // dominates, v_A^2 and a^2 are close to one, and 1 - a^2, 1 - v^2 a^2 and
    // the bracket under the square root would lose digits if taken by
    // subtraction. So they are built from 1 - v_A^2.
    alfven_speed_squared =
        get(det_times_b_squared) / (get(det_times_b_squared) + det_times_rho_h);
    one_minus_alfven_speed_squared =
        det_times_rho_h / (get(det_times_b_squared) + det_times_rho_h);

    // Compute a^2, and 1 - a^2 as (1 - c_s^2) (1 - v_A^2).
    sound_speed_squared = clamp(
        get(equation_of_state.sound_speed_squared_from_density_and_temperature(
            rest_mass_density, temperature, electron_fraction)),
        0.0, 1.0);
    a_squared = sound_speed_squared +
                alfven_speed_squared * (1.0 - sound_speed_squared);
    one_minus_a_squared =
        one_minus_alfven_speed_squared * (1.0 - sound_speed_squared);

    // Compute lambda^pm from the formula above. The variable discriminant
    // holds the term under the square root. Both 1 - v^2 a^2 and the bracket
    // in that term are built from 1 - a^2:
    //   1 - v^2 a^2 = (1 - v^2) + v^2 (1 - a^2),
    //   1 - v^2 a^2 - v_n^2 (1 - a^2) = (1 - v^2) + (v^2 - v_n^2) (1 - a^2).
    one_minus_v2_a2 =
        (1.0 - get(v_squared)) + get(v_squared) * one_minus_a_squared;
    discriminant =
        a_squared * (1.0 - get(v_squared)) *
        ((1.0 - get(v_squared)) +
         (get(v_squared) - square(get(v_dot_normal))) * one_minus_a_squared);
    discriminant = max(discriminant, 0.0);
    discriminant = sqrt(discriminant);
    dot_product(make_not_null(&shift_dot_normal), shift, normal_covector);
    lapse_over_one_minus_v2_a2 = get(lapse) / one_minus_v2_a2;
    v_dot_normal_times_one_minus_a2 = get(v_dot_normal) * one_minus_a_squared;
    get(*packaged_fast_outgoing_char_speed) =
        lapse_over_one_minus_v2_a2 *
            (v_dot_normal_times_one_minus_a2 + discriminant) -
        get(shift_dot_normal);
    get(*packaged_fast_ingoing_char_speed) =
        lapse_over_one_minus_v2_a2 *
            (v_dot_normal_times_one_minus_a2 - discriminant) -
        get(shift_dot_normal);
    if (normal_dot_mesh_velocity.has_value()) {
      get(*packaged_fast_outgoing_char_speed) -= get(*normal_dot_mesh_velocity);
      get(*packaged_fast_ingoing_char_speed) -= get(*normal_dot_mesh_velocity);
    }
    // Keep the light speed in the atmosphere, as the largest speeds do.
    for (size_t pt = 0; pt < num_points; ++pt) {
      if (get(rest_mass_density)[pt] <= light_speed_density_cutoff_) {
        get(*packaged_fast_outgoing_char_speed)[pt] =
            get(*packaged_largest_outgoing_char_speed)[pt];
        get(*packaged_fast_ingoing_char_speed)[pt] =
            get(*packaged_largest_ingoing_char_speed)[pt];
      }
    }
  }

  *packaged_tilde_d = tilde_d;
  *packaged_tilde_ye = tilde_ye;
  *packaged_tilde_tau = tilde_tau;
  *packaged_tilde_s = tilde_s;
  *packaged_tilde_b = tilde_b;
  *packaged_tilde_phi = tilde_phi;

  normal_dot_flux(packaged_normal_dot_flux_tilde_d, normal_covector,
                  flux_tilde_d);
  normal_dot_flux(packaged_normal_dot_flux_tilde_ye, normal_covector,
                  flux_tilde_ye);
  normal_dot_flux(packaged_normal_dot_flux_tilde_tau, normal_covector,
                  flux_tilde_tau);
  normal_dot_flux(packaged_normal_dot_flux_tilde_s, normal_covector,
                  flux_tilde_s);
  normal_dot_flux(packaged_normal_dot_flux_tilde_b, normal_covector,
                  flux_tilde_b);
  normal_dot_flux(packaged_normal_dot_flux_tilde_phi, normal_covector,
                  flux_tilde_phi);

  using std::max;
  return max(max(abs(get(*packaged_largest_outgoing_char_speed))),
             max(abs(get(*packaged_largest_ingoing_char_speed))));
}

void Hll::dg_boundary_terms(
    const gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_d,
    const gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_ye,
    const gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_tau,
    const gsl::not_null<tnsr::i<DataVector, 3, Frame::Inertial>*>
        boundary_correction_tilde_s,
    const gsl::not_null<tnsr::I<DataVector, 3, Frame::Inertial>*>
        boundary_correction_tilde_b,
    const gsl::not_null<Scalar<DataVector>*> boundary_correction_tilde_phi,
    const Scalar<DataVector>& tilde_d_int,
    const Scalar<DataVector>& tilde_ye_int,
    const Scalar<DataVector>& tilde_tau_int,
    const tnsr::i<DataVector, 3, Frame::Inertial>& tilde_s_int,
    const tnsr::I<DataVector, 3, Frame::Inertial>& tilde_b_int,
    const Scalar<DataVector>& tilde_phi_int,
    const Scalar<DataVector>& normal_dot_flux_tilde_d_int,
    const Scalar<DataVector>& normal_dot_flux_tilde_ye_int,
    const Scalar<DataVector>& normal_dot_flux_tilde_tau_int,
    const tnsr::i<DataVector, 3, Frame::Inertial>& normal_dot_flux_tilde_s_int,
    const tnsr::I<DataVector, 3, Frame::Inertial>& normal_dot_flux_tilde_b_int,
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
    const tnsr::i<DataVector, 3, Frame::Inertial>& normal_dot_flux_tilde_s_ext,
    const tnsr::I<DataVector, 3, Frame::Inertial>& normal_dot_flux_tilde_b_ext,
    const Scalar<DataVector>& normal_dot_flux_tilde_phi_ext,
    const Scalar<DataVector>& largest_outgoing_char_speed_ext,
    const Scalar<DataVector>& largest_ingoing_char_speed_ext,
    const Scalar<DataVector>& fast_outgoing_char_speed_ext,
    const Scalar<DataVector>& fast_ingoing_char_speed_ext,
    const tnsr::i<DataVector, 3, Frame::Inertial>& interface_unit_normal_ext,
    const tnsr::I<DataVector, 3, Frame::Inertial>&
        interface_unit_normal_vector_ext,
    const dg::Formulation dg_formulation) {
  const size_t num_points = get(tilde_d_int).size();
  const bool weak = dg_formulation == dg::Formulation::WeakInertial;

  Variables<tmpl::list<
      ::Tags::TempScalar<0>, ::Tags::TempScalar<1>, ::Tags::TempScalar<2>,
      ::Tags::TempScalar<3>, ::Tags::TempScalar<4>, ::Tags::TempScalar<5>,
      ::Tags::TempScalar<6>, ::Tags::TempScalar<7>, ::Tags::TempScalar<8>,
      ::Tags::TempScalar<9>, ::Tags::TempScalar<10>, ::Tags::TempScalar<11>,
      ::Tags::TempScalar<12>, ::Tags::TempScalar<13>,
      ::Tags::Tempi<0, 3, Frame::Inertial>,
      ::Tags::TempI<0, 3, Frame::Inertial>>>
      temp_buffer{num_points};
  auto& largest_max = get(get<::Tags::TempScalar<0>>(temp_buffer));
  auto& largest_min = get(get<::Tags::TempScalar<1>>(temp_buffer));
  auto& largest_lambdas_product = get(get<::Tags::TempScalar<2>>(temp_buffer));
  auto& one_over_largest_lambda_max_minus_min =
      get(get<::Tags::TempScalar<3>>(temp_buffer));
  auto& fast_max = get(get<::Tags::TempScalar<4>>(temp_buffer));
  auto& fast_min = get(get<::Tags::TempScalar<5>>(temp_buffer));
  auto& fast_lambdas_product = get(get<::Tags::TempScalar<6>>(temp_buffer));
  auto& one_over_fast_lambda_max_minus_min =
      get(get<::Tags::TempScalar<7>>(temp_buffer));

  // The divergence cleaning pair (Phi and the normal magnetic field) uses
  // bounds from the largest speeds, which are the light speeds on a side with
  // a magnetic field. The other variables use bounds from the fast speeds,
  // which are also the light speeds in the atmosphere. The exterior packaged
  // its speeds with its own outward normal, which points the other way, so its
  // speeds enter with a minus sign and with ingoing and outgoing swapped.
  largest_max = max(0., get(largest_outgoing_char_speed_int),
                    -get(largest_ingoing_char_speed_ext));
  largest_min = min(0., get(largest_ingoing_char_speed_int),
                    -get(largest_outgoing_char_speed_ext));
  fast_max = max(0., get(fast_outgoing_char_speed_int),
                 -get(fast_ingoing_char_speed_ext));
  fast_min = min(0., get(fast_ingoing_char_speed_int),
                 -get(fast_outgoing_char_speed_ext));
  // Precompute the two expressions of each pair of bounds that every
  // component uses.
  largest_lambdas_product = largest_max * largest_min;
  one_over_largest_lambda_max_minus_min = 1.0 / (largest_max - largest_min);
  fast_lambdas_product = fast_max * fast_min;
  one_over_fast_lambda_max_minus_min = 1.0 / (fast_max - fast_min);

  // hll() computes the HLL boundary correction of one component, which is G in
  // the weak form and G - F_int in the strong form.
  const auto hll = [&weak](const gsl::not_null<DataVector*> result,
                           const DataVector& lambda_max,
                           const DataVector& lambda_min,
                           const DataVector& lambdas_product,
                           const DataVector& one_over_lambda_max_minus_min,
                           const DataVector& u_int, const DataVector& nf_int,
                           const DataVector& u_ext, const DataVector& nf_ext) {
    if (weak) {
      *result = (lambda_max * nf_int + lambda_min * nf_ext +
                 lambdas_product * (u_ext - u_int)) *
                one_over_lambda_max_minus_min;
    } else {
      *result =
          (lambda_min * (nf_int + nf_ext) + lambdas_product * (u_ext - u_int)) *
          one_over_lambda_max_minus_min;
    }
  };

  hll(make_not_null(&get(*boundary_correction_tilde_d)), fast_max, fast_min,
      fast_lambdas_product, one_over_fast_lambda_max_minus_min,
      get(tilde_d_int), get(normal_dot_flux_tilde_d_int), get(tilde_d_ext),
      get(normal_dot_flux_tilde_d_ext));
  hll(make_not_null(&get(*boundary_correction_tilde_ye)), fast_max, fast_min,
      fast_lambdas_product, one_over_fast_lambda_max_minus_min,
      get(tilde_ye_int), get(normal_dot_flux_tilde_ye_int), get(tilde_ye_ext),
      get(normal_dot_flux_tilde_ye_ext));
  hll(make_not_null(&get(*boundary_correction_tilde_tau)), fast_max, fast_min,
      fast_lambdas_product, one_over_fast_lambda_max_minus_min,
      get(tilde_tau_int), get(normal_dot_flux_tilde_tau_int),
      get(tilde_tau_ext), get(normal_dot_flux_tilde_tau_ext));
  hll(make_not_null(&get(*boundary_correction_tilde_phi)), largest_max,
      largest_min, largest_lambdas_product,
      one_over_largest_lambda_max_minus_min, get(tilde_phi_int),
      get(normal_dot_flux_tilde_phi_int), get(tilde_phi_ext),
      get(normal_dot_flux_tilde_phi_ext));
  for (size_t i = 0; i < 3; ++i) {
    hll(make_not_null(&boundary_correction_tilde_s->get(i)), fast_max, fast_min,
        fast_lambdas_product, one_over_fast_lambda_max_minus_min,
        tilde_s_int.get(i), normal_dot_flux_tilde_s_int.get(i),
        tilde_s_ext.get(i), normal_dot_flux_tilde_s_ext.get(i));
  }
  // Without a magnetic field on either side, or in the atmosphere, the two
  // pairs of bounds are equal and the split below would recombine into the
  // plain HLL flux of the other variables.
  if (std::equal(fast_max.begin(), fast_max.end(), largest_max.begin()) and
      std::equal(fast_min.begin(), fast_min.end(), largest_min.begin())) {
    for (size_t i = 0; i < 3; ++i) {
      hll(make_not_null(&boundary_correction_tilde_b->get(i)), fast_max,
          fast_min, fast_lambdas_product, one_over_fast_lambda_max_minus_min,
          tilde_b_int.get(i), normal_dot_flux_tilde_b_int.get(i),
          tilde_b_ext.get(i), normal_dot_flux_tilde_b_ext.get(i));
    }
    return;
  }
  // From here on, the function computes the split of the magnetic field in the
  // class documentation. The normal part of tilde_B^i is
  // m^i m_j tilde_B^j / (m_k m^k), so n_lower holds m_i and n_upper holds
  // m^i / (m_k m^k).
  auto& n_lower = get<::Tags::Tempi<0, 3, Frame::Inertial>>(temp_buffer);
  auto& n_upper = get<::Tags::TempI<0, 3, Frame::Inertial>>(temp_buffer);
  for (size_t i = 0; i < 3; ++i) {
    n_lower.get(i) = 0.5 * (interface_unit_normal_int.get(i) -
                            interface_unit_normal_ext.get(i));
    n_upper.get(i) = 0.5 * (interface_unit_normal_vector_int.get(i) -
                            interface_unit_normal_vector_ext.get(i));
  }
  auto& one_over_n_squared = get(get<::Tags::TempScalar<8>>(temp_buffer));
  one_over_n_squared =
      1.0 / (n_lower.get(0) * n_upper.get(0) + n_lower.get(1) * n_upper.get(1) +
             n_lower.get(2) * n_upper.get(2));
  for (size_t i = 0; i < 3; ++i) {
    n_upper.get(i) *= one_over_n_squared;
  }
  // On each side, bn = m_j tilde_B^j is the magnetic field along m, and nfbn
  // is m_j times the normal flux of tilde_B^j. g_bn holds G_light(bn), the HLL
  // correction of bn with the light-speed bounds.
  auto& bn_int = get(get<::Tags::TempScalar<9>>(temp_buffer));
  auto& bn_ext = get(get<::Tags::TempScalar<10>>(temp_buffer));
  auto& nfbn_int = get(get<::Tags::TempScalar<11>>(temp_buffer));
  auto& nfbn_ext = get(get<::Tags::TempScalar<12>>(temp_buffer));
  auto& g_bn = get(get<::Tags::TempScalar<13>>(temp_buffer));
  bn_int = get<0>(tilde_b_int) * get<0>(n_lower) +
           get<1>(tilde_b_int) * get<1>(n_lower) +
           get<2>(tilde_b_int) * get<2>(n_lower);
  bn_ext = get<0>(tilde_b_ext) * get<0>(n_lower) +
           get<1>(tilde_b_ext) * get<1>(n_lower) +
           get<2>(tilde_b_ext) * get<2>(n_lower);
  nfbn_int = get<0>(normal_dot_flux_tilde_b_int) * get<0>(n_lower) +
             get<1>(normal_dot_flux_tilde_b_int) * get<1>(n_lower) +
             get<2>(normal_dot_flux_tilde_b_int) * get<2>(n_lower);
  nfbn_ext = get<0>(normal_dot_flux_tilde_b_ext) * get<0>(n_lower) +
             get<1>(normal_dot_flux_tilde_b_ext) * get<1>(n_lower) +
             get<2>(normal_dot_flux_tilde_b_ext) * get<2>(n_lower);
  hll(make_not_null(&g_bn), largest_max, largest_min, largest_lambdas_product,
      one_over_largest_lambda_max_minus_min, bn_int, nfbn_int, bn_ext,
      nfbn_ext);
  // Add the correction of the tangential part,
  // G_fast(tilde_B^i - bn n_upper^i), and that of the normal part,
  // g_bn n_upper^i, one component at a time.
  for (size_t i = 0; i < 3; ++i) {
    const DataVector& n_upper_i = n_upper.get(i);
    if (weak) {
      boundary_correction_tilde_b->get(i) =
          (fast_max *
               (normal_dot_flux_tilde_b_int.get(i) - nfbn_int * n_upper_i) +
           fast_min *
               (normal_dot_flux_tilde_b_ext.get(i) - nfbn_ext * n_upper_i) +
           fast_lambdas_product * ((tilde_b_ext.get(i) - bn_ext * n_upper_i) -
                                   (tilde_b_int.get(i) - bn_int * n_upper_i))) *
              one_over_fast_lambda_max_minus_min +
          g_bn * n_upper_i;
    } else {
      boundary_correction_tilde_b->get(i) =
          (fast_min *
               ((normal_dot_flux_tilde_b_int.get(i) - nfbn_int * n_upper_i) +
                (normal_dot_flux_tilde_b_ext.get(i) - nfbn_ext * n_upper_i)) +
           fast_lambdas_product * ((tilde_b_ext.get(i) - bn_ext * n_upper_i) -
                                   (tilde_b_int.get(i) - bn_int * n_upper_i))) *
              one_over_fast_lambda_max_minus_min +
          g_bn * n_upper_i;
    }
  }
}

bool operator==(const Hll& lhs, const Hll& rhs) {
  return lhs.magnetic_field_magnitude_for_hydro_ ==
             rhs.magnetic_field_magnitude_for_hydro_ and
         lhs.light_speed_density_cutoff_ == rhs.light_speed_density_cutoff_;
}
bool operator!=(const Hll& lhs, const Hll& rhs) { return not(lhs == rhs); }

// NOLINTNEXTLINE
PUP::able::PUP_ID Hll::my_PUP_ID = 0;
}  // namespace grmhd::ValenciaDivClean::BoundaryCorrections
