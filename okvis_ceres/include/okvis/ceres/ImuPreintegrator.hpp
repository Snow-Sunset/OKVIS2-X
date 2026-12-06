// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <okvis/Measurements.hpp>
#include <okvis/Parameters.hpp>
#include <okvis/Time.hpp>

namespace okvis {
namespace ceres {

/// \brief Narrow, self-contained IMU preintegrator sharing OKVIS's midpoint
///        trapezoidal integration and endpoint interpolation, while exposing
///        explicit right-perturbation bias Jacobians, 9x9 noise covariance,
///        and unrestricted explicit re-preintegration for initialization.
///
/// Kinematics convention (matching okvis::ceres::ImuError):
///   g_W = [0, 0, +g]^T
///   R_1 = R_0 * deltaR
///   v_1 = v_0 + R_0 * deltaV - g_W * dt
///   p_1 = p_0 + v_0 * dt + R_0 * deltaP - 0.5 * g_W * dt^2
///
/// Right-perturbation bias Jacobian convention:
///   deltaR(b_g + db_g)         ~= deltaR(b_g) * Exp(dR_dbg * db_g)
///   deltaV(b_g + db_g, b_a+da) ~= deltaV + dv_dbg * db_g + dv_dba * db_a
///   deltaP(b_g + db_g, b_a+da) ~= deltaP + dp_dbg * db_g + dp_dba * db_a
///
/// 9x9 covariance ordering: [delta_p (0..2), delta_phi_R (3..5), delta_v (6..8)]
/// where delta_phi_R is a right perturbation on deltaR: deltaR_tilde = deltaR * Exp(delta_phi_R).
class ImuPreintegrator {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  using Matrix9d = Eigen::Matrix<double, 9, 9>;
  using Vector9d = Eigen::Matrix<double, 9, 1>;

  ImuPreintegrator() = default;

  /// \brief Integrate IMU measurements spanning [t0, t1] around reference biases (b_g, b_a).
  /// \return Number of integrated sub-intervals, or -1 if IMU coverage is insufficient.
  int integrate(const ImuMeasurementDeque& imuMeasurements,
                const ImuParameters& imuParameters,
                const Time& t0,
                const Time& t1,
                const Eigen::Vector3d& b_g,
                const Eigen::Vector3d& b_a);

  /// \brief Explicitly re-integrate the stored [t0, t1] IMU slice around new biases.
  /// \return Number of integrated sub-intervals, or -1 if uninitialized.
  int reintegrate(const Eigen::Vector3d& b_g, const Eigen::Vector3d& b_a);

  bool valid() const { return numSteps_ > 0 && dt_ > 0.0; }
  int numSteps() const { return numSteps_; }
  double dt() const { return dt_; }
  const Time& t0() const { return t0_; }
  const Time& t1() const { return t1_; }

  const Eigen::Vector3d& bgRef() const { return bgRef_; }
  const Eigen::Vector3d& baRef() const { return baRef_; }

  const Eigen::Quaterniond& deltaQ() const { return deltaQ_; }
  const Eigen::Matrix3d& deltaR() const { return deltaR_; }
  const Eigen::Vector3d& deltaV() const { return deltaV_; }
  const Eigen::Vector3d& deltaP() const { return deltaP_; }

  const Eigen::Matrix3d& dR_dbg() const { return dR_dbg_; }
  const Eigen::Matrix3d& dv_dbg() const { return dv_dbg_; }
  const Eigen::Matrix3d& dv_dba() const { return dv_dba_; }
  const Eigen::Matrix3d& dp_dbg() const { return dp_dbg_; }
  const Eigen::Matrix3d& dp_dba() const { return dp_dba_; }

  const Matrix9d& covariance() const { return covariance_; }
  const Matrix9d& sqrtInformation() const { return sqrtInformation_; }
  const ImuParameters& imuParameters() const { return imuParameters_; }
  const ImuMeasurementDeque& imuSlice() const { return imuSlice_; }

  /// \brief First-order bias-corrected preintegration increments.
  Eigen::Matrix3d correctedDeltaR(const Eigen::Vector3d& b_g) const;
  Eigen::Quaterniond correctedDeltaQ(const Eigen::Vector3d& b_g) const;
  Eigen::Vector3d correctedDeltaV(const Eigen::Vector3d& b_g, const Eigen::Vector3d& b_a) const;
  Eigen::Vector3d correctedDeltaP(const Eigen::Vector3d& b_g, const Eigen::Vector3d& b_a) const;

  /// \brief SO(3) exponential map Exp(phi).
  static Eigen::Matrix3d expSO3(const Eigen::Vector3d& phi);

  /// \brief SO(3) quaternion exponential map.
  static Eigen::Quaterniond expQuat(const Eigen::Vector3d& phi);

  /// \brief SO(3) logarithmic map Log(R).
  static Eigen::Vector3d logSO3(const Eigen::Matrix3d& R);

  /// \brief Inverse of the SO(3) right Jacobian J_r^{-1}(phi).
  static Eigen::Matrix3d rightJacobianInverse(const Eigen::Vector3d& phi);

 private:
  int integrateSlice(const Eigen::Vector3d& b_g, const Eigen::Vector3d& b_a);

  ImuParameters imuParameters_{};
  ImuMeasurementDeque imuSlice_;
  Time t0_;
  Time t1_;
  double dt_ = 0.0;
  int numSteps_ = 0;

  Eigen::Vector3d bgRef_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d baRef_ = Eigen::Vector3d::Zero();

  Eigen::Quaterniond deltaQ_ = Eigen::Quaterniond::Identity();
  Eigen::Matrix3d deltaR_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d deltaV_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d deltaP_ = Eigen::Vector3d::Zero();

  Eigen::Matrix3d dR_dbg_ = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d dv_dbg_ = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d dv_dba_ = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d dp_dbg_ = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d dp_dba_ = Eigen::Matrix3d::Zero();

  Matrix9d covariance_ = Matrix9d::Zero();
  Matrix9d sqrtInformation_ = Matrix9d::Zero();
};

}  // namespace ceres
}  // namespace okvis
