/**
 * OKVIS2-X - Open Keyframe-based Visual-Inertial SLAM Configurable with Dense 
 * Depth or LiDAR, and GNSS
 *
 * Copyright (c) 2015, Autonomous Systems Lab / ETH Zurich
 * Copyright (c) 2020, Smart Robotics Lab / Imperial College London
 * Copyright (c) 2025, Mobile Robotics Lab / Technical University of Munich 
 * and ETH Zurich
 *
 * SPDX-License-Identifier: BSD-3-Clause, see LICENESE file for details
 */

/**
 * @file implementation/ReprojectionError.hpp
 * @brief Header implementation file for the ReprojectionError class.
 * @author Stefan Leutenegger
 */

#pragma once

#include <okvis/kinematics/operators.hpp>
#include <okvis/kinematics/Transformation.hpp>

#include <okvis/ceres/ReprojectionError.hpp>

/// \brief okvis Main namespace of this package.
namespace okvis {
/// \brief ceres Namespace for ceres-related functionality implemented in okvis.
namespace ceres {

// Default constructor.
template<class GEOMETRY_T>
ReprojectionError<GEOMETRY_T>::ReprojectionError()
    : cameraGeometry_(new camera_geometry_t) {
}

// Construct with measurement and information matrix.
template<class GEOMETRY_T>
ReprojectionError<GEOMETRY_T>::ReprojectionError(
    std::shared_ptr<const camera_geometry_t> cameraGeometry, uint64_t cameraId,
    const measurement_t & measurement, const covariance_t & information) {
  setCameraId(cameraId);
  setMeasurement(measurement);
  setInformation(information);
  setCameraGeometry(cameraGeometry);
}

// Set the information.
template<class GEOMETRY_T>
void ReprojectionError<GEOMETRY_T>::setInformation(
    const covariance_t& information) {
  information_ = information;
  covariance_ = information.inverse();
  // perform the Cholesky decomposition on order to obtain the correct error weighting
  Eigen::LLT<Eigen::Matrix2d> lltOfInformation(information_);
  squareRootInformation_ = lltOfInformation.matrixL().transpose();
}

// This evaluates the error term and additionally computes the Jacobians.
template<class GEOMETRY_T>
bool ReprojectionError<GEOMETRY_T>::Evaluate(double const* const * parameters,
                                             double* residuals,
                                             double** jacobians) const {

  return EvaluateWithMinimalJacobians(parameters, residuals, jacobians, nullptr);
}

// This evaluates the error term and additionally computes
// the Jacobians in the minimal internal representation.
template<class GEOMETRY_T>
bool ReprojectionError<GEOMETRY_T>::EvaluateWithMinimalJacobians(
    double const* const * parameters, double* residuals, double** jacobians,
    double** jacobiansMinimal) const {

  // We avoid the use of okvis::kinematics::Transformation here due to quaternion normalization etc.
  // This only matters in order to be able to check Jacobians with numeric differentiation chained,
  // first w.r.t. q and then d_alpha.

  // pose: world to sensor transformation
  Eigen::Map<const Eigen::Vector3d> t_WS_W(&parameters[0][0]);
  Eigen::Quaterniond q_WS(parameters[0][6], parameters[0][3],
                          parameters[0][4], parameters[0][5]);
  q_WS.normalize();

  // the point in world coordinates
  Eigen::Map<const Eigen::Vector4d> hp_W(&parameters[1][0]);

  // the sensor to camera transformation
  Eigen::Map<const Eigen::Vector3d> t_SC_S(&parameters[2][0]);
  Eigen::Quaterniond q_SC(parameters[2][6], parameters[2][3],
                          parameters[2][4], parameters[2][5]);
  q_SC.normalize();

  // transform the point into the camera directly in 3D (avoid 4x4 matrix construction/products)
  const Eigen::Matrix3d C_SC = q_SC.toRotationMatrix();
  const Eigen::Matrix3d C_CS = C_SC.transpose();
  const Eigen::Matrix3d C_WS = q_WS.toRotationMatrix();
  const Eigen::Matrix3d C_SW = C_WS.transpose();

  const double w = hp_W[3];
  const Eigen::Vector3d p_W_minus_t = hp_W.head<3>() - t_WS_W * w;
  const Eigen::Vector3d p_S = C_SW * p_W_minus_t;
  const Eigen::Vector3d p_S_minus_t = p_S - t_SC_S * w;
  const Eigen::Vector4d hp_C(
      C_CS.row(0).dot(p_S_minus_t),
      C_CS.row(1).dot(p_S_minus_t),
      C_CS.row(2).dot(p_S_minus_t),
      w);

  // calculate the reprojection error
  measurement_t kp;
  Eigen::Matrix<double, 2, 4> Jh;
  Eigen::Matrix<double, 2, 4> Jh_weighted;
  if (jacobians != nullptr) {
    cameraGeometry_->projectHomogeneous(hp_C, &kp, &Jh);
    Jh_weighted = squareRootInformation_ * Jh;
  } else {
    cameraGeometry_->projectHomogeneous(hp_C, &kp);
  }

  const measurement_t weighted_error = squareRootInformation_ * (measurement_ - kp);

  // assign:
  residuals[0] = weighted_error[0];
  residuals[1] = weighted_error[1];

  // calculate jacobians, if required
  // This is pretty close to Paul Furgale's thesis. eq. 3.100 on page 40
  if (jacobians != nullptr) {
    const Eigen::Matrix<double, 2, 3> Jh_3 = Jh_weighted.leftCols<3>();
    const Eigen::Matrix<double, 2, 3> Jh_CS = Jh_3 * C_CS;
    const bool needJ0 = (jacobians[0] != nullptr);
    const bool needJ1 = (jacobians[1] != nullptr);
    Eigen::Matrix<double, 2, 3> Jh_CW;
    if (needJ0 || needJ1) {
      Jh_CW = Jh_CS * C_SW;
    }

    if (needJ0) {
      // compute the minimal version: J0_minimal = Jh_3 * C_CS * [C_SW * w, -C_SW * [p]_x]
      Eigen::Matrix<double, 2, 6, Eigen::RowMajor> J0_minimal;
      J0_minimal.leftCols<3>() = Jh_CW * w;
      J0_minimal.block<1, 3>(0, 3) = p_W_minus_t.cross(Jh_CW.row(0).transpose()).transpose();
      J0_minimal.block<1, 3>(1, 3) = p_W_minus_t.cross(Jh_CW.row(1).transpose()).transpose();

      // pseudo inverse of the local parametrization Jacobian:
      // J_lift = [I_3, 0; 0, 2 * oplus(q_inv).topRows<3>()]
      const Eigen::Quaterniond q_WS_inv(parameters[0][6], -parameters[0][3],
                                        -parameters[0][4], -parameters[0][5]);
      const Eigen::Matrix<double, 3, 4> J_lift_q =
          2.0 * okvis::kinematics::oplus(q_WS_inv).topRows<3>();

      // hallucinate Jacobian w.r.t. state
      Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor> > J0(jacobians[0]);
      J0.leftCols<3>() = J0_minimal.leftCols<3>();
      J0.rightCols<4>() = J0_minimal.rightCols<3>() * J_lift_q;

      // if requested, provide minimal Jacobians
      if (jacobiansMinimal != nullptr && jacobiansMinimal[0] != nullptr) {
        Eigen::Map<Eigen::Matrix<double, 2, 6, Eigen::RowMajor> > J0_minimal_mapped(
            jacobiansMinimal[0]);
        J0_minimal_mapped = J0_minimal;
      }
    }
    if (needJ1) {
      Eigen::Map<Eigen::Matrix<double, 2, 4, Eigen::RowMajor> > J1(jacobians[1]);
      J1.leftCols<3>() = -Jh_CW;
      J1.col(3) = Jh_CW * t_WS_W + Jh_CS * t_SC_S - Jh_weighted.col(3);

      // if requested, provide minimal Jacobians
      if (jacobiansMinimal != nullptr && jacobiansMinimal[1] != nullptr) {
        Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor> > J1_minimal_mapped(
            jacobiansMinimal[1]);
        J1_minimal_mapped = J1.leftCols<3>();  // Euclidean-style perturbation.
      }
    }
    if (jacobians[2] != nullptr) {
      // compute the minimal version: J2_minimal = Jh_3 * [C_CS * w, -C_CS * [p_S - t_SC*w]_x]
      Eigen::Matrix<double, 2, 6, Eigen::RowMajor> J2_minimal;
      J2_minimal.leftCols<3>() = Jh_CS * w;
      J2_minimal.block<1, 3>(0, 3) = p_S_minus_t.cross(Jh_CS.row(0).transpose()).transpose();
      J2_minimal.block<1, 3>(1, 3) = p_S_minus_t.cross(Jh_CS.row(1).transpose()).transpose();

      const Eigen::Quaterniond q_SC_inv(parameters[2][6], -parameters[2][3],
                                        -parameters[2][4], -parameters[2][5]);
      const Eigen::Matrix<double, 3, 4> J_lift_q =
          2.0 * okvis::kinematics::oplus(q_SC_inv).topRows<3>();

      // hallucinate Jacobian w.r.t. state
      Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor> > J2(jacobians[2]);
      J2.leftCols<3>() = J2_minimal.leftCols<3>();
      J2.rightCols<4>() = J2_minimal.rightCols<3>() * J_lift_q;

      // if requested, provide minimal Jacobians
      if (jacobiansMinimal != nullptr && jacobiansMinimal[2] != nullptr) {
        Eigen::Map<Eigen::Matrix<double, 2, 6, Eigen::RowMajor> > J2_minimal_mapped(
            jacobiansMinimal[2]);
        J2_minimal_mapped = J2_minimal;
      }
    }
  }

  return true;
}


}
}
