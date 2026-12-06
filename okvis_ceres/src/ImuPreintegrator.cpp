// SPDX-License-Identifier: BSD-3-Clause
#include <okvis/ceres/ImuPreintegrator.hpp>

#include <algorithm>
#include <cmath>
#include <iterator>

#include <Eigen/Cholesky>
#include <glog/logging.h>

#include <okvis/PseudoInverse.hpp>
#include <okvis/ceres/ode/ode.hpp>
#include <okvis/kinematics/Transformation.hpp>
#include <okvis/kinematics/operators.hpp>

namespace okvis {
namespace ceres {

namespace {

ImuSensorReadings interpolateImuSample(const ImuMeasurement& left,
                                       const ImuMeasurement& right,
                                       const Time& timestamp) {
  if (timestamp == left.timeStamp) return left.measurement;
  if (timestamp == right.timeStamp) return right.measurement;
  const double span = (right.timeStamp - left.timeStamp).toSec();
  if (span <= 0.0) return left.measurement;
  const double fraction = (timestamp - left.timeStamp).toSec() / span;
  ImuSensorReadings reading;
  reading.gyroscopes = (1.0 - fraction) * left.measurement.gyroscopes
                       + fraction * right.measurement.gyroscopes;
  reading.accelerometers = (1.0 - fraction) * left.measurement.accelerometers
                           + fraction * right.measurement.accelerometers;
  return reading;
}

}  // namespace

Eigen::Quaterniond ImuPreintegrator::expQuat(const Eigen::Vector3d& phi) {
  const double thetaHalf = 0.5 * phi.norm();
  const double sincHalf = ode::sinc(thetaHalf);
  Eigen::Quaterniond q;
  q.w() = std::cos(thetaHalf);
  q.vec() = sincHalf * 0.5 * phi;
  q.normalize();
  return q;
}

Eigen::Matrix3d ImuPreintegrator::expSO3(const Eigen::Vector3d& phi) {
  return expQuat(phi).toRotationMatrix();
}

Eigen::Vector3d ImuPreintegrator::logSO3(const Eigen::Matrix3d& R) {
  const double trace = R.trace();
  const double cosTheta = std::clamp(0.5 * (trace - 1.0), -1.0, 1.0);
  const double theta = std::acos(cosTheta);
  const Eigen::Vector3d vee(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
  if (theta < 1.0e-5) {
    return 0.5 * (1.0 + theta * theta / 6.0) * vee;
  }
  if (M_PI - theta < 1.0e-4) {
    // Near pi, extract axis from quaternion for numerical stability.
    const Eigen::AngleAxisd aa(R);
    return aa.angle() * aa.axis();
  }
  return (theta / (2.0 * std::sin(theta))) * vee;
}

Eigen::Matrix3d ImuPreintegrator::rightJacobianInverse(const Eigen::Vector3d& phi) {
  const double theta = phi.norm();
  const Eigen::Matrix3d phiX = okvis::kinematics::crossMx(phi);
  if (theta < 1.0e-4) {
    return Eigen::Matrix3d::Identity() + 0.5 * phiX + (1.0 / 12.0) * (phiX * phiX);
  }
  const double halfTheta = 0.5 * theta;
  const double cotHalf = std::cos(halfTheta) / std::sin(halfTheta);
  const double coeff = (1.0 / (theta * theta)) - (1.0 + std::cos(theta)) / (2.0 * theta * std::sin(theta));
  (void)cotHalf;
  return Eigen::Matrix3d::Identity() + 0.5 * phiX + coeff * (phiX * phiX);
}

int ImuPreintegrator::integrate(const ImuMeasurementDeque& imuMeasurements,
                                const ImuParameters& imuParameters,
                                const Time& t0,
                                const Time& t1,
                                const Eigen::Vector3d& b_g,
                                const Eigen::Vector3d& b_a) {
  imuSlice_.clear();
  numSteps_ = 0;
  dt_ = 0.0;
  if (imuMeasurements.size() < 2 || t1 <= t0) return -1;
  if (imuMeasurements.front().timeStamp > t0 || imuMeasurements.back().timeStamp < t1) {
    return -1;
  }

  // Extract the minimal bracketing slice covering [t0, t1].
  auto firstAfterT0 = std::upper_bound(
      imuMeasurements.cbegin(), imuMeasurements.cend(), t0,
      [](const Time& t, const ImuMeasurement& m) { return t < m.timeStamp; });
  auto sliceBegin = (firstAfterT0 == imuMeasurements.cbegin())
                        ? imuMeasurements.cbegin()
                        : std::prev(firstAfterT0);

  auto firstAtOrAfterT1 = std::lower_bound(
      sliceBegin, imuMeasurements.cend(), t1,
      [](const ImuMeasurement& m, const Time& t) { return m.timeStamp < t; });
  auto sliceEnd = (firstAtOrAfterT1 == imuMeasurements.cend())
                      ? imuMeasurements.cend()
                      : std::next(firstAtOrAfterT1);

  imuSlice_.assign(sliceBegin, sliceEnd);
  if (imuSlice_.size() < 2) return -1;

  imuParameters_ = imuParameters;
  t0_ = t0;
  t1_ = t1;
  return integrateSlice(b_g, b_a);
}

int ImuPreintegrator::reintegrate(const Eigen::Vector3d& b_g, const Eigen::Vector3d& b_a) {
  if (imuSlice_.size() < 2 || t1_ <= t0_) return -1;
  return integrateSlice(b_g, b_a);
}

int ImuPreintegrator::integrateSlice(const Eigen::Vector3d& b_g, const Eigen::Vector3d& b_a) {
  bgRef_ = b_g;
  baRef_ = b_a;

  Eigen::Quaterniond deltaQ = Eigen::Quaterniond::Identity();
  Eigen::Matrix3d C_int = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d C_dint = Eigen::Matrix3d::Zero();
  Eigen::Vector3d acc_int = Eigen::Vector3d::Zero();
  Eigen::Vector3d acc_dint = Eigen::Vector3d::Zero();

  Eigen::Matrix3d dR_dbg = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d dv_dbg = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d dp_dbg = Eigen::Matrix3d::Zero();

  Matrix9d P = Matrix9d::Zero();
  const double sigma_g = std::max(imuParameters_.sigma_g_c, 1.0e-6);
  const double sigma_a = std::max(imuParameters_.sigma_a_c, 1.0e-6);

  Time time = t0_;
  const Time end = t1_;
  double totalDt = 0.0;
  int steps = 0;

  for (auto it = imuSlice_.cbegin(); it != imuSlice_.cend(); ++it) {
    const auto next = std::next(it);
    if (next == imuSlice_.cend()) break;
    const Time nextTime = std::min(next->timeStamp, end);
    const double dt = (nextTime - time).toSec();
    if (dt <= 0.0) continue;

    const auto startSample = interpolateImuSample(*it, *next, time);
    const auto endSample = interpolateImuSample(*it, *next, nextTime);
    const Eigen::Vector3d& omega0 = startSample.gyroscopes;
    const Eigen::Vector3d& acc0 = startSample.accelerometers;
    const Eigen::Vector3d& omega1 = endSample.gyroscopes;
    const Eigen::Vector3d& acc1 = endSample.accelerometers;

    double gyrSat = 1.0;
    double accSat = 1.0;
    if (imuParameters_.g_max > 0.0 &&
        (omega0.cwiseAbs().maxCoeff() > imuParameters_.g_max ||
         omega1.cwiseAbs().maxCoeff() > imuParameters_.g_max)) {
      gyrSat = 100.0;
    }
    if (imuParameters_.a_max > 0.0 &&
        (acc0.cwiseAbs().maxCoeff() > imuParameters_.a_max ||
         acc1.cwiseAbs().maxCoeff() > imuParameters_.a_max)) {
      accSat = 100.0;
    }

    const Eigen::Vector3d omegaTrue = 0.5 * (omega0 + omega1) - b_g;
    const Eigen::Vector3d accTrue = 0.5 * (acc0 + acc1) - b_a;
    const Eigen::Vector3d dPhi = omegaTrue * dt;
    const Eigen::Quaterniond dq = expQuat(dPhi);
    const Eigen::Matrix3d dR = dq.toRotationMatrix();
    const Eigen::Matrix3d dRT = dR.transpose();
    const Eigen::Matrix3d Jr = okvis::kinematics::rightJacobian(dPhi);

    const Eigen::Quaterniond deltaQ1 = (deltaQ * dq).normalized();
    const Eigen::Matrix3d R0 = deltaQ.toRotationMatrix();
    const Eigen::Matrix3d R1 = deltaQ1.toRotationMatrix();
    const Eigen::Matrix3d Rmid = 0.5 * (R0 + R1);

    // Midpoint trapezoidal integration (matches ImuError::redoPreintegration).
    const Eigen::Matrix3d C_int1 = C_int + Rmid * dt;
    const Eigen::Vector3d acc_int1 = acc_int + Rmid * accTrue * dt;
    C_dint += C_int * dt + 0.5 * Rmid * dt * dt;
    acc_dint += acc_int * dt + 0.5 * Rmid * accTrue * dt * dt;

    // Exact right-perturbation bias Jacobians.
    const Eigen::Matrix3d dR_dbg1 = dRT * dR_dbg - Jr * dt;
    const Eigen::Matrix3d accX = okvis::kinematics::crossMx(accTrue);
    const Eigen::Matrix3d dv_dbg_term =
        -0.5 * dt * (R0 * accX * dR_dbg + R1 * accX * dR_dbg1);
    const Eigen::Matrix3d dv_dbg1 = dv_dbg + dv_dbg_term;
    dp_dbg += dv_dbg * dt + 0.5 * dt * dv_dbg_term;

    // 9x9 covariance propagation in order [dp, dphi_R, dv].
    Matrix9d A = Matrix9d::Identity();
    const Eigen::Matrix3d rotToVel = -0.5 * dt * (R0 * accX + R1 * accX * dRT);
    A.block<3, 3>(0, 6) = Eigen::Matrix3d::Identity() * dt;
    A.block<3, 3>(0, 3) = 0.5 * dt * rotToVel;
    A.block<3, 3>(3, 3) = dRT;
    A.block<3, 3>(6, 3) = rotToVel;

    Eigen::Matrix<double, 9, 6> B = Eigen::Matrix<double, 9, 6>::Zero();
    // Columns 0..2: gyro white noise eta_g; columns 3..5: acc white noise eta_a.
    const Eigen::Matrix3d JrDt = Jr * dt;
    B.block<3, 3>(3, 0) = JrDt;
    const Eigen::Matrix3d gyroToVel = -0.5 * dt * R1 * accX * JrDt;
    B.block<3, 3>(6, 0) = gyroToVel;
    B.block<3, 3>(0, 0) = 0.5 * dt * gyroToVel;
    B.block<3, 3>(6, 3) = Rmid * dt;
    B.block<3, 3>(0, 3) = 0.5 * Rmid * dt * dt;

    Eigen::Matrix<double, 6, 6> Qd = Eigen::Matrix<double, 6, 6>::Zero();
    const double varG = (sigma_g * sigma_g * gyrSat * gyrSat) / dt;
    const double varA = (sigma_a * sigma_a * accSat * accSat) / dt;
    Qd.topLeftCorner<3, 3>() = varG * Eigen::Matrix3d::Identity();
    Qd.bottomRightCorner<3, 3>() = varA * Eigen::Matrix3d::Identity();

    P = A * P * A.transpose() + B * Qd * B.transpose();

    deltaQ = deltaQ1;
    C_int = C_int1;
    acc_int = acc_int1;
    dR_dbg = dR_dbg1;
    dv_dbg = dv_dbg1;
    time = nextTime;
    totalDt += dt;
    ++steps;

    if (nextTime == end) break;
  }

  if (steps <= 0 || totalDt <= 0.0) {
    numSteps_ = 0;
    dt_ = 0.0;
    return -1;
  }

  deltaQ_ = deltaQ.normalized();
  deltaR_ = deltaQ_.toRotationMatrix();
  deltaV_ = acc_int;
  deltaP_ = acc_dint;
  dR_dbg_ = dR_dbg;
  dv_dbg_ = dv_dbg;
  dv_dba_ = -C_int;
  dp_dbg_ = dp_dbg;
  dp_dba_ = -C_dint;
  dt_ = totalDt;
  numSteps_ = steps;

  // Enforce symmetry and add tiny floor for single-step intervals where dp/dv
  // are perfectly collinear before Cholesky inversion.
  P = 0.5 * (P + P.transpose());
  const double posFloor = 1.0e-12 * totalDt * totalDt * totalDt + 1.0e-15;
  const double rotFloor = 1.0e-12 * totalDt + 1.0e-15;
  const double velFloor = 1.0e-12 * totalDt + 1.0e-15;
  P.block<3, 3>(0, 0).diagonal().array() += posFloor;
  P.block<3, 3>(3, 3).diagonal().array() += rotFloor;
  P.block<3, 3>(6, 6).diagonal().array() += velFloor;
  covariance_ = P;

  Eigen::LLT<Matrix9d> llt(covariance_);
  if (llt.info() == Eigen::Success) {
    // covariance = L * L^T => covariance^{-1} = L^{-T} * L^{-1} = W^T * W with W = L^{-1}.
    sqrtInformation_ = llt.matrixL().solve(Matrix9d::Identity());
  } else {
    PseudoInverse::symmSqrtU(covariance_, sqrtInformation_);
  }

  return steps;
}

Eigen::Matrix3d ImuPreintegrator::correctedDeltaR(const Eigen::Vector3d& b_g) const {
  return deltaR_ * expSO3(dR_dbg_ * (b_g - bgRef_));
}

Eigen::Quaterniond ImuPreintegrator::correctedDeltaQ(const Eigen::Vector3d& b_g) const {
  return (deltaQ_ * expQuat(dR_dbg_ * (b_g - bgRef_))).normalized();
}

Eigen::Vector3d ImuPreintegrator::correctedDeltaV(const Eigen::Vector3d& b_g,
                                                  const Eigen::Vector3d& b_a) const {
  return deltaV_ + dv_dbg_ * (b_g - bgRef_) + dv_dba_ * (b_a - baRef_);
}

Eigen::Vector3d ImuPreintegrator::correctedDeltaP(const Eigen::Vector3d& b_g,
                                                  const Eigen::Vector3d& b_a) const {
  return deltaP_ + dp_dbg_ * (b_g - bgRef_) + dp_dba_ * (b_a - baRef_);
}

}  // namespace ceres
}  // namespace okvis
