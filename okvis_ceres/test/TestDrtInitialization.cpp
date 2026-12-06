// SPDX-License-Identifier: BSD-3-Clause
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <okvis/ceres/ImuError.hpp>
#include <okvis/ceres/ImuPreintegrator.hpp>
#include <okvis/init/DrtInitializer.hpp>
#include <okvis/init/ShortWindowViRefiner.hpp>

namespace {

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("TEST FAILED: " + msg);
}

okvis::ImuParameters makeImuParams() {
  okvis::ImuParameters p{};
  p.use = true;
  p.a_max = 176.0;
  p.g_max = 7.8;
  p.sigma_g_c = 2.0e-3;
  p.sigma_a_c = 1.0e-2;
  p.sigma_bg = 0.05;
  p.sigma_ba = 0.1;
  p.sigma_gw_c = 1.0e-4;
  p.sigma_aw_c = 1.0e-3;
  p.g = 9.81007;
  p.g0.setZero();
  p.a0.setZero();
  p.s_a = Eigen::Vector3d::Ones();
  p.T_BS.setIdentity();
  return p;
}

struct SyntheticState {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  okvis::Time t;
  Eigen::Matrix3d R_WS;
  Eigen::Vector3d p_WS;
  Eigen::Vector3d v_W;
  Eigen::Vector3d omega_S;
  Eigen::Vector3d acc_S_true;  // specific force in S (without bias/noise)
};

// Smooth 3D analytic trajectory with excitation in all axes (rotation + translation).
SyntheticState evalExcitedTrajectory(double tSec, double g) {
  SyntheticState s;
  s.t = okvis::Time(10.0 + tSec);

  // Position p(t)
  const double wx = 1.4, wy = 1.1, wz = 0.9;
  s.p_WS = Eigen::Vector3d(1.6 * std::sin(wx * tSec),
                           1.2 * (1.0 - std::cos(wy * tSec)),
                           0.7 * std::sin(wz * tSec));
  s.v_W = Eigen::Vector3d(1.6 * wx * std::cos(wx * tSec),
                          1.2 * wy * std::sin(wy * tSec),
                          0.7 * wz * std::cos(wz * tSec));
  const Eigen::Vector3d a_W(-1.6 * wx * wx * std::sin(wx * tSec),
                            1.2 * wy * wy * std::cos(wy * tSec),
                            -0.7 * wz * wz * std::sin(wz * tSec));

  // Orientation via Euler angles (roll, pitch, yaw) with finite-difference omega_S.
  auto evalR = [](double tau) {
    const double roll = 0.25 * std::sin(1.2 * tau) + 0.1;
    const double pitch = 0.22 * std::cos(1.0 * tau) - 0.15;
    const double yaw = 0.45 * tau + 0.2 * std::sin(0.8 * tau);
    return (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
            Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
            Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()))
        .toRotationMatrix();
  };
  s.R_WS = evalR(tSec);
  const double eps = 1.0e-6;
  const Eigen::Matrix3d dR = evalR(tSec - eps).transpose() * evalR(tSec + eps);
  s.omega_S = okvis::ceres::ImuPreintegrator::logSO3(dR) / (2.0 * eps);

  // OKVIS gravity convention: g_W = [0, 0, +g]^T, a_W = R_WS * f_S - g_W => f_S = R_WS^T * (a_W + g_W).
  const Eigen::Vector3d g_W(0.0, 0.0, g);
  s.acc_S_true = s.R_WS.transpose() * (a_W + g_W);
  return s;
}

void testImuPreintegratorJacobiansAndParity() {
  std::cout << "[1/4] Testing ImuPreintegrator Jacobians (finite diff) & OKVIS parity..." << std::endl;
  const auto imuParams = makeImuParams();
  const Eigen::Vector3d bgTrue(0.03, -0.02, 0.04);
  const Eigen::Vector3d baTrue(-0.08, 0.06, -0.11);

  okvis::ImuMeasurementDeque imu;
  const double dtImu = 0.005;  // 200 Hz
  for (int i = 0; i <= 120; ++i) {
    const double tSec = i * dtImu;
    const auto st = evalExcitedTrajectory(tSec, imuParams.g);
    imu.emplace_back(st.t, okvis::ImuSensorReadings(st.omega_S + bgTrue, st.acc_S_true + baTrue));
  }

  const okvis::Time t0 = okvis::Time(10.023);  // non-aligned timestamps to test interpolation
  const okvis::Time t1 = okvis::Time(10.487);
  const Eigen::Vector3d bgLin(0.01, -0.005, 0.015);
  const Eigen::Vector3d baLin(0.02, -0.03, 0.01);

  okvis::ceres::ImuPreintegrator preint;
  check(preint.integrate(imu, imuParams, t0, t1, bgLin, baLin) > 0,
        "Preintegration failed on valid IMU slice");

  // 1) Finite-difference verification of all 5 bias Jacobians.
  const double eps = 1.0e-6;
  Eigen::Matrix3d num_dR_dbg, num_dv_dbg, num_dp_dbg, num_dv_dba, num_dp_dba;
  for (int axis = 0; axis < 3; ++axis) {
    Eigen::Vector3d e = Eigen::Vector3d::Zero();
    e[axis] = eps;

    okvis::ceres::ImuPreintegrator pPlus, pMinus;
    pPlus.integrate(imu, imuParams, t0, t1, bgLin + e, baLin);
    pMinus.integrate(imu, imuParams, t0, t1, bgLin - e, baLin);
    num_dR_dbg.col(axis) =
        okvis::ceres::ImuPreintegrator::logSO3(pMinus.deltaR().transpose() * pPlus.deltaR()) /
        (2.0 * eps);
    num_dv_dbg.col(axis) = (pPlus.deltaV() - pMinus.deltaV()) / (2.0 * eps);
    num_dp_dbg.col(axis) = (pPlus.deltaP() - pMinus.deltaP()) / (2.0 * eps);

    pPlus.integrate(imu, imuParams, t0, t1, bgLin, baLin + e);
    pMinus.integrate(imu, imuParams, t0, t1, bgLin, baLin - e);
    num_dv_dba.col(axis) = (pPlus.deltaV() - pMinus.deltaV()) / (2.0 * eps);
    num_dp_dba.col(axis) = (pPlus.deltaP() - pMinus.deltaP()) / (2.0 * eps);
  }

  check((preint.dR_dbg() - num_dR_dbg).norm() < 1.0e-5, "dR_dbg mismatch");
  check((preint.dv_dbg() - num_dv_dbg).norm() < 1.0e-5, "dv_dbg mismatch");
  check((preint.dp_dbg() - num_dp_dbg).norm() < 1.0e-5, "dp_dbg mismatch");
  check((preint.dv_dba() - num_dv_dba).norm() < 1.0e-6, "dv_dba mismatch");
  check((preint.dp_dba() - num_dp_dba).norm() < 1.0e-6, "dp_dba mismatch");

  // 2) Verify kinematics against ImuError::propagation at the true biases.
  okvis::ceres::ImuPreintegrator preintTrue;
  check(preintTrue.integrate(imu, imuParams, t0, t1, bgTrue, baTrue) > 0, "true preint failed");
  const auto st0 = evalExcitedTrajectory(0.023, imuParams.g);
  okvis::kinematics::Transformation T0(st0.p_WS, Eigen::Quaterniond(st0.R_WS));
  okvis::SpeedAndBias sb0;
  sb0.head<3>() = st0.v_W;
  sb0.segment<3>(3) = bgTrue;
  sb0.tail<3>() = baTrue;

  okvis::kinematics::Transformation Tprop = T0;
  okvis::SpeedAndBias sbProp = sb0;
  check(okvis::ceres::ImuError::propagation(imu, imuParams, Tprop, sbProp, t0, t1) > 0,
        "ImuError::propagation failed");

  const Eigen::Vector3d g_W(0.0, 0.0, imuParams.g);
  const double dt = preintTrue.dt();
  const Eigen::Matrix3d R1_pre = st0.R_WS * preintTrue.deltaR();
  const Eigen::Vector3d v1_pre = st0.v_W + st0.R_WS * preintTrue.deltaV() - g_W * dt;
  const Eigen::Vector3d p1_pre =
      st0.p_WS + st0.v_W * dt + st0.R_WS * preintTrue.deltaP() - 0.5 * g_W * dt * dt;

  check((R1_pre - Tprop.C()).norm() < 1.0e-12, "Rotation mismatch vs ImuError::propagation");
  check((v1_pre - sbProp.head<3>()).norm() < 1.0e-12, "Velocity mismatch vs ImuError::propagation");
  check((p1_pre - Tprop.r()).norm() < 1.0e-12, "Position mismatch vs ImuError::propagation");

  // 3) Check covariance symmetry & positive definiteness.
  const auto W = preint.sqrtInformation();
  const auto recon = W.transpose() * W * preint.covariance();
  check((recon - okvis::ceres::ImuPreintegrator::Matrix9d::Identity()).norm() < 1.0e-6,
        "sqrtInformation inverse check failed");
  std::cout << "  PASS" << std::endl;
}

void testDrtInitializerExcitedTrajectory() {
  std::cout << "[2/4] Testing DrtInitializer on excited 3D trajectory with known bias..."
            << std::endl;
  const auto imuParams = makeImuParams();
  const Eigen::Vector3d bgTrue(0.035, -0.025, 0.045);
  const Eigen::Vector3d baTrue(0.0, 0.0, 0.0);  // Exact DRT-l parity test with b_a = 0.

  // Non-identity camera extrinsics T_SC0 (similar to vehicle/EuRoC camera).
  Eigen::Matrix3d R_SC0;
  R_SC0 << 0, 0, 1,
          -1, 0, 0,
           0, -1, 0;
  const okvis::kinematics::Transformation T_SC0(
      Eigen::Vector3d(0.12, -0.05, 0.08), Eigen::Quaterniond(R_SC0));

  // Generate IMU at 400 Hz over 2.0 s.
  okvis::ImuMeasurementDeque imu;
  for (int i = 0; i <= 800; ++i) {
    const double tSec = i * 0.0025;
    const auto st = evalExcitedTrajectory(tSec, imuParams.g);
    imu.emplace_back(st.t, okvis::ImuSensorReadings(st.omega_S + bgTrue, st.acc_S_true + baTrue));
  }

  // Sample 10 keyframes across [0.1, 1.9] s (dt = 0.2 s).
  const size_t N = 10;
  std::vector<SyntheticState> kfStates;
  okvis::init::DrtInitInput input;
  input.T_SC0 = T_SC0;
  input.gravityMagnitude = imuParams.g;
  for (size_t i = 0; i < N; ++i) {
    const double tSec = 0.1 + 0.2 * double(i);
    kfStates.push_back(evalExcitedTrajectory(tSec, imuParams.g));
    input.timestamps.push_back(kfStates.back().t);
  }
  for (size_t i = 0; i + 1 < N; ++i) {
    okvis::ceres::ImuPreintegrator pre;
    check(pre.integrate(imu, imuParams, input.timestamps[i], input.timestamps[i + 1],
                        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()) > 0,
          "Keyframe preintegration failed");
    input.preintegrations.push_back(std::move(pre));
  }

  // Generate 60 random 3D landmarks in front of the camera trajectory.
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> distX(4.0, 14.0);
  std::uniform_real_distribution<double> distYZ(-5.0, 5.0);
  std::normal_distribution<double> rayNoise(0.0, 3.0e-4);  // ~0.35 px at f=1200

  for (uint64_t id = 1; id <= 60; ++id) {
    const Eigen::Vector3d lm_W(distX(rng), distYZ(rng), distYZ(rng));
    okvis::init::FeatureTrackData track;
    track.trackId = id;
    for (size_t i = 0; i < N; ++i) {
      const okvis::kinematics::Transformation T_WC =
          okvis::kinematics::Transformation(kfStates[i].p_WS, Eigen::Quaterniond(kfStates[i].R_WS)) *
          T_SC0;
      const Eigen::Vector3d p_C = T_WC.C().transpose() * (lm_W - T_WC.r());
      if (p_C.z() <= 0.5) continue;
      Eigen::Vector3d ray = p_C.normalized();
      ray += Eigen::Vector3d(rayNoise(rng), rayNoise(rng), rayNoise(rng));
      ray.normalize();
      track.cam0Obs.push_back({i, size_t(id), ray, Eigen::Vector2d::Zero(), 1.0});
    }
    if (track.cam0Obs.size() >= 4) {
      input.tracks.push_back(std::move(track));
    }
  }

  okvis::init::DrtInitConfig cfg;
  cfg.mode = okvis::init::DrtInitMode::StrictParity;
  okvis::init::DrtInitializer drt(cfg);
  const auto res = drt.solve(input);
  check(res.success, "DrtInitializer failed: " + okvis::init::toString(res.failureReason));

  const double bgErr = (res.b_g - bgTrue).norm();
  const Eigen::Vector3d gTrueS0 = kfStates[0].R_WS.transpose() * Eigen::Vector3d(0, 0, imuParams.g);
  const double gravAngleDeg =
      std::acos(std::clamp(res.g_S0.normalized().dot(gTrueS0.normalized()), -1.0, 1.0)) * 180.0 /
      M_PI;

  // Check metric scale via relative displacement norm.
  const double trueDisp = (kfStates.back().p_WS - kfStates.front().p_WS).norm();
  const double estDisp = (res.T_WS.back().r() - res.T_WS.front().r()).norm();
  const double scaleErrPct = std::abs(estDisp - trueDisp) / trueDisp * 100.0;

  std::cout << "  bgErr=" << bgErr << " rad/s, gravErr=" << gravAngleDeg
            << " deg, scaleErr=" << scaleErrPct << "%, gbePasses=" << res.gbePasses << std::endl;

  check(bgErr < 2.0e-3, "Gyro bias error too large");
  check(gravAngleDeg < 1.0, "Gravity direction error too large");
  check(scaleErrPct < 3.0, "Scale error too large");
  std::cout << "  PASS" << std::endl;
}

void testDrtInitializerRejectsPureRotation() {
  std::cout << "[3/4] Testing DrtInitializer pure-rotation degeneracy rejection..." << std::endl;
  const auto imuParams = makeImuParams();
  const Eigen::Vector3d bgTrue(0.01, -0.01, 0.02);

  okvis::ImuMeasurementDeque imu;
  for (int i = 0; i <= 400; ++i) {
    const double tSec = i * 0.005;
    const Eigen::Vector3d omega(0.15, -0.2, 0.35);
    const Eigen::Matrix3d R = okvis::ceres::ImuPreintegrator::expSO3(omega * tSec);
    const Eigen::Vector3d acc = R.transpose() * Eigen::Vector3d(0, 0, imuParams.g);
    imu.emplace_back(okvis::Time(20.0 + tSec),
                     okvis::ImuSensorReadings(omega + bgTrue, acc));
  }

  okvis::init::DrtInitInput input;
  input.T_SC0.setIdentity();
  input.gravityMagnitude = imuParams.g;
  const size_t N = 8;
  std::vector<Eigen::Matrix3d> Rs(N);
  for (size_t i = 0; i < N; ++i) {
    const double tSec = 0.1 + 0.2 * double(i);
    input.timestamps.push_back(okvis::Time(20.0 + tSec));
    Rs[i] = okvis::ceres::ImuPreintegrator::expSO3(Eigen::Vector3d(0.15, -0.2, 0.35) * tSec);
  }
  for (size_t i = 0; i + 1 < N; ++i) {
    okvis::ceres::ImuPreintegrator pre;
    pre.integrate(imu, imuParams, input.timestamps[i], input.timestamps[i + 1],
                  Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
    input.preintegrations.push_back(std::move(pre));
  }

  std::mt19937 rng(7);
  std::uniform_real_distribution<double> distXY(-4.0, 4.0);
  std::uniform_real_distribution<double> distZ(4.0, 12.0);
  for (uint64_t id = 1; id <= 40; ++id) {
    const Eigen::Vector3d lm_W(distXY(rng), distXY(rng), distZ(rng));
    okvis::init::FeatureTrackData track;
    track.trackId = id;
    for (size_t i = 0; i < N; ++i) {
      const Eigen::Vector3d p_C = Rs[i].transpose() * lm_W;
      if (p_C.z() <= 0.5) continue;
      track.cam0Obs.push_back({i, size_t(id), p_C.normalized(), Eigen::Vector2d::Zero(), 1.0});
    }
    if (track.cam0Obs.size() >= 3) input.tracks.push_back(std::move(track));
  }

  okvis::init::DrtInitializer drt;
  const auto res = drt.solve(input);
  check(!res.success, "Pure rotation should NOT succeed in LiGT");
  std::cout << "  Rejected cleanly with reason=" << okvis::init::toString(res.failureReason)
            << std::endl;
  std::cout << "  PASS" << std::endl;
}

void testDrtInitializerStereoScaleRescueConstantVelocity() {
  std::cout << "[4/4] Testing DrtInitializer stereo scale rescue under constant-velocity motion..."
            << std::endl;
  const auto imuParams = makeImuParams();
  const Eigen::Vector3d bgTrue(0.015, -0.01, 0.02);
  const Eigen::Vector3d vTrue(5.0, 0.0, 0.0);  // Constant velocity -> mono scale unobservable!

  Eigen::Matrix3d R_SC;
  R_SC << 0, 0, 1,
         -1, 0, 0,
          0, -1, 0;
  const okvis::kinematics::Transformation T_SC0(
      Eigen::Vector3d(0.1, 0.25, 0.0), Eigen::Quaterniond(R_SC));
  const okvis::kinematics::Transformation T_SC1(
      Eigen::Vector3d(0.1, -0.25, 0.0), Eigen::Quaterniond(R_SC));  // 0.5 m baseline

  // Constant velocity + zero angular velocity, slight roll/pitch tilt.
  const Eigen::Matrix3d R_WS =
      (Eigen::AngleAxisd(0.05, Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(-0.04, Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
  const Eigen::Vector3d accTrue = R_WS.transpose() * Eigen::Vector3d(0, 0, imuParams.g);

  okvis::ImuMeasurementDeque imu;
  for (int i = 0; i <= 400; ++i) {
    imu.emplace_back(okvis::Time(30.0 + i * 0.005),
                     okvis::ImuSensorReadings(bgTrue, accTrue));
  }

  const size_t N = 8;
  okvis::init::DrtInitInput input;
  input.T_SC0 = T_SC0;
  input.hasStereo = true;
  input.T_SC1 = T_SC1;
  input.gravityMagnitude = imuParams.g;
  std::vector<Eigen::Vector3d> positions(N);
  for (size_t i = 0; i < N; ++i) {
    const double tSec = 0.1 + 0.2 * double(i);
    input.timestamps.push_back(okvis::Time(30.0 + tSec));
    positions[i] = vTrue * tSec;
  }
  for (size_t i = 0; i + 1 < N; ++i) {
    okvis::ceres::ImuPreintegrator pre;
    pre.integrate(imu, imuParams, input.timestamps[i], input.timestamps[i + 1],
                  Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
    input.preintegrations.push_back(std::move(pre));
  }

  std::mt19937 rng(99);
  std::uniform_real_distribution<double> distX(10.0, 28.0);
  std::uniform_real_distribution<double> distYZ(-6.0, 6.0);
  for (uint64_t id = 1; id <= 50; ++id) {
    const Eigen::Vector3d lm_W(distX(rng), distYZ(rng), distYZ(rng));
    okvis::init::FeatureTrackData track;
    track.trackId = id;
    for (size_t i = 0; i < N; ++i) {
      const okvis::kinematics::Transformation T_WS_i(positions[i], Eigen::Quaterniond(R_WS));
      const auto T_WC0 = T_WS_i * T_SC0;
      const auto T_WC1 = T_WS_i * T_SC1;
      const Eigen::Vector3d p0 = T_WC0.C().transpose() * (lm_W - T_WC0.r());
      const Eigen::Vector3d p1 = T_WC1.C().transpose() * (lm_W - T_WC1.r());
      if (p0.z() <= 1.0 || p1.z() <= 1.0) continue;
      track.cam0Obs.push_back({i, size_t(id), p0.normalized(), Eigen::Vector2d::Zero(), 1.0});
      track.cam1Obs.push_back({i, size_t(id), p1.normalized(), Eigen::Vector2d::Zero(), 1.0});
    }
    if (track.cam0Obs.size() >= 4) input.tracks.push_back(std::move(track));
  }

  okvis::init::DrtInitConfig cfg;
  cfg.mode = okvis::init::DrtInitMode::Production;
  cfg.allowStereoScaleRescue = true;
  okvis::init::DrtInitializer drt(cfg);
  const auto res = drt.solve(input);
  check(res.success, "Stereo scale rescue failed: " + okvis::init::toString(res.failureReason));
  check(res.usedStereoScaleRescue, "Expected stereo scale rescue to trigger at constant velocity");

  const double vErr = (res.v_W[0].norm() - vTrue.norm());
  std::cout << "  usedStereoRescue=" << res.usedStereoScaleRescue
            << ", |v0|=" << res.v_W[0].norm() << " m/s (true " << vTrue.norm() << " m/s)"
            << std::endl;
  check(std::abs(vErr) < 0.1, "Recovered speed error too large under stereo rescue");
  std::cout << "  PASS" << std::endl;
}

void testShortWindowRefinerL1FullBiasRecovery() {
  std::cout << "[5/6] Testing ShortWindowViRefiner L1 full (b_g + b_a) recovery & out-of-window drift..."
            << std::endl;
  const auto imuParams = makeImuParams();
  const Eigen::Vector3d bgTrue(0.035, -0.025, 0.045);
  const Eigen::Vector3d baTrue(0.12, -0.09, -0.14);  // Significant 3-axis acc bias!

  Eigen::Matrix3d R_SC0;
  R_SC0 << 0, 0, 1,
          -1, 0, 0,
           0, -1, 0;
  const okvis::kinematics::Transformation T_SC0(
      Eigen::Vector3d(0.12, 0.25, 0.05), Eigen::Quaterniond(R_SC0));
  const okvis::kinematics::Transformation T_SC1(
      Eigen::Vector3d(0.12, -0.25, 0.05), Eigen::Quaterniond(R_SC0));

  // Generate 3.0 s of 400 Hz IMU (init window [0.1, 1.9], out-of-window validation [1.9, 2.4]).
  okvis::ImuMeasurementDeque imu;
  for (int i = 0; i <= 1200; ++i) {
    const double tSec = i * 0.0025;
    const auto st = evalExcitedTrajectory(tSec, imuParams.g);
    imu.emplace_back(st.t, okvis::ImuSensorReadings(st.omega_S + bgTrue, st.acc_S_true + baTrue));
  }

  const size_t N = 10;
  std::vector<SyntheticState> kfStates;
  okvis::init::DrtInitInput drtIn;
  drtIn.T_SC0 = T_SC0;
  drtIn.hasStereo = true;
  drtIn.T_SC1 = T_SC1;
  drtIn.gravityMagnitude = imuParams.g;
  for (size_t i = 0; i < N; ++i) {
    const double tSec = 0.1 + 0.2 * double(i);
    kfStates.push_back(evalExcitedTrajectory(tSec, imuParams.g));
    drtIn.timestamps.push_back(kfStates.back().t);
  }
  for (size_t i = 0; i + 1 < N; ++i) {
    okvis::ceres::ImuPreintegrator pre;
    check(pre.integrate(imu, imuParams, drtIn.timestamps[i], drtIn.timestamps[i + 1],
                        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()) > 0,
          "Preintegration failed");
    drtIn.preintegrations.push_back(std::move(pre));
  }

  std::mt19937 rng(123);
  std::uniform_real_distribution<double> distX(4.0, 14.0);
  std::uniform_real_distribution<double> distYZ(-5.0, 5.0);
  std::normal_distribution<double> rayNoise(0.0, 2.5e-4);

  for (uint64_t id = 1; id <= 70; ++id) {
    const Eigen::Vector3d lm_W(distX(rng), distYZ(rng), distYZ(rng));
    okvis::init::FeatureTrackData track;
    track.trackId = id;
    for (size_t i = 0; i < N; ++i) {
      const okvis::kinematics::Transformation T_WS_i(
          kfStates[i].p_WS, Eigen::Quaterniond(kfStates[i].R_WS));
      const auto T_WC0 = T_WS_i * T_SC0;
      const auto T_WC1 = T_WS_i * T_SC1;
      const Eigen::Vector3d p0 = T_WC0.C().transpose() * (lm_W - T_WC0.r());
      const Eigen::Vector3d p1 = T_WC1.C().transpose() * (lm_W - T_WC1.r());
      if (p0.z() > 0.5) {
        Eigen::Vector3d r0 = (p0.normalized() + Eigen::Vector3d(rayNoise(rng), rayNoise(rng), rayNoise(rng))).normalized();
        track.cam0Obs.push_back({i, size_t(id), r0, Eigen::Vector2d::Zero(), 1.0});
      }
      if (p1.z() > 0.5) {
        Eigen::Vector3d r1 = (p1.normalized() + Eigen::Vector3d(rayNoise(rng), rayNoise(rng), rayNoise(rng))).normalized();
        track.cam1Obs.push_back({i, size_t(id), r1, Eigen::Vector2d::Zero(), 1.0});
      }
    }
    if (track.cam0Obs.size() >= 4) drtIn.tracks.push_back(std::move(track));
  }

  okvis::init::DrtInitializer drt;
  const auto drtRes = drt.solve(drtIn);
  check(drtRes.success, "DRT-l failed before refinement: " + okvis::init::toString(drtRes.failureReason));

  okvis::init::ShortWindowRefineInput refIn;
  refIn.timestamps = drtRes.timestamps;
  refIn.initialT_WS = drtRes.T_WS;
  refIn.initialV_W = drtRes.v_W;
  refIn.initialBg = drtRes.b_g;
  refIn.initialBa = drtRes.b_a;
  refIn.preintegrations = drtRes.preintegrations;
  refIn.tracks = drtIn.tracks;
  refIn.T_SC0 = T_SC0;
  refIn.hasStereo = true;
  refIn.T_SC1 = T_SC1;
  refIn.gravityMagnitude = imuParams.g;
  refIn.useBgPrior = true;
  refIn.bgPriorMean = Eigen::Vector3d::Zero();
  refIn.bgPriorSigma = 0.2;
  refIn.useBaPrior = true;
  refIn.baPriorMean = Eigen::Vector3d::Zero();
  refIn.baPriorSigma = 0.5;

  okvis::init::ShortWindowViRefiner refiner;
  const auto refRes = refiner.refine(refIn);
  check(refRes.success, "ShortWindowViRefiner failed: " + refRes.failureDetail);
  check(refRes.observability == okvis::init::BiasObservabilityLevel::FullTrust,
        "Expected L1 FullTrust on excited stereo trajectory, got " +
            okvis::init::toString(refRes.observability));

  const double bgErr = (refRes.b_g - bgTrue).norm();
  const double baErr = (refRes.b_a - baTrue).norm();

  // Out-of-window 0.5s IMU prediction error from end of window [1.9s -> 2.4s].
  const auto stEnd = kfStates.back();
  const auto stFuture = evalExcitedTrajectory(2.4, imuParams.g);
  const auto evalOutOfWindowErr = [&](const okvis::kinematics::Transformation& T_init,
                                      const Eigen::Vector3d& v_init,
                                      const Eigen::Vector3d& bgEst,
                                      const Eigen::Vector3d& baEst) {
    okvis::kinematics::Transformation T_pred = T_init;
    okvis::SpeedAndBias sb;
    sb.head<3>() = v_init;
    sb.segment<3>(3) = bgEst;
    sb.tail<3>() = baEst;
    okvis::ceres::ImuError::propagation(imu, imuParams, T_pred, sb, stEnd.t, stFuture.t);
    const Eigen::Vector3d predDispS = T_init.C().transpose() * (T_pred.r() - T_init.r());
    const Eigen::Vector3d trueDispS = stEnd.R_WS.transpose() * (stFuture.p_WS - stEnd.p_WS);
    return (predDispS - trueDispS).norm();
  };

  const double driftDrtOnly =
      evalOutOfWindowErr(drtRes.T_WS.back(), drtRes.v_W.back(), drtRes.b_g, drtRes.b_a);
  const double driftRefined =
      evalOutOfWindowErr(refRes.T_WS.back(), refRes.v_W.back(), refRes.b_g, refRes.b_a);

  std::cout << "  obs=" << okvis::init::toString(refRes.observability)
            << ", bgErr=" << bgErr << " rad/s, baErr=" << baErr
            << " m/s^2 (sigma_bg=" << refRes.gyroBiasWorstSigma
            << ", sigma_ba=" << refRes.accBiasWorstSigma << ")"
            << ", 0.5s out-of-window drift: DRT-l=" << driftDrtOnly
            << " m -> Refined=" << driftRefined << " m" << std::endl;

  check(bgErr < 1.5e-3, "Refined gyro bias error too large");
  check(baErr < 0.03, "Refined acc bias error too large");
  check(driftRefined < driftDrtOnly * 0.5 && driftRefined < 0.02,
        "Refinement did not improve out-of-window IMU prediction drift");
  std::cout << "  PASS" << std::endl;
}

void testShortWindowRefinerL2ConstantVelocityFallback() {
  std::cout << "[6/6] Testing ShortWindowViRefiner L2 fallback on constant-velocity stereo..."
            << std::endl;
  const auto imuParams = makeImuParams();
  const Eigen::Vector3d bgTrue(0.015, -0.01, 0.02);
  const Eigen::Vector3d baCalib(0.07, 0.03, -0.11);  // Known calibrated a0 (like VBR).
  const Eigen::Vector3d vTrue(6.0, 0.0, 0.0);

  Eigen::Matrix3d R_SC;
  R_SC << 0, 0, 1,
         -1, 0, 0,
          0, -1, 0;
  const okvis::kinematics::Transformation T_SC0(
      Eigen::Vector3d(0.1, 0.25, 0.0), Eigen::Quaterniond(R_SC));
  const okvis::kinematics::Transformation T_SC1(
      Eigen::Vector3d(0.1, -0.25, 0.0), Eigen::Quaterniond(R_SC));

  const Eigen::Matrix3d R_WS =
      (Eigen::AngleAxisd(0.04, Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(-0.03, Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
  const Eigen::Vector3d accTrue = R_WS.transpose() * Eigen::Vector3d(0, 0, imuParams.g);

  okvis::ImuMeasurementDeque imu;
  for (int i = 0; i <= 400; ++i) {
    imu.emplace_back(okvis::Time(40.0 + i * 0.005),
                     okvis::ImuSensorReadings(bgTrue, accTrue + baCalib));
  }

  const size_t N = 8;
  okvis::init::DrtInitInput drtIn;
  drtIn.T_SC0 = T_SC0;
  drtIn.hasStereo = true;
  drtIn.T_SC1 = T_SC1;
  drtIn.gravityMagnitude = imuParams.g;
  drtIn.initialBa = baCalib;
  std::vector<Eigen::Vector3d> positions(N);
  for (size_t i = 0; i < N; ++i) {
    const double tSec = 0.1 + 0.2 * double(i);
    drtIn.timestamps.push_back(okvis::Time(40.0 + tSec));
    positions[i] = vTrue * tSec;
  }
  for (size_t i = 0; i + 1 < N; ++i) {
    okvis::ceres::ImuPreintegrator pre;
    pre.integrate(imu, imuParams, drtIn.timestamps[i], drtIn.timestamps[i + 1],
                  Eigen::Vector3d::Zero(), baCalib);
    drtIn.preintegrations.push_back(std::move(pre));
  }

  std::mt19937 rng(314);
  std::uniform_real_distribution<double> distX(10.0, 28.0);
  std::uniform_real_distribution<double> distYZ(-6.0, 6.0);
  for (uint64_t id = 1; id <= 50; ++id) {
    const Eigen::Vector3d lm_W(distX(rng), distYZ(rng), distYZ(rng));
    okvis::init::FeatureTrackData track;
    track.trackId = id;
    for (size_t i = 0; i < N; ++i) {
      const okvis::kinematics::Transformation T_WS_i(positions[i], Eigen::Quaterniond(R_WS));
      const auto T_WC0 = T_WS_i * T_SC0;
      const auto T_WC1 = T_WS_i * T_SC1;
      const Eigen::Vector3d p0 = T_WC0.C().transpose() * (lm_W - T_WC0.r());
      const Eigen::Vector3d p1 = T_WC1.C().transpose() * (lm_W - T_WC1.r());
      if (p0.z() <= 1.0 || p1.z() <= 1.0) continue;
      track.cam0Obs.push_back({i, size_t(id), p0.normalized(), Eigen::Vector2d::Zero(), 1.0});
      track.cam1Obs.push_back({i, size_t(id), p1.normalized(), Eigen::Vector2d::Zero(), 1.0});
    }
    if (track.cam0Obs.size() >= 4) drtIn.tracks.push_back(std::move(track));
  }

  okvis::init::DrtInitializer drt;
  const auto drtRes = drt.solve(drtIn);
  check(drtRes.success, "DRT stereo rescue failed: " + okvis::init::toString(drtRes.failureReason));

  okvis::init::ShortWindowRefineInput refIn;
  refIn.timestamps = drtRes.timestamps;
  refIn.initialT_WS = drtRes.T_WS;
  refIn.initialV_W = drtRes.v_W;
  refIn.initialBg = drtRes.b_g;
  refIn.initialBa = baCalib;
  refIn.preintegrations = drtRes.preintegrations;
  refIn.tracks = drtIn.tracks;
  refIn.T_SC0 = T_SC0;
  refIn.hasStereo = true;
  refIn.T_SC1 = T_SC1;
  refIn.gravityMagnitude = imuParams.g;
  refIn.useBgPrior = true;
  refIn.bgPriorMean = Eigen::Vector3d::Zero();
  refIn.bgPriorSigma = 0.2;
  refIn.useBaPrior = true;
  refIn.baPriorMean = baCalib;
  refIn.baPriorSigma = 0.2;

  okvis::init::ShortWindowViRefiner refiner;
  const auto refRes = refiner.refine(refIn);
  check(refRes.success, "L2 refinement failed: " + refRes.failureDetail);
  check(refRes.observability == okvis::init::BiasObservabilityLevel::PoseAndGyroOnly,
        "Expected L2 PoseAndGyroOnly under planar constant velocity, got " +
            okvis::init::toString(refRes.observability));
  check((refRes.b_a - baCalib).norm() < 1.0e-12, "L2 must revert b_a to calibrated a0");
  check((refRes.b_g - bgTrue).norm() < 2.0e-3, "L2 gyro bias error too large");
  check(std::abs(refRes.v_W[0].norm() - vTrue.norm()) < 0.05, "L2 velocity error too large");

  std::cout << "  obs=" << okvis::init::toString(refRes.observability)
            << ", sigma_bg=" << refRes.gyroBiasWorstSigma
            << ", sigma_ba=" << refRes.accBiasWorstSigma
            << ", bgErr=" << (refRes.b_g - bgTrue).norm()
            << ", |v0|=" << refRes.v_W[0].norm() << " m/s" << std::endl;
  std::cout << "  PASS" << std::endl;
}

void testZuptConstraintsMixedStaticMovingWindow() {
  std::cout << "[7/7] Testing Visual+IMU ZUPT constraints on mixed static-then-moving window..."
            << std::endl;
  const auto imuParams = makeImuParams();
  const Eigen::Vector3d bgTrue(0.032, -0.021, 0.041);
  const Eigen::Vector3d baTrue(0.10, -0.08, -0.13);

  Eigen::Matrix3d R_SC0;
  R_SC0 << 0, 0, 1,
          -1, 0, 0,
           0, -1, 0;
  const okvis::kinematics::Transformation T_SC0(
      Eigen::Vector3d(0.1, 0.25, 0.0), Eigen::Quaterniond(R_SC0));
  const okvis::kinematics::Transformation T_SC1(
      Eigen::Vector3d(0.1, -0.25, 0.0), Eigen::Quaterniond(R_SC0));

  // Piecewise C^1 trajectory: stationary on [0.0, 0.6s], smooth excited 3D motion on [0.6s, 2.4s].
  auto evalPiecewise = [&](double tSec) -> SyntheticState {
    SyntheticState s;
    s.t = okvis::Time(50.0 + tSec);
    const double tMove = std::max(0.0, tSec - 0.6);
    if (tMove <= 0.0) {
      s.R_WS = (Eigen::AngleAxisd(0.08, Eigen::Vector3d::UnitY()) *
                Eigen::AngleAxisd(-0.06, Eigen::Vector3d::UnitX()))
                   .toRotationMatrix();
      s.p_WS.setZero();
      s.v_W.setZero();
      s.omega_S.setZero();
      s.acc_S_true = s.R_WS.transpose() * Eigen::Vector3d(0.0, 0.0, imuParams.g);
      return s;
    }
    const double wx = 1.4, wy = 1.1, wz = 0.9;
    s.p_WS = Eigen::Vector3d(1.5 * (1.0 - std::cos(wx * tMove)),
                             1.1 * (1.0 - std::cos(wy * tMove)),
                             0.7 * (1.0 - std::cos(wz * tMove)));
    s.v_W = Eigen::Vector3d(1.5 * wx * std::sin(wx * tMove),
                            1.1 * wy * std::sin(wy * tMove),
                            0.7 * wz * std::sin(wz * tMove));
    const Eigen::Vector3d a_W(1.5 * wx * wx * std::cos(wx * tMove),
                              1.1 * wy * wy * std::cos(wy * tMove),
                              0.7 * wz * wz * std::cos(wz * tMove));
    auto evalR = [](double tau) {
      const double roll = -0.06 + 0.28 * (1.0 - std::cos(1.3 * tau));
      const double pitch = 0.08 + 0.25 * (1.0 - std::cos(1.1 * tau));
      const double yaw = 0.55 * (tau - std::sin(1.2 * tau) / 1.2);
      return (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
              Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
              Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
    };
    s.R_WS = evalR(tMove);
    const double eps = 1.0e-6;
    const Eigen::Matrix3d dR = evalR(std::max(0.0, tMove - eps)).transpose() * evalR(tMove + eps);
    s.omega_S = okvis::ceres::ImuPreintegrator::logSO3(dR) / (tMove > eps ? 2.0 * eps : eps);
    s.acc_S_true = s.R_WS.transpose() * (a_W + Eigen::Vector3d(0.0, 0.0, imuParams.g));
    return s;
  };

  okvis::ImuMeasurementDeque imu;
  for (int i = 0; i <= 1100; ++i) {
    const auto st = evalPiecewise(i * 0.0025);
    imu.emplace_back(st.t, okvis::ImuSensorReadings(st.omega_S + bgTrue, st.acc_S_true + baTrue));
  }

  // 11 frames: frames 0, 1, 2 are stationary (0.1, 0.3, 0.5s); frames 3..10 are moving (0.8..2.6s).
  const std::vector<double> kfTimes = {0.1, 0.3, 0.5, 0.8, 1.05, 1.3, 1.55, 1.8, 2.05, 2.3, 2.55};
  const size_t N = kfTimes.size();
  std::vector<SyntheticState> kfStates;
  okvis::init::DrtInitInput drtIn;
  drtIn.T_SC0 = T_SC0;
  drtIn.hasStereo = true;
  drtIn.T_SC1 = T_SC1;
  drtIn.gravityMagnitude = imuParams.g;
  drtIn.staticFrames.assign(N, false);
  drtIn.staticFrames[0] = true;
  drtIn.staticFrames[1] = true;
  drtIn.staticFrames[2] = true;

  for (double tSec : kfTimes) {
    kfStates.push_back(evalPiecewise(tSec));
    drtIn.timestamps.push_back(kfStates.back().t);
  }
  for (size_t i = 0; i + 1 < N; ++i) {
    okvis::ceres::ImuPreintegrator pre;
    check(pre.integrate(imu, imuParams, drtIn.timestamps[i], drtIn.timestamps[i + 1],
                        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()) > 0,
          "ZUPT test preintegration failed");
    drtIn.preintegrations.push_back(std::move(pre));
  }

  std::mt19937 rng(2026);
  std::uniform_real_distribution<double> distX(4.0, 16.0), distY(-8.0, 8.0), distZ(-5.0, 5.0);
  std::normal_distribution<double> rayNoise(0.0, 2.5e-4);
  for (uint64_t id = 1; id <= 90; ++id) {
    const Eigen::Vector3d lm_W(distX(rng), distY(rng), distZ(rng));
    okvis::init::FeatureTrackData track;
    track.trackId = id;
    for (size_t i = 0; i < N; ++i) {
      const okvis::kinematics::Transformation T_WS_i(
          kfStates[i].p_WS, Eigen::Quaterniond(kfStates[i].R_WS));
      const auto T_WC0 = T_WS_i * T_SC0;
      const auto T_WC1 = T_WS_i * T_SC1;
      const Eigen::Vector3d p0 = T_WC0.C().transpose() * (lm_W - T_WC0.r());
      const Eigen::Vector3d p1 = T_WC1.C().transpose() * (lm_W - T_WC1.r());
      if (p0.z() > 0.5) {
        Eigen::Vector3d r0 =
            (p0.normalized() + Eigen::Vector3d(rayNoise(rng), rayNoise(rng), rayNoise(rng))).normalized();
        track.cam0Obs.push_back({i, size_t(id), r0, Eigen::Vector2d::Zero(), 1.0});
      }
      if (p1.z() > 0.5) {
        Eigen::Vector3d r1 =
            (p1.normalized() + Eigen::Vector3d(rayNoise(rng), rayNoise(rng), rayNoise(rng))).normalized();
        track.cam1Obs.push_back({i, size_t(id), r1, Eigen::Vector2d::Zero(), 1.0});
      }
    }
    if (track.cam0Obs.size() >= 4) drtIn.tracks.push_back(std::move(track));
  }

  okvis::init::DrtInitializer drt;
  const auto drtRes = drt.solve(drtIn);
  check(drtRes.success, "ZUPT DRT-l failed: " + okvis::init::toString(drtRes.failureReason));

  okvis::init::ShortWindowRefineInput refIn;
  refIn.timestamps = drtRes.timestamps;
  refIn.initialT_WS = drtRes.T_WS;
  refIn.initialV_W = drtRes.v_W;
  refIn.initialBg = drtRes.b_g;
  refIn.initialBa = drtRes.b_a;
  refIn.preintegrations = drtRes.preintegrations;
  refIn.tracks = drtIn.tracks;
  refIn.T_SC0 = T_SC0;
  refIn.hasStereo = true;
  refIn.T_SC1 = T_SC1;
  refIn.gravityMagnitude = imuParams.g;
  refIn.useBgPrior = true;
  refIn.bgPriorMean = Eigen::Vector3d::Zero();
  refIn.bgPriorSigma = 0.2;
  refIn.useBaPrior = true;
  refIn.baPriorMean = Eigen::Vector3d::Zero();
  refIn.baPriorSigma = 0.5;
  refIn.zuptFrames = drtIn.staticFrames;
  refIn.zuptIntervals.assign(N - 1, false);
  refIn.zuptIntervals[0] = true;
  refIn.zuptIntervals[1] = true;

  okvis::init::ShortWindowViRefiner refiner;
  const auto refRes = refiner.refine(refIn);
  check(refRes.success, "ZUPT ShortWindowViRefiner failed: " + refRes.failureDetail);
  check(refRes.zuptFrameCount == 3 && refRes.zuptIntervalCount == 2,
        "Unexpected ZUPT frame/interval count");
  check(refRes.observability == okvis::init::BiasObservabilityLevel::FullTrust,
        "Expected L1 FullTrust on ZUPT static-then-moving window");

  const double staticVelMax =
      std::max({refRes.v_W[0].norm(), refRes.v_W[1].norm(), refRes.v_W[2].norm()});
  const double staticPosDrift =
      std::max((refRes.T_WS[1].r() - refRes.T_WS[0].r()).norm(),
               (refRes.T_WS[2].r() - refRes.T_WS[1].r()).norm());
  const double bgErr = (refRes.b_g - bgTrue).norm();
  const double baErr = (refRes.b_a - baTrue).norm();
  const double movingVelErr = std::abs(refRes.v_W.back().norm() - kfStates.back().v_W.norm());

  std::cout << "  obs=" << okvis::init::toString(refRes.observability)
            << ", zupt(frames=" << refRes.zuptFrameCount
            << ", intervals=" << refRes.zuptIntervalCount << ")"
            << ", maxStatic|v|=" << staticVelMax << " m/s"
            << ", maxStatic|dp|=" << staticPosDrift << " m"
            << ", bgErr=" << bgErr << " rad/s, baErr=" << baErr
            << " m/s^2, endSpeedErr=" << movingVelErr << " m/s" << std::endl;

  check(staticVelMax < 0.01, "ZUPT did not clamp stationary velocities near zero");
  check(staticPosDrift < 0.003, "ZUPT did not clamp stationary relative pose drift");
  check(bgErr < 1.0e-3, "ZUPT bg error too large");
  check(baErr < 0.03, "ZUPT ba error too large");
  check(movingVelErr < 0.05, "Moving frame velocity corrupted by ZUPT");
  std::cout << "  PASS" << std::endl;
}

}  // namespace

int main() {
  testImuPreintegratorJacobiansAndParity();
  testDrtInitializerExcitedTrajectory();
  testDrtInitializerRejectsPureRotation();
  testDrtInitializerStereoScaleRescueConstantVelocity();
  testShortWindowRefinerL1FullBiasRecovery();
  testShortWindowRefinerL2ConstantVelocityFallback();
  testZuptConstraintsMixedStaticMovingWindow();
  std::cout << "ALL DRT + SHORT-WINDOW REFINER + ZUPT TESTS PASSED!" << std::endl;
  return 0;
}
