/**
 * OKVIS2-X - Open Keyframe-based Visual-Inertial SLAM Configurable with Dense
 * Depth or LiDAR, and GNSS
 *
 * SPDX-License-Identifier: BSD-3-Clause, see LICENESE file for details
 */

#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include <okvis/AdaptiveImuNoiseEstimator.hpp>
#include <okvis/ceres/ImuError.hpp>

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << std::endl;
    ++gFailures;
  }
}

okvis::ImuParameters makeBaseImuParams() {
  okvis::ImuParameters p;
  p.use = true;
  p.T_BS.setIdentity();
  p.a_max = 176.0;
  p.g_max = 7.8;
  p.sigma_g_c = 0.004;
  p.sigma_a_c = 0.02;
  p.sigma_bg = 0.01;
  p.sigma_ba = 0.01;
  p.sigma_gw_c = 0.0002;
  p.sigma_aw_c = 0.0006;
  p.g0.setZero();
  p.a0.setZero();
  p.g = 9.81007;
  p.s_a.setOnes();

  p.adaptive_noise.enabled = true;
  p.adaptive_noise.window_size = 8;
  p.adaptive_noise.warmup_frames = 3;
  p.adaptive_noise.min_tracking_quality = 0.35;
  p.adaptive_noise.min_visual_observations = 15;
  p.adaptive_noise.max_gyro_scale = 5.0;
  p.adaptive_noise.max_acc_scale = 5.0;
  p.adaptive_noise.ema_alpha_up = 0.40;
  p.adaptive_noise.ema_alpha_down = 0.15;
  p.adaptive_noise.max_edge_nis = 50.0;
  p.adaptive_noise.nis_deadband = 0.25;
  return p;
}

// Synthesize an ImuError edge over dt = 0.1 s at 200 Hz with exact ground-truth motion
// and controlled gyro / acc white-noise multipliers relative to baseParams.
okvis::AdaptiveImuNoiseEstimator::EdgeSample makeSimulatedEdgeSample(
    const okvis::ImuParameters& baseParams,
    const okvis::ImuParameters& factorParams,
    double gyroNoiseMultiplier,
    double accNoiseMultiplier,
    std::mt19937& rng) {
  constexpr double dt = 0.005;  // 200 Hz
  constexpr int steps = 20;     // 0.10 s
  const okvis::Time t0(10.0);
  const okvis::Time t1(10.0 + steps * dt);

  const Eigen::Vector3d g_W(0.0, 0.0, baseParams.g);
  const Eigen::Vector3d omegaTrue(0.15, -0.08, 0.25);
  const Eigen::Vector3d accWorldTrue(0.4, -0.2, 0.05);

  okvis::kinematics::Transformation T_WS_0(Eigen::Vector3d(1.0, -2.0, 0.5),
                                           Eigen::Quaterniond::Identity());
  okvis::SpeedAndBias sb0 = okvis::SpeedAndBias::Zero();
  sb0.head<3>() = Eigen::Vector3d(2.0, 0.5, -0.1);

  // Propagate noiseless ground truth and record noisy IMU measurements.
  okvis::kinematics::Transformation T_curr = T_WS_0;
  Eigen::Vector3d v_curr = sb0.head<3>();
  okvis::ImuMeasurementDeque meas;

  std::normal_distribution<double> normal(0.0, 1.0);
  const double sg_d = (baseParams.sigma_g_c * gyroNoiseMultiplier) / std::sqrt(dt);
  const double sa_d = (baseParams.sigma_a_c * accNoiseMultiplier) / std::sqrt(dt);

  for (int i = 0; i <= steps; ++i) {
    const okvis::Time ti(10.0 + i * dt);
    const Eigen::Vector3d a_S_true = T_curr.C().transpose() * (accWorldTrue + g_W);
    Eigen::Vector3d w_meas = omegaTrue;
    Eigen::Vector3d a_meas = a_S_true;
    if (i > 0) {
      w_meas += Eigen::Vector3d(normal(rng), normal(rng), normal(rng)) * sg_d;
      a_meas += Eigen::Vector3d(normal(rng), normal(rng), normal(rng)) * sa_d;
    }
    meas.emplace_back(ti, okvis::ImuSensorReadings(w_meas, a_meas));

    if (i < steps) {
      // Midpoint step for ground-truth pose & velocity
      const Eigen::Quaterniond dqHalf = okvis::kinematics::deltaQ(0.5 * omegaTrue * dt);
      const Eigen::Quaterniond dqFull = okvis::kinematics::deltaQ(omegaTrue * dt);
      const Eigen::Quaterniond qNext = (T_curr.q() * dqFull).normalized();
      const Eigen::Vector3d rNext = T_curr.r() + v_curr * dt + 0.5 * accWorldTrue * dt * dt;
      v_curr += accWorldTrue * dt;
      (void)dqHalf;
      T_curr.set(rNext, qNext);
    }
  }

  okvis::SpeedAndBias sb1 = sb0;
  sb1.head<3>() = v_curr;

  okvis::ceres::ImuError imuError(meas, factorParams, t0, t1);
  const int integrated = imuError.redoPreintegration(T_WS_0, sb0);
  check(integrated > 0, "redoPreintegration should succeed");

  // Exercise Evaluate so redoCounter_ > 0, matching normal Ceres lifecycle.
  const okvis::kinematics::Transformation& cT0 = T_WS_0;
  const okvis::kinematics::Transformation& cT1 = T_curr;
  double const* params[4] = {
      cT0.coeffs().data(), sb0.data(), cT1.coeffs().data(), sb1.data()};
  Eigen::Matrix<double, 15, 1> weightedRes;
  check(imuError.Evaluate(params, weightedRes.data(), nullptr), "ImuError::Evaluate succeeded");

  okvis::AdaptiveImuNoiseEstimator::EdgeSample sample;
  const bool ok = imuError.computeUnwhitenedResidualAndSensitivities(
      T_WS_0, sb0, T_curr, sb1, sample.error, sample.dPdsigma);
  check(ok, "computeUnwhitenedResidualAndSensitivities should succeed");
  return sample;
}

void testWarmupAndNominalStability() {
  const auto base = makeBaseImuParams();
  okvis::AdaptiveImuNoiseEstimator est;
  est.configure(base);

  std::mt19937 rng(42);

  // Warmup frames must hold multipliers at 1.0 even under strong vibration.
  for (int f = 0; f < base.adaptive_noise.warmup_frames; ++f) {
    std::vector<okvis::AdaptiveImuNoiseEstimator::EdgeSample,
                Eigen::aligned_allocator<okvis::AdaptiveImuNoiseEstimator::EdgeSample>> samples;
    for (int k = 0; k < 8; ++k) {
      samples.push_back(makeSimulatedEdgeSample(base, est.effectiveImuParameters(), 5.0, 5.0, rng));
    }
    const auto d = est.update(samples, 0.85, 80);
    check(d.warmupActive, "warmupActive should be true during warmup");
    check(std::abs(d.alphaGyro - 1.0) < 1e-12, "alphaGyro stays 1.0 during warmup");
    check(std::abs(d.alphaAcc - 1.0) < 1e-12, "alphaAcc stays 1.0 during warmup");
  }

  // Nominal calibrated noise: multipliers should stay very close to 1.0 (no upward creep).
  okvis::AdaptiveImuNoiseEstimator::Diagnostics d;
  for (int f = 0; f < 20; ++f) {
    std::vector<okvis::AdaptiveImuNoiseEstimator::EdgeSample,
                Eigen::aligned_allocator<okvis::AdaptiveImuNoiseEstimator::EdgeSample>> samples;
    for (int k = 0; k < 8; ++k) {
      samples.push_back(makeSimulatedEdgeSample(base, est.effectiveImuParameters(), 1.0, 1.0, rng));
    }
    d = est.update(samples, 0.85, 80);
  }
  std::cout << "[Nominal] alpha_g=" << d.alphaGyro << " alpha_a=" << d.alphaAcc
            << " nis_g=" << d.meanNisGyro << " nis_a=" << d.meanNisAcc << std::endl;
  check(!d.warmupActive, "warmupActive should be false after warmup");
  check(d.alphaGyro >= 1.0 && d.alphaGyro < 1.25, "nominal alphaGyro should stay near 1.0");
  check(d.alphaAcc >= 1.0 && d.alphaAcc < 1.25, "nominal alphaAcc should stay near 1.0");
}

void testGyroOnlyDecouplingAndBiasRandomWalkInvariance() {
  auto base = makeBaseImuParams();
  base.adaptive_noise.warmup_frames = 0;
  okvis::AdaptiveImuNoiseEstimator est;
  est.configure(base);

  std::mt19937 rng(123);
  okvis::AdaptiveImuNoiseEstimator::Diagnostics d;
  for (int f = 0; f < 15; ++f) {
    std::vector<okvis::AdaptiveImuNoiseEstimator::EdgeSample,
                Eigen::aligned_allocator<okvis::AdaptiveImuNoiseEstimator::EdgeSample>> samples;
    for (int k = 0; k < 8; ++k) {
      samples.push_back(makeSimulatedEdgeSample(base, est.effectiveImuParameters(), 4.0, 1.0, rng));
    }
    d = est.update(samples, 0.90, 100);
  }

  const auto& eff = est.effectiveImuParameters();
  std::cout << "[GyroOnly4x] alpha_g=" << d.alphaGyro << " alpha_a=" << d.alphaAcc
            << " nis_g=" << d.meanNisGyro << " nis_a=" << d.meanNisAcc << std::endl;
  check(d.alphaGyro > 2.5 && d.alphaGyro <= base.adaptive_noise.max_gyro_scale,
        "gyro-only 4x vibration should inflate alphaGyro substantially");
  check(d.alphaAcc < 1.5, "gyro-only vibration should not strongly inflate alphaAcc");
  check(std::abs(eff.sigma_gw_c - base.sigma_gw_c) < 1e-15,
        "sigma_gw_c must remain strictly unchanged");
  check(std::abs(eff.sigma_aw_c - base.sigma_aw_c) < 1e-15,
        "sigma_aw_c must remain strictly unchanged");
  check(std::abs(eff.sigma_g_c - base.sigma_g_c * d.alphaGyro) < 1e-15,
        "effective sigma_g_c must equal base * alphaGyro");
}

void testAccClampingVisualGateAndRecovery() {
  auto base = makeBaseImuParams();
  base.adaptive_noise.warmup_frames = 0;
  okvis::AdaptiveImuNoiseEstimator est;
  est.configure(base);

  std::mt19937 rng(777);
  okvis::AdaptiveImuNoiseEstimator::Diagnostics d;

  // 1. Strong 8x accelerometer vibration -> should clamp at max_acc_scale (5.0).
  for (int f = 0; f < 15; ++f) {
    std::vector<okvis::AdaptiveImuNoiseEstimator::EdgeSample,
                Eigen::aligned_allocator<okvis::AdaptiveImuNoiseEstimator::EdgeSample>> samples;
    for (int k = 0; k < 8; ++k) {
      samples.push_back(makeSimulatedEdgeSample(base, est.effectiveImuParameters(), 1.0, 8.0, rng));
    }
    d = est.update(samples, 0.85, 80);
  }
  std::cout << "[Acc8xClamp] alpha_g=" << d.alphaGyro << " alpha_a=" << d.alphaAcc << std::endl;
  check(d.alphaAcc > 4.2 && d.alphaAcc <= 5.0 + 1e-12, "alphaAcc should approach and clamp at 5.0");
  check(d.alphaGyro < 1.35, "acc-only vibration should not inflate alphaGyro");

  // 2. Visual tracking degradation (quality = 0.15 < 0.35) with huge IMU residuals:
  //    must gate inflation and decay downward instead of inflating!
  const double beforeGateAcc = d.alphaAcc;
  for (int f = 0; f < 5; ++f) {
    std::vector<okvis::AdaptiveImuNoiseEstimator::EdgeSample,
                Eigen::aligned_allocator<okvis::AdaptiveImuNoiseEstimator::EdgeSample>> samples;
    for (int k = 0; k < 8; ++k) {
      samples.push_back(makeSimulatedEdgeSample(base, est.effectiveImuParameters(), 10.0, 10.0, rng));
    }
    d = est.update(samples, 0.15, 50);
    check(d.visuallyGated, "low trackingQuality must trigger visual gate");
  }
  std::cout << "[VisualGate] before=" << beforeGateAcc << " after=" << d.alphaAcc
            << " alpha_g=" << d.alphaGyro << std::endl;
  check(d.alphaAcc < beforeGateAcc - 0.5, "visual gate must decay alphaAcc toward 1.0");
  check(d.alphaGyro < 1.35, "visual gate must prevent alphaGyro from inflating");

  // 3. Calm motion recovery: alphaAcc should smoothly return near 1.0.
  for (int f = 0; f < 30; ++f) {
    std::vector<okvis::AdaptiveImuNoiseEstimator::EdgeSample,
                Eigen::aligned_allocator<okvis::AdaptiveImuNoiseEstimator::EdgeSample>> samples;
    for (int k = 0; k < 8; ++k) {
      samples.push_back(makeSimulatedEdgeSample(base, est.effectiveImuParameters(), 1.0, 1.0, rng));
    }
    d = est.update(samples, 0.90, 90);
  }
  std::cout << "[Recovery] alpha_g=" << d.alphaGyro << " alpha_a=" << d.alphaAcc << std::endl;
  check(d.alphaAcc < 1.3, "calm motion should smoothly recover alphaAcc toward 1.0");
}

void testDisabledReturnsExactBaseline() {
  auto base = makeBaseImuParams();
  base.adaptive_noise.enabled = false;
  okvis::AdaptiveImuNoiseEstimator est;
  est.configure(base);
  check(!est.isEnabled(), "disabled estimator should report isEnabled() == false");

  std::mt19937 rng(9);
  std::vector<okvis::AdaptiveImuNoiseEstimator::EdgeSample,
              Eigen::aligned_allocator<okvis::AdaptiveImuNoiseEstimator::EdgeSample>> samples;
  samples.push_back(makeSimulatedEdgeSample(base, base, 6.0, 6.0, rng));
  const auto d = est.update(samples, 0.95, 100);
  check(std::abs(d.alphaGyro - 1.0) < 1e-12, "disabled alphaGyro == 1.0");
  check(std::abs(d.alphaAcc - 1.0) < 1e-12, "disabled alphaAcc == 1.0");
  check(std::abs(est.effectiveImuParameters().sigma_g_c - base.sigma_g_c) < 1e-15,
        "disabled sigma_g_c == base");
}

}  // namespace

int main() {
  testWarmupAndNominalStability();
  testGyroOnlyDecouplingAndBiasRandomWalkInvariance();
  testAccClampingVisualGateAndRecovery();
  testDisabledReturnsExactBaseline();

  if (gFailures > 0) {
    std::cerr << "TestAdaptiveImuNoise FAILED with " << gFailures << " failure(s)." << std::endl;
    return 1;
  }
  std::cout << "TestAdaptiveImuNoise: ALL PASSED." << std::endl;
  return 0;
}
