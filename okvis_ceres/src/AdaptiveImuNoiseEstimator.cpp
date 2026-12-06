/**
 * OKVIS2-X - Open Keyframe-based Visual-Inertial SLAM Configurable with Dense
 * Depth or LiDAR, and GNSS
 *
 * SPDX-License-Identifier: BSD-3-Clause, see LICENESE file for details
 */

/**
 * @file AdaptiveImuNoiseEstimator.cpp
 * @brief Implementation of AdaptiveImuNoiseEstimator.
 */

#include <okvis/AdaptiveImuNoiseEstimator.hpp>

#include <algorithm>
#include <cmath>

#include <Eigen/Cholesky>

namespace okvis {

namespace {

inline double sq(double x) {
  return x * x;
}

template <int Dim>
bool computeNormalizedMahalanobis(const Eigen::Matrix<double, Dim, 1>& e,
                                  const Eigen::Matrix<double, Dim, Dim>& covRaw,
                                  double& nisOut) {
  if (!e.allFinite() || !covRaw.allFinite()) {
    return false;
  }
  Eigen::Matrix<double, Dim, Dim> cov = 0.5 * (covRaw + covRaw.transpose());
  const double diagMax = cov.diagonal().maxCoeff();
  if (!(diagMax > 0.0) || !std::isfinite(diagMax)) {
    return false;
  }

  Eigen::LDLT<Eigen::Matrix<double, Dim, Dim>> ldlt(cov);
  if (ldlt.info() != Eigen::Success || ldlt.vectorD().minCoeff() <= 1.0e-15 * diagMax) {
    cov.diagonal().array() += 1.0e-12 * diagMax;
    ldlt.compute(cov);
    if (ldlt.info() != Eigen::Success || ldlt.vectorD().minCoeff() <= 0.0) {
      return false;
    }
  }

  const Eigen::Matrix<double, Dim, 1> sol = ldlt.solve(e);
  if (!sol.allFinite()) {
    return false;
  }
  const double q = e.dot(sol);
  if (!std::isfinite(q) || q < 0.0) {
    return false;
  }
  nisOut = q / static_cast<double>(Dim);
  return true;
}

Eigen::Matrix<double, 6, 6> extractPvBlock(const Eigen::Matrix<double, 15, 15>& P) {
  Eigen::Matrix<double, 6, 6> P_pv;
  P_pv.topLeftCorner<3, 3>() = P.block<3, 3>(0, 0);
  P_pv.topRightCorner<3, 3>() = P.block<3, 3>(0, 6);
  P_pv.bottomLeftCorner<3, 3>() = P.block<3, 3>(6, 0);
  P_pv.bottomRightCorner<3, 3>() = P.block<3, 3>(6, 6);
  return P_pv;
}

}  // namespace

void AdaptiveImuNoiseEstimator::configure(const ImuParameters& baseImuParameters) {
  baseImuParameters_ = baseImuParameters;
  configured_ = true;
  reset();
}

void AdaptiveImuNoiseEstimator::reset() {
  alphaGyro_ = 1.0;
  alphaAcc_ = 1.0;
  postInitFrames_ = 0;
  diagnostics_ = Diagnostics{};
  refreshEffectiveParameters();
}

void AdaptiveImuNoiseEstimator::refreshEffectiveParameters() {
  effectiveImuParameters_ = baseImuParameters_;
  if (isEnabled()) {
    effectiveImuParameters_.sigma_g_c = baseImuParameters_.sigma_g_c * alphaGyro_;
    effectiveImuParameters_.sigma_a_c = baseImuParameters_.sigma_a_c * alphaAcc_;
  }
}

AdaptiveImuNoiseEstimator::Diagnostics AdaptiveImuNoiseEstimator::update(
    const std::vector<EdgeSample, Eigen::aligned_allocator<EdgeSample>>& samples,
    double trackingQuality,
    int visualObservations) {
  Diagnostics diag;
  diag.trackingQuality = trackingQuality;
  diag.visualObservations = visualObservations;

  if (!isEnabled()) {
    alphaGyro_ = 1.0;
    alphaAcc_ = 1.0;
    refreshEffectiveParameters();
    diag.alphaGyro = alphaGyro_;
    diag.alphaAcc = alphaAcc_;
    diag.warmupActive = false;
    diagnostics_ = diag;
    return diagnostics_;
  }

  const auto& cfg = baseImuParameters_.adaptive_noise;
  ++postInitFrames_;

  // 1. Warmup guard: let initial velocity and biases settle on nominal calibrated parameters.
  if (postInitFrames_ <= cfg.warmup_frames) {
    alphaGyro_ = 1.0;
    alphaAcc_ = 1.0;
    refreshEffectiveParameters();
    diag.alphaGyro = alphaGyro_;
    diag.alphaAcc = alphaAcc_;
    diag.warmupActive = true;
    diagnostics_ = diag;
    return diagnostics_;
  }
  diag.warmupActive = false;

  // 2. Visual quality gate: never inflate IMU covariance when visual tracking is weak.
  //    Instead gently decay back toward calibrated baseline so IMU carries the trajectory.
  if (trackingQuality < cfg.min_tracking_quality ||
      visualObservations < cfg.min_visual_observations || samples.empty()) {
    diag.visuallyGated = true;
    alphaGyro_ = std::clamp(
        (1.0 - cfg.ema_alpha_down) * alphaGyro_ + cfg.ema_alpha_down * 1.0,
        1.0, cfg.max_gyro_scale);
    alphaAcc_ = std::clamp(
        (1.0 - cfg.ema_alpha_down) * alphaAcc_ + cfg.ema_alpha_down * 1.0,
        1.0, cfg.max_acc_scale);
    refreshEffectiveParameters();
    diag.alphaGyro = alphaGyro_;
    diag.alphaAcc = alphaAcc_;
    diagnostics_ = diag;
    return diagnostics_;
  }

  const double sg2_base = sq(baseImuParameters_.sigma_g_c);
  const double sa2_base = sq(baseImuParameters_.sigma_a_c);
  const double sgw2_base = sq(baseImuParameters_.sigma_gw_c);
  const double saw2_base = sq(baseImuParameters_.sigma_aw_c);

  // 3. Evaluate Gyro rotation Block-NIS against calibrated baseline covariance.
  double sumNisGyro = 0.0;
  int validGyro = 0;
  for (const auto& s : samples) {
    const Eigen::Matrix3d P_RR =
        s.dPdsigma[0].block<3, 3>(3, 3) * sg2_base +
        s.dPdsigma[1].block<3, 3>(3, 3) * sa2_base +
        s.dPdsigma[2].block<3, 3>(3, 3) * sgw2_base +
        s.dPdsigma[3].block<3, 3>(3, 3) * saw2_base;
    double nisG = 0.0;
    if (computeNormalizedMahalanobis<3>(s.error.segment<3>(3), P_RR, nisG)) {
      sumNisGyro += std::clamp(nisG, 0.0, cfg.max_edge_nis);
      ++validGyro;
    }
  }

  double targetAlphaGyro = 1.0;
  if (validGyro > 0) {
    diag.meanNisGyro = sumNisGyro / static_cast<double>(validGyro);
    const double adjustedNisG = std::max(1.0, diag.meanNisGyro - cfg.nis_deadband);
    targetAlphaGyro = std::clamp(std::sqrt(adjustedNisG), 1.0, cfg.max_gyro_scale);
  }

  // 4. Evaluate Accelerometer pos+vel Block-NIS using gyro-adjusted reference variance
  //    so pure gyro vibration does not falsely inflate sigma_a_c.
  const double sg2_ref = sq(baseImuParameters_.sigma_g_c * targetAlphaGyro);
  double sumNisAcc = 0.0;
  int validAcc = 0;
  for (const auto& s : samples) {
    const Eigen::Matrix<double, 15, 15> P_acc_ref =
        s.dPdsigma[0] * sg2_ref +
        s.dPdsigma[1] * sa2_base +
        s.dPdsigma[2] * sgw2_base +
        s.dPdsigma[3] * saw2_base;
    const Eigen::Matrix<double, 6, 6> P_pv = extractPvBlock(P_acc_ref);
    Eigen::Matrix<double, 6, 1> e_pv;
    e_pv.head<3>() = s.error.segment<3>(0);
    e_pv.tail<3>() = s.error.segment<3>(6);
    double nisA = 0.0;
    if (computeNormalizedMahalanobis<6>(e_pv, P_pv, nisA)) {
      sumNisAcc += std::clamp(nisA, 0.0, cfg.max_edge_nis);
      ++validAcc;
    }
  }

  double targetAlphaAcc = 1.0;
  if (validAcc > 0) {
    diag.meanNisAcc = sumNisAcc / static_cast<double>(validAcc);
    const double adjustedNisA = std::max(1.0, diag.meanNisAcc - cfg.nis_deadband);
    targetAlphaAcc = std::clamp(std::sqrt(adjustedNisA), 1.0, cfg.max_acc_scale);
  }

  diag.usedEdges = std::max(validGyro, validAcc);
  if (diag.usedEdges == 0) {
    diag.alphaGyro = alphaGyro_;
    diag.alphaAcc = alphaAcc_;
    diagnostics_ = diag;
    return diagnostics_;
  }

  // 5. Asymmetric EMA: fast attack on vibration spikes, slow recovery during calm motion.
  const double betaG = (targetAlphaGyro > alphaGyro_) ? cfg.ema_alpha_up : cfg.ema_alpha_down;
  const double betaA = (targetAlphaAcc > alphaAcc_) ? cfg.ema_alpha_up : cfg.ema_alpha_down;
  alphaGyro_ = std::clamp((1.0 - betaG) * alphaGyro_ + betaG * targetAlphaGyro,
                          1.0, cfg.max_gyro_scale);
  alphaAcc_ = std::clamp((1.0 - betaA) * alphaAcc_ + betaA * targetAlphaAcc,
                         1.0, cfg.max_acc_scale);

  refreshEffectiveParameters();
  diag.alphaGyro = alphaGyro_;
  diag.alphaAcc = alphaAcc_;
  diagnostics_ = diag;
  return diagnostics_;
}

}  // namespace okvis
