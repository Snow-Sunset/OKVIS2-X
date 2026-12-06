/**
 * OKVIS2-X - Open Keyframe-based Visual-Inertial SLAM Configurable with Dense
 * Depth or LiDAR, and GNSS
 *
 * SPDX-License-Identifier: BSD-3-Clause, see LICENESE file for details
 */

/**
 * @file AdaptiveImuNoiseEstimator.hpp
 * @brief Sliding-window Block-NIS adaptive IMU noise covariance estimator.
 */

#ifndef INCLUDE_OKVIS_ADAPTIVEIMUNOISEESTIMATOR_HPP_
#define INCLUDE_OKVIS_ADAPTIVEIMUNOISEESTIMATOR_HPP_

#include <array>
#include <vector>

#include <Eigen/Core>
#include <Eigen/StdVector>

#include <okvis/Parameters.hpp>

namespace okvis {

/**
 * @brief Online Block-NIS adaptive IMU white-noise estimator (IAE + asymmetric EMA).
 *
 * Evaluates unwhitened IMU residuals against calibrated baseline covariance sensitivities
 * dP/d(sigma_j^2) over a sliding window of active realtime-graph IMU links. Produces bounded
 * scale multipliers (alpha_g, alpha_a) >= 1.0 applied exclusively to (sigma_g_c, sigma_a_c),
 * while keeping calibrated values as strict lower bounds and leaving bias random walks
 * (sigma_gw_c, sigma_aw_c) untouched.
 */
class AdaptiveImuNoiseEstimator {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  /// \brief Residual and cached covariance sensitivities from one active ImuError link.
  struct EdgeSample {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Matrix<double, 15, 1> error = Eigen::Matrix<double, 15, 1>::Zero();
    std::array<Eigen::Matrix<double, 15, 15>, 4> dPdsigma{};
  };

  /// \brief Per-update telemetry snapshot.
  struct Diagnostics {
    double alphaGyro = 1.0;
    double alphaAcc = 1.0;
    double meanNisGyro = 0.0;
    double meanNisAcc = 0.0;
    double trackingQuality = 0.0;
    int visualObservations = 0;
    int usedEdges = 0;
    bool warmupActive = true;
    bool visuallyGated = false;
  };

  AdaptiveImuNoiseEstimator() = default;

  /// \brief Configure with calibrated baseline IMU parameters (resets runtime state).
  void configure(const ImuParameters& baseImuParameters);

  /// \brief Reset dynamic multipliers and frame counters back to baseline.
  void reset();

  /// \brief Whether adaptive IMU noise scaling is configured and enabled.
  bool isEnabled() const {
    return configured_ && baseImuParameters_.use && baseImuParameters_.adaptive_noise.enabled;
  }

  /// \brief Configured sliding-window edge count.
  int windowSize() const {
    return baseImuParameters_.adaptive_noise.window_size;
  }

  /// \brief Whether to also refresh the newest active IMU edge in realtimeGraph_.
  bool updateNewestFactor() const {
    return baseImuParameters_.adaptive_noise.update_newest_factor;
  }

  /// \brief Immutable calibrated baseline IMU parameters.
  const ImuParameters& baseImuParameters() const {
    return baseImuParameters_;
  }

  /// \brief Current effective IMU parameters (baseline * [alpha_g, alpha_a]).
  const ImuParameters& effectiveImuParameters() const {
    return effectiveImuParameters_;
  }

  /// \brief Most recent diagnostics snapshot.
  const Diagnostics& diagnostics() const {
    return diagnostics_;
  }

  /**
   * @brief Update adaptive multipliers from recent active IMU edge samples.
   * @param[in] samples Unwhitened residual + dPdsigma samples from active realtime IMU edges.
   * @param[in] trackingQuality Visual tracking quality in [0, 1] of the newest frame.
   * @param[in] visualObservations Number of visual observations on the newest frame.
   * @return Updated diagnostics snapshot.
   */
  Diagnostics update(
      const std::vector<EdgeSample, Eigen::aligned_allocator<EdgeSample>>& samples,
      double trackingQuality,
      int visualObservations);

 private:
  void refreshEffectiveParameters();

  bool configured_ = false;
  ImuParameters baseImuParameters_{};
  ImuParameters effectiveImuParameters_{};
  double alphaGyro_ = 1.0;
  double alphaAcc_ = 1.0;
  int postInitFrames_ = 0;
  Diagnostics diagnostics_{};
};

}  // namespace okvis

#endif  // INCLUDE_OKVIS_ADAPTIVEIMUNOISEESTIMATOR_HPP_
