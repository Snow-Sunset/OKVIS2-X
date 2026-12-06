// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <okvis/Time.hpp>
#include <okvis/ceres/ImuPreintegrator.hpp>
#include <okvis/init/DrtInitializer.hpp>
#include <okvis/kinematics/Transformation.hpp>

namespace okvis {
namespace init {

enum class BiasObservabilityLevel {
  Rejected,         ///< L3: Residuals, scale, or b_g observability failed.
  PoseAndGyroOnly,  ///< L2: Pose, scale, and b_g trusted; b_a weakly observable (reverted to a0).
  FullTrust         ///< L1: Pose, scale, b_g, and b_a all well-observed and trusted.
};

std::string toString(BiasObservabilityLevel level);

struct TriangulatedLandmark {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  uint64_t trackId = 0;
  Eigen::Vector3d point_W = Eigen::Vector3d::Zero();
  std::vector<FeatureObservation> cam0Inliers;
  std::vector<FeatureObservation> cam1Inliers;
};

struct ShortWindowRefineConfig {
  int maxIterationsPerPass = 20;
  double maxSolverTimeSec = 0.05;
  int maxOuterReintegratePasses = 2;

  double reintegrateBgThreshold = 1.0e-3;   ///< rad/s
  double reintegrateBaThreshold = 2.0e-2;   ///< m/s^2

  double bearingSigmaRad = 1.5e-3;          ///< ~1.5 px at f=1000
  double huberDelta = 2.5;                  ///< Normalized pixel/angular Huber threshold
  double inlierReprojThresholdRad = 4.0e-3; ///< ~4 px at f=1000

  // Residual acceptance gates
  size_t minInlierLandmarks = 15;
  size_t maxLandmarks = 180;                ///< Cap landmarks in BA/Schur to bound init latency.
  double maxMedianReprojRad = 2.5e-3;
  double maxMeanImuNormalizedChi2 = 25.0;   ///< Whitened IMU residual^2 / 9

  // Measurement-only Schur-complement observability thresholds (posterior 1-sigma upper bound)
  double maxGyroBiasPosteriorSigma = 0.02;  ///< rad/s
  double maxAccBiasPosteriorSigma = 0.15;   ///< m/s^2

  // Sanity bounds
  double maxGyroBiasNorm = 0.5;             ///< rad/s
  double maxAccBiasNorm = 2.0;              ///< m/s^2

  // Visual + IMU Zero-Velocity Update (ZUPT) constraint settings
  bool enableZupt = true;
  double zuptVelSigma = 0.02;               ///< m/s; zero-velocity residual std on stationary frames.
  double zuptPosSigma = 0.005;              ///< m; zero-relative-translation std on stationary intervals.
  double zuptRotSigma = 0.002;              ///< rad; zero-relative-rotation (ZARU) std on stationary intervals.
  double zuptHuberDelta = 3.0;              ///< Robust Huber threshold on ZUPT residuals.
};

struct ShortWindowRefineInput {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  std::vector<Time> timestamps;
  std::vector<kinematics::Transformation> initialT_WS;
  std::vector<Eigen::Vector3d> initialV_W;
  Eigen::Vector3d initialBg = Eigen::Vector3d::Zero();
  Eigen::Vector3d initialBa = Eigen::Vector3d::Zero();
  std::vector<ceres::ImuPreintegrator> preintegrations;
  std::vector<FeatureTrackData> tracks;

  kinematics::Transformation T_SC0 = kinematics::Transformation::Identity();
  bool hasStereo = false;
  kinematics::Transformation T_SC1 = kinematics::Transformation::Identity();
  double gravityMagnitude = 9.81007;

  // Physical priors (from calibration or stationary phase — never from DRT-l linear output).
  bool useBgPrior = true;
  Eigen::Vector3d bgPriorMean = Eigen::Vector3d::Zero();
  double bgPriorSigma = 0.05;

  bool useBaPrior = true;
  Eigen::Vector3d baPriorMean = Eigen::Vector3d::Zero();
  double baPriorSigma = 0.1;

  bool isStaticAnchor = false;
  double staticVelSigma = 0.05;

  // Dual visual+IMU verified stationary indicators for ZUPT constraints.
  std::vector<bool> zuptFrames;     ///< Optional size-N: enforce v_i = 0.
  std::vector<bool> zuptIntervals;  ///< Optional size-(N-1): enforce T_{WS_i} = T_{WS_{i+1}}.
};

struct ShortWindowRefineResult {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  bool success = false;
  BiasObservabilityLevel observability = BiasObservabilityLevel::Rejected;
  std::string failureDetail;

  std::vector<Time> timestamps;
  std::vector<kinematics::Transformation> T_WS;
  std::vector<Eigen::Vector3d> v_W;
  Eigen::Vector3d b_g = Eigen::Vector3d::Zero();
  Eigen::Vector3d b_a = Eigen::Vector3d::Zero();
  std::vector<ceres::ImuPreintegrator> preintegrations;
  std::vector<TriangulatedLandmark> landmarks;

  // Diagnostics
  double medianReprojRad = 0.0;
  double meanImuChi2 = 0.0;
  double gyroBiasWorstSigma = 0.0;
  double accBiasWorstSigma = 0.0;
  int outerPasses = 0;
  size_t zuptFrameCount = 0;
  size_t zuptIntervalCount = 0;
};

/// \brief Standalone short-window tightly-coupled visual-inertial refiner with shared
///        (b_g, b_a), stereo reprojection support, outer-loop explicit re-preintegration,
///        and measurement-only Schur-complement L1/L2/L3 bias observability gating.
class ShortWindowViRefiner {
 public:
  explicit ShortWindowViRefiner(
      const ShortWindowRefineConfig& config = ShortWindowRefineConfig{});

  ShortWindowRefineResult refine(const ShortWindowRefineInput& input) const;

 private:
  ShortWindowRefineConfig config_;
};

}  // namespace init
}  // namespace okvis
