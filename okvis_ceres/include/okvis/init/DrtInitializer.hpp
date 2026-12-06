// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <okvis/Time.hpp>
#include <okvis/ceres/ImuPreintegrator.hpp>
#include <okvis/kinematics/Transformation.hpp>

namespace okvis {
namespace init {

enum class DrtInitMode {
  StrictParity,  ///< Official DRT-l parity: cam0 only, b_a = 0, no stereo rescue.
  Production     ///< Deployment mode: uses a0/g0/static priors, robust weights, stereo scale rescue.
};

enum class DrtFailureReason {
  None,
  InsufficientFrames,
  InsufficientTracks,
  InsufficientImuCoverage,
  GbeFailed,
  DegenerateTranslation,
  InvalidDepthSign,
  IllConditionedAlignment,
  InvalidScale,
  InvalidGravity
};

std::string toString(DrtFailureReason reason);

/// \brief Single feature observation in a camera frame.
struct FeatureObservation {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  size_t frameIdx = 0;         ///< Index into the initialization window [0, N-1].
  size_t keypointIdx = 0;      ///< Keypoint index in MultiFrame (for downstream lookup).
  Eigen::Vector3d bearing = Eigen::Vector3d::UnitZ();  ///< Unit bearing ray in camera frame.
  Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
  double keypointSize = 1.0;
};

/// \brief Multi-frame feature track observed in reference camera (cam0) and optionally cam1.
struct FeatureTrackData {
  uint64_t trackId = 0;
  std::vector<FeatureObservation> cam0Obs;
  std::vector<FeatureObservation> cam1Obs;  ///< Optional stereo right-camera observations.
};

struct DrtInitConfig {
  DrtInitMode mode = DrtInitMode::Production;
  size_t minFrames = 6;
  size_t minTracks = 15;
  size_t minTrackLength = 3;

  // GBE parameters
  double gbeCauchyScale = 0.01;
  double gbeReintegrateThreshold = 1.0e-3;  ///< rad/s; triggers 2nd GBE pass.
  int gbeMaxIterations = 25;
  double maxGyroBiasNorm = 0.5;             ///< rad/s sanity bound.

  // LiGT parameters
  double minBaseParallaxRad = 0.005;        ///< ~0.29 deg minimum base-view parallax.
  double maxEigenRatio = 0.25;              ///< lambda_0 / lambda_1 degeneracy gate.
  double minPositiveDepthRatio = 0.6;

  // Alignment parameters
  double minScale = 0.05;
  double maxScale = 200.0;
  double maxAlignmentCond = 1.0e6;
  int gravityRefineIterations = 4;
  bool allowStereoScaleRescue = true;
  bool enableZupt = true;
  double zuptVelSigma = 0.02;               ///< m/s; ZUPT zero-velocity std in linear alignment.
};

struct DrtInitInput {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  std::vector<Time> timestamps;                         ///< Size N.
  std::vector<ceres::ImuPreintegrator> preintegrations; ///< Size N-1, adjacent [i, i+1].
  std::vector<FeatureTrackData> tracks;                 ///< Outlier-filtered tracks.
  kinematics::Transformation T_SC0 = kinematics::Transformation::Identity();
  bool hasStereo = false;
  kinematics::Transformation T_SC1 = kinematics::Transformation::Identity();
  double gravityMagnitude = 9.81007;

  // Optional initial bias / static anchor seeds (ignored in StrictParity mode).
  Eigen::Vector3d initialBg = Eigen::Vector3d::Zero();
  Eigen::Vector3d initialBa = Eigen::Vector3d::Zero();
  bool hasStaticBgPrior = false;
  double staticBgSigma = 0.01;
  std::vector<bool> staticFrames;  ///< Optional size-N ZUPT flags (verified stationary frames).
};

struct DrtInitResult {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  bool success = false;
  DrtFailureReason failureReason = DrtFailureReason::None;
  bool usedStereoScaleRescue = false;

  std::vector<Time> timestamps;
  std::vector<kinematics::Transformation> T_WS;  ///< Gravity-aligned poses, p_WS[0] = 0.
  std::vector<Eigen::Vector3d> v_W;              ///< Velocities in OKVIS world frame W.
  Eigen::Vector3d b_g = Eigen::Vector3d::Zero();
  Eigen::Vector3d b_a = Eigen::Vector3d::Zero();
  Eigen::Vector3d g_S0 = Eigen::Vector3d::Zero(); ///< Gravity in frame S0 before world alignment.
  double scale = 1.0;

  // Diagnostics
  double ligtEigenRatio = 1.0;
  double positiveDepthRatio = 0.0;
  double alignmentConditionNumber = 0.0;
  int gbePasses = 0;

  // Re-integrated preintegrations at final (b_g, b_a).
  std::vector<ceres::ImuPreintegrator> preintegrations;
};

/// \brief Rotation-translation-decoupled visual-inertial initializer (DRT-l: GBE + LiGT +
///        Linear VI Alignment with gravity magnitude constraint and optional stereo scale rescue).
class DrtInitializer {
 public:
  explicit DrtInitializer(const DrtInitConfig& config = DrtInitConfig{});

  DrtInitResult solve(const DrtInitInput& input) const;

  /// \brief Compute rotation R_W_S0 mapping gravity vector g_S0 to [0, 0, +|g|]^T
  ///        with zero initial yaw around world Z.
  static Eigen::Matrix3d gravityAlignmentRotation(const Eigen::Vector3d& g_S0);

 private:
  bool estimateGyroBias(const DrtInitInput& input,
                        std::vector<ceres::ImuPreintegrator>& preints,
                        Eigen::Vector3d& bg,
                        int& passes) const;

  bool solveLiGT(const DrtInitInput& input,
                 const std::vector<Eigen::Matrix3d>& R_S0_Si,
                 std::vector<Eigen::Vector3d>& p_C_unscaled,
                 double& eigenRatio,
                 double& positiveDepthRatio,
                 DrtFailureReason& failureReason) const;

  bool estimateStereoScale(const DrtInitInput& input,
                           const std::vector<Eigen::Matrix3d>& R_S0_Si,
                           const std::vector<Eigen::Vector3d>& p_C_unscaled,
                           double& stereoScale) const;

  bool linearAlignment(const DrtInitInput& input,
                       const std::vector<ceres::ImuPreintegrator>& preints,
                       const std::vector<Eigen::Matrix3d>& R_S0_Si,
                       const std::vector<Eigen::Vector3d>& p_C_unscaled,
                       bool fixScale,
                       double& scale,
                       std::vector<Eigen::Vector3d>& v_S0,
                       Eigen::Vector3d& g_S0,
                       double& conditionNumber) const;

  DrtInitConfig config_;
};

}  // namespace init
}  // namespace okvis
