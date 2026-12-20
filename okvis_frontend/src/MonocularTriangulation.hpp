// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <okvis/FrameTypedefs.hpp>
#include <okvis/cameras/CameraBase.hpp>
#include <memory>
#include <vector>

namespace okvis::triangulation {

/// A temporally verified observation. Camera poses are fixed during point refinement.
struct MonocularView {
  KeypointIdentifier key;
  std::shared_ptr<const cameras::CameraBase> camera;
  Eigen::Vector3d center;
  Eigen::Matrix3d R_CW;
  Eigen::Vector3d direction;  ///< Unit world bearing.
  Eigen::Vector2d pixel;
  double sigmaPixels;
  double focalLength;
  bool rotationOnly;
};

struct MonocularTrack {
  LandmarkId landmark;
  bool conflicting = false;
  std::vector<MonocularView> views;  ///< Current view first, then distinct historical frames.
};

/// On success, inliers contains indices into track.views, including the current view.
bool triangulateMonocular(const MonocularTrack& track, Eigen::Vector4d& point,
                          std::vector<size_t>& inliers);

/// CPU-only test of the current pixel against a point inferred from older views.
/// The pose covariance is conditional on the current frame's mature map matches.
class MotionFilter {
 public:
  void addPoseInlier(const cameras::CameraBase& camera, const Eigen::Vector3d& p_C,
                     const Eigen::Vector2d& measured, double sigma);
  bool prepare();
  bool inconsistent(const MonocularTrack& track) const;

 private:
  using Matrix6 = Eigen::Matrix<double, 6, 6>;
  Matrix6 information_ = Matrix6::Zero(), covariance_ = Matrix6::Zero();
  size_t count_ = 0;
  double cost_ = 0.;
  bool ready_ = false;
};

/// Only a weak, low-parallax seed. Never bypasses failed high-parallax geometry.
enum class DepthUse { Reject, PredictOnly, Seed };
DepthUse seedFromInverseDepth(const MonocularTrack& track, double inverseDepth,
                          Eigen::Vector4d& point, std::vector<size_t>& inliers);

}  // namespace okvis::triangulation
