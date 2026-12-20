// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "MogeInference.hpp"
#include <okvis/ViSlamBackend.hpp>
#include <unordered_map>

namespace okvis {

struct DepthHint {
  double inverse = 0., sigma = 0., previous = 0.;
};

namespace mde {
struct Alignment {
  double scale = 0., shift = 0., scatter = 0.;
  double minInput = 0., maxInput = 0.;
  double apply(double x) const { return scale * x + shift; }
};
/// Each correspondence is (network inverse Z, geometric inverse Z).
Alignment align(const std::vector<Eigen::Vector2d>& pairs, const Alignment& previous);
/// Require support on held-out tracks. They are never reused as measurements.
bool validate(const Alignment& fit, const std::vector<Eigen::Vector2d>& holdout);
/// Project a *point*, including camera translation, and gate only the network prediction.
DepthHint temporalHint(const cameras::CameraBase& camera, const kinematics::Transformation& T_CP,
                       const Eigen::Vector3d& previous, const Eigen::Vector2d& pixel,
                       double sigmaPixels, double rho, double scatter, double& variance);
}  // namespace mde

class MonocularDepth {
 public:
  explicit MonocularDepth(const FrontendParameters& parameters)
      : model_(parameters.moge_model, parameters.moge_tokens),
        stride_(parameters.moge_stride), maxGap_(parameters.track_max_gap) {}
  void reset();
  std::vector<DepthHint> update(const ViSlamBackend& estimator, const MultiFrame& frame, size_t im);

 private:
  MogeInference model_;
  int stride_;
  double maxGap_;
  uint64_t counter_ = 0;
  double previousTime_ = -1.;
  StateId previousState_;
  mde::Alignment alignment_;
  struct Sample {
    Eigen::Vector3d p;
    double variance;
  };
  std::unordered_map<uint64_t, Sample> previous_;
};
}  // namespace okvis
