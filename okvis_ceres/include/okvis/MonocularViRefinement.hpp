// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <limits>

namespace okvis {

/// Local measurement-only uncertainty. Infinity means insufficient support.
struct MonocularViUncertainty {
  double relativeScale = std::numeric_limits<double>::infinity();
  double accBias = std::numeric_limits<double>::infinity();
};

/// Per-session scheduling, driven exclusively by sensor time.
class MonocularViRefinement {
 public:
  bool due(double timestamp) const;
  void update(double timestamp, const MonocularViUncertainty& measurement);
  bool holdAccBias() const { return holdAccBias_; }
  double depthWeight() const;
  bool allowDepthSeeds(double timestamp) const {
    return timestamp >= last_ && timestamp - last_ <= 0.6 && depthWeight() > 0.;
  }
  int pendingStage(double timestamp) const;
  void acceptStage() { ++completed_; }
  bool expandWindow(double timestamp) const;

 private:
  double start_ = -1.0;
  double last_ = -1.0;
  int completed_ = 0;
  int trustedBiasChecks_ = 0;
  bool holdAccBias_ = true;
  bool previousScaleSupported_ = false;
  MonocularViUncertainty uncertainty_;
};

}  // namespace okvis
