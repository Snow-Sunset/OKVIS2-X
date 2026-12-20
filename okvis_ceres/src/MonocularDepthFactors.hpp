// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <ceres/problem.h>
#include <ceres/cost_function.h>
#include <ceres/loss_function.h>
#include <Eigen/Core>
#include <memory>
#include <set>
#include <vector>

namespace okvis {
struct MonocularDepthPrior;

/// Scoped to a single joint solve. The realtime graph does not own costs/losses.
class MonocularDepthFactors {
 public:
  explicit MonocularDepthFactors(::ceres::Problem& problem) : problem_(problem) {}
  ~MonocularDepthFactors();
  void add(const MonocularDepthPrior& prior, double* pose, double* extrinsics,
           double* point, bool ordinal);
  bool keepInSchurComplement(double* point) const { return retained_.count(point); }
  size_t numPairs() const { return retained_.size(); }
  size_t numPriors() const { return entries_.size(); }

 private:
  struct Entry {
    const MonocularDepthPrior* prior;
    double* point;
  };
  ::ceres::Problem& problem_;
  std::vector<Entry> entries_;
  std::set<double*> retained_;
  std::vector<std::unique_ptr<::ceres::CostFunction>> costs_;
  std::vector<::ceres::ResidualBlockId> ids_;
  ::ceres::CauchyLoss loss_{1.0};
};
}  // namespace okvis
