// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <ceres/problem.h>
#include <ceres/solver.h>
#include <memory>
#include <string_view>

namespace okvis::root {
// The graph retains ownership of the cost functions and manifolds. All
// nonlinear iterations run on private values until an accepted solve commits.
class Solver {
 public:
  struct Timings {
    double cudaProjection = 0., landmarkQr = 0., reducedSolve = 0., backSubstitution = 0.;
  };
  const Timings& timings() const;
  Solver();
  ~Solver();
  static bool enabled(bool global);
  bool solve(::ceres::Problem& problem, const ::ceres::Solver::Options& options,
             bool global, ::ceres::Solver::Summary& summary);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace okvis::root
