// SPDX-License-Identifier: BSD-3-Clause
#include "../src/MonocularDepthFactors.hpp"
#include <okvis/ViSlamBackend.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}
}  // namespace

int main() {
  try {
    ceres::Problem::Options options;
    options.cost_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem problem(options);
    double pose[] = {0., 0., 1., 0., 0., 0., 1.};
    double extrinsics[] = {0., 0., .5, 0., 0., 0., 1.};
    double a[] = {0., 0., 7., 2.}, b[] = {0., 0., 5.5, 1.};
    okvis::MonocularDepthPrior near{{1,0,1}, okvis::LandmarkId(1), .5, .1, .6, {10,10}};
    okvis::MonocularDepthPrior far{{1,0,2}, okvis::LandmarkId(2), .25, .1, .3, {20,25}};
    auto residuals = [&]() {
      ceres::Problem::EvaluateOptions evaluate;
      evaluate.apply_loss_function = false;
      double cost;
      std::vector<double> values;
      check(problem.Evaluate(evaluate, &cost, &values, nullptr, nullptr), "Cannot evaluate priors");
      return values;
    };
    {
      okvis::MonocularDepthFactors factors(problem);
      factors.add(near, pose, extrinsics, a, true);
      factors.add(far, pose, extrinsics, b, true);
      check(factors.numPairs() == 1 && factors.keepInSchurComplement(b),
            "Ordinal constraint violates Schur independence");
      const auto r = residuals();
      check(r.size() == 3 && r[0] == 0. && r[1] == 0. && r[2] == 0.,
            "Invalid projection of homogeneous points to camera Z");
      a[2] = 13.;
      const auto reversed = residuals();
      check(std::abs(reversed[0] + 3.) < 1.e-8 && reversed[2] > 0.,
            "Inverse-depth residual or ordinal sign incorrect");
      a[2] = 1.;
      const auto behind = residuals();
      check(behind[0] == 0. && behind[2] == 0., "Behind-camera point retained depth information");
      a[3] = 0.;
      const auto infinite = residuals();
      check(infinite[0] == 0. && infinite[2] == 0., "Point at infinity retained depth information");
      a[3] = 2.;
      a[2] = 7.;
    }
    check(problem.NumResidualBlocks() == 0, "Learned factor survived a realtime solve");
    far.previousInverseDepth = .8;
    okvis::MonocularDepthFactors factors(problem);
    factors.add(near, pose, extrinsics, a, true);
    factors.add(far, pose, extrinsics, b, true);
    check(factors.numPairs() == 0, "Unstable temporal ordering created a constraint");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
