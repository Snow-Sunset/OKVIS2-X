// SPDX-License-Identifier: BSD-3-Clause
#include "../src/MonocularViUncertainty.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void checkUncertainty() {
  std::vector<Eigen::Vector3d> p{{-1.,0.,0.},{0.,0.,0.},{1.,0.,0.}};
  Eigen::MatrixXd J = Eigen::MatrixXd::Identity(45,45);
  J(43,43) = 0.25;
  auto m = okvis::localViUncertainty(J,p);
  check(std::abs(m.relativeScale - std::sqrt(0.5)) < 1.e-10, "wrong relative scale sigma");
  check(std::abs(m.accBias - 4.) < 1.e-10, "wrong weakest bias sigma");

  // Translation and yaw are gauges, neither should reduce relative scale confidence.
  Eigen::VectorXd gauge = Eigen::VectorXd::Zero(45);
  gauge[0] = gauge[15] = gauge[30] = 1.;
  J -= gauge*gauge.transpose()/gauge.squaredNorm();
  gauge.setZero();
  gauge[1] = -1.;
  gauge[31] = 1.;
  gauge[5] = gauge[20] = gauge[35] = 1.;
  J -= gauge*gauge.transpose()/gauge.squaredNorm();
  for (auto& pos : p) pos += Eigen::Vector3d(1000., 200., -1.);
  m = okvis::localViUncertainty(J,p);
  check(std::abs(m.relativeScale - std::sqrt(0.5)) < 1.e-9, "sensitive to gauge freedom");

  // Remove the remaining scale direction, leaving bias observable.
  gauge.setZero();
  gauge[0] = -1.;
  gauge[30] = 1.;
  J -= gauge*gauge.transpose()/gauge.squaredNorm();
  m = okvis::localViUncertainty(J,p);
  check(std::isinf(m.relativeScale) && std::abs(m.accBias - 4.) < 1.e-9,
        "null scale treated as certain or contaminated bias");
  J.setIdentity();
  J.col(44).setZero();
  m = okvis::localViUncertainty(J,p);
  check(std::isinf(m.accBias) && std::isfinite(m.relativeScale), "unobservable bias");
  J.setIdentity();
  J.col(44) = J.col(30) - J.col(0);
  m = okvis::localViUncertainty(J,p);
  check(std::isinf(m.accBias) && std::isinf(m.relativeScale), "coupled bias and scale nullspace");
  J.setIdentity();
  J(0,0) = std::numeric_limits<double>::quiet_NaN();
  check(std::isinf(okvis::localViUncertainty(J,p).relativeScale), "invalid input accepted");
  J.setIdentity();
  for (auto& pos : p) pos.setZero();
  check(std::isinf(okvis::localViUncertainty(J,p).relativeScale), "pure rotation implies scale");
}

void checkSchedule() {
  okvis::MonocularViRefinement policy;
  check(policy.due(12.) && !policy.allowDepthSeeds(12.), "uninitialised policy");
  policy.update(12., {0.12, 0.1});
  check(policy.holdAccBias() && policy.depthWeight() == 0., "single window trusted");
  check(!policy.due(12.4) && policy.due(12.5), "wrong sampling interval");
  policy.update(12.5, {0.125, 0.1});
  check(!policy.holdAccBias() && std::abs(policy.depthWeight() - 0.5) < 1.e-9,
        "invalid confidence or bias release");
  check(policy.allowDepthSeeds(12.7) && !policy.allowDepthSeeds(13.2), "stale measurement");
  policy.update(13., {0.02, 0.18});
  check(!policy.holdAccBias() && policy.depthWeight() == 1., "bias hysteresis");
  policy.update(13.5, {0.2, 0.21});
  check(policy.holdAccBias() && !policy.allowDepthSeeds(13.6), "unsafe window");
  check(!policy.expandWindow(14.) && policy.expandWindow(15.1), "early window growth");
  policy.update(17., {});
  check(policy.pendingStage(17.) == 0, "refinement on weak window");
  policy.update(18., {0.1, 0.5});
  check(policy.pendingStage(18.) == 1, "delayed first stage");
  policy.acceptStage();
  check(!policy.pendingStage(19.) && !policy.expandWindow(19.), "repeated first stage");
  policy.update(27., {0.1, 0.5});
  check(policy.pendingStage(27.) == 2 && !policy.allowDepthSeeds(27.), "second stage or gap");
  policy.acceptStage();
  check(!policy.pendingStage(28.) && !policy.expandWindow(28.), "second stage repeated");
  policy.update(28., {0.1, 0.1});
  policy.update(30., {0.1, 0.1});
  check(policy.holdAccBias(), "bias released across a gap");
  policy = {};
  policy.update(0., {});
  policy.update(15., {0.1, 1.});
  check(policy.pendingStage(15.) == 2, "expired first stage blocked the second");
}
}  // namespace

int main() {
  try {
    checkUncertainty();
    checkSchedule();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
