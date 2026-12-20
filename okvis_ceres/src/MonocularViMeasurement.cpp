// SPDX-License-Identifier: BSD-3-Clause
#include <okvis/ViSlamBackend.hpp>
#include "MonocularViUncertainty.hpp"

#include <Eigen/QR>
#include <algorithm>
#include <map>

namespace okvis {

MonocularViUncertainty ViSlamBackend::measureMonocularVi() {
  // Only contiguous, unfrozen states. Do not import pose graph links,
  // marginal priors, learned depth, or the bias anchor into this calculation.
  constexpr int maxStates = 12, maxTracks = 120;
  auto& problem = *realtimeGraph_.problem_;
  std::vector<const ViGraph::State*> states;
  for (auto it = realtimeGraph_.states_.rbegin();
       it != realtimeGraph_.states_.rend() && states.size() < maxStates; ++it) {
    const auto& state = it->second;
    if (!problem.HasParameterBlock(state.pose->parameters()) ||
        !problem.HasParameterBlock(state.speedAndBias->parameters()) ||
        problem.IsParameterBlockConstant(state.pose->parameters()) ||
        problem.IsParameterBlockConstant(state.speedAndBias->parameters()) ||
        problem.ParameterBlockTangentSize(state.speedAndBias->parameters()) != 9) break;
    states.push_back(&state);
  }
  const int n = int(states.size());
  if (n < 5) return {};
  std::reverse(states.begin(), states.end());
  if ((states.back()->timestamp - states.front()->timestamp).toSec() < 0.5) return {};

  using Observation = std::pair<int, ::ceres::ResidualBlockId>;
  std::map<LandmarkId, std::vector<Observation>> tracks;
  std::vector<Eigen::Vector3d> positions;
  const int cols = 15*n;
  int rows = 15*(n-1);
  Eigen::MatrixXd J = Eigen::MatrixXd::Zero(rows + maxTracks*(2*n-3), cols);
  double cost = 0.;
  for (int i = 0; i < n; ++i) {
    const auto& state = *states[i];
    positions.push_back(state.pose->estimate().r());
    for (const auto& obs : state.observations)
      tracks[obs.second.landmarkId].emplace_back(i, obs.second.residualBlockId);
    if (!i) continue;
    const auto& edge = state.previousImuLink;
    if (!edge.residualBlockId || !edge.errorTerm ||
        edge.errorTerm->t0() != states[i-1]->timestamp || edge.errorTerm->t1() != state.timestamp)
      return {};
    Eigen::Matrix<double,15,6,Eigen::RowMajor> p0, p1;
    Eigen::Matrix<double,15,9,Eigen::RowMajor> b0, b1;
    double* blocks[] = {p0.data(), b0.data(), p1.data(), b1.data()};
    if (!problem.EvaluateResidualBlock(edge.residualBlockId, true, &cost, nullptr, blocks))
      return {};
    J.block<15,30>(15*(i-1), 15*(i-1)) << p0, b0, p1, b1;
  }

  int used = 0;
  for (const auto& entry : tracks) {
    const int count = int(entry.second.size());
    if (count < 3 || count > n) continue;
    const auto& lm = realtimeGraph_.landmarks_.at(entry.first);
    if (!lm.hPoint->initialized() || !problem.HasParameterBlock(lm.hPoint->parameters()) ||
        problem.IsParameterBlockConstant(lm.hPoint->parameters()) ||
        problem.ParameterBlockTangentSize(lm.hPoint->parameters()) != 3)
      continue;
    // Eliminate each 3-DoF homogeneous landmark independently. The Ceres
    // tangent Jacobians already contain pixel whitening and robust weights.
    Eigen::MatrixXd point(2*count, 3);
    Eigen::MatrixXd poses = Eigen::MatrixXd::Zero(2*count, 6*count);
    for (int k = 0; k < count; ++k) {
      Eigen::Matrix<double,2,6,Eigen::RowMajor> pose;
      Eigen::Matrix<double,2,3,Eigen::RowMajor> xyz;
      double* blocks[] = {pose.data(), xyz.data(), nullptr};
      if (!problem.EvaluateResidualBlock(entry.second[k].second, true, &cost, nullptr, blocks))
        return {};
      point.middleRows<2>(2*k) = xyz;
      poses.block<2,6>(2*k,6*k) = pose;
    }
    if (!point.allFinite() || !poses.allFinite()) continue;
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(point);
    if (qr.setThreshold(1.e-7).rank() != 3) continue;
    poses.applyOnTheLeft(qr.householderQ().adjoint());
    const int reduced = 2*count-3;
    for (int k = 0; k < count; ++k)
      J.block(rows, 15*entry.second[k].first, reduced, 6) += poses.block(3, 6*k, reduced, 6);
    rows += reduced;
    if (++used == maxTracks) break;
  }
  if (used < 15) return {};
  return localViUncertainty(J.topRows(rows), positions);
}

}  // namespace okvis
