// SPDX-License-Identifier: BSD-3-Clause
#include <okvis/TemporalMatching.hpp>
#include <opengv/relative_pose/CentralRelativeAdapter.hpp>
#include <opengv/sac/Ransac.hpp>
#include <opengv/sac_problems/relative_pose/CentralRelativePoseSacProblem.hpp>
#include <opengv/sac_problems/relative_pose/RotationOnlySacProblem.hpp>
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace okvis {
std::vector<TemporalPair> temporalTrackPairs(const MultiFrame& previous,
    const MultiFrame& current, size_t camera, int minimumLength) {
  std::unordered_map<uint64_t, size_t> indices;
  const size_t duplicate = previous.numKeypoints(camera);
  indices.reserve(duplicate);
  for (size_t k = 0; k < duplicate; ++k) {
    const auto track = previous.featureTrack(camera, k);
    if (!track.id) continue;
    const auto [it, inserted] = indices.emplace(track.id, k);
    if (!inserted) it->second = duplicate;
  }
  std::vector<TemporalPair> pairs;
  std::unordered_set<uint64_t> used;
  used.reserve(current.numKeypoints(camera));
  for (size_t k = 0; k < current.numKeypoints(camera); ++k) {
    const auto track = current.featureTrack(camera, k);
    if (!track.mature(minimumLength)) continue;
    const auto old = indices.find(track.id);
    if (old == indices.end() || old->second == duplicate
        || !used.insert(track.id).second) continue;
    pairs.push_back({old->second, k});
  }
  return pairs;
}

double temporalPredictionGate(std::vector<double> errors, double fallback) {
  if (errors.size() < 20) return fallback;
  auto median = errors.begin() + errors.size() / 2;
  std::nth_element(errors.begin(), median, errors.end());
  // A common large innovation can signal pose error. Let pose recovery
  // handle that case instead of discarding the observations it needs.
  const double typicalError = *median;
  if (typicalError > 4.) return fallback;
  return std::min(fallback, std::max(6., 4. * typicalError));
}

std::vector<bool> temporalRansac(const MultiFrame& previous, const MultiFrame& current,
    size_t camera, const std::vector<TemporalPair>& pairs, double angularThreshold,
    bool* rotationOnly) {
  *rotationOnly = true;
  std::vector<bool> inliers(pairs.size(), false);
  opengv::bearingVectors_t a, b;
  std::vector<size_t> indices;
  for (size_t i = 0; i < pairs.size(); ++i) {
    Eigen::Vector3d rayA, rayB;
    if (!previous.getBackProjection(camera, pairs[i].previous, rayA)
        || !current.getBackProjection(camera, pairs[i].current, rayB)
        || !rayA.allFinite() || !rayB.allFinite()
        || rayA.norm() < 1.e-12 || rayB.norm() < 1.e-12) continue;
    a.push_back(rayA.normalized()); b.push_back(rayB.normalized()); indices.push_back(i);
  }
  if (indices.size() < 8) return inliers;
  opengv::relative_pose::CentralRelativeAdapter adapter(a, b);
  using Rotation = opengv::sac_problems::relative_pose::RotationOnlySacProblem;
  opengv::sac::Ransac<Rotation> rotation;
  rotation.sac_model_ = std::make_shared<Rotation>(adapter, false);
  rotation.threshold_ = 1.0 - std::cos(angularThreshold);
  rotation.max_iterations_ = 100;
  const bool haveRotation = rotation.computeModel();
  const size_t rotationCount = haveRotation ? rotation.inliers_.size() : 0;
  // A rotation explaining over 80% of the rays wins regardless of the relative-pose result.
  if (rotationCount >= 8 && double(rotationCount) / indices.size() > .8) {
    for (const auto index : rotation.inliers_) inliers.at(indices.at(size_t(index))) = true;
    return inliers;
  }
  using Relative = opengv::sac_problems::relative_pose::CentralRelativePoseSacProblem;
  opengv::sac::Ransac<Relative> relative;
  relative.sac_model_ = std::make_shared<Relative>(adapter, Relative::STEWENIUS, false);
  relative.threshold_ = 2.0 * (1.0 - std::cos(angularThreshold));
  relative.max_iterations_ = 100;
  const bool haveRelative = relative.computeModel();
  const size_t relativeCount = haveRelative ? relative.inliers_.size() : 0;
  const bool useRotation = rotationCount >= 8 && rotationCount >= relativeCount;
  const auto& selected = useRotation ? rotation.inliers_ : relative.inliers_;
  if ((!useRotation && !haveRelative) || selected.size() < 8
      || selected.size() * 2 < indices.size()) return inliers;
  *rotationOnly = useRotation;
  for (const auto index : selected) inliers.at(indices.at(size_t(index))) = true;
  return inliers;
}
}  // namespace okvis
