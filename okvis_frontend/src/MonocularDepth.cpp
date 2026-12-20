// SPDX-License-Identifier: BSD-3-Clause
#include "MonocularDepth.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <random>

namespace okvis {
namespace mde {
Alignment align(const std::vector<Eigen::Vector2d>& pairs, const Alignment& previous) {
  constexpr size_t minSupport = 12;
  if (pairs.size() < minSupport) return {};
  auto consensus = [&](const Alignment& model, std::vector<size_t>& inliers) {
    inliers.clear();
    for (size_t i = 0; i < pairs.size(); ++i) {
      const auto& p = pairs[i];
      if (std::abs(model.apply(p.x()) - p.y()) < .15 * p.y()) inliers.push_back(i);
    }
  };
  std::mt19937 gen(41);
  std::uniform_int_distribution<size_t> pick(0, pairs.size() - 1);
  std::vector<size_t> best, trial;
  for (int iteration = 0; iteration < 64; ++iteration) {
    const auto& a = pairs[pick(gen)];
    const auto& b = pairs[pick(gen)];
    if (std::abs(a.x() - b.x()) < .1 * std::max(a.x(), b.x())) continue;
    const double scale = (a.y() - b.y()) / (a.x() - b.x());
    if (!(scale > 0.)) continue;
    consensus({scale, a.y() - scale * a.x()}, trial);
    if (trial.size() > best.size()) best.swap(trial);
  }
  if (best.size() < minSupport || best.size() * 2 <= pairs.size()) return {};
  Eigen::Vector2d mean = Eigen::Vector2d::Zero();
  for (auto i : best) mean += pairs[i];
  mean /= double(best.size());
  double xx = 0., xy = 0.;
  for (auto i : best) {
    const Eigen::Vector2d d = pairs[i] - mean;
    xx += d.x() * d.x();
    xy += d.x() * d.y();
  }
  // A single-depth wall does not determine two affine parameters.
  if (xx <= .01 * best.size() * mean.x() * mean.x() || xy <= 0.) return {};
  Alignment fit{xy / xx, mean.y() - xy / xx * mean.x()};
  if (previous.scale > 0.) {
    Alignment smoothed{.7 * previous.scale + .3 * fit.scale, .7 * previous.shift + .3 * fit.shift};
    consensus(smoothed, trial);
    if (trial.size() >= .9 * best.size()) fit = smoothed;
  }
  consensus(fit, best);
  if (best.size() < minSupport || best.size() * 2 <= pairs.size()) return {};
  fit.minInput = fit.maxInput = pairs[best.front()].x();
  for (auto i : best) {
    fit.minInput = std::min(fit.minInput, pairs[i].x());
    fit.maxInput = std::max(fit.maxInput, pairs[i].x());
    const double e = fit.apply(pairs[i].x()) / pairs[i].y() - 1.;
    fit.scatter += e * e;
  }
  fit.scatter = std::sqrt(fit.scatter / best.size());
  return fit;
}

bool validate(const Alignment& fit, const std::vector<Eigen::Vector2d>& holdout) {
  if (!(fit.scale > 0.) || holdout.size() < 4) return false;
  size_t consistent = 0;
  for (const auto& p : holdout)
    if (std::abs(fit.apply(p.x()) - p.y()) < .2 * p.y()) ++consistent;
  return consistent * 2 > holdout.size();
}

DepthHint temporalHint(const cameras::CameraBase& camera, const kinematics::Transformation& T_CP,
                       const Eigen::Vector3d& previous, const Eigen::Vector2d& pixel,
                       double sigmaPixels, double rho, double scatter, double& variance) {
  // Transformation::operator*(Vector3d) treats its input as a direction.
  const Eigen::Vector3d rotated = T_CP.C() * previous;
  const Eigen::Vector3d predicted = rotated + T_CP.r();
  Eigen::Vector2d uv;
  Eigen::Matrix<double, 2, 3> J;
  if (!(rho > 0. && predicted.z() > .2 && sigmaPixels > 0.)
      || camera.project(predicted, &uv, &J) != cameras::ProjectionStatus::Successful
      || !J.allFinite() || !uv.allFinite()) return {};
  const double change = rho * predicted.z() - 1.;
  variance = .5 * (variance + change * change);
  if (!(variance <= .04)) return {};
  const double relSigma = std::hypot(.2, scatter);
  const Eigen::Vector2d sensitivity = J * rotated * relSigma;
  const Eigen::Matrix2d cov = Eigen::Matrix2d::Identity() * (4. + sigmaPixels * sigmaPixels)
      + sensitivity * sensitivity.transpose();
  const Eigen::Vector2d error = pixel - uv;
  if (!(error.dot(cov.ldlt().solve(error)) <= 9.21034)) return {};
  // Compare ordinal depths in the same camera frame, even during rotation.
  return {rho, rho * relSigma * std::exp(12.5 * variance), 1. / predicted.z()};
}
}  // namespace mde

void MonocularDepth::reset() {
  previous_.clear();
  previousTime_ = -1.;
  counter_ = 0;
  alignment_ = {};
}

std::vector<DepthHint> MonocularDepth::update(const ViSlamBackend& estimator,
                                              const MultiFrame& frame, size_t im) {
  if (counter_++ % stride_) return {};
  const double now = frame.timestamp().toSec();
  const bool contiguous = previousTime_ >= 0. && now > previousTime_ && now - previousTime_ <= maxGap_
      && (estimator.imuFrames().count(previousState_) || estimator.keyFrames().count(previousState_));
  previousTime_ = -1.;  // A failed inference breaks the temporal chain.
  if (!contiguous) {
    previous_.clear();
    alignment_ = {};
  }
  const auto raw = model_.predict(frame, im);
  if (raw.empty()) return {};
  const StateId state(frame.id());
  const kinematics::Transformation T_CW = (estimator.pose(state) * estimator.extrinsics(state, im)).inverse();
  const auto camera = frame.geometry(im);
  kinematics::Transformation T_CP = kinematics::Transformation::Identity();
  if (contiguous)
    T_CP = T_CW * estimator.pose(previousState_) * estimator.extrinsics(previousState_, im);
  previousState_ = state;
  previousTime_ = now;
  std::vector<Eigen::Vector2d> anchors, holdout;
  for (size_t k = 0; k < raw.size(); ++k) {
    const LandmarkId id(frame.landmarkId(im, k));
    if (!id.isInitialised() || !(raw[k] > 0.) || !frame.featureTrack(im, k).id) continue;
    ViSlamBackend::LandmarkEstimate landmark;
    if (!estimator.getLandmarkEstimate(id, landmark) || !landmark.isInitialised || landmark.quality <= .04
        || landmark.numObservations < 3 || std::abs(landmark.point.w()) < 1.e-10) continue;
    const Eigen::Vector4d p = T_CW * Eigen::Vector4d(landmark.point);
    Eigen::Vector2d pixel, projected;
    const double z = p.z() / p.w();
    if (!(z > .2 && z < 150.) || !frame.getKeypoint(im, k, pixel)
        || camera->projectHomogeneous(p, &projected) != cameras::ProjectionStatus::Successful
        || !((pixel - projected).squaredNorm() < 4.)) continue;
    auto& samples = frame.featureTrack(im, k).id % 4 == 0 ? holdout : anchors;
    samples.emplace_back(raw[k], 1. / z);
  }
  const auto fit = mde::align(anchors, alignment_);
  if (!mde::validate(fit, holdout)) {
    previous_.clear();
    alignment_ = {};
    LOG_EVERY_N(INFO, 50) << "MoGe skipped unreliable alignment, anchors=" << anchors.size()
                          << " holdout=" << holdout.size();
    return {};
  }
  std::vector<DepthHint> hints(raw.size());
  std::unordered_map<uint64_t, Sample> next;
  size_t accepted = 0;
  for (size_t k = 0; k < raw.size(); ++k) {
    const auto track = frame.featureTrack(im, k);
    const double rho = fit.apply(raw[k]);
    Eigen::Vector3d ray;
    Eigen::Vector2d pixel;
    double size;
    if (!track.id || frame.landmarkId(im, k) || raw[k] < fit.minInput || raw[k] > fit.maxInput
        || !(rho > 1./150. && rho < 5.)
        || !frame.getBackProjection(im, k, ray) || !ray.allFinite() || ray.z() < 1.e-6
        || !frame.getKeypoint(im, k, pixel) || !frame.getKeypointSize(im, k, size)) continue;
    auto& sample = next[track.id];
    sample = {ray / (rho * ray.z()), 0.};
    const auto old = previous_.find(track.id);
    if (old == previous_.end()) continue;
    sample.variance = old->second.variance;
    hints[k] = mde::temporalHint(*camera, T_CP, old->second.p, pixel, size / 8.,
                                 rho, fit.scatter, sample.variance);
    if (hints[k].inverse > 0.) ++accepted;
  }
  previous_ = std::move(next);
  alignment_ = fit;
  LOG_EVERY_N(INFO, 20) << "MoGe anchors=" << anchors.size() << " scale=" << fit.scale
      << " shift=" << fit.shift << " holdout=" << holdout.size() << " consistent=" << accepted;
  return hints;
}
}  // namespace okvis
