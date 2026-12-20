// SPDX-License-Identifier: BSD-3-Clause
#include "MonocularTriangulation.hpp"
#include <okvis/triangulation/stereo_triangulation.hpp>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <limits>

namespace okvis::triangulation {
namespace {
constexpr double kMinDepth = 0.2;
constexpr double kMaxErrorPixels = 4.0;

bool project(const MonocularView& view, const Eigen::Vector3d& point,
             Eigen::Vector2d& error, Eigen::Matrix<double, 2, 3>* jacobian = nullptr) {
  const Eigen::Vector3d p = view.R_CW * (point - view.center);
  if (!p.allFinite() || p.z() < kMinDepth) return false;
  Eigen::Vector2d pixel;
  const auto status = jacobian ? view.camera->project(p, &pixel, jacobian)
                               : view.camera->project(p, &pixel);
  if (status != cameras::ProjectionStatus::Successful || !pixel.allFinite()) return false;
  error = pixel - view.pixel;
  return error.squaredNorm() < kMaxErrorPixels * kMaxErrorPixels;
}

// Keep the poses fixed. Use the same pixel noise as the graph, with a Huber
// loss in standard deviations for observations close to the 4 px boundary.
double linearize(const MonocularTrack& track, const std::vector<size_t>& inliers,
                 const Eigen::Vector3d& point, Eigen::Matrix3d& H, Eigen::Vector3d& g) {
  H.setZero();
  g.setZero();
  double cost = 0.0;
  for (const auto index : inliers) {
    const auto& view = track.views[index];
    Eigen::Vector2d error;
    Eigen::Matrix<double, 2, 3> J;
    if (!project(view, point, error, &J) || !J.allFinite())
      return std::numeric_limits<double>::infinity();
    J = (J * view.R_CW) / view.sigmaPixels;
    error /= view.sigmaPixels;
    const double norm = error.norm();
    constexpr double delta = 2.0;
    const double weight = norm > delta ? delta / norm : 1.0;
    H.noalias() += weight * J.transpose() * J;
    g.noalias() += weight * J.transpose() * error;
    cost += norm > delta ? delta * (2.0 * norm - delta) : norm * norm;
  }
  return cost;
}

void refine(const MonocularTrack& track, const std::vector<size_t>& inliers,
            Eigen::Vector3d& point) {
  Eigen::Matrix3d H;
  Eigen::Vector3d g;
  double cost = linearize(track, inliers, point, H, g);
  for (int step = 0; step < 3 && std::isfinite(cost); ++step) {
    const Eigen::LDLT<Eigen::Matrix3d> solver(H);
    if (solver.info() != Eigen::Success || !solver.isPositive()
        || solver.vectorD().minCoeff() < 1.e-10 * solver.vectorD().maxCoeff()) break;
    const Eigen::Vector3d dx = solver.solve(g);
    if (!dx.allFinite() || dx.squaredNorm() < 1.e-16) break;
    const Eigen::Vector3d trial = point - dx;
    const double next = linearize(track, inliers, trial, H, g);
    if (!(next < cost)) break;  // Also protects every accepted view's depth and reprojection.
    point = trial;
    cost = next;
  }
}
using PoseJacobian = Eigen::Matrix<double, 2, 6>;
PoseJacobian poseJacobian(const Eigen::Vector3d& p, const Eigen::Matrix<double, 2, 3>& J) {
  Eigen::Matrix3d negativeSkew;
  negativeSkew << 0., p.z(), -p.y(), -p.z(), 0., p.x(), p.y(), -p.x(), 0.;
  PoseJacobian result;
  result << J, J * negativeSkew;
  return result;
}
}  // namespace

void MotionFilter::addPoseInlier(const cameras::CameraBase& camera, const Eigen::Vector3d& p_C,
                                 const Eigen::Vector2d& measured, double sigma) {
  Eigen::Vector2d pixel;
  Eigen::Matrix<double, 2, 3> J;
  if (!(p_C.z() > kMinDepth && sigma > 0.) || !p_C.allFinite()
      || camera.project(p_C, &pixel, &J) != cameras::ProjectionStatus::Successful
      || !J.allFinite()) return;
  const double error2 = (pixel - measured).squaredNorm();
  if (!(error2 < kMaxErrorPixels * kMaxErrorPixels)) return;
  const PoseJacobian A = poseJacobian(p_C, J) / sigma;
  information_.noalias() += A.transpose() * A;
  cost_ += error2 / (sigma * sigma);
  ++count_;
}

bool MotionFilter::prepare() {
  ready_ = false;
  if (count_ < 20) return false;
  const Eigen::LDLT<Matrix6> ldlt(information_);
  if (ldlt.info() != Eigen::Success || !ldlt.isPositive()
      || ldlt.vectorD().minCoeff() <= 1.e-10 * ldlt.vectorD().maxCoeff()) return false;
  covariance_ = ldlt.solve(Matrix6::Identity()) * std::max(1., cost_ / (2 * count_ - 6));
  ready_ = covariance_.allFinite();
  return ready_;
}

bool MotionFilter::inconsistent(const MonocularTrack& track) const {
  if (!ready_ || track.conflicting || track.views.size() < 4) return false;
  // Hold the current observation out of the landmark fit. Otherwise a moving
  // endpoint can drag its own prediction towards the measured pixel.
  const auto& views = track.views;
  double best = 6.;
  Eigen::Vector3d point = Eigen::Vector3d::Zero();
  std::vector<size_t> history;
  for (size_t i = 1; i < views.size(); ++i) {
    history.push_back(i);
    const auto& a = views[i];
    for (size_t j = 1; j < i; ++j) {
      const auto& b = views[j];
      const double sigma = std::max(a.sigmaPixels / a.focalLength, b.sigmaPixels / b.focalLength);
      const double score = a.direction.cross(b.direction).norm() / sigma;
      if (score <= best || a.direction.dot(b.direction) < .8) continue;
      bool valid, parallel;
      const auto seed = triangulateFast(a.center, a.direction, b.center, b.direction,
                                        sigma, valid, parallel);
      if (!valid || parallel || !seed.allFinite()) continue;
      best = score;
      point = seed.head<3>();
    }
  }
  if (best <= 6.) return false;
  refine(track, history, point);
  Eigen::Matrix3d H;
  Eigen::Vector3d g;
  const double cost = linearize(track, history, point, H, g);
  const double dof = 2. * history.size() - 3.;
  if (!(cost < 4. * dof)) return false;
  const Eigen::LDLT<Eigen::Matrix3d> ldlt(H);
  if (ldlt.info() != Eigen::Success || !ldlt.isPositive()
      || ldlt.vectorD().minCoeff() <= 1.e-10 * ldlt.vectorD().maxCoeff()) return false;
  const auto& current = views.front();
  const Eigen::Vector3d p = current.R_CW * (point - current.center);
  Eigen::Vector2d uv;
  Eigen::Matrix<double, 2, 3> J;
  if (!(p.z() > kMinDepth)
      || current.camera->project(p, &uv, &J) != cameras::ProjectionStatus::Successful
      || !J.allFinite() || !uv.allFinite()) return false;
  const PoseJacobian A = poseJacobian(p, J);
  const Eigen::Matrix<double, 2, 3> B = J * current.R_CW;
  // Use the absolute-pose adapter's LK noise model with a subpixel floor.
  const double sigma = std::max(.8, current.sigmaPixels * 8. / 15.);
  const Eigen::Matrix2d S = Eigen::Matrix2d::Identity() * (sigma * sigma)
      + A * covariance_ * A.transpose()
      + std::max(1., cost / dof) * B * ldlt.solve(B.transpose());
  const Eigen::Vector2d error = uv - current.pixel;
  const double d2 = error.dot(S.ldlt().solve(error));
  return std::isfinite(d2) && d2 > 9.21034;  // chi-square(2), 99%
}

bool triangulateMonocular(const MonocularTrack& track, Eigen::Vector4d& point,
                          std::vector<size_t>& inliers) {
  inliers.clear();
  const auto& views = track.views;
  if (track.conflicting || views.size() < 2) return false;
  const auto& current = views.front();
  std::vector<size_t> support;
  support.reserve(views.size());
  double bestScore = 0.0;
  size_t bestReference = 0;
  for (size_t i = 1; i < views.size(); ++i) {
    const auto& ref = views[i];
    // A rotation-only match can validate another seed but cannot supply depth.
    if (ref.rotationOnly || ref.direction.dot(current.direction) < 0.8) continue;
    const double sigma = std::max(ref.sigmaPixels / ref.focalLength,
                                  current.sigmaPixels / current.focalLength);
    const double sinAngle = ref.direction.cross(current.direction).norm();
    if (sinAngle <= 1.e-6) continue;
    bool valid, parallel;
    const Eigen::Vector4d seed = triangulateFast(ref.center, ref.direction,
        current.center, current.direction, sigma, valid, parallel);
    if (!valid || parallel || !seed.allFinite()) continue;
    support.clear();
    for (size_t j = 0; j < views.size(); ++j) {
      Eigen::Vector2d error;
      if (project(views[j], seed.head<3>(), error)) support.push_back(j);
    }
    // Require the current observation, the seed pair and a strict majority
    // of the historical views. With a single reference this is a two-view test.
    if (support.empty() || support.front() != 0
        || !std::binary_search(support.begin(), support.end(), i)
        || 2 * (support.size() - 1) <= views.size() - 1) continue;
    const double score = sinAngle / sigma;
    if (support.size() > inliers.size() || (support.size() == inliers.size() && score > bestScore)) {
      bestReference = i;
      bestScore = score;
      inliers = support;
      point = seed;
    }
  }
  if (!bestReference) return false;
  if (inliers.size() > 2) {
    Eigen::Vector3d refined = point.head<3>();
    refine(track, inliers, refined);
    const auto& ref = views[bestReference];
    const double sigma = std::max(ref.sigmaPixels / ref.focalLength,
                                  current.sigmaPixels / current.focalLength);
    if ((refined - current.center).normalized().dot((refined - ref.center).normalized())
        <= std::cos(6.0 * sigma)) point.head<3>() = refined;
  }
  return true;
}
DepthUse seedFromInverseDepth(const MonocularTrack& track, double inverseDepth,
                          Eigen::Vector4d& point, std::vector<size_t>& inliers) {
  inliers.clear();
  if (track.conflicting || track.views.size() < 2 || !(inverseDepth > 0.)) return DepthUse::Reject;
  const auto& current = track.views.front();
  const double z = current.R_CW.row(2).dot(current.direction);
  if (z <= 0.) return DepthUse::Reject;
  point.head<3>() = current.center + current.direction / (z * inverseDepth);
  point.w() = 1.;
  bool translation = false;
  for (const auto& view : track.views) {
    const double sigma = std::max(view.sigmaPixels / view.focalLength,
                                  current.sigmaPixels / current.focalLength);
    if (view.direction.dot(current.direction) < std::cos(6. * sigma)) return DepthUse::Reject;
    Eigen::Vector2d error;
    if (!project(view, point.head<3>(), error) || error.squaredNorm() > 2.5 * 2.5) return DepthUse::Reject;
    if (!view.rotationOnly && (view.center - current.center).norm() > .01) translation = true;
  }
  if (!translation) return DepthUse::PredictOnly;
  for (size_t i = 0; i < track.views.size(); ++i) inliers.push_back(i);
  return DepthUse::Seed;
}
}  // namespace okvis::triangulation
