// SPDX-License-Identifier: BSD-3-Clause
#include "MonocularViUncertainty.hpp"

#include <Eigen/QR>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>

namespace okvis {
namespace {
// Experimental relative standard deviations, not universal sensor thresholds.
constexpr double kTrustedScale = 0.05;
constexpr double kWeakScale = 0.20;
constexpr double kStageTimes[] = {5., 15.};
constexpr double kGrace = 5.;
}

bool MonocularViRefinement::due(double timestamp) const {
  return last_ < 0. || timestamp - last_ >= 0.5;
}

void MonocularViRefinement::update(double timestamp, const MonocularViUncertainty& measurement) {
  if (start_ < 0.) start_ = timestamp;
  const bool consecutive = last_ >= 0. && timestamp > last_ && timestamp - last_ <= 1.;
  if (!consecutive) {
    trustedBiasChecks_ = 0;
    holdAccBias_ = true;
  }
  previousScaleSupported_ = consecutive &&
      uncertainty_.relativeScale >= 0. && uncertainty_.relativeScale < kWeakScale;
  last_ = timestamp;
  uncertainty_ = measurement;
  // Hysteresis. One bad window protects the bias immediately. Two consecutive
  // well-excited windows are required before releasing it.
  if (!(measurement.accBias >= 0. && measurement.accBias <= 0.20)) {
    holdAccBias_ = true;
    trustedBiasChecks_ = 0;
  } else if (measurement.accBias <= 0.15) {
    if (holdAccBias_ && ++trustedBiasChecks_ >= 2) holdAccBias_ = false;
  } else {
    trustedBiasChecks_ = 0;
  }
  while (completed_ < 2 && timestamp - start_ > kStageTimes[completed_] + kGrace)
    ++completed_;
}

double MonocularViRefinement::depthWeight() const {
  const double s = uncertainty_.relativeScale;
  if (!previousScaleSupported_ || !(s >= 0. && s < kWeakScale)) return 0.;
  return std::min(1., (kWeakScale - s) / (kWeakScale - kTrustedScale));
}

int MonocularViRefinement::pendingStage(double timestamp) const {
  if (completed_ >= 2 || start_ < 0. ||
      !(uncertainty_.relativeScale >= 0. && uncertainty_.relativeScale < kWeakScale)) return 0;
  const double delay = timestamp - start_ - kStageTimes[completed_];
  return delay >= 0. && delay <= kGrace ? completed_ + 1 : 0;
}

bool MonocularViRefinement::expandWindow(double timestamp) const {
  if (completed_ >= 2 || start_ < 0.) return false;
  const double delay = timestamp - start_ - kStageTimes[completed_];
  return delay >= -2. && delay <= kGrace;
}

MonocularViUncertainty localViUncertainty(Eigen::MatrixXd J,
                                         const std::vector<Eigen::Vector3d>& positions) {
  MonocularViUncertainty result;
  const int n = int(positions.size());
  if (n < 3 || J.cols() != 15*n || J.rows() < J.cols()-4 || !J.allFinite()) return result;

  // log RMS radius of the trajectory about its centroid. The differential
  // annihilates global translations and yaw. Rotate existing translation
  // coordinates into this direction instead of adding a redundant scale state.
  Eigen::Vector3d centre = Eigen::Vector3d::Zero();
  for (const auto& p : positions) centre += p;
  centre /= n;
  Eigen::VectorXd d = Eigen::VectorXd::Zero(J.cols());
  for (int i = 0; i < n; ++i) d.segment<3>(15*i) = positions[i] - centre;
  const double norm = d.norm();
  if (!std::isfinite(norm) || norm < 0.05 * std::sqrt(double(n))) return result;
  d[0] += std::copysign(norm, d[0]);
  d.normalize();
  const Eigen::VectorXd Jd = J * d;
  J.noalias() -= 2. * Jd * d.transpose();
  J.col(0) *= norm;

  // Eliminate nuisance directions in square-root form, including gauge
  // freedoms. Retain only log scale and the newest accelerometer bias.
  Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(J.middleCols(1, J.cols()-4));
  qr.setThreshold(1.e-9);
  Eigen::MatrixXd target(J.rows(), 4);
  target << J.col(0), J.rightCols(3);
  target.applyOnTheLeft(qr.householderQ().setLength(qr.rank()).adjoint());
  const auto projected = target.bottomRows(J.rows() - qr.rank());
  if (projected.rows() < 4 || !projected.allFinite()) return result;
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(projected, Eigen::ComputeFullV);
  if (svd.info() != Eigen::Success) return result;
  Eigen::Matrix4d cov = Eigen::Matrix4d::Zero();
  bool scaleValid = true, biasValid = true;
  for (int i = 0; i < 4; ++i) {
    const auto v = svd.matrixV().col(i);
    const double s = svd.singularValues()[i];
    if (s < 1.e-7) {
      // A pseudo-inverse alone would assign zero variance to a null mode.
      if (std::abs(v[0]) > 1.e-7) scaleValid = false;
      if (v.tail<3>().norm() > 1.e-7) biasValid = false;
    } else {
      cov.noalias() += v * v.transpose() / (s*s);
    }
  }
  if (scaleValid) result.relativeScale = std::sqrt(cov(0,0));
  if (biasValid) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(cov.bottomRightCorner<3,3>());
    if (eigen.info() == Eigen::Success) result.accBias = std::sqrt(eigen.eigenvalues().maxCoeff());
  }
  return result;
}

}  // namespace okvis
