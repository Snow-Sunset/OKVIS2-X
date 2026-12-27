// SPDX-License-Identifier: BSD-3-Clause
#include "Marginalization.hpp"
#include <Eigen/QR>
#include <cstdlib>
#include <string_view>
#include <glog/logging.h>

namespace okvis::root {
bool useRootMarginalization() {
  const char* setting = std::getenv("OKVIS_ROOT_MARGINAL");
  return setting && std::string_view(setting) == "1";
}

Marginalization::Marginalization(int dimension) : n_(dimension) {}

void Marginalization::begin(int observations) {
  rows_ = 0;
  if (local_.rows() < 2 * observations) local_.resize(2 * observations, n_ + 4);
}

void Marginalization::add(const PointJac& point, const PoseJac& pose,
                          const Eigen::Vector2d& residual, int offset, const PoseJac* extrinsics) {
  auto pair = local_.middleRows<2>(rows_);
  pair.setZero();
  pair.leftCols<3>() = point;
  pair.middleCols<6>(3) = pose;
  if (extrinsics) pair.middleCols<6>(3 + offset) = *extrinsics;
  pair.col(n_ + 3) = residual;
  rows_ += 2;
}

void Marginalization::eliminate(double depth) {
  if (!rows_) return;
  // Thin SVD of just the three point columns. Along each left singular
  // vector scale by sqrt(1 - sigma^2 / max(sigma^2, tol)). This projects
  // out observable directions and preserves the legacy inverse floor for
  // weak directions, without squaring the point Jacobian.
  svd_.compute(local_.topLeftCorner(rows_, 3), Eigen::ComputeThinU);
  const auto& s = svd_.singularValues();
  const double tol = std::max(1.e-7, 3.e-7 * s[0] * s[0]);
  if (depth < 2.99 && (s.size() < 3 || s[2] * s[2] <= tol)) return;
  if (used_ + rows_ > stack_.rows())
    stack_.conservativeResize(std::max(used_ + rows_, std::max(64, 2 * used_)), n_ + 1);
  auto out = stack_.middleRows(used_, rows_);
  out = local_.topRows(rows_).rightCols(n_ + 1);
  projected_.noalias() = svd_.matrixU().transpose() * out;
  for (int i = 0; i < s.size(); ++i)
    projected_.row(i) *= 1. - std::sqrt(std::max(0., 1. - s[i] * s[i] / tol));
  out.noalias() -= svd_.matrixU() * projected_;
  used_ += rows_;
}

void Marginalization::finish() {
  LOG_FIRST_N(INFO, 1) << "Root marginalization: projected rows=" << used_ << " columns=" << n_;
  J.setZero(n_, n_);
  delta.setZero(n_);
  if (!used_) return;
  // Compress [J r] together, then remove gauge directions on the small R.
  Eigen::HouseholderQR<Eigen::MatrixXd> qr(stack_.topRows(used_));
  Eigen::MatrixXd R = Eigen::MatrixXd::Zero(n_, n_ + 1);
  const int m = std::min(n_, used_);
  R.topRows(m) = qr.matrixQR().topRows(m).triangularView<Eigen::Upper>();
  svd_.compute(R.leftCols(n_), Eigen::ComputeFullU | Eigen::ComputeFullV);
  const auto& s = svd_.singularValues();
  const double tol = std::sqrt(1.e-8 * n_) * s[0];
  for (int i = 0; i < n_ && s[i] > tol; ++i) {
    J.row(i) = s[i] * svd_.matrixV().col(i).transpose();
    delta += svd_.matrixV().col(i) * (svd_.matrixU().col(i).dot(R.col(n_)) / s[i]);
  }
}
}  // namespace okvis::root
