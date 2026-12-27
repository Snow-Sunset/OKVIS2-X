// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <Eigen/Core>
#include <Eigen/SVD>

namespace okvis::root {

// Construct a relative pose prior directly from whitened residual rows.
// The optional extrinsics occupy columns starting at their original graph offset.
class Marginalization {
 public:
  using PoseJac = Eigen::Matrix<double, 2, 6, Eigen::RowMajor>;
  using PointJac = Eigen::Matrix<double, 2, 3, Eigen::RowMajor>;
  explicit Marginalization(int dimension);
  void begin(int observations);
  void add(const PointJac& point, const PoseJac& pose, const Eigen::Vector2d& residual,
           int offset = 0, const PoseJac* extrinsics = nullptr);
  void eliminate(double depth);
  void finish();
  Eigen::MatrixXd J;
  Eigen::VectorXd delta;
 private:
  int n_, rows_ = 0, used_ = 0;
  Eigen::MatrixXd local_, stack_, projected_;
  Eigen::JacobiSVD<Eigen::MatrixXd> svd_;
};
bool useRootMarginalization();
}  // namespace okvis::root
