// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "Kernels.hpp"
#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <vector>

namespace okvis::root {
using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Vector = Eigen::VectorXd;
struct Block {
  Tile tile{};
  int point = -1;                // Parameter index, or -1 for a state-only factor.
  int row = 0;                   // First row in the reduced system.
  std::vector<int> columns;      // Local-to-retained tangent coordinate map.
  int skip() const { return point < 0 ? 0 : 3; }
  int rhs() const { return skip() + int(columns.size()); }
  int rows() const { return tile.rows - skip(); }
  Eigen::Map<Matrix> view(double* data) const {
    return {data + tile.offset, tile.rows, tile.stride};
  }
};

class Reduced {
 public:
  static bool useIterative(int rows, int columns, bool global);
  bool solve(const std::vector<Block>& blocks, int count, int rows, double* data,
             const Vector& damping, bool forceIterative, Vector& step);
  bool iterative = false;
  int iterations = 0;
 private:
  bool panelQr(const std::vector<Block>& blocks, int count, double* data,
               const Vector& damping, Vector& step);
  std::vector<int> order_, perm_, weight_, first_, end_, offset_;
  bool lsqr(int n, Vector& step);
  std::vector<double> denseStorage_;
  Eigen::SparseMatrix<double, Eigen::RowMajor> sparse_;
  Vector rhs_, work_, v_, w_, u_, scale_, next_;
};
}  // namespace okvis::root
