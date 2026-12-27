// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <vector>

// Square-root elimination for independent three-dimensional landmark blocks.
// The reduced pose/IMU solve and trust region remain owned by Ceres.
namespace okvis::landmark_qr {
using Rows = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct Factor {
  std::vector<int> columns;
  Rows upper;
};

template<typename Scalar>
bool eliminate(Rows& rows) {
  // Givens rotations of [J_landmark J_state b], including any damping rows.
  // Preserve the first three rows for back substitution.
  using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  Matrix a = rows.cast<Scalar>();
  const auto scale = a.leftCols(3).cwiseAbs().maxCoeff();
  for (int col = 0; col < 3; ++col) {
    for (int i = col + 1; i < a.rows(); ++i) {
      if (a(i,col) == Scalar(0)) continue;
      const Scalar norm = std::hypot(a(col,col), a(i,col));
      const Scalar c = a(col,col) / norm, s = a(i,col) / norm;
      a(col,col) = norm;
      a(i,col) = 0;
      for (int j = col+1; j < a.cols(); ++j) {
        const Scalar u = a(col,j), v = a(i,j);
        a(col,j) = c*u + s*v;
        a(i,j) = c*v - s*u;
      }
    }
    if (!(std::abs(a(col,col)) > scale * (16 * std::numeric_limits<Scalar>::epsilon())))
      return false;
  }
  rows = a.template cast<double>();
  return rows.allFinite();
}

struct Reduction {
  std::vector<Factor> factors;
  Eigen::MatrixXd h;
  Eigen::VectorXd g;

  // Layout follows Ceres BlockSparseMatrix. Rows with the same eliminated
  // block must be contiguous. Reject unsupported sparsity before publishing.
  template<class Structure>
  bool build(const Structure& bs, int n, int width, const double* values,
             const double* b, const double* damping, bool mixed) {
    const int dim = width - 3*n;
    if (dim <= 0 || dim > 512 || n <= 0 || n > 8192 || n >= int(bs.cols.size())) return false;
    for (int i = 0; i < n; ++i)
      if (bs.cols[i].size != 3 || bs.cols[i].position != 3*i) return false;
    factors.clear();
    factors.resize(n);
    h.setZero(dim, dim);
    g.setZero(dim);
    if (damping) h.diagonal() = Eigen::Map<const Eigen::VectorXd>(damping+3*n,dim).array().square();
    std::vector<int> offset(bs.cols.size(), -1);
    std::vector<int> touched;
    Rows a;
    for (size_t first = 0; first < bs.rows.size();) {
      const auto& cells = bs.rows[first].cells;
      if (cells.empty()) return false;
      const int block = cells.front().block_id;
      const int lead = block < n ? 3 : 0;
      Factor state;
      Factor& f = lead ? factors[block] : state;
      if (f.upper.size()) return false;
      size_t last = first;
      int rows = 0;
      touched.clear();
      do {
        const auto& row = bs.rows[last++];
        rows += row.block.size;
        for (const auto& cell : row.cells) {
          const int id = cell.block_id;
          if (id < n) {
            if (id != block) return false;
            continue;
          }
          if (offset[id] >= 0) continue;
          touched.push_back(id);
          offset[id] = lead + int(f.columns.size());
          for (int k = 0; k < bs.cols[id].size; ++k)
            f.columns.push_back(bs.cols[id].position - 3*n + k);
        }
      } while (lead && last < bs.rows.size() && !bs.rows[last].cells.empty() &&
               bs.rows[last].cells.front().block_id == block);
      const int cols = int(f.columns.size());
      if (rows > 4096 || rows + (damping ? lead : 0) < lead) return false;
      a.setZero(rows + (damping ? lead : 0), lead + cols + 1);
      int r = 0;
      for (size_t i = first; i < last; ++i) {
        const auto& row = bs.rows[i];
        for (const auto& cell : row.cells) {
          const int w = bs.cols[cell.block_id].size;
          a.block(r, cell.block_id < n ? 0 : offset[cell.block_id], row.block.size, w)
              = Eigen::Map<const Rows>(values + cell.position, row.block.size, w);
        }
        a.col(lead+cols).segment(r, row.block.size)
            = Eigen::Map<const Eigen::VectorXd>(b + row.block.position, row.block.size);
        r += row.block.size;
      }
      for (int id : touched) offset[id] = -1;
      if (lead) {
        if (damping) for (int j = 0; j < 3; ++j) a(rows+j,j) = damping[3*block+j];
        if (!(mixed ? eliminate<float>(a) : eliminate<double>(a))) return false;
        f.upper = a.topRows(3);
      }
      // The bottom rows are the nullspace projection. Accumulate only the
      // small state columns actually involved in this landmark.
      for (int j = 0; j < cols; ++j) {
        const auto col = a.col(lead+j).tail(a.rows()-lead);
        const int u = f.columns[j];
        g[u] += col.dot(a.col(lead+cols).tail(col.size()));
        for (int k = j; k < cols; ++k) {
          const int v = f.columns[k];
          const double value = col.dot(a.col(lead+k).tail(col.size()));
          h(u,v) += value;
          if (u != v) h(v,u) += value;
        }
      }
      first = last;
    }
    for (const auto& f : factors) if (!f.upper.size()) return false;
    return h.allFinite() && g.allFinite();
  }

  bool recover(const double* state, double* x) const {
    for (const auto& f : factors) {
      const auto& a = f.upper;
      for (int j = 2; j >= 0; --j) {
        double b = a(j, a.cols()-1);
        for (size_t k = 0; k < f.columns.size(); ++k) b -= a(j,3+k)*state[f.columns[k]];
        for (int k = j+1; k < 3; ++k) b -= a(j,k)*x[k];
        x[j] = b/a(j,j);
        if (!std::isfinite(x[j])) return false;
      }
      x += 3;
    }
    return true;
  }
};
}  // namespace okvis::landmark_qr
