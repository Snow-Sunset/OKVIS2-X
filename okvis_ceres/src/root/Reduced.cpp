// SPDX-License-Identifier: BSD-3-Clause
#include "Reduced.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

// LAPACK 3.4+ blocked Householder QR (LP64).
extern "C" {
void dgeqrt_(const int*, const int*, const int*, double*, const int*, double*, const int*,
             double*, int*);
void dgemqrt_(const char*, const char*, const int*, const int*, const int*, const int*,
              const double*, const int*, const double*, const int*, double*, const int*,
              double*, int*);
}

namespace okvis::root {
bool Reduced::useIterative(int rows, int columns, bool global) {
  // Cap packed QR workspace at ~64 MiB. Large global graphs use the
  // sparse operator even when the total observation count is modest.
  return (global && columns > 512) || size_t(rows + columns)*(columns + 1) > 8000000;
}

bool Reduced::solve(const std::vector<Block>& blocks, int count, int rows, double* data,
                    const Vector& damping, bool forceIterative, Vector& step) {
  const int n = damping.size(), m = rows + n;
  iterative = forceIterative || useIterative(rows, n, false);
  iterations = 0;
  if (!n) return true;
  if (!iterative) return panelQr(blocks, count, data, damping, step);
  rhs_.setZero(m);
  sparse_.resize(m, n);
  sparse_.setZero();
  size_t nnz = n;
  for (int i = 0; i < count; ++i) nnz += blocks[i].rows() * blocks[i].columns.size();
  sparse_.reserve(nnz);
  for (int i = 0; i < count; ++i) {
    const auto& b = blocks[i];
    const auto mat = b.view(data);
    rhs_.segment(b.row, b.rows()) = mat.col(b.rhs()).tail(b.rows());
    for (int r = 0; r < b.rows(); ++r) {
      sparse_.startVec(b.row + r);
      for (int j = 0; j < int(b.columns.size()); ++j) {
        double a = mat(r + b.skip(), j + b.skip());
        if (a != 0) sparse_.insertBackByOuterInnerUnordered(b.row+r, b.columns[j]) = a;
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    sparse_.startVec(rows+i);
    sparse_.insertBack(rows+i, i) = damping[i];
  }
  sparse_.finalize();
  return lsqr(n, step);
}

// Order columns by increasing support. A row first becomes active at
// the panel containing its leftmost nonzero. Earlier reflectors have zero
// support on the entire row. This avoids factoring thousands of zero
// entries for the velocity and bias states in each visual observation.
bool Reduced::panelQr(const std::vector<Block>& blocks, int count, double* data,
                      const Vector& damping, Vector& step) {
  constexpr int width = 16;
  const int n = damping.size(), panels = (n + width - 1)/width;
  weight_.assign(n, 0);
  order_.resize(n);
  perm_.resize(n);
  first_.resize(count);
  end_.assign(panels, 0);
  for (int i = 0; i < count; ++i)
    for (int c : blocks[i].columns) weight_[c] += blocks[i].rows();
  std::iota(order_.begin(), order_.end(), 0);
  std::sort(order_.begin(), order_.end(), [&](int i, int j) {
    return weight_[i] != weight_[j] ? weight_[i] < weight_[j] : i < j;
  });
  for (int c = 0; c < n; ++c) {
    perm_[order_[c]] = c;
    ++end_[c/width];  // damping
  }
  for (int i = 0; i < count; ++i) {
    int first = panels;
    for (int c : blocks[i].columns) first = std::min(first, perm_[c]/width);
    first_[i] = first;
    if (first != panels) end_[first] += blocks[i].rows();
  }
  std::partial_sum(end_.begin(), end_.end(), end_.begin());
  const int m = end_.back();
  denseStorage_.resize(size_t(m)*(n+1));
  Eigen::Map<Eigen::MatrixXd> dense(denseStorage_.data(),m,n+1);
  offset_ = end_;
  for (int c = 0; c < n; ++c) {
    dense.col(c).head(end_[c/width]).setZero();
    dense(--offset_[c/width],c) = damping[order_[c]];
  }
  dense.col(n).setZero();
  for (int i = 0; i < count; ++i) {
    if (first_[i] == panels) continue;
    const auto& b = blocks[i];
    const auto mat = b.view(data);
    const int row = (offset_[first_[i]] -= b.rows());
    dense.col(n).segment(row,b.rows()) = mat.col(b.rhs()).tail(b.rows());
    for (int j = 0; j < int(b.columns.size()); ++j)
      dense.col(perm_[b.columns[j]]).segment(row,b.rows()) =
          mat.col(j + b.skip()).tail(b.rows());
  }
  work_.resize(width * (n+1));
  Eigen::Matrix<double,width,width> T;
  for (int k = 0; k < n; k += width) {
    const int h = end_[k/width]-k, w = std::min(n-k,width), trailing = n+1-k-w;
    int info = 0;
    dgeqrt_(&h, &w, &w, &dense(k,k), &m, T.data(), &width, work_.data(), &info);
    if (info) return false;
    dgemqrt_("L", "T", &h, &trailing, &w, &w, &dense(k,k), &m, T.data(), &width,
             &dense(k,k+w), &m, work_.data(), &info);
    if (info) return false;
  }
  rhs_ = dense.topLeftCorner(n,n).triangularView<Eigen::Upper>().solve(dense.col(n).head(n));
  for (int i = 0; i < n; ++i) step[order_[i]] = rhs_[i];
  return rhs_.allFinite();
}

// Right-scaled Golub-Kahan bidiagonalization. Only products with A and
// A^T are needed; the global state-state normal matrix is never built.
bool Reduced::lsqr(int n, Vector& step) {
  scale_.setZero(n);
  for (int k = 0; k < sparse_.nonZeros(); ++k) {
    const double a = sparse_.valuePtr()[k];
    scale_[sparse_.innerIndexPtr()[k]] += a*a;
  }
  scale_ = scale_.array().rsqrt();
  if (!scale_.allFinite()) return false;
  for (int k = 0; k < sparse_.nonZeros(); ++k)
    sparse_.valuePtr()[k] *= scale_[sparse_.innerIndexPtr()[k]];
  auto x = step.head(n);
  x.setZero();
  double beta = rhs_.norm();
  if (!beta) return true;
  u_ = rhs_ / beta;
  v_.noalias() = sparse_.transpose() * u_;
  double alpha = v_.norm();
  if (!alpha) return true;
  v_ /= alpha;
  w_ = v_;
  double phiBar = beta, rhoBar = alpha;
  const double initialGradient = alpha * beta;
  const int limit = std::min(240, 2*n + 10);
  for (int i = 0; i < limit; ++i) {
    ++iterations;
    u_ *= -alpha;
    u_.noalias() += sparse_ * v_;
    beta = u_.norm();
    if (beta) u_ /= beta;
    next_.noalias() = sparse_.transpose() * u_;
    next_ -= beta * v_;
    alpha = next_.norm();
    if (alpha) v_ = next_ / alpha;
    const double rho = std::hypot(rhoBar, beta);
    if (!(rho > 0)) return false;
    const double c = rhoBar/rho, s = beta/rho;
    const double phi = c*phiBar;
    phiBar *= s;
    rhoBar = -c*alpha;
    x += (phi/rho) * w_;
    w_ = v_ - (s*alpha/rho) * w_;
    if (std::abs(rhoBar*phiBar) <= 1.e-7*initialGradient || !beta || !alpha) break;
  }
  x.array() *= scale_.array();
  return x.allFinite();
}
}  // namespace okvis::root
