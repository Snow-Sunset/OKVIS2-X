// SPDX-License-Identifier: BSD-3-Clause
#include "Kernels.hpp"
#include <Eigen/Core>
#include <cmath>

namespace okvis::root {
template<typename T>
void eliminate(const Tile* tiles, int count, T* values, int threads) {
  // Each worker owns disjoint tiles, including RHS. Fixed-size packets keep
  // the two input rows live until both results of a Givens rotation are ready.
  constexpr int width = 32 / sizeof(T);
  using Packet = Eigen::Array<T, width, 1>;
  using View = Eigen::Map<Packet, Eigen::Unaligned>;
  (void)threads;
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 32) num_threads(threads) if (count >= 64 && threads > 1)
#endif
  for (int i = 0; i < count; ++i) {
    const auto& t = tiles[i];
    T* base = values + t.offset;
    for (int k = 0; k < 3; ++k) {
      T* a = base + k * t.stride;
      for (int r = 3; r < t.rows; ++r) {
        T* b = base + r * t.stride;
        if (b[k] == 0) continue;
        const T norm = std::sqrt(a[k] * a[k] + b[k] * b[k]);
        const T c = a[k] / norm, s = b[k] / norm;
        // Stride includes padding to a multiple of eight scalars.
        for (int j = 0; j < t.stride; j += width) {
          const Packet x = View(a + j), y = View(b + j);
          View(a + j) = c * x + s * y;
          View(b + j) = c * y - s * x;
        }
        a[k] = norm;
        b[k] = 0;
      }
    }
  }
}
template void eliminate(const Tile*, int, float*, int);
template void eliminate(const Tile*, int, double*, int);
}  // namespace okvis::root
