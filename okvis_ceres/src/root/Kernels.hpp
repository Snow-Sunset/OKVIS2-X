// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstddef>

namespace okvis::root {

// Row-major [point | local states | -residual], first three rows are LM damping.
struct Tile {
  size_t offset;
  int rows, stride;
};
struct Observation {
  double pose[7], point[4], extrinsics[7], camera[8], measurement[2], weight[4];
};
struct Projection {
  double residual[2], pose[12], point[6], extrinsics[12];
};

#ifdef OKVIS_ROOT_CUDA
class Device {
 public:
  Device();
  ~Device();
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  bool project(const Observation* input, Projection* output, size_t count);
  template<typename T>
  bool eliminate(const Tile* tiles, size_t count, T* values, size_t elements);
 private:
  struct Storage;
  Storage* storage_;
};
#endif

template<typename T>
void eliminate(const Tile* tiles, int count, T* values, int threads);
}  // namespace okvis::root
