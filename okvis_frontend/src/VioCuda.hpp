// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cuda_runtime_api.h>
#include <cstdlib>
#include <string_view>

namespace okvis::vio_cuda {
inline bool enabled(const char* key) {
  const char* value = std::getenv(key);
  return value && std::string_view(value) == "1";
}
// All returned views expire at the next call of the same kind on this thread.
struct Match { int index; float cost; };
bool wait(cudaStream_t stream);
bool prepare(const unsigned char* src, size_t step, int w, int h, float* dst,
             int width, int height, cudaStream_t stream);
const Match* mutual(const float* device, int rows, int cols, int stride,
                    float threshold, cudaStream_t stream);

struct Point { double x, y, z, w; };
struct Pixel { double u, v; };
struct Calibration { double k[8]; };
struct Observation { double xyz[3], bearing[3], variance; };
struct Pose { double row[3][4]; };
struct Landmark { Pixel projection; int first, count; };
struct Candidate { int index; double best, second, reprojection; };
const Pixel* project(const Point* points, int n, Calibration calibration);
const double* score(const Observation* observations, int n, Pose cameraFromWorld);
const Candidate* search(const Pixel* keys, const float* features, int n,
                        const Landmark* map, int m, const float* descriptors, int rows,
                        double radiusSq, double threshold);
}  // namespace okvis::vio_cuda
