// SPDX-License-Identifier: BSD-3-Clause
#include "LidarSubmapCuda.hpp"

#include <Eigen/Geometry>
#include <cuda_runtime_api.h>

#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <vector>

int main() {
  int deviceCount = 0;
  if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0) return 77;

  using Cuda = okvis::LidarSubmapCuda;
  Cuda cuda;
  const int count = 8000;
  auto* input = cuda.prepare(count);
  if (!input) return 1;

  std::mt19937 random(317);
  std::uniform_real_distribution<float> coordinate(-5, 5);
  std::uniform_real_distribution<float> jitter(-0.01f, 0.01f);
  const Eigen::Vector3f axis = Eigen::Vector3f(2, 3, 4).normalized();
  const Eigen::Isometry3f T_KW = Eigen::Translation3f(1.2f, -0.3f, 0.4f)
      * Eigen::AngleAxisf(0.23f, axis);
  constexpr float resolution = 0.05f;
  constexpr double nearPlane = 0.4, farPlane = 7.0;
  std::set<std::array<int, 3>> voxels;
  std::vector<Cuda::Endpoint> expected;
  for (int i = 0; i < count; ++i) {
    const Eigen::Isometry3f T_WL = Eigen::Translation3f(jitter(random), jitter(random), jitter(random))
        * Eigen::AngleAxisf(jitter(random), axis);
    Eigen::Vector3f ray;
    if (i % 2 == 0) ray = {coordinate(random), coordinate(random), coordinate(random)};
    else ray = Eigen::Map<const Eigen::Vector3f>(input[i - 1].point);
    if (i == 0) ray = Eigen::Vector3f::Zero();
    if (i == 1) ray.z() = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(input[i].worldFromLidar, T_WL.matrix().data(), sizeof(input[i].worldFromLidar));
    std::memcpy(input[i].point, ray.data(), sizeof(input[i].point));
    const double range = ray.norm();
    if (!std::isfinite(range) || range < nearPlane || range > farPlane) continue;
    const Eigen::Isometry3f T_KL = T_KW * T_WL;
    const Eigen::Vector3f point = T_KL * ray;
    const Eigen::Vector3i voxel = (point / resolution).array().floor().cast<int>();
    if (voxels.insert({voxel.x(), voxel.y(), voxel.z()}).second) {
      expected.push_back({{point.x(), point.y(), point.z()}, i});
    }
  }

  for (int repeat = 0; repeat < 2; ++repeat) {
    Cuda::Batch batch;
    if (!cuda.run(count, T_KW.matrix().data(), resolution, nearPlane, farPlane, batch)
        || batch.size != int(expected.size())) {
      std::cerr << "Unexpected CUDA batch size " << batch.size << " vs " << expected.size() << '\n';
      return 1;
    }
    for (int i = 0; i < batch.size; ++i) {
      const auto& a = batch.endpoints[i];
      const auto& b = expected[i];
      if (a.rayIndex != b.rayIndex
          || (Eigen::Map<const Eigen::Vector3f>(a.point)
              - Eigen::Map<const Eigen::Vector3f>(b.point)).cwiseAbs().maxCoeff() > 1e-6f) {
        std::cerr << "First incompatible point " << i << ' ' << a.rayIndex << ' ' << b.rayIndex << '\n';
        return 1;
      }
    }
  }

  Eigen::Isometry3f farOrigin = T_KW;
  farOrigin.translation().x() = 1e6f;
  Cuda::Batch batch;
  if (cuda.run(count, farOrigin.matrix().data(), resolution, nearPlane, farPlane, batch)) {
    std::cerr << "Unrepresentable voxel coordinates should use the CPU path\n";
    return 1;
  }
  return 0;
}
