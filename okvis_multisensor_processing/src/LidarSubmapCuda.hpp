// SPDX-License-Identifier: BSD-3-Clause
#ifndef OKVIS_LIDAR_SUBMAP_CUDA_HPP
#define OKVIS_LIDAR_SUBMAP_CUDA_HPP

#include <cstddef>
#include <memory>

namespace okvis {

class LidarSubmapCuda {
 public:
  struct Ray {
    float worldFromLidar[16];  // Column-major homogeneous matrix.
    float point[3];
  };
  struct Endpoint {
    float point[3];
    int rayIndex;
  };
  struct Batch {
    const Endpoint* endpoints = nullptr;
    int size = 0;
  };

  LidarSubmapCuda();
  ~LidarSubmapCuda();
  // Returns reusable pinned input storage, or nullptr if CUDA is unavailable.
  Ray* prepare(std::size_t count);
  // Keeps the first valid ray per voxel in input order. The output remains
  // valid until the next call to prepare or run.
  bool run(int count, const float* localFromWorld, float voxelSize,
           double nearPlane, double farPlane, Batch& batch);

 private:
  struct Workspace;
  std::unique_ptr<Workspace> workspace_;
};

}  // namespace okvis
#endif
