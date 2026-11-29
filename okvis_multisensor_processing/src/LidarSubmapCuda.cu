// SPDX-License-Identifier: BSD-3-Clause
#include "LidarSubmapCuda.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace okvis {
namespace {

using Key = uint64_t;
constexpr Key invalidKey = ~Key{0};
constexpr int voxelBias = 1 << 20;
constexpr int threadsPerBlock = 256;

template<class T, bool Pinned = false>
class Buffer {
 public:
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { release(); }

  bool reserve(size_t size) {
    if (size <= capacity_) return true;
    size = std::max(size, capacity_ + capacity_ / 2);
    T* replacement = nullptr;
    const auto status = Pinned ? cudaMallocHost(&replacement, size * sizeof(T))
                               : cudaMalloc(&replacement, size * sizeof(T));
    if (status != cudaSuccess) return false;
    release();
    data_ = replacement;
    capacity_ = size;
    return true;
  }

  T* data() const { return data_; }

 private:
  void release() {
    if (!data_) return;
    if (Pinned) cudaFreeHost(data_);
    else cudaFree(data_);
  }

  T* data_ = nullptr;
  size_t capacity_ = 0;
};

struct Transform {
  float matrix[16];
};

__device__ float dotRow(const float* matrix, int row, const float* vector) {
  return matrix[row] * vector[0] + (matrix[row + 4] * vector[1] + matrix[row + 8] * vector[2]);
}

__global__ void projectRays(const LidarSubmapCuda::Ray* rays, int count,
                            Transform localFromWorld, float voxelSize,
                            double nearPlane, double farPlane,
                            LidarSubmapCuda::Endpoint* endpoints,
                            Key* keys, int* indices, int* overflow) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const auto& ray = rays[index];
  keys[index] = invalidKey;
  indices[index] = index;
  const float x = ray.point[0], y = ray.point[1], z = ray.point[2];
  const float range = sqrtf(x * x + (y * y + z * z));
  if (!isfinite(range) || range < nearPlane || range > farPlane) return;

  Key key = 0;
  for (int row = 0; row < 3; ++row) {
    const float r0 = dotRow(localFromWorld.matrix, row, ray.worldFromLidar);
    const float r1 = dotRow(localFromWorld.matrix, row, ray.worldFromLidar + 4);
    const float r2 = dotRow(localFromWorld.matrix, row, ray.worldFromLidar + 8);
    const float translation = dotRow(localFromWorld.matrix, row, ray.worldFromLidar + 12)
        + localFromWorld.matrix[row + 12];
    const float point = r0 * x + (r1 * y + r2 * z) + translation;
    if (!isfinite(point)) return;
    const float cell = floorf(point / voxelSize);
    if (cell < -voxelBias || cell >= voxelBias) {
      // Unusually large submap coordinates are handled by the CPU path.
      atomicExch(overflow, 1);
      return;
    }
    key = (key << 21) | Key(int(cell) + voxelBias);
    endpoints[index].point[row] = point;
  }
  endpoints[index].rayIndex = index;
  keys[index] = key;
}

__global__ void markFirstInVoxel(const Key* keys, const int* indices, int count,
                                 unsigned char* keep) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count || keys[index] == invalidKey) return;
  if (index == 0 || keys[index] != keys[index - 1]) keep[indices[index]] = 1;
}

}  // namespace

struct LidarSubmapCuda::Workspace {
  cudaStream_t stream = nullptr;
  cudaEvent_t finished = nullptr;
  size_t preparedCount = 0;
  Buffer<Ray, true> hostRays;
  Buffer<Endpoint, true> hostEndpoints;
  Buffer<int, true> hostStatus;
  Buffer<Ray> rays;
  Buffer<Endpoint> endpoints;
  Buffer<Endpoint> selected;
  Buffer<int> status;  // Selected count and coordinate overflow.
  Buffer<Key> keys;
  Buffer<Key> sortedKeys;
  Buffer<int> indices;
  Buffer<int> sortedIndices;
  Buffer<unsigned char> keep;
  Buffer<char> temporary;

  ~Workspace() {
    if (finished) cudaEventDestroy(finished);
    if (stream) cudaStreamDestroy(stream);
  }
};

LidarSubmapCuda::LidarSubmapCuda() : workspace_(std::make_unique<Workspace>()) {}
LidarSubmapCuda::~LidarSubmapCuda() = default;

LidarSubmapCuda::Ray* LidarSubmapCuda::prepare(size_t count) {
  auto& w = *workspace_;
  w.preparedCount = 0;
  if (!count || count > size_t(std::numeric_limits<int>::max() - threadsPerBlock)) return nullptr;
  if (!w.stream && cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking) != cudaSuccess)
    return nullptr;
  if (!w.finished && cudaEventCreateWithFlags(&w.finished, cudaEventDisableTiming
      | cudaEventBlockingSync) != cudaSuccess) return nullptr;
  if (!w.hostRays.reserve(count) || !w.hostEndpoints.reserve(count) || !w.hostStatus.reserve(2)
      || !w.rays.reserve(count) || !w.endpoints.reserve(count) || !w.selected.reserve(count)
      || !w.status.reserve(2) || !w.keys.reserve(count) || !w.sortedKeys.reserve(count)
      || !w.indices.reserve(count) || !w.sortedIndices.reserve(count) || !w.keep.reserve(count))
    return nullptr;
  w.preparedCount = count;
  return w.hostRays.data();
}

bool LidarSubmapCuda::run(int count, const float* localFromWorld, float voxelSize,
                          double nearPlane, double farPlane, Batch& batch) {
  batch = {};
  if (count <= 0) return count == 0;
  auto& w = *workspace_;
  if (size_t(count) > w.preparedCount || !std::isfinite(voxelSize) || voxelSize <= 0) return false;
  size_t sortBytes = 0, selectBytes = 0;
  if (cub::DeviceRadixSort::SortPairs(nullptr, sortBytes, w.keys.data(), w.sortedKeys.data(),
        w.indices.data(), w.sortedIndices.data(), count, 0, 64, w.stream) != cudaSuccess
      || cub::DeviceSelect::Flagged(nullptr, selectBytes, w.endpoints.data(), w.keep.data(),
        w.selected.data(), w.status.data(), count, w.stream) != cudaSuccess
      || !w.temporary.reserve(std::max(sortBytes, selectBytes))) return false;

  const auto failed = [&w]() {
    // Retire submitted transfers before the caller falls back or reuses input.
    cudaStreamSynchronize(w.stream);
    return false;
  };
  if (cudaMemcpyAsync(w.rays.data(), w.hostRays.data(), size_t(count) * sizeof(Ray),
          cudaMemcpyHostToDevice, w.stream) != cudaSuccess
      || cudaMemsetAsync(w.status.data() + 1, 0, sizeof(int), w.stream) != cudaSuccess
      || cudaMemsetAsync(w.keep.data(), 0, size_t(count), w.stream) != cudaSuccess) return failed();

  Transform transform;
  std::memcpy(transform.matrix, localFromWorld, sizeof(transform.matrix));
  const int blocks = (count + threadsPerBlock - 1) / threadsPerBlock;
  projectRays<<<blocks, threadsPerBlock, 0, w.stream>>>(w.rays.data(), count, transform,
      voxelSize, nearPlane, farPlane, w.endpoints.data(), w.keys.data(), w.indices.data(),
      w.status.data() + 1);
  // Stable radix sort keeps the earliest input index at the head of each voxel.
  if (cudaGetLastError() != cudaSuccess
      || cub::DeviceRadixSort::SortPairs(w.temporary.data(), sortBytes, w.keys.data(),
        w.sortedKeys.data(), w.indices.data(), w.sortedIndices.data(), count, 0, 64, w.stream)
        != cudaSuccess) return failed();
  markFirstInVoxel<<<blocks, threadsPerBlock, 0, w.stream>>>(w.sortedKeys.data(),
      w.sortedIndices.data(), count, w.keep.data());
  if (cudaGetLastError() != cudaSuccess
      || cub::DeviceSelect::Flagged(w.temporary.data(), selectBytes, w.endpoints.data(),
        w.keep.data(), w.selected.data(), w.status.data(), count, w.stream) != cudaSuccess
      || cudaMemcpyAsync(w.hostStatus.data(), w.status.data(), 2 * sizeof(int),
        cudaMemcpyDeviceToHost, w.stream) != cudaSuccess
      || cudaMemcpyAsync(w.hostEndpoints.data(), w.selected.data(), size_t(count) * sizeof(Endpoint),
        cudaMemcpyDeviceToHost, w.stream) != cudaSuccess
      || cudaEventRecord(w.finished, w.stream) != cudaSuccess
      || cudaEventSynchronize(w.finished) != cudaSuccess) return failed();
  if (w.hostStatus.data()[1] != 0) return false;
  batch = {w.hostEndpoints.data(), w.hostStatus.data()[0]};
  return true;
}

}  // namespace okvis
