// SPDX-License-Identifier: BSD-3-Clause
#include "HfNetCuda.hpp"

#include <cub/device/device_segmented_sort.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace okvis::hfnet_cuda {
namespace {

constexpr int kDescriptorSize = 256;
constexpr int kWarpSize = 32;
constexpr unsigned kWarpMask = 0xffffffffU;
constexpr int kCachedPositions = 1024;
using PeakKey = uint64_t;

template<typename T, bool Pinned = false>
class Buffer {
 public:
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { release(data_); }

  bool reserve(size_t count) {
    if (count <= capacity_) return true;
    count = std::max(count, capacity_ + capacity_ / 2);
    T* replacement = nullptr;
    const cudaError_t result = Pinned ? cudaMallocHost(&replacement, count * sizeof(T))
                                      : cudaMalloc(&replacement, count * sizeof(T));
    if (result != cudaSuccess) return false;
    release(data_);
    data_ = replacement;
    capacity_ = count;
    return true;
  }

  T* data() const { return data_; }

 private:
  static void release(T* data) {
    if (data) {
      if (Pinned) cudaFreeHost(data);
      else cudaFree(data);
    }
  }

  T* data_ = nullptr;
  size_t capacity_ = 0;
};

__global__ void detectPeaks(Maps maps, float threshold, int radius, int border,
                            PeakKey* peaks, int* count) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x + border;
  const int y = blockIdx.y * blockDim.y + threadIdx.y + border;
  if (x >= maps.scoreWidth - border || y >= maps.scoreHeight - border) return;
  if (x < maps.padX + border || y < maps.padY + border ||
      x >= maps.scoreWidth - maps.padX - border ||
      y >= maps.scoreHeight - maps.padY - border) return;
  const float score = maps.scores[y * maps.scoreWidth + x];
  if (!(score >= threshold)) return;
  for (int dy = -radius; dy <= radius; ++dy) {
    const float* row = maps.scores + (y + dy) * maps.scoreWidth;
    for (int dx = -radius; dx <= radius; ++dx) {
      if (row[x + dx] > score) return;
    }
  }
  // Sort by descending float score, then ascending row-major index. Treat
  // signed zeros as equal, just as the CPU score comparator does.
  const unsigned bits = __float_as_uint(score == 0.0f ? 0.0f : score);
  const unsigned ordered = bits ^ ((bits & 0x80000000U) ? 0xffffffffU : 0x80000000U);
  const unsigned pixel = y * maps.scoreWidth + x;
  peaks[atomicAdd(count, 1)] = (PeakKey(~ordered) << 32) | pixel;
}

__device__ float2 scaledPosition(unsigned pixel, int width, float scaleX, float scaleY) {
  return make_float2((float(pixel % width) + 0.5f) * scaleX - 0.5f,
                     (float(pixel / width) + 0.5f) * scaleY - 0.5f);
}

__device__ bool tooClose(float2 a, float2 b, float minDistanceSquared) {
  const float dx = a.x - b.x;
  const float dy = a.y - b.y;
  return dx * dx + dy * dy < minDistanceSquared;
}

struct SearchGrid {
  int cellWidth, cellHeight;
  int columns, rows;
};

int cellSize(float distance, float scale, int pixels) {
  // Account for rounding in scaledPosition when choosing a conservative grid.
  // Points less than distance apart can only be in the same or adjacent cells.
  const double rounding = 4 * std::numeric_limits<float>::epsilon()
      * (double(pixels) * scale + 1.0);
  return int(std::min(double(pixels), std::ceil((double(distance) + rounding) / scale)));
}

__global__ void selectPeaks(const PeakKey* sorted, const int* peakCount, int width,
                            int limit, float scaleX, float scaleY, float minDistance,
                            SearchGrid grid, int* cellHeads, int* next,
                            unsigned* selected, int* selectedCount) {
  const int lane = threadIdx.x;
  const int count = *peakCount;
  if (!(minDistance > 0.0f)) {
    const int kept = min(count, limit);
    for (int i = lane; i < kept; i += kWarpSize) selected[i] = unsigned(sorted[i]);
    if (lane == 0) *selectedCount = kept;
    return;
  }

  // Visit sorted tiles in order. Test against all earlier accepted points,
  // then consume the surviving lanes in score order within this tile.
  __shared__ float2 positions[kCachedPositions];
  const float minDistanceSquared = minDistance * minDistance;
  int kept = 0;
  for (int base = 0; base < count && kept < limit; base += kWarpSize) {
    const int index = base + lane;
    const unsigned pixel = index < count ? unsigned(sorted[index]) : 0;
    const float2 position = scaledPosition(pixel, width, scaleX, scaleY);
    const int cellX = (pixel % width) / grid.cellWidth;
    const int cellY = (pixel / width) / grid.cellHeight;
    bool available = index < count;
    for (int y = max(0, cellY - 1); y <= min(cellY + 1, grid.rows - 1) && available; ++y) {
      for (int x = max(0, cellX - 1); x <= min(cellX + 1, grid.columns - 1) && available; ++x) {
        for (int i = cellHeads[y * grid.columns + x]; i >= 0 && available; i = next[i]) {
          const float2 earlier = i < kCachedPositions ? positions[i]
              : scaledPosition(selected[i], width, scaleX, scaleY);
          available = !tooClose(position, earlier, minDistanceSquared);
        }
      }
    }
    unsigned remaining = __ballot_sync(kWarpMask, available);
    while (remaining && kept < limit) {
      const int first = __ffs(remaining) - 1;
      if (lane == first) {
        selected[kept] = pixel;
        if (kept < kCachedPositions) positions[kept] = position;
        const int cell = cellY * grid.columns + cellX;
        next[kept] = cellHeads[cell];
        cellHeads[cell] = kept;
      }
      const float2 accepted = make_float2(__shfl_sync(kWarpMask, position.x, first),
                                         __shfl_sync(kWarpMask, position.y, first));
      remaining &= __ballot_sync(kWarpMask,
          lane != first && !tooClose(position, accepted, minDistanceSquared));
      ++kept;
      __syncwarp(kWarpMask);
    }
  }
  if (lane == 0) *selectedCount = kept;
}

__device__ float refine(float center, float left, float right) {
  const float denominator = left - 2.0f * center + right;
  return denominator < -1e-7f
      ? fminf(0.5f, fmaxf(-0.5f, 0.5f * (left - right) / denominator)) : 0.0f;
}

__global__ void gatherDescriptors(Maps maps, const unsigned* selected, const int* count,
                                  Point* points, float* output) {
  if (int(blockIdx.x) >= *count) return;
  const int d = threadIdx.x;
  __shared__ int offsets[4];
  __shared__ float weights[4];
  __shared__ float squared[kDescriptorSize];
  if (d == 0) {
    const int index = selected[blockIdx.x];
    const float center = maps.scores[index];
    const float x = float(index % maps.scoreWidth) + (maps.superpoint ? 0.f :
        refine(center, maps.scores[index - 1], maps.scores[index + 1]));
    const float y = float(index / maps.scoreWidth) + (maps.superpoint ? 0.f :
        refine(center, maps.scores[index - maps.scoreWidth], maps.scores[index + maps.scoreWidth]));
    points[blockIdx.x] = {x, y, center};

    // SuperPoint stride-8 grid_sample uses align_corners=true.
    const float fx = maps.superpoint ?
        (x - 3.5f) * (maps.descriptorWidth - 1) / (maps.scoreWidth - 4.5f) :
        fminf(float(maps.descriptorWidth - 1),
              fmaxf(0.f, (x + 0.5f) * (float(maps.descriptorWidth) / maps.scoreWidth) - 0.5f));
    const float fy = maps.superpoint ?
        (y - 3.5f) * (maps.descriptorHeight - 1) / (maps.scoreHeight - 4.5f) :
        fminf(float(maps.descriptorHeight - 1),
              fmaxf(0.f, (y + 0.5f) * (float(maps.descriptorHeight) / maps.scoreHeight) - 0.5f));
    const int x0 = int(fx), y0 = int(fy);
    const int x1 = min(x0 + 1, maps.descriptorWidth - 1);
    const int y1 = min(y0 + 1, maps.descriptorHeight - 1);
    const float wx = fx - x0, wy = fy - y0;
    offsets[0] = y0 * maps.descriptorWidth + x0;
    offsets[1] = y0 * maps.descriptorWidth + x1;
    offsets[2] = y1 * maps.descriptorWidth + x0;
    offsets[3] = y1 * maps.descriptorWidth + x1;
    weights[0] = (1.0f - wx) * (1.0f - wy);
    weights[1] = wx * (1.0f - wy);
    weights[2] = (1.0f - wx) * wy;
    weights[3] = wx * wy;
  }
  __syncthreads();

  const int stride = maps.descriptorNchw ? 1 : kDescriptorSize;
  const int channelOffset = maps.descriptorNchw ? d * maps.descriptorWidth * maps.descriptorHeight : d;
  const float* channel = maps.descriptors + channelOffset;
  float value = weights[0] * channel[offsets[0] * stride];
  for (int i = 1; i < 4; ++i) value += weights[i] * channel[offsets[i] * stride];
  squared[d] = value * value;
  for (int half = kDescriptorSize / 2; half > 0; half /= 2) {
    __syncthreads();
    if (d < half) squared[d] += squared[d + half];
  }
  __syncthreads();
  const float norm = sqrtf(squared[0]);
  output[blockIdx.x * kDescriptorSize + d] = norm > 1e-12f ? value / norm : value;
}

// Complete any queued copies before a caller reuses TensorRT's buffers after a failed operation.
bool finish(cudaStream_t stream, bool submitted) {
  const cudaError_t result = cudaStreamSynchronize(stream);
  return submitted && result == cudaSuccess;
}

}  // namespace

struct Postprocessor::Workspace {
  Buffer<int> offsets;  // {0, number of detected peaks}, supplied to the segmented sort.
  Buffer<PeakKey> peaks;
  Buffer<PeakKey> sorted;
  Buffer<char> sortStorage;
  int peakCapacity = 0;
  size_t sortBytes = 0;
  Buffer<unsigned> selected;
  Buffer<int> cellHeads;
  Buffer<int> next;
  Buffer<int> count;
  Buffer<int, true> hostCount;
  Buffer<Point> points;
  Buffer<Point, true> hostPoints;
  Buffer<float> descriptors;
  Buffer<float, true> hostDescriptors;
};

Postprocessor::Postprocessor() : workspace_(std::make_unique<Workspace>()) {}
Postprocessor::~Postprocessor() = default;

bool Postprocessor::run(const Maps& maps, float threshold, int radius, int maxKeypoints,
                        float scaleX, float scaleY, float minDistancePx, cudaStream_t stream,
                        Result& result) {
  result = {};
  const int border = std::max(4, radius);
  if (maxKeypoints <= 0 || border > (std::min(maps.scoreWidth, maps.scoreHeight) - 1) / 2)
    return finish(stream, true);
  if (maps.scoreWidth <= 0 || maps.scoreHeight <= 0 || !(scaleX > 0.0f) || !(scaleY > 0.0f)
      || !std::isfinite(scaleX) || !std::isfinite(scaleY)
      || size_t(maps.scoreWidth) * maps.scoreHeight > std::numeric_limits<int>::max())
    return finish(stream, false);
  const int width = maps.scoreWidth - 2 * border;
  const int height = maps.scoreHeight - 2 * border;
  const int capacity = width * height;
  const int limit = std::min(maxKeypoints, capacity);

  auto& w = *workspace_;
  if (!w.offsets.reserve(2) || !w.peaks.reserve(capacity) || !w.sorted.reserve(capacity))
    return finish(stream, false);
  if (capacity != w.peakCapacity) {
    size_t sortBytes = 0;
    if (cub::DeviceSegmentedSort::SortKeys(nullptr, sortBytes, w.peaks.data(), w.sorted.data(),
            capacity, 1, w.offsets.data(), w.offsets.data() + 1, stream) != cudaSuccess
        || !w.sortStorage.reserve(sortBytes)) return finish(stream, false);
    w.peakCapacity = capacity;
    w.sortBytes = sortBytes;
  }
  const size_t descriptorCount = size_t(limit) * kDescriptorSize;
  if (!w.selected.reserve(limit) || !w.points.reserve(limit) || !w.hostPoints.reserve(limit)
      || !w.descriptors.reserve(descriptorCount) || !w.hostDescriptors.reserve(descriptorCount)
      || !w.count.reserve(1) || !w.hostCount.reserve(1)) return finish(stream, false);
  SearchGrid grid{};
  if (minDistancePx > 0.0f) {
    grid.cellWidth = cellSize(minDistancePx, scaleX, maps.scoreWidth);
    grid.cellHeight = cellSize(minDistancePx, scaleY, maps.scoreHeight);
    grid.columns = (maps.scoreWidth - 1) / grid.cellWidth + 1;
    grid.rows = (maps.scoreHeight - 1) / grid.cellHeight + 1;
    const size_t cells = size_t(grid.columns) * grid.rows;
    if (!w.cellHeads.reserve(cells) || !w.next.reserve(limit)
        || cudaMemsetAsync(w.cellHeads.data(), -1, cells * sizeof(int), stream) != cudaSuccess)
      return finish(stream, false);
  }
  if (cudaMemsetAsync(w.offsets.data(), 0, 2 * sizeof(int), stream) != cudaSuccess)
    return finish(stream, false);
  const dim3 threads(32, 8);
  const dim3 blocks((width + threads.x - 1) / threads.x, (height + threads.y - 1) / threads.y);
  detectPeaks<<<blocks, threads, 0, stream>>>(maps, threshold, radius, border, w.peaks.data(),
                                            w.offsets.data() + 1);
  if (cudaGetLastError() != cudaSuccess || cub::DeviceSegmentedSort::SortKeys(w.sortStorage.data(),
          w.sortBytes, w.peaks.data(), w.sorted.data(), capacity, 1, w.offsets.data(),
          w.offsets.data() + 1, stream) != cudaSuccess) return finish(stream, false);
  selectPeaks<<<1, kWarpSize, 0, stream>>>(w.sorted.data(), w.offsets.data() + 1, maps.scoreWidth,
      limit, scaleX, scaleY, minDistancePx, grid, w.cellHeads.data(), w.next.data(),
      w.selected.data(), w.count.data());
  if (cudaGetLastError() != cudaSuccess) return finish(stream, false);
  gatherDescriptors<<<limit, kDescriptorSize, 0, stream>>>(maps, w.selected.data(), w.count.data(),
                                                          w.points.data(), w.descriptors.data());
  // Read a bounded output buffer to avoid a CPU round trip for the count.
  // Only the prefix given by count belongs to this image.
  if (!finish(stream, cudaGetLastError() == cudaSuccess &&
      cudaMemcpyAsync(w.hostCount.data(), w.count.data(), sizeof(int),
                      cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
      cudaMemcpyAsync(w.hostPoints.data(), w.points.data(), limit * sizeof(Point),
                      cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
      cudaMemcpyAsync(w.hostDescriptors.data(), w.descriptors.data(), descriptorCount * sizeof(float),
                      cudaMemcpyDeviceToHost, stream) == cudaSuccess)) return false;
  result = {w.hostPoints.data(), w.hostDescriptors.data(), *w.hostCount.data()};
  return true;
}

}  // namespace okvis::hfnet_cuda
