// SPDX-License-Identifier: BSD-3-Clause
#ifndef OKVIS_HFNET_CUDA_HPP_
#define OKVIS_HFNET_CUDA_HPP_

#include <cuda_runtime_api.h>
#include <memory>

namespace okvis::hfnet_cuda {

struct Candidate {
  int x;
  int y;
  float score;
};

struct Point {
  float x;
  float y;
  float score;
};

struct Maps {
  const float* scores;
  const float* descriptors;
  int scoreWidth;
  int scoreHeight;
  int descriptorWidth;
  int descriptorHeight;
  bool descriptorNchw;
  bool superPoint;
  bool hostNormalization = false;
};

class Postprocessor {
 public:
  // This view remains valid until the next run on the same postprocessor.
  struct Result {
    const Point* points = nullptr;
    const float* descriptors = nullptr;
    int count = 0;
  };

  Postprocessor();
  ~Postprocessor();

  bool run(const Maps& maps, float threshold, int radius, int maxKeypoints,
           float scaleX, float scaleY, float minDistancePx, cudaStream_t stream,
           Result& result);

 private:
  struct Workspace;
  std::unique_ptr<Workspace> workspace_;
};

}  // namespace okvis::hfnet_cuda
#endif  // OKVIS_HFNET_CUDA_HPP_
