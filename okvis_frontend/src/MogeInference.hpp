// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <okvis/MultiFrame.hpp>
#include <vector>

namespace okvis {
struct MogeOutput {
  const float* points;
  const float* mask;
  float scale;
};

class MogeBackend {
 public:
  virtual ~MogeBackend() = default;
  /// Output buffers belong to the backend until the next call.
  virtual MogeOutput run(std::vector<float>& input, int height, int width) = 0;
};

std::unique_ptr<MogeBackend> loadMogeEngine(const std::string& path);

class MogeInference {
 public:
  MogeInference(const std::string& model, int tokens);
  /// Raw inverse camera-Z at keypoint indices. Zero marks invalid or discontinuous depth.
  std::vector<double> predict(const MultiFrame& frame, size_t camera);
 private:
  int tokens_;
  std::unique_ptr<MogeBackend> impl_;
};
}  // namespace okvis
