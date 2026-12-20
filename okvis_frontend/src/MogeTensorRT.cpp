// SPDX-License-Identifier: BSD-3-Clause
#include "MogeInference.hpp"
#include "TensorRtLogger.hpp"
#include <cuda_runtime_api.h>
#include <glog/logging.h>
#include <fstream>
#include <stdexcept>

namespace okvis {
namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("MoGe CUDA error: ") + cudaGetErrorString(status));
}

struct Stream {
  cudaStream_t handle = nullptr;
  Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(handle); }
};

using Buffer = std::unique_ptr<void, decltype(&cudaFree)>;

class MogeTensorRT final : public MogeBackend {
 public:
  explicit MogeTensorRT(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamsize length = file.tellg();
    if (length <= 0) throw std::runtime_error("Missing or empty MoGe engine: " + path);
    std::vector<char> data(static_cast<size_t>(length));
    file.seekg(0);
    if (!file.read(data.data(), length)) throw std::runtime_error("Cannot read MoGe engine: " + path);
    runtime_.reset(nvinfer1::createInferRuntime(tensorRtLogger()));
    if (runtime_) engine_.reset(runtime_->deserializeCudaEngine(data.data(), data.size()));
    if (engine_) context_.reset(engine_->createExecutionContext());
    if (!context_) throw std::runtime_error("Cannot load MoGe engine. Rebuild it on this GPU: " + path);
    const auto shape = engine_->getTensorShape("image");
    if (engine_->getNbIOTensors() != 5 || shape.nbDims != 4 || shape.d[0] != 1 || shape.d[1] != 3
        || shape.d[2] <= 0 || shape.d[3] <= 0)
      throw std::runtime_error("Expected a fixed-shape MoGe-2 ViT-S engine");
    height_ = int(shape.d[2]);
    width_ = int(shape.d[3]);
    image_ = bind("image", {1, 3, height_, width_}, nvinfer1::TensorIOMode::kINPUT);
    points_ = bind("points", {1, height_, width_, 3});
    normal_ = bind("normal", {1, height_, width_, 3});
    mask_ = bind("mask", {1, height_, width_});
    scale_ = bind("scale", {1});
    maskHost_.resize(size_t(width_) * height_);
    pointsHost_.resize(3 * maskHost_.size());
    LOG(INFO) << "MoGe TensorRT " << width_ << "x" << height_ << " loaded from " << path;
  }

  MogeOutput run(std::vector<float>& input, int height, int width) override {
    if (height != height_ || width != width_ || input.size() != pointsHost_.size())
      throw std::runtime_error("MoGe engine shape mismatch. Check moge_tokens and camera aspect ratio.");
    const auto stream = stream_.handle;
    check(cudaMemcpyAsync(image_.get(), input.data(), input.size() * sizeof(float),
                          cudaMemcpyHostToDevice, stream));
    if (!context_->enqueueV3(stream)) throw std::runtime_error("MoGe TensorRT inference failed");
    // The normals are not used for sparse depth. Keep them on the device.
    check(cudaMemcpyAsync(pointsHost_.data(), points_.get(), pointsHost_.size() * sizeof(float),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(maskHost_.data(), mask_.get(), maskHost_.size() * sizeof(float),
                          cudaMemcpyDeviceToHost, stream));
    float scale;
    check(cudaMemcpyAsync(&scale, scale_.get(), sizeof(float), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    return {pointsHost_.data(), maskHost_.data(), scale};
  }

 private:
  Buffer bind(const char* name, std::initializer_list<int> shape,
              nvinfer1::TensorIOMode mode = nvinfer1::TensorIOMode::kOUTPUT) {
    const auto dims = engine_->getTensorShape(name);
    if (engine_->getTensorIOMode(name) != mode || dims.nbDims != int(shape.size())
        || !std::equal(shape.begin(), shape.end(), dims.d)
        || engine_->getTensorDataType(name) != nvinfer1::DataType::kFLOAT
        || engine_->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR)
      throw std::runtime_error(std::string("Unexpected MoGe engine tensor: ") + name);
    size_t bytes = sizeof(float);
    for (int n : shape) bytes *= n;
    void* ptr = nullptr;
    check(cudaMalloc(&ptr, bytes));
    Buffer buffer(ptr, cudaFree);
    if (!context_->setTensorAddress(name, ptr))
      throw std::runtime_error(std::string("Cannot bind MoGe tensor: ") + name);
    return buffer;
  }

  int height_ = 0, width_ = 0;
  Stream stream_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  Buffer image_{nullptr, cudaFree}, points_{nullptr, cudaFree}, normal_{nullptr, cudaFree};
  Buffer mask_{nullptr, cudaFree}, scale_{nullptr, cudaFree};
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  std::vector<float> maskHost_, pointsHost_;
};
}  // namespace

std::unique_ptr<MogeBackend> loadMogeEngine(const std::string& path) {
  return std::make_unique<MogeTensorRT>(path);
}
}  // namespace okvis
