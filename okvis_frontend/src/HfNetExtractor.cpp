/**
 * OKVIS2-X - TensorRT HFNet local keypoint/descriptor & NetVLAD global descriptor extractor.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <okvis/HfNetExtractor.hpp>
#include <okvis/DescriptorMatching.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

#include <glog/logging.h>
#include <opencv2/imgproc.hpp>

#ifdef OKVIS_USE_HFNET
#include "HfNetCuda.hpp"
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#endif

namespace okvis {

#ifdef OKVIS_USE_HFNET

namespace {

class TrtLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    switch (severity) {
      case Severity::kINTERNAL_ERROR:
      case Severity::kERROR:
        LOG(ERROR) << "[HFNet-TRT] " << msg;
        break;
      case Severity::kWARNING:
        LOG(WARNING) << "[HFNet-TRT] " << msg;
        break;
      default:
        break;
    }
  }
};

size_t dataTypeSize(nvinfer1::DataType type) {
  switch (type) {
    case nvinfer1::DataType::kFLOAT:
    case nvinfer1::DataType::kINT32:
      return 4;
    case nvinfer1::DataType::kHALF:
    case nvinfer1::DataType::kBF16:
      return 2;
    case nvinfer1::DataType::kINT8:
    case nvinfer1::DataType::kBOOL:
    case nvinfer1::DataType::kUINT8:
    case nvinfer1::DataType::kFP8:
      return 1;
    case nvinfer1::DataType::kINT64:
      return 8;
    default:
      return 4;
  }
}

struct TensorBinding {
  std::string name;
  nvinfer1::TensorIOMode mode = nvinfer1::TensorIOMode::kOUTPUT;
  nvinfer1::DataType dtype = nvinfer1::DataType::kFLOAT;
  nvinfer1::Dims dims{};
  size_t elementCount = 0;
  size_t byteSize = 0;
  void* devicePtr = nullptr;
};

struct TrtEngineRunner {
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  cudaStream_t stream = nullptr;
  std::vector<TensorBinding> bindings;
  int inputIdx = -1;
  int inputH = 480;
  int inputW = 640;
  bool inputNchw = false;
  cv::Mat resizedScratch;
  cv::Mat inputFloatScratch;
  std::vector<float> scoreHostScratch;
  std::vector<float> descHostScratch;
  std::unique_ptr<hfnet_cuda::Postprocessor> cudaPostprocessor;
  mutable std::mutex mutex;

  ~TrtEngineRunner() {
    for (auto& b : bindings) {
      if (b.devicePtr) {
        cudaFree(b.devicePtr);
        b.devicePtr = nullptr;
      }
    }
    if (stream) {
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }

  bool load(const std::string& enginePath, TrtLogger& logger,
            int desiredH, int desiredW) {
    std::ifstream file(enginePath, std::ios::binary | std::ios::ate);
    if (!file.good()) {
      LOG(ERROR) << "HFNet TensorRT engine file not found: " << enginePath;
      return false;
    }
    const std::streamsize size = file.tellg();
    if (size <= 0) {
      LOG(ERROR) << "HFNet TensorRT engine file is empty: " << enginePath;
      return false;
    }
    file.seekg(0, std::ios::beg);
    std::vector<char> buffer(static_cast<size_t>(size));
    if (!file.read(buffer.data(), size)) {
      LOG(ERROR) << "Failed to read HFNet TensorRT engine: " << enginePath;
      return false;
    }

    runtime.reset(nvinfer1::createInferRuntime(logger));
    if (!runtime) return false;
    engine.reset(runtime->deserializeCudaEngine(buffer.data(), buffer.size()));
    if (!engine) return false;
    context.reset(engine->createExecutionContext());
    if (!context) return false;
    if (cudaStreamCreate(&stream) != cudaSuccess) return false;

    const int nbTensors = engine->getNbIOTensors();
    bindings.resize(size_t(nbTensors));

    // Pass 1: discover input tensor and resolve dynamic shapes if any.
    for (int i = 0; i < nbTensors; ++i) {
      const char* name = engine->getIOTensorName(i);
      auto& b = bindings[size_t(i)];
      b.name = name;
      b.mode = engine->getTensorIOMode(name);
      b.dtype = engine->getTensorDataType(name);
      b.dims = engine->getTensorShape(name);
      if (b.mode == nvinfer1::TensorIOMode::kINPUT) {
        inputIdx = i;
        bool hasDynamic = false;
        for (int d = 0; d < b.dims.nbDims; ++d) {
          if (b.dims.d[d] < 0) hasDynamic = true;
        }
        if (b.dims.nbDims == 4) {
          // Determine NCHW [1,1,H,W] vs NHWC [1,H,W,1].
          if (b.dims.d[1] == 1 && b.dims.d[3] != 1) {
            inputNchw = true;
            if (b.dims.d[0] < 0) b.dims.d[0] = 1;
            if (b.dims.d[2] < 0) b.dims.d[2] = desiredH;
            if (b.dims.d[3] < 0) b.dims.d[3] = desiredW;
            inputH = int(b.dims.d[2]);
            inputW = int(b.dims.d[3]);
          } else {
            inputNchw = false;
            if (b.dims.d[0] < 0) b.dims.d[0] = 1;
            if (b.dims.d[1] < 0) b.dims.d[1] = desiredH;
            if (b.dims.d[2] < 0) b.dims.d[2] = desiredW;
            if (b.dims.d[3] < 0) b.dims.d[3] = 1;
            inputH = int(b.dims.d[1]);
            inputW = int(b.dims.d[2]);
          }
          if (hasDynamic) context->setInputShape(name, b.dims);
        } else if (b.dims.nbDims == 3) {
          inputNchw = false;
          if (b.dims.d[0] < 0) b.dims.d[0] = 1;
          if (b.dims.d[1] < 0) b.dims.d[1] = desiredH;
          if (b.dims.d[2] < 0) b.dims.d[2] = desiredW;
          inputH = int(b.dims.d[1]);
          inputW = int(b.dims.d[2]);
          if (hasDynamic) context->setInputShape(name, b.dims);
        }
      }
    }

    if (inputIdx < 0) {
      LOG(ERROR) << "HFNet TensorRT engine has no input tensor: " << enginePath;
      return false;
    }

    // Pass 2: query resolved output shapes and allocate device buffers for every I/O tensor.
    for (int i = 0; i < nbTensors; ++i) {
      auto& b = bindings[size_t(i)];
      b.dims = context->getTensorShape(b.name.c_str());
      size_t count = 1;
      for (int d = 0; d < b.dims.nbDims; ++d) {
        if (b.dims.d[d] <= 0) {
          LOG(ERROR) << "Unresolved dimension on tensor " << b.name << " in " << enginePath;
          return false;
        }
        count *= size_t(b.dims.d[d]);
      }
      b.elementCount = count;
      b.byteSize = count * dataTypeSize(b.dtype);
      if (cudaMalloc(&b.devicePtr, b.byteSize) != cudaSuccess) {
        LOG(ERROR) << "cudaMalloc failed (" << b.byteSize << " bytes) for tensor " << b.name;
        return false;
      }
      if (!context->setTensorAddress(b.name.c_str(), b.devicePtr)) {
        LOG(ERROR) << "setTensorAddress failed for tensor " << b.name;
        return false;
      }
    }
    LOG(INFO) << "Loaded HFNet TensorRT engine " << enginePath
              << " (input " << inputW << "x" << inputH
              << (inputNchw ? " NCHW" : " NHWC") << ", " << nbTensors << " I/O tensors)";
    return true;
  }

  int findOutputBySubstring(const std::string& sub) const {
    for (size_t i = 0; i < bindings.size(); ++i) {
      if (bindings[i].mode == nvinfer1::TensorIOMode::kOUTPUT &&
          bindings[i].name.find(sub) != std::string::npos) {
        return int(i);
      }
    }
    return -1;
  }
};

}  // namespace

struct HfNetExtractor::Impl {
  HfNetConfig config;
  TrtLogger logger;
  std::unique_ptr<TrtEngineRunner> localRunner;
  std::unique_ptr<TrtEngineRunner> globalRunner;
  int scoreOutputIdx = -1;
  int descOutputIdx = -1;
  int globalOutputIdx = -1;

  explicit Impl(const HfNetConfig& cfg) : config(cfg) {
    if (!config.localEnginePath.empty()) {
      auto runner = std::make_unique<TrtEngineRunner>();
      if (runner->load(config.localEnginePath, logger,
                       config.inputHeight, config.inputWidth)) {
        scoreOutputIdx = runner->findOutputBySubstring("DepthToSpace");
        if (scoreOutputIdx < 0) scoreOutputIdx = runner->findOutputBySubstring("scores_dense");
        descOutputIdx = runner->findOutputBySubstring("l2_normalize");
        if (descOutputIdx < 0) descOutputIdx = runner->findOutputBySubstring("descriptor");

        // Fallback by tensor rank/channel dimensions if names were stripped.
        if (scoreOutputIdx < 0 || descOutputIdx < 0) {
          for (size_t i = 0; i < runner->bindings.size(); ++i) {
            const auto& b = runner->bindings[i];
            if (b.mode != nvinfer1::TensorIOMode::kOUTPUT) continue;
            bool has256 = false;
            for (int d = 0; d < b.dims.nbDims; ++d) {
              if (b.dims.d[d] == int(kHfNetDescriptorDim)) has256 = true;
            }
            if (has256 && descOutputIdx < 0) {
              descOutputIdx = int(i);
            } else if (!has256 && scoreOutputIdx < 0) {
              scoreOutputIdx = int(i);
            }
          }
        }

        if (scoreOutputIdx >= 0 && descOutputIdx >= 0) {
          const char* setting = std::getenv("OKVIS_HFNET_CUDA");
          if (config.cudaPostprocessing.value_or(setting && std::string_view(setting) == "1")) {
            runner->cudaPostprocessor = std::make_unique<hfnet_cuda::Postprocessor>();
          }
          localRunner = std::move(runner);
        } else {
          LOG(ERROR) << "HFNet local engine missing expected score/descriptor outputs: "
                     << config.localEnginePath;
        }
      }
    }

    if (!config.globalEnginePath.empty()) {
      auto runner = std::make_unique<TrtEngineRunner>();
      if (runner->load(config.globalEnginePath, logger, 480, 640)) {
        globalOutputIdx = runner->findOutputBySubstring("global_descriptor");
        if (globalOutputIdx < 0) {
          for (size_t i = 0; i < runner->bindings.size(); ++i) {
            if (runner->bindings[i].mode == nvinfer1::TensorIOMode::kOUTPUT &&
                runner->bindings[i].elementCount == kHfNetGlobalDim) {
              globalOutputIdx = int(i);
              break;
            }
          }
        }
        if (globalOutputIdx >= 0) {
          globalRunner = std::move(runner);
        } else {
          LOG(ERROR) << "HFNet global engine missing 4096-D global_descriptor output: "
                     << config.globalEnginePath;
        }
      }
    }
  }
};

bool HfNetExtractor::isCompiledWithTensorRT() { return true; }

bool HfNetExtractor::hasLocalEngine() const { return impl_ && impl_->localRunner != nullptr; }

bool HfNetExtractor::hasGlobalEngine() const { return impl_ && impl_->globalRunner != nullptr; }

bool HfNetExtractor::extractLocal(const cv::Mat& grayImage,
                                  int maxKeypoints,
                                  float minDistancePx,
                                  std::vector<cv::KeyPoint>& keypoints,
                                  cv::Mat& descriptors) const {
  keypoints.clear();
  descriptors.release();
  if (!hasLocalEngine() || grayImage.empty()) return false;

  auto& runner = *impl_->localRunner;
  std::lock_guard<std::mutex> lock(runner.mutex);

  cv::Mat gray;
  if (grayImage.channels() == 1) {
    gray = grayImage;
  } else {
    cv::cvtColor(grayImage, gray, cv::COLOR_BGR2GRAY);
  }

  cv::Mat* resizedPtr = &gray;
  if (gray.cols != runner.inputW || gray.rows != runner.inputH) {
    cv::resize(gray, runner.resizedScratch, cv::Size(runner.inputW, runner.inputH), 0, 0, cv::INTER_AREA);
    resizedPtr = &runner.resizedScratch;
  }
  resizedPtr->convertTo(runner.inputFloatScratch, CV_32FC1);
  if (!runner.inputFloatScratch.isContinuous()) runner.inputFloatScratch = runner.inputFloatScratch.clone();

  const auto& inBinding = runner.bindings[size_t(runner.inputIdx)];
  const auto& scoreBinding = runner.bindings[size_t(impl_->scoreOutputIdx)];
  const auto& descBinding = runner.bindings[size_t(impl_->descOutputIdx)];

  if (cudaMemcpyAsync(inBinding.devicePtr, runner.inputFloatScratch.ptr<float>(),
                      inBinding.byteSize, cudaMemcpyHostToDevice, runner.stream) != cudaSuccess) {
    return false;
  }
  if (!runner.context->enqueueV3(runner.stream)) {
    return false;
  }

  auto& scoreHost = runner.scoreHostScratch;
  auto& descHost = runner.descHostScratch;
  const auto copyOutputMaps = [&] {
    scoreHost.resize(scoreBinding.elementCount);
    descHost.resize(descBinding.elementCount);
    const bool submitted = cudaMemcpyAsync(scoreHost.data(), scoreBinding.devicePtr,
        scoreBinding.byteSize, cudaMemcpyDeviceToHost, runner.stream) == cudaSuccess
        && cudaMemcpyAsync(descHost.data(), descBinding.devicePtr, descBinding.byteSize,
                          cudaMemcpyDeviceToHost, runner.stream) == cudaSuccess;
    const auto status = cudaStreamSynchronize(runner.stream);
    return submitted && status == cudaSuccess;
  };

  // Parse score map dimensions.
  int scoreH = runner.inputH;
  int scoreW = runner.inputW;
  if (scoreBinding.dims.nbDims == 4) {
    if (scoreBinding.dims.d[1] == 1) {
      scoreH = int(scoreBinding.dims.d[2]);
      scoreW = int(scoreBinding.dims.d[3]);
    } else {
      scoreH = int(scoreBinding.dims.d[1]);
      scoreW = int(scoreBinding.dims.d[2]);
    }
  } else if (scoreBinding.dims.nbDims == 3) {
    scoreH = int(scoreBinding.dims.d[1]);
    scoreW = int(scoreBinding.dims.d[2]);
  }

  // Parse descriptor map dimensions (NHWC [1, Hd, Wd, 256] or NCHW [1, 256, Hd, Wd]).
  bool descNchw = false;
  int descH = scoreH / 8;
  int descW = scoreW / 8;
  if (descBinding.dims.nbDims == 4) {
    if (descBinding.dims.d[1] == int(kHfNetDescriptorDim)) {
      descNchw = true;
      descH = int(descBinding.dims.d[2]);
      descW = int(descBinding.dims.d[3]);
    } else {
      descNchw = false;
      descH = int(descBinding.dims.d[1]);
      descW = int(descBinding.dims.d[2]);
    }
  }

  // 2D NMS on score map.
  const float threshold = impl_->config.keypointThreshold;
  const int nmsR = std::max(1, impl_->config.nmsRadius);
  const int border = std::max(4, nmsR);
  const float scaleX = float(gray.cols) / float(scoreW);
  const float scaleY = float(gray.rows) / float(scoreH);
  const float kpScaleSize = std::max(8.0f, 6.0f * std::max(scaleX, scaleY));
  const auto addKeypoint = [&](float subX, float subY, float score) {
    const float x = std::clamp((subX + 0.5f) * scaleX - 0.5f, 0.0f, float(gray.cols - 1));
    const float y = std::clamp((subY + 0.5f) * scaleY - 0.5f, 0.0f, float(gray.rows - 1));
    keypoints.emplace_back(x, y, kpScaleSize, -1.0f, score);
  };
  const hfnet_cuda::Maps maps{static_cast<const float*>(scoreBinding.devicePtr),
      static_cast<const float*>(descBinding.devicePtr), scoreW, scoreH, descW, descH, descNchw};
  const bool cudaLayout = scoreBinding.dtype == nvinfer1::DataType::kFLOAT
      && descBinding.dtype == nvinfer1::DataType::kFLOAT
      && scoreBinding.elementCount == size_t(scoreW) * scoreH
      && descBinding.elementCount == size_t(descW) * descH * kHfNetDescriptorDim;
  if (runner.cudaPostprocessor && !cudaLayout) {
    LOG(WARNING) << "HFNet CUDA postprocessing requires FP32 score and descriptor maps.";
    runner.cudaPostprocessor.reset();
  }
  if (runner.cudaPostprocessor) {
    hfnet_cuda::Postprocessor::Result output;
    if (runner.cudaPostprocessor->run(maps, threshold, nmsR, maxKeypoints,
            scaleX, scaleY, minDistancePx, runner.stream, output)) {
      LOG_FIRST_N(INFO, 1) << "HFNet CUDA postprocessing active (GPU sort and greedy selection)";
      keypoints.reserve(output.count);
      descriptors.create(output.count, int(kHfNetDescriptorDim), CV_32FC1);
      if (output.count > 0) {
        std::memcpy(descriptors.data, output.descriptors,
                    size_t(output.count) * kHfNetDescriptorDim * sizeof(float));
      }
      for (int i = 0; i < output.count; ++i) {
        const auto& point = output.points[i];
        addKeypoint(point.x, point.y, point.score);
      }
      return true;
    }
    LOG(WARNING) << "HFNet CUDA postprocessing failed. Using CPU postprocessing.";
    runner.cudaPostprocessor.reset();
  }
  if (!copyOutputMaps()) return false;

  using hfnet_cuda::Candidate;
  std::vector<Candidate> candidates;
  candidates.reserve(2048);
  for (int y = border; y < scoreH - border; ++y) {
    const float* rowPtr = scoreHost.data() + size_t(y) * size_t(scoreW);
    for (int x = border; x < scoreW - border; ++x) {
      const float val = rowPtr[x];
      if (!(val >= threshold)) continue;
      bool isMax = true;
      for (int dy = -nmsR; dy <= nmsR && isMax; ++dy) {
        const float* nRow = scoreHost.data() + size_t(y + dy) * size_t(scoreW);
        for (int dx = -nmsR; dx <= nmsR; ++dx) {
          if (nRow[x + dx] > val) {
            isMax = false;
            break;
          }
        }
      }
      if (isMax) candidates.push_back(Candidate{x, y, val});
    }
  }

  // Match the GPU tie rule by keeping equal scores in scan order.
  std::stable_sort(candidates.begin(), candidates.end(),
                   [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
  const float minDistSq = minDistancePx * minDistancePx;

  std::vector<Candidate> kept;
  kept.reserve(size_t(std::max(1, maxKeypoints)));
  for (const auto& c : candidates) {
    if (int(kept.size()) >= maxKeypoints) break;
    const float ox = (float(c.x) + 0.5f) * scaleX - 0.5f;
    const float oy = (float(c.y) + 0.5f) * scaleY - 0.5f;
    if (minDistancePx > 0.0f) {
      bool tooClose = false;
      for (const auto& k : kept) {
        const float kx = (float(k.x) + 0.5f) * scaleX - 0.5f;
        const float ky = (float(k.y) + 0.5f) * scaleY - 0.5f;
        const float dx = ox - kx;
        const float dy = oy - ky;
        if (dx * dx + dy * dy < minDistSq) {
          tooClose = true;
          break;
        }
      }
      if (tooClose) continue;
    }
    kept.push_back(c);
  }

  const size_t nKpts = kept.size();
  keypoints.reserve(nKpts);
  descriptors.create(int(nKpts), int(kHfNetDescriptorDim), CV_32FC1);

  const float descScaleX = float(descW) / float(scoreW);
  const float descScaleY = float(descH) / float(scoreH);
  const size_t descPlaneSize = size_t(descH) * size_t(descW);
  for (size_t i = 0; i < nKpts; ++i) {
    const auto& c = kept[i];
    // 1D quadratic sub-pixel peak refinement on the score map to reduce quantization jitter
    // when upscaling from network resolution (640x480) to high-res cameras (e.g. 1224x1024).
    float subX = float(c.x);
    float subY = float(c.y);
    if (c.x > 0 && c.x + 1 < scoreW && c.y > 0 && c.y + 1 < scoreH) {
      const float sC = scoreHost[size_t(c.y) * size_t(scoreW) + size_t(c.x)];
      const float sL = scoreHost[size_t(c.y) * size_t(scoreW) + size_t(c.x - 1)];
      const float sR = scoreHost[size_t(c.y) * size_t(scoreW) + size_t(c.x + 1)];
      const float sU = scoreHost[size_t(c.y - 1) * size_t(scoreW) + size_t(c.x)];
      const float sD = scoreHost[size_t(c.y + 1) * size_t(scoreW) + size_t(c.x)];
      const float denomX = sL - 2.0f * sC + sR;
      const float denomY = sU - 2.0f * sC + sD;
      if (denomX < -1e-7f) {
        subX += std::clamp(0.5f * (sL - sR) / denomX, -0.5f, 0.5f);
      }
      if (denomY < -1e-7f) {
        subY += std::clamp(0.5f * (sU - sD) / denomY, -0.5f, 0.5f);
      }
    }

    addKeypoint(subX, subY, c.score);

    // Bilinear interpolation in descriptor feature map.
    const float fx = std::clamp((subX + 0.5f) * descScaleX - 0.5f,
                                0.0f, float(descW - 1));
    const float fy = std::clamp((subY + 0.5f) * descScaleY - 0.5f,
                                0.0f, float(descH - 1));
    const int x0 = int(std::floor(fx));
    const int y0 = int(std::floor(fy));
    const int x1 = std::min(x0 + 1, descW - 1);
    const int y1 = std::min(y0 + 1, descH - 1);
    const float wx = fx - float(x0);
    const float wy = fy - float(y0);
    const float w00 = (1.0f - wx) * (1.0f - wy);
    const float w10 = wx * (1.0f - wy);
    const float w01 = (1.0f - wx) * wy;
    const float w11 = wx * wy;

    float* outRow = descriptors.ptr<float>(int(i));
    if (!descNchw) {
      const float* p00 = descHost.data() + (size_t(y0) * size_t(descW) + size_t(x0)) * kHfNetDescriptorDim;
      const float* p10 = descHost.data() + (size_t(y0) * size_t(descW) + size_t(x1)) * kHfNetDescriptorDim;
      const float* p01 = descHost.data() + (size_t(y1) * size_t(descW) + size_t(x0)) * kHfNetDescriptorDim;
      const float* p11 = descHost.data() + (size_t(y1) * size_t(descW) + size_t(x1)) * kHfNetDescriptorDim;
      for (size_t d = 0; d < kHfNetDescriptorDim; ++d) {
        outRow[d] = w00 * p00[d] + w10 * p10[d] + w01 * p01[d] + w11 * p11[d];
      }
    } else {
      const size_t idx00 = size_t(y0) * size_t(descW) + size_t(x0);
      const size_t idx10 = size_t(y0) * size_t(descW) + size_t(x1);
      const size_t idx01 = size_t(y1) * size_t(descW) + size_t(x0);
      const size_t idx11 = size_t(y1) * size_t(descW) + size_t(x1);
      for (size_t d = 0; d < kHfNetDescriptorDim; ++d) {
        const float* plane = descHost.data() + d * descPlaneSize;
        outRow[d] = w00 * plane[idx00] + w10 * plane[idx10] +
                    w01 * plane[idx01] + w11 * plane[idx11];
      }
    }
    hfnetL2Normalize(outRow, kHfNetDescriptorDim);
  }

  return true;
}

bool HfNetExtractor::extractGlobal(const cv::Mat& grayImage,
                                   std::vector<float>& globalDescriptor) const {
  globalDescriptor.clear();
  if (!hasGlobalEngine() || grayImage.empty()) return false;

  auto& runner = *impl_->globalRunner;
  std::lock_guard<std::mutex> lock(runner.mutex);

  cv::Mat gray;
  if (grayImage.channels() == 1) {
    gray = grayImage;
  } else {
    cv::cvtColor(grayImage, gray, cv::COLOR_BGR2GRAY);
  }

  cv::Mat* resizedPtr = &gray;
  if (gray.cols != runner.inputW || gray.rows != runner.inputH) {
    cv::resize(gray, runner.resizedScratch, cv::Size(runner.inputW, runner.inputH), 0, 0, cv::INTER_AREA);
    resizedPtr = &runner.resizedScratch;
  }
  resizedPtr->convertTo(runner.inputFloatScratch, CV_32FC1);
  if (!runner.inputFloatScratch.isContinuous()) runner.inputFloatScratch = runner.inputFloatScratch.clone();

  const auto& inBinding = runner.bindings[size_t(runner.inputIdx)];
  const auto& outBinding = runner.bindings[size_t(impl_->globalOutputIdx)];
  globalDescriptor.resize(outBinding.elementCount);

  if (cudaMemcpyAsync(inBinding.devicePtr, runner.inputFloatScratch.ptr<float>(),
                      inBinding.byteSize, cudaMemcpyHostToDevice, runner.stream) != cudaSuccess ||
      !runner.context->enqueueV3(runner.stream) ||
      cudaMemcpyAsync(globalDescriptor.data(), outBinding.devicePtr,
                      outBinding.byteSize, cudaMemcpyDeviceToHost, runner.stream) != cudaSuccess ||
      cudaStreamSynchronize(runner.stream) != cudaSuccess) {
    globalDescriptor.clear();
    return false;
  }

  hfnetL2Normalize(globalDescriptor.data(), globalDescriptor.size());
  return true;
}

#else

struct HfNetExtractor::Impl {
  explicit Impl(const HfNetConfig&) {}
};

bool HfNetExtractor::isCompiledWithTensorRT() { return false; }
bool HfNetExtractor::hasLocalEngine() const { return false; }
bool HfNetExtractor::hasGlobalEngine() const { return false; }

bool HfNetExtractor::extractLocal(const cv::Mat&, int, float,
                                  std::vector<cv::KeyPoint>&, cv::Mat&) const {
  LOG_FIRST_N(ERROR, 1)
      << "HFNet local extraction requested, but OKVIS2-X was built without -DUSE_HFNET=ON (TensorRT).";
  return false;
}

bool HfNetExtractor::extractGlobal(const cv::Mat&, std::vector<float>&) const {
  LOG_FIRST_N(ERROR, 1)
      << "HFNet global descriptor extraction requested, but OKVIS2-X was built without -DUSE_HFNET=ON (TensorRT).";
  return false;
}

#endif

HfNetExtractor::HfNetExtractor(const HfNetConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}

HfNetExtractor::~HfNetExtractor() = default;

}  // namespace okvis
