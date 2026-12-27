/**
 * OKVIS2-X - TensorRT HFNet, SuperPoint and LightGlue inference.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <okvis/HfNetExtractor.hpp>
#include "LightGlueMatcher.hpp"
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
#include "VioCuda.hpp"
#include "TensorRtLogger.hpp"
#include <cuda_runtime_api.h>
#endif

namespace okvis {

#ifdef OKVIS_USE_HFNET

namespace {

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

  bool load(const std::string& enginePath, int desiredH, int desiredW) {
    std::ifstream file(enginePath, std::ios::binary | std::ios::ate);
    if (!file.good()) {
      LOG(ERROR) << "TensorRT engine file not found: " << enginePath;
      return false;
    }
    const std::streamsize size = file.tellg();
    if (size <= 0) {
      LOG(ERROR) << "TensorRT engine file is empty: " << enginePath;
      return false;
    }
    file.seekg(0, std::ios::beg);
    std::vector<char> buffer(static_cast<size_t>(size));
    if (!file.read(buffer.data(), size)) {
      LOG(ERROR) << "Failed to read TensorRT engine: " << enginePath;
      return false;
    }

    runtime.reset(nvinfer1::createInferRuntime(tensorRtLogger()));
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
      LOG(ERROR) << "TensorRT engine has no input tensor: " << enginePath;
      return false;
    }

    // Pass 2: query resolved output shapes and allocate device buffers for every I/O tensor.
    for (int i = 0; i < nbTensors; ++i) {
      auto& b = bindings[size_t(i)];
      b.dims = context->getTensorShape(b.name.c_str());
      if (b.dims.nbDims < 0 || engine->getTensorFormat(b.name.c_str()) != nvinfer1::TensorFormat::kLINEAR) {
        LOG(ERROR) << "Unsupported TensorRT I/O layout for " << b.name;
        return false;
      }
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
    LOG(INFO) << "Loaded TensorRT engine " << enginePath << " (" << nbTensors << " I/O tensors)";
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

  bool hasFloatImageInput() const {
    const auto& input = bindings.at(inputIdx);
    return input.dtype == nvinfer1::DataType::kFLOAT &&
           input.elementCount == size_t(inputH) * inputW;
  }

  bool hasScoreMap(int index) const {
    if (index < 0) return false;
    const auto& b = bindings.at(index);
    const auto& s = b.dims;
    const int h = s.nbDims == 4 && s.d[1] == 1 ? 2 : 1;
    return b.dtype == nvinfer1::DataType::kFLOAT &&
           (s.nbDims == 3 || s.nbDims == 4) && s.d[0] == 1 &&
           s.d[h] == inputH && s.d[h+1] == inputW &&
           b.elementCount == size_t(inputH) * inputW;
  }

  bool hasDescriptorMap(int index) const {
    if (index < 0) return false;
    const auto& b = bindings.at(index);
    const auto& s = b.dims;
    return b.dtype == nvinfer1::DataType::kFLOAT && s.nbDims == 4 && s.d[0] == 1 &&
           (s.d[1] == int(kHfNetDescriptorDim) || s.d[3] == int(kHfNetDescriptorDim));
  }
};

}  // namespace

struct LightGlueMatcher::Impl {
  TrtEngineRunner runner;
  std::vector<float> features;
  cv::Mat scores;
  int capacity = 0;
  int output = -1;
  float threshold = 0.f;
};

LightGlueMatcher::LightGlueMatcher(const std::string& path, int maxPoints, float threshold)
    : impl_(std::make_unique<Impl>()) {
  auto& r = impl_->runner;
  if (!r.load(path, 0, 0)) throw std::runtime_error("Cannot load LightGlue engine: " + path);
  impl_->output = r.findOutputBySubstring("assignment");
  if (impl_->output < 0 || r.bindings.size() != 2)
    throw std::runtime_error("Expected LightGlue features and assignment tensors");
  const auto& input = r.bindings[r.inputIdx];
  const auto& output = r.bindings[impl_->output];
  const auto& shape = input.dims;
  if (input.name != "features" || shape.nbDims != 3 || shape.d[0] != 2 || shape.d[2] != 259 ||
      output.dims.nbDims != 2 || output.dims.d[0] != shape.d[1] || output.dims.d[1] != shape.d[1] ||
      input.dtype != nvinfer1::DataType::kFLOAT || output.dtype != nvinfer1::DataType::kFLOAT ||
      maxPoints <= 0 || maxPoints > shape.d[1]) {
    throw std::runtime_error("Expected FP32 LightGlue [2,N,259] -> [N,N], N >= max_num_keypoints");
  }
  impl_->threshold = threshold;
  impl_->capacity = int(shape.d[1]);
  impl_->features.resize(input.elementCount);
  impl_->scores.create(impl_->capacity, impl_->capacity, CV_32F);
}

std::vector<HfNetMatch> LightGlueMatcher::match(const cv::Size& size,
    const std::vector<cv::KeyPoint>& previous, const cv::Mat& previousDescriptors,
    const std::vector<cv::KeyPoint>& current, const cv::Mat& currentDescriptors) {
  if (previous.empty() || current.empty()) return {};
  auto& r = impl_->runner;
  std::lock_guard<std::mutex> lock(r.mutex);
  const int n = impl_->capacity;
  const float scale = 2.f / std::max(size.width, size.height);
  std::fill(impl_->features.begin(), impl_->features.end(), 0.f);
  auto pack = [&](int side, const auto& keys, const cv::Mat& descriptors) {
    if (keys.size() > size_t(n) || descriptors.rows != int(keys.size()) ||
        !isHfNetDescriptorMat(descriptors)) throw std::runtime_error("Invalid LightGlue feature rows");
    for (int i = 0; i < n; ++i) {
      float* row = impl_->features.data() + (side * n + i) * 259;
      if (i >= descriptors.rows) {
        row[258] = -10000.f;  // Exclude padding from self/cross attention and assignment.
        continue;
      }
      std::copy_n(descriptors.ptr<float>(i), 256, row);
      row[256] = (keys[i].pt.x - size.width * .5f) * scale;
      row[257] = (keys[i].pt.y - size.height * .5f) * scale;
    }
  };
  pack(0, previous, previousDescriptors);
  pack(1, current, currentDescriptors);
  const auto& in = r.bindings[r.inputIdx];
  const auto& out = r.bindings[impl_->output];
  const bool submitted = cudaMemcpyAsync(in.devicePtr, impl_->features.data(), in.byteSize,
      cudaMemcpyHostToDevice, r.stream) == cudaSuccess && r.context->enqueueV3(r.stream);
  if (!submitted) {
    vio_cuda::wait(r.stream);
    throw std::runtime_error("LightGlue TensorRT submission failed");
  }
  std::vector<HfNetMatch> matches;
  const auto* compact = vio_cuda::enabled("OKVIS_CUDA_LIGHTGLUE") ?
      vio_cuda::mutual(static_cast<const float*>(out.devicePtr), int(previous.size()),
                       int(current.size()), n, impl_->threshold, r.stream) : nullptr;
  if (compact) {
    LOG_FIRST_N(INFO, 1) << "CUDA mutual LightGlue matching active";
    for (int i = 0; i < int(previous.size()); ++i)
      if (compact[i].index >= 0) matches.push_back({i, compact[i].index, compact[i].cost});
  } else {
    const auto copy = cudaMemcpyAsync(impl_->scores.data, out.devicePtr, out.byteSize,
                                      cudaMemcpyDeviceToHost, r.stream);
    if (!vio_cuda::wait(r.stream) || copy != cudaSuccess)
      throw std::runtime_error("LightGlue TensorRT inference failed");
    matches = mutualAssignments(impl_->scores(cv::Rect(0, 0, int(current.size()), int(previous.size()))),
                                impl_->threshold);
  }
  LOG_EVERY_N(INFO, 100) << "LightGlue matches=" << matches.size() << " previous=" << previous.size()
                         << " current=" << current.size() << " threshold=" << impl_->threshold;
  return matches;
}

struct HfNetExtractor::Impl {
  HfNetConfig config;
  std::unique_ptr<TrtEngineRunner> localRunner;
  std::unique_ptr<TrtEngineRunner> globalRunner;
  int scoreOutputIdx = -1;
  int descOutputIdx = -1;
  int globalOutputIdx = -1;

  explicit Impl(const HfNetConfig& cfg) : config(cfg) {
    if (!config.localEnginePath.empty()) {
      auto runner = std::make_unique<TrtEngineRunner>();
      if (runner->load(config.localEnginePath, config.inputHeight, config.inputWidth)) {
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

        if (config.superPoint) {
          const auto& image = runner->bindings.at(runner->inputIdx);
          if (image.name != "image" || !runner->inputNchw || !runner->hasDescriptorMap(descOutputIdx) ||
              !runner->hasScoreMap(scoreOutputIdx))
            throw std::runtime_error("Expected a SuperPoint engine from convert_superpoint_lightglue.py");
          const auto& desc = runner->bindings.at(descOutputIdx).dims;
          if (desc.d[1] != 256 || desc.d[2] * 8 != runner->inputH || desc.d[3] * 8 != runner->inputW)
            throw std::runtime_error("SuperPoint descriptor map must have stride 8 and 256 channels");
        }
        if (runner->hasFloatImageInput() && runner->hasDescriptorMap(descOutputIdx) &&
            runner->hasScoreMap(scoreOutputIdx)) {
          const char* setting = std::getenv("OKVIS_HFNET_CUDA");
          if (config.cudaPostprocessing.value_or(setting && std::string_view(setting) == "1")) {
            runner->cudaPostprocessor = std::make_unique<hfnet_cuda::Postprocessor>();
          }
          localRunner = std::move(runner);
        } else {
          LOG(ERROR) << "Local TensorRT engine missing expected score/descriptor outputs: "
                     << config.localEnginePath;
        }
      }
    }

    if (!config.globalEnginePath.empty()) {
      auto runner = std::make_unique<TrtEngineRunner>();
      if (runner->load(config.globalEnginePath, 480, 640)) {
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
        if (globalOutputIdx >= 0 && runner->hasFloatImageInput() &&
            runner->bindings[globalOutputIdx].dtype == nvinfer1::DataType::kFLOAT &&
            runner->bindings[globalOutputIdx].elementCount == kHfNetGlobalDim) {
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

  const auto& inBinding = runner.bindings[size_t(runner.inputIdx)];
  const auto& scoreBinding = runner.bindings[size_t(impl_->scoreOutputIdx)];
  const auto& descBinding = runner.bindings[size_t(impl_->descOutputIdx)];

  if (impl_->config.superPoint && gray.type() == CV_8UC1 &&
      vio_cuda::enabled("OKVIS_CUDA_PREPROCESS") &&
      vio_cuda::prepare(gray.data, gray.step, gray.cols, gray.rows,
                        static_cast<float*>(inBinding.devicePtr), runner.inputW, runner.inputH, runner.stream)) {
    LOG_FIRST_N(INFO, 1) << "CUDA area resize active";
  } else {
    cv::Mat* resizedPtr = &gray;
    if (gray.cols != runner.inputW || gray.rows != runner.inputH) {
      cv::resize(gray, runner.resizedScratch, cv::Size(runner.inputW, runner.inputH), 0, 0, cv::INTER_AREA);
      resizedPtr = &runner.resizedScratch;
    }
    resizedPtr->convertTo(runner.inputFloatScratch, CV_32FC1);
    if (!runner.inputFloatScratch.isContinuous()) runner.inputFloatScratch = runner.inputFloatScratch.clone();
    if (cudaMemcpyAsync(inBinding.devicePtr, runner.inputFloatScratch.ptr<float>(),
                        inBinding.byteSize, cudaMemcpyHostToDevice, runner.stream) != cudaSuccess) {
      return false;
    }
  }
  if (!runner.context->enqueueV3(runner.stream)) {
    cudaStreamSynchronize(runner.stream);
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
    const bool ready = vio_cuda::wait(runner.stream);
    return submitted && ready;
  };

  // Input and dense score shapes were checked when loading the engines.
  const int scoreH = runner.inputH;
  const int scoreW = runner.inputW;
  const bool descNchw = descBinding.dims.d[1] == int(kHfNetDescriptorDim);
  const int descH = int(descBinding.dims.d[descNchw ? 2 : 1]);
  const int descW = int(descBinding.dims.d[descNchw ? 3 : 2]);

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
      static_cast<const float*>(descBinding.devicePtr), scoreW, scoreH, descW, descH, descNchw,
      impl_->config.superPoint, vio_cuda::enabled("OKVIS_CUDA_SP_HOST_NORM")};
  if (runner.cudaPostprocessor) {
    hfnet_cuda::Postprocessor::Result output;
    if (runner.cudaPostprocessor->run(maps, threshold, nmsR, maxKeypoints,
            scaleX, scaleY, minDistancePx, runner.stream, output)) {
      LOG_FIRST_N(INFO, 1) << (impl_->config.superPoint ? "SuperPoint" : "HFNet")
                           << " CUDA postprocessing active (GPU sort and greedy selection)";
      keypoints.reserve(output.count);
      descriptors.create(output.count, int(kHfNetDescriptorDim), CV_32FC1);
      if (output.count > 0) {
        std::memcpy(descriptors.data, output.descriptors,
                    size_t(output.count) * kHfNetDescriptorDim * sizeof(float));
      }
      for (int i = 0; i < output.count; ++i) {
        // Reuse the reference Eigen reduction order for bitwise reproducibility.
        if (maps.hostNormalization) hfnetL2Normalize(descriptors.ptr<float>(i), kHfNetDescriptorDim);
        const auto& point = output.points[i];
        addKeypoint(point.x, point.y, point.score);
      }
      return true;
    }
    LOG(WARNING) << "CUDA feature postprocessing failed. Using CPU postprocessing.";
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
    const float fx = std::clamp(impl_->config.superPoint
                                ? (subX - 3.5f) * (descW - 1) / (scoreW - 4.5f)
                                : (subX + 0.5f) * descScaleX - 0.5f,
                                0.0f, float(descW - 1));
    const float fy = std::clamp(impl_->config.superPoint
                                ? (subY - 3.5f) * (descH - 1) / (scoreH - 4.5f)
                                : (subY + 0.5f) * descScaleY - 0.5f,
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
      !vio_cuda::wait(runner.stream)) {
    globalDescriptor.clear();
    return false;
  }

  hfnetL2Normalize(globalDescriptor.data(), globalDescriptor.size());
  return true;
}

#else

struct LightGlueMatcher::Impl {};
LightGlueMatcher::LightGlueMatcher(const std::string&, int, float) {
  throw std::runtime_error("SuperPoint + LightGlue requires -DUSE_HFNET=ON (TensorRT)");
}
std::vector<HfNetMatch> LightGlueMatcher::match(const cv::Size&,
    const std::vector<cv::KeyPoint>&, const cv::Mat&, const std::vector<cv::KeyPoint>&, const cv::Mat&) {
  throw std::runtime_error("LightGlue was built without TensorRT");
}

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
LightGlueMatcher::~LightGlueMatcher() = default;

}  // namespace okvis
