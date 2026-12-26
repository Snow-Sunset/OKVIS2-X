// SPDX-License-Identifier: BSD-3-Clause
#include <okvis/MogeDepth.hpp>

#include <okvis/CudaImageOps.hpp>

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <glog/logging.h>

#include <cmath>
#include <fstream>
#include <map>
#include <vector>

namespace okvis {
namespace depth {
namespace {

class MogeTrtLogger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    if (severity <= Severity::kWARNING) {
      LOG(WARNING) << "[MoGe-TRT] " << msg;
    }
  }
};

struct TensorInfo {
  void* ptr = nullptr;
  nvinfer1::Dims dims{};
  nvinfer1::DataType dtype = nvinfer1::DataType::kFLOAT;
  std::size_t elements = 0;
  std::size_t bytes = 0;
};

std::size_t dtypeBytes(nvinfer1::DataType dt) {
  switch (dt) {
    case nvinfer1::DataType::kFLOAT:
    case nvinfer1::DataType::kINT32: return 4;
    case nvinfer1::DataType::kHALF: return 2;
    case nvinfer1::DataType::kINT8:
    case nvinfer1::DataType::kUINT8:
    case nvinfer1::DataType::kBOOL: return 1;
    case nvinfer1::DataType::kINT64: return 8;
    default: return 4;
  }
}

__global__ void mogePostprocessKernel(const float* points_hwc,
                                      const float* mask_hw,
                                      const float* metric_scale_ptr,
                                      int w, int h,
                                      float mask_thresh,
                                      float min_d, float max_d,
                                      float* out_depth,
                                      unsigned char* out_mask) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;

  const int idx = y * w + x;
  const float scale = (metric_scale_ptr != nullptr && isfinite(metric_scale_ptr[0]) &&
                       metric_scale_ptr[0] > 0.0f) ? metric_scale_ptr[0] : 1.0f;
  const float pz = points_hwc[idx * 3 + 2];
  const bool pass_mask = (mask_hw == nullptr) || (mask_hw[idx] > mask_thresh);
  const float d = pz * scale;

  if (pass_mask && isfinite(d) && d >= min_d && d <= max_d) {
    out_depth[idx] = d;
    out_mask[idx] = 255;
  } else {
    out_depth[idx] = 0.0f;
    out_mask[idx] = 0;
  }
}

}  // namespace

struct MogeDepthEstimator::TrtImpl {
  MogeTrtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  std::map<std::string, TensorInfo> tensors;
  std::string input_name;

  void release() {
    for (auto& kv : tensors) {
      if (kv.second.ptr) cudaFree(kv.second.ptr);
    }
    tensors.clear();
    context.reset();
    engine.reset();
    runtime.reset();
    input_name.clear();
  }

  ~TrtImpl() { release(); }
};

MogeDepthEstimator::MogeDepthEstimator() : trt_(std::make_unique<TrtImpl>()) {}
MogeDepthEstimator::~MogeDepthEstimator() { release(); }

bool MogeDepthEstimator::isLoaded() const {
  return trt_ && trt_->context != nullptr && d_input_nchw_ != nullptr;
}

bool MogeDepthEstimator::init(const Config& config, int gpu_id) {
  release();
  config_ = config;
  gpu_id_ = gpu_id;

  if (config_.engine_path.empty()) {
    LOG(ERROR) << "MoGe engine path is empty.";
    return false;
  }

  std::ifstream ifs(config_.engine_path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    LOG(ERROR) << "Cannot open MoGe TensorRT engine: " << config_.engine_path;
    return false;
  }
  const std::streamsize size = ifs.tellg();
  if (size <= 0) return false;
  ifs.seekg(0, std::ios::beg);
  std::vector<char> blob(static_cast<std::size_t>(size));
  if (!ifs.read(blob.data(), size)) return false;

  if (cudaSetDevice(gpu_id_) != cudaSuccess) return false;

  trt_->runtime.reset(nvinfer1::createInferRuntime(trt_->logger));
  if (!trt_->runtime) return false;
  trt_->engine.reset(trt_->runtime->deserializeCudaEngine(blob.data(), blob.size()));
  if (!trt_->engine) return false;
  trt_->context.reset(trt_->engine->createExecutionContext());
  if (!trt_->context) return false;

  const int32_t nbTensors = trt_->engine->getNbIOTensors();
  for (int32_t i = 0; i < nbTensors; ++i) {
    const char* name = trt_->engine->getIOTensorName(i);
    const auto mode = trt_->engine->getTensorIOMode(name);
    const auto dims = trt_->engine->getTensorShape(name);
    const auto dtype = trt_->engine->getTensorDataType(name);
    std::size_t elements = 1;
    for (int d = 0; d < dims.nbDims; ++d) {
      if (dims.d[d] <= 0) {
        LOG(ERROR) << "Dynamic dimension not supported in MoGe tensor " << name;
        release();
        return false;
      }
      elements *= static_cast<std::size_t>(dims.d[d]);
    }
    const std::size_t bytes = elements * dtypeBytes(dtype);

    TensorInfo info;
    info.dims = dims;
    info.dtype = dtype;
    info.elements = elements;
    info.bytes = bytes;
    if (mode == nvinfer1::TensorIOMode::kINPUT) {
      trt_->input_name = name;
      if (dims.nbDims == 4) {
        in_h_ = dims.d[2];
        in_w_ = dims.d[3];
      }
      // Input uses our dedicated d_input_nchw_ buffer.
    } else {
      if (cudaMalloc(&info.ptr, bytes) != cudaSuccess) {
        release();
        return false;
      }
      trt_->context->setTensorAddress(name, info.ptr);
    }
    trt_->tensors.emplace(name, info);
  }

  if (in_w_ <= 0 || in_h_ <= 0 || trt_->input_name.empty()) {
    LOG(ERROR) << "Invalid MoGe input tensor dimensions.";
    release();
    return false;
  }

  const std::size_t plane = static_cast<std::size_t>(in_w_) * in_h_;
  if (cudaMalloc(&d_input_nchw_, plane * 3U * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_out_depth_, plane * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_out_mask_, plane * sizeof(unsigned char)) != cudaSuccess) {
    release();
    return false;
  }
  trt_->context->setTensorAddress(trt_->input_name.c_str(), d_input_nchw_);

  LOG(INFO) << "MoGe TensorRT engine loaded: " << config_.engine_path
            << " (" << in_w_ << "x" << in_h_ << ")";
  return true;
}

void MogeDepthEstimator::release() {
  if (trt_) trt_->release();
  if (d_input_nchw_) { cudaFree(d_input_nchw_); d_input_nchw_ = nullptr; }
  if (d_out_depth_) { cudaFree(d_out_depth_); d_out_depth_ = nullptr; }
  if (d_out_mask_) { cudaFree(d_out_mask_); d_out_mask_ = nullptr; }
  in_w_ = 0;
  in_h_ = 0;
}

bool MogeDepthEstimator::infer(const unsigned char* d_rect_bgr,
                               int img_w, int img_h,
                               cudaStream_t stream,
                               GpuOutput& out) {
  if (!isLoaded() || !d_rect_bgr) return false;
  cudaSetDevice(gpu_id_);

  if (!resizeBgrToRgbNchwGpu(d_rect_bgr, img_w, img_h, d_input_nchw_, in_w_, in_h_, stream)) {
    return false;
  }
  if (!trt_->context->enqueueV3(stream)) {
    return false;
  }

  const auto pts_it = trt_->tensors.find("points");
  if (pts_it == trt_->tensors.end()) return false;
  const auto mask_it = trt_->tensors.find("mask");
  const auto scale_it = trt_->tensors.find("metric_scale");

  const dim3 block(16, 16);
  const dim3 grid((in_w_ + 15) / 16, (in_h_ + 15) / 16);
  mogePostprocessKernel<<<grid, block, 0, stream>>>(
      static_cast<const float*>(pts_it->second.ptr),
      (mask_it != trt_->tensors.end()) ? static_cast<const float*>(mask_it->second.ptr) : nullptr,
      (scale_it != trt_->tensors.end()) ? static_cast<const float*>(scale_it->second.ptr) : nullptr,
      in_w_, in_h_, config_.mask_thresh, config_.min_depth_m, config_.max_depth_m,
      d_out_depth_, d_out_mask_);

  out.d_depth = d_out_depth_;
  out.d_mask = d_out_mask_;
  out.width = in_w_;
  out.height = in_h_;
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace depth
}  // namespace okvis
