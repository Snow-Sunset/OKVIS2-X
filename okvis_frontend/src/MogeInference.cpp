// SPDX-License-Identifier: BSD-3-Clause
#include "MogeInference.hpp"
#include <stdexcept>
#ifdef OKVIS_USE_MOGE
#include <onnxruntime_cxx_api.h>
#endif
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>

namespace okvis {
#ifdef OKVIS_USE_MOGE
struct MogeOnnx final : MogeBackend {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "okvis-moge"};
  Ort::Session session{nullptr};
  int64_t tokens;
  std::string scaleName = "scale";

  std::vector<Ort::Value> values;
  MogeOnnx(const std::string& path, int count) : tokens(count) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(4);
    session = Ort::Session(env, path.c_str(), options);
    Ort::AllocatorWithDefaultOptions alloc;
    for (size_t i = 0; i < session.GetOutputCount(); ++i) {
      if (std::string(session.GetOutputNameAllocated(i, alloc).get()) == "metric_scale")
        scaleName = "metric_scale";
    }
  }

  MogeOutput run(std::vector<float>& input, int height, int width) override {
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const int64_t shape[] = {1, 3, height, width};
    Ort::Value inputs[] = {
        Ort::Value::CreateTensor<float>(memory, input.data(), input.size(), shape, 4),
        Ort::Value::CreateTensor<int64_t>(memory, &tokens, 1, nullptr, 0)};
    const char* in[] = {"image", "num_tokens"};
    const char* out[] = {"points", "mask", scaleName.c_str()};
    values = session.Run(Ort::RunOptions{}, in, inputs, 2, out, 3);
    if (values[0].GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{1, height, width, 3}
        || values[1].GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{1, height, width}
        || values[2].GetTensorTypeAndShapeInfo().GetElementCount() != 1)
      throw std::runtime_error("Unexpected MoGe-2 point, mask or scale dimensions");
    for (const auto& v : values)
      if (v.GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("Expected FP32 MoGe-2 outputs");
    return {values[0].GetTensorData<float>(), values[1].GetTensorData<float>(),
            values[2].GetTensorData<float>()[0]};
  }
};
#endif

MogeInference::MogeInference(const std::string& model, int tokens) : tokens_(tokens) {
  if (tokens < 64 || tokens > 4096) throw std::invalid_argument("moge_tokens must be in [64,4096]");
  if (std::filesystem::path(model).extension() == ".engine") {
#ifdef OKVIS_USE_MOGE_TRT
    impl_ = loadMogeEngine(model);
#else
    throw std::runtime_error("MoGe .engine requires -DUSE_MOGE_TRT=ON");
#endif
  } else {
#ifdef OKVIS_USE_MOGE
    impl_ = std::make_unique<MogeOnnx>(model, tokens);
#else
    throw std::runtime_error("MoGe ONNX requires -DUSE_MOGE=ON");
#endif
  }
}

std::vector<double> MogeInference::predict(const MultiFrame& frame, size_t im) {
  const auto& image = frame.image(im);
  if (image.empty() || !frame.numKeypoints(im)) return {};
  const double aspect = double(image.cols) / image.rows;
  const int width = 14 * std::max(1, int(std::round(std::sqrt(tokens_ * aspect))));
  const int height = 14 * std::max(1, int(std::round(std::sqrt(tokens_ / aspect))));
  cv::Mat small, rgb;
  cv::resize(image, small, cv::Size(width, height), 0, 0, cv::INTER_AREA);
  cv::cvtColor(small, rgb, small.channels() == 1 ? cv::COLOR_GRAY2RGB : cv::COLOR_BGR2RGB);
  rgb.convertTo(rgb, CV_32F, 1./255.);
  std::vector<float> input(3 * width * height);
  std::vector<cv::Mat> channels;
  for (int c = 0; c < 3; ++c)
    channels.emplace_back(height, width, CV_32F, input.data() + c * width * height);
  cv::split(rgb, channels);

  const auto [points, mask, scale] = impl_->run(input, height, width);
  if (!std::isfinite(scale) || scale <= 0) return {};

  // The exported graph stops before MoGe's shift recovery. With calibrated
  // rays (x,y,1), each prediction gives [X,Y] = (Z + shift) [x,y].
  // Estimate the common shift robustly away from the ill-conditioned centre.
  std::vector<double> shifts;
  const auto camera = frame.geometry(im);
  for (int y = 4; y < height; y += 8) for (int x = 4; x < width; x += 8) {
    const int i = y * width + x;
    if (!(mask[i] > .5f)) continue;
    Eigen::Vector3d ray;
    const Eigen::Vector2d pixel((x + .5) * image.cols / width - .5,
                               (y + .5) * image.rows / height - .5);
    if (!camera->backProject(pixel, &ray) || ray.z() <= 0.) continue;
    const Eigen::Vector2d r = ray.head<2>() / ray.z();
    if (r.squaredNorm() < .025) continue;
    const double shift = (points[3*i] * r.x() + points[3*i+1] * r.y()) / r.squaredNorm()
                         - points[3*i+2];
    if (std::isfinite(shift)) shifts.push_back(shift);
  }
  if (shifts.size() < 20) return {};
  auto mid = shifts.begin() + shifts.size() / 2;
  std::nth_element(shifts.begin(), mid, shifts.end());
  std::vector<double> result(frame.numKeypoints(im), 0.);
  for (size_t k = 0; k < result.size(); ++k) {
    Eigen::Vector2d pixel;
    if (!frame.getKeypoint(im, k, pixel) || !pixel.allFinite()) continue;
    const int x = int((pixel.x() + .5) * width / image.cols);
    const int y = int((pixel.y() + .5) * height / image.rows);
    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) continue;
    double lo = std::numeric_limits<double>::infinity(), hi = 0., sum = 0.;
    int valid = 0;
    for (int v = y - 1; v <= y + 1; ++v) for (int u = x - 1; u <= x + 1; ++u) {
      const int i = v * width + u;
      const double z = (points[3*i+2] + *mid) * scale;
      if (!(mask[i] > .5f && z > .1 && z < 500.)) continue;
      lo = std::min(lo, z);
      hi = std::max(hi, z);
      sum += z;
      ++valid;
    }
    if (valid == 9 && hi < 1.25 * lo) result[k] = valid / sum;
  }
  return result;
}
}  // namespace okvis
