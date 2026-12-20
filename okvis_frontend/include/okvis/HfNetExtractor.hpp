/**
 * OKVIS2-X - TensorRT HFNet local keypoint/descriptor & NetVLAD global descriptor extractor.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef INCLUDE_OKVIS_HFNET_EXTRACTOR_HPP_
#define INCLUDE_OKVIS_HFNET_EXTRACTOR_HPP_

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

namespace okvis {

struct HfNetConfig {
  std::string localEnginePath;
  std::string globalEnginePath;
  int inputWidth = 640;
  int inputHeight = 480;
  float keypointThreshold = 0.005f;
  int nmsRadius = 4;
  std::optional<bool> cudaPostprocessing;
  bool superPoint = false; ///< Use SuperPoint's align_corners sampling convention.
};

/**
 * @brief Thread-safe TensorRT runner for dual-model HFNet:
 *  - Local model (`hfnet_full_local.engine`): extracts keypoints + 256-D float32 L2-normalized descriptors.
 *  - Global model (`hfnet_global.engine`): extracts 4096-D float32 L2-normalized NetVLAD global descriptors.
 *
 * Compiles cleanly both with and without TensorRT (`OKVIS_USE_HFNET`).
 */
class HfNetExtractor {
 public:
  explicit HfNetExtractor(const HfNetConfig& config);
  ~HfNetExtractor();

  HfNetExtractor(const HfNetExtractor&) = delete;
  HfNetExtractor& operator=(const HfNetExtractor&) = delete;

  /// True if compiled with TensorRT support (`OKVIS_USE_HFNET`).
  static bool isCompiledWithTensorRT();

  /// True if the local TensorRT engine is loaded and ready.
  bool hasLocalEngine() const;

  /// True if the global TensorRT engine is loaded and ready.
  bool hasGlobalEngine() const;

  /// Extract keypoints and 256-D float32 L2-normalized descriptors (`CV_32FC1`, N x 256) from a grayscale image.
  /// Keypoint coordinates are returned in the original `grayImage` pixel frame.
  bool extractLocal(const cv::Mat& grayImage,
                    int maxKeypoints,
                    float minDistancePx,
                    std::vector<cv::KeyPoint>& keypoints,
                    cv::Mat& descriptors) const;

  /// Extract 4096-D float32 L2-normalized NetVLAD global descriptor from a grayscale image.
  bool extractGlobal(const cv::Mat& grayImage,
                     std::vector<float>& globalDescriptor) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace okvis

#endif  // INCLUDE_OKVIS_HFNET_EXTRACTOR_HPP_
