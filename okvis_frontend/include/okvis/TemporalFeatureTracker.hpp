// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <Eigen/Core>
#include <okvis/FeatureTrack.hpp>
#include <okvis/Parameters.hpp>
#include <okvis/Time.hpp>
#include <opencv2/features2d.hpp>
#include <functional>
#include <map>
#include <memory>
#include <vector>

namespace okvis {
class LightGlueMatcher;

/// Per-camera image tracking state. No backend graph or mutable MultiFrame is retained.
/// propose()/commit() bracket descriptor extraction, which may delete/reorder keypoints.
/// class_id is only a temporary index connecting the surviving keypoints to their tracks.
///
/// The LK association follows VINS-Fusion's FeatureTracker::trackImage():
/// predicted initial flow (1 pyramid level, falling back to 3 levels when fewer than
/// 10 points survive), reverse flow from the forward result, a round-trip threshold and
/// a 1-pixel image border.
class TemporalFeatureTracker {
 public:
  /// Projects a world point into the current image with the predicted camera pose.
  using Predictor = std::function<bool(const Eigen::Vector3d& p_W, cv::Point2f* pixel)>;
  /// Short-lived estimates, usable only for the flow from this exact image.
  struct PredictionHints {
    Time timestamp;
    std::map<uint64_t, Eigen::Vector3d> points;
  };

  explicit TemporalFeatureTracker(const FrontendParameters& parameters, size_t cameraIndex = 0);
  std::vector<cv::KeyPoint> propose(const cv::Mat& image, const Time& timestamp,
                                    const Predictor& predictor = Predictor(),
                                    const PredictionHints* hints = nullptr);
  std::vector<FeatureTrack> commit(const cv::Mat& image, const Time& timestamp,
                                 const std::vector<cv::KeyPoint>& describedKeypoints);
  void reset();

  /// Latest 3D estimates of live tracks (VINS: Estimator::predictPtsInNextFrame()).
  /// Entries for tracks that are no longer alive in this camera are ignored.
  void setTrackPoints(const std::map<uint64_t, Eigen::Vector3d>& points);
  size_t numTrackPoints() const { return trackPoints_.size(); }

  /// Prebuilt 3-level LK optical-flow pyramid from the latest propose() image (empty before propose or after commit).
  const std::vector<cv::Mat>& pendingPyramid() const { return pendingPyramid_; }
  /// Prebuilt 3-level LK optical-flow pyramid from the last committed image.
  const std::vector<cv::Mat>& previousPyramid() const { return previousPyramid_; }
  /// Build a 3-level optical-flow pyramid compatible with 21x21 LK tracking.
  static void buildPyramid(const cv::Mat& image, std::vector<cv::Mat>* pyramid);

  /// Left-to-right LK with right-to-left reverse check (VINS-Fusion stereo tracking).
  /// Returned keypoints are copies of the left ones at the right-image position, with
  /// class_id holding the index of the corresponding left keypoint.
  static std::vector<cv::KeyPoint> trackStereo(const cv::Mat& left, const cv::Mat& right,
                                               const std::vector<cv::KeyPoint>& leftKeypoints,
                                               double maxRoundTripError);
  /// Overload reusing a prebuilt left optical-flow pyramid to avoid rebuilding it.
  static std::vector<cv::KeyPoint> trackStereo(const std::vector<cv::Mat>& leftPyramid,
                                               const cv::Size& leftSize,
                                               const cv::Mat& right,
                                               const std::vector<cv::KeyPoint>& leftKeypoints,
                                               double maxRoundTripError);

  /// Descriptor-based temporal tracking (e.g., HFNet 256-D float32 descriptors)
  /// Raw detections always stay aligned with descriptor rows for the next match.
  /// If requested, measurements contains the coordinates to backproject this frame.
  std::vector<FeatureTrack> trackByDescriptors(
      const cv::Mat& image, const Time& timestamp,
      const std::vector<cv::KeyPoint>& currentKeypoints,
      const cv::Mat& currentDescriptors,
      double maxL2Distance,
      const Predictor& predictor = Predictor(),
      std::vector<cv::KeyPoint>* measurements = nullptr);

  /// Descriptor-based left-to-right stereo matching (e.g., HFNet 256-D float32).
  /// Returns rightToLeft of size rightKeypoints.size() (-1 if unmatched).
  static std::vector<int> matchStereoDescriptors(
      const std::vector<cv::KeyPoint>& leftKeypoints,
      const cv::Mat& leftDescriptors,
      const std::vector<cv::KeyPoint>& rightKeypoints,
      const cv::Mat& rightDescriptors,
      double maxL2Distance);

 private:
  std::shared_ptr<LightGlueMatcher> lightGlue_;
  FrontendParameters parameters_;
  size_t cameraIndex_;
  cv::Mat previousImage_;
  std::vector<cv::Mat> previousPyramid_;
  cv::Mat pendingImage_;
  std::vector<cv::Mat> pendingPyramid_;
  Time previousTime_;
  std::vector<cv::KeyPoint> previousKeypoints_;
  cv::Mat previousDescriptors_;
  std::vector<FeatureTrack> previousTracks_;
  std::map<uint64_t, Eigen::Vector3d> trackPoints_;
};

}  // namespace okvis
