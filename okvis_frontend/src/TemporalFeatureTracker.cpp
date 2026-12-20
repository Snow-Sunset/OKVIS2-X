// SPDX-License-Identifier: BSD-3-Clause
#include <okvis/TemporalFeatureTracker.hpp>
#include "LightGlueMatcher.hpp"
#include "LightGlueRefinement.hpp"
#include <okvis/DescriptorMatching.hpp>

#include <glog/logging.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <condition_variable>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <stdexcept>

namespace okvis {
namespace {
std::atomic<uint64_t> nextTrackId{1};
// VINS-Fusion FeatureTracker::inBorder() with BORDER_SIZE = 1.
bool inImage(const cv::Point2f& point, const cv::Mat& image) {
  constexpr int border = 1;
  if (!std::isfinite(point.x) || !std::isfinite(point.y)) return false;
  const int x = cvRound(point.x), y = cvRound(point.y);
  return border <= x && x < image.cols - border && border <= y && y < image.rows - border;
}

const cv::TermCriteria& lkCriteria() {
  static const cv::TermCriteria criteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, .01);
  return criteria;
}

bool hasDesktopDisplay() {
  static const bool available =
      std::getenv("DISPLAY") != nullptr || std::getenv("WAYLAND_DISPLAY") != nullptr;
  return available;
}

bool temporalMatchVisualizationEnabled(bool configEnabled) {
  // Environment variable OKVIS_SHOW_TEMPORAL_MATCHES, if set, overrides the YAML config.
  static const int envOverride = [] {
    const char* setting = std::getenv("OKVIS_SHOW_TEMPORAL_MATCHES");
    if (!setting) return -1;
    const std::string value(setting);
    if (value == "1" || value == "true" || value == "TRUE" || value == "on" || value == "ON")
      return 1;
    return 0;
  }();
  const bool enabled = envOverride >= 0 ? (envOverride == 1) : configEnabled;
  return enabled && hasDesktopDisplay();
}

struct TemporalRenderJob {
  cv::Mat previousImage;
  cv::Mat currentImage;
  std::vector<cv::KeyPoint> previousKeypoints;
  std::vector<FeatureTrack> previousTracks;
  std::vector<cv::KeyPoint> matches;
};

cv::Mat renderTemporalMatches(size_t cameraIndex, const TemporalRenderJob& job) {
  cv::Mat previousColor, currentColor;
  cv::cvtColor(job.previousImage, previousColor, cv::COLOR_GRAY2BGR);
  cv::cvtColor(job.currentImage, currentColor, cv::COLOR_GRAY2BGR);
  cv::Mat display;
  cv::hconcat(previousColor, currentColor, display);

  size_t drawn = 0;
  size_t shortTracks = 0;
  size_t mediumTracks = 0;
  size_t matureTracks = 0;
  uint32_t longestTrack = 1;
  for (const auto& key : job.matches) {
    if (key.class_id < 0 || size_t(key.class_id) >= job.previousKeypoints.size()
        || size_t(key.class_id) >= job.previousTracks.size()) continue;
    const size_t oldIndex = size_t(key.class_id);
    const uint32_t length = job.previousTracks[oldIndex].length == std::numeric_limits<uint32_t>::max()
        ? job.previousTracks[oldIndex].length : job.previousTracks[oldIndex].length + 1;
    longestTrack = std::max(longestTrack, length);
    if (length < 10) ++shortTracks;
    else if (length < 30) ++mediumTracks;
    else ++matureTracks;

    // Short tracks are red, mature tracks become green. Both endpoints and
    // their connecting line use the same color to make each association clear.
    const double maturity = std::min(1.0, double(length > 2 ? length - 2 : 0) / 28.0);
    const cv::Scalar color(0, 255.0 * maturity, 255.0 * (1.0 - maturity));
    const cv::Point2f oldPoint = job.previousKeypoints[oldIndex].pt;
    const cv::Point2f currentPoint(key.pt.x + float(job.previousImage.cols), key.pt.y);
    cv::line(display, oldPoint, currentPoint, color, 1, cv::LINE_AA);
    cv::circle(display, oldPoint, 3, color, cv::FILLED, cv::LINE_AA);
    cv::circle(display, currentPoint, 3, color, cv::FILLED, cv::LINE_AA);
    ++drawn;
  }

  // Keep the two-camera montage within a typical desktop window size.
  const double scale = std::min({1.0, 1400.0 / display.cols, 900.0 / display.rows});
  if (scale < 1.0) cv::resize(display, display, cv::Size(), scale, scale, cv::INTER_AREA);

  cv::putText(display, "Previous", cv::Point(12, 26), cv::FONT_HERSHEY_SIMPLEX,
              0.7, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
  cv::putText(display, "Current", cv::Point(display.cols / 2 + 12, 26),
              cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
  const std::string counts = "Camera " + std::to_string(cameraIndex) + " | LK kept: "
      + std::to_string(drawn) + "/" + std::to_string(job.previousKeypoints.size())
      + " | age <10: " + std::to_string(shortTracks) + " | 10-29: "
      + std::to_string(mediumTracks) + " | >=30: " + std::to_string(matureTracks)
      + " | longest: " + std::to_string(longestTrack);
  cv::putText(display, counts, cv::Point(12, display.rows - 34),
              cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
  cv::putText(display, "red: short-lived | green: >=30 frames",
              cv::Point(12, display.rows - 10), cv::FONT_HERSHEY_SIMPLEX,
              0.5, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
  return display;
}

class TemporalMatchViewer {
 public:
  static TemporalMatchViewer& instance() {
    static TemporalMatchViewer viewer;
    return viewer;
  }

  void submit(size_t cameraIndex, TemporalRenderJob&& job) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_) return;
      pending_[cameraIndex] = std::move(job);
    }
    condition_.notify_one();
  }

  ~TemporalMatchViewer() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    condition_.notify_one();
    if (worker_.joinable()) worker_.join();
  }

 private:
  TemporalMatchViewer() : worker_(&TemporalMatchViewer::run, this) {}

  void run() {
    std::set<size_t> openWindows;
    while (true) {
      std::map<size_t, TemporalRenderJob> jobs;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait_for(lock, std::chrono::milliseconds(30),
                            [&] { return stopping_ || !pending_.empty(); });
        if (stopping_) break;
        jobs.swap(pending_);
      }

      try {
        for (const auto& entry : jobs) {
          if (entry.second.previousImage.empty() || entry.second.currentImage.empty()) continue;
          const cv::Mat display = renderTemporalMatches(entry.first, entry.second);
          const std::string name = "OKVIS temporal matches camera " + std::to_string(entry.first);
          if (openWindows.insert(entry.first).second) {
            cv::namedWindow(name, cv::WINDOW_NORMAL);
            cv::resizeWindow(name, display.cols, display.rows);
          }
          cv::imshow(name, display);
        }
        // All rendering, HighGUI event processing, and window lifecycle stay on this
        // background thread so tracking never pays drawing overhead or races GUI state.
        cv::waitKey(1);
      } catch (const cv::Exception& error) {
        std::cerr << "OpenCV temporal match visualization stopped: " << error.what() << std::endl;
        break;
      }
    }

    for (const size_t cameraIndex : openWindows) {
      try {
        cv::destroyWindow("OKVIS temporal matches camera " + std::to_string(cameraIndex));
      } catch (const cv::Exception&) {
      }
    }
  }

  std::mutex mutex_;
  std::condition_variable condition_;
  std::map<size_t, TemporalRenderJob> pending_;
  bool stopping_ = false;
  std::thread worker_;
};

void showTemporalMatches(const cv::Mat& previousImage,
                         const std::vector<cv::KeyPoint>& previousKeypoints,
                         const std::vector<FeatureTrack>& previousTracks,
                         const cv::Mat& currentImage,
                         const std::vector<cv::KeyPoint>& matches,
                         size_t cameraIndex,
                         bool configEnabled) {
  if (!temporalMatchVisualizationEnabled(configEnabled)) return;
  TemporalRenderJob job;
  job.previousImage = previousImage;
  job.currentImage = currentImage;
  job.previousKeypoints = previousKeypoints;
  job.previousTracks = previousTracks;
  job.matches = matches;
  TemporalMatchViewer::instance().submit(cameraIndex, std::move(job));
}
}

TemporalFeatureTracker::TemporalFeatureTracker(const FrontendParameters& parameters, size_t cameraIndex)
    : parameters_(parameters), cameraIndex_(cameraIndex) {
  if (parameters.useSuperPoint()) {
    lightGlue_ = std::make_shared<LightGlueMatcher>(parameters.lightglue_engine,
        parameters.max_num_keypoints, float(parameters.lightglue_threshold));
  }
}

void TemporalFeatureTracker::reset() {
  previousImage_.release();
  previousPyramid_.clear();
  pendingImage_.release();
  pendingPyramid_.clear();
  previousKeypoints_.clear();
  previousDescriptors_.release();
  previousTracks_.clear();
  trackPoints_.clear();
}

void TemporalFeatureTracker::buildPyramid(const cv::Mat& image, std::vector<cv::Mat>* pyramid) {
  if (!pyramid) return;
  pyramid->clear();
  if (image.empty() || image.type() != CV_8UC1) return;
  cv::buildOpticalFlowPyramid(image, *pyramid, cv::Size(21, 21), 3, true);
}

void TemporalFeatureTracker::setTrackPoints(const std::map<uint64_t, Eigen::Vector3d>& points) {
  for (const auto& track : previousTracks_) {
    if (!track.id) continue;
    const auto point = points.find(track.id);
    if (point != points.end() && point->second.allFinite()) trackPoints_[track.id] = point->second;
  }
}

std::vector<cv::KeyPoint> TemporalFeatureTracker::trackStereo(
    const std::vector<cv::Mat>& leftPyramid, const cv::Size& leftSize,
    const cv::Mat& right, const std::vector<cv::KeyPoint>& leftKeypoints,
    double maxRoundTripError) {
  if (leftKeypoints.empty() || leftPyramid.empty() || right.empty() || leftSize != right.size()
      || right.type() != CV_8UC1) return {};
  std::vector<cv::Mat> rightPyramid;
  buildPyramid(right, &rightPyramid);
  if (rightPyramid.empty()) return {};
  std::vector<cv::Point2f> leftPoints, rightPoints, reverseLeftPoints;
  leftPoints.reserve(leftKeypoints.size());
  for (const auto& key : leftKeypoints) leftPoints.push_back(key.pt);
  std::vector<uchar> status, reverseStatus;
  std::vector<float> error;
  // cur left ---- cur right
  cv::calcOpticalFlowPyrLK(leftPyramid, rightPyramid, leftPoints, rightPoints, status, error,
                           cv::Size(21, 21), 3);
  // reverse check cur right ---- cur left
  cv::calcOpticalFlowPyrLK(rightPyramid, leftPyramid, rightPoints, reverseLeftPoints, reverseStatus, error,
                           cv::Size(21, 21), 3);
  std::vector<cv::KeyPoint> keys;
  keys.reserve(leftKeypoints.size());
  for (size_t i = 0; i < status.size(); ++i) {
    if (!status[i] || !reverseStatus[i] || !inImage(rightPoints[i], right)
        || cv::norm(leftPoints[i] - reverseLeftPoints[i]) > maxRoundTripError) continue;
    cv::KeyPoint key = leftKeypoints[i];
    key.pt = rightPoints[i];
    key.class_id = int(i);
    keys.push_back(key);
  }
  return keys;
}

std::vector<cv::KeyPoint> TemporalFeatureTracker::trackStereo(
    const cv::Mat& left, const cv::Mat& right, const std::vector<cv::KeyPoint>& leftKeypoints,
    double maxRoundTripError) {
  if (leftKeypoints.empty() || left.empty() || right.empty() || left.size() != right.size()
      || left.type() != CV_8UC1 || right.type() != CV_8UC1) return {};
  std::vector<cv::Mat> leftPyramid;
  buildPyramid(left, &leftPyramid);
  return trackStereo(leftPyramid, left.size(), right, leftKeypoints, maxRoundTripError);
}

std::vector<cv::KeyPoint> TemporalFeatureTracker::propose(
    const cv::Mat& image, const Time& timestamp, const Predictor& predictor,
    const PredictionHints* hints) {
  if (image.type() != CV_8UC1 || image.empty())
    throw std::invalid_argument("Temporal tracking requires a nonempty CV_8UC1 image");
  if (!previousImage_.empty() && (image.size() != previousImage_.size()
      || timestamp <= previousTime_
      || (timestamp - previousTime_).toSec() > parameters_.track_max_gap)) reset();
  // Build the current image pyramid once and reuse it for forward LK, reverse LK,
  // stereo LK (cam0->cam1), and the next frame's previousPyramid_ after commit().
  pendingImage_ = image;
  buildPyramid(image, &pendingPyramid_);
  if (previousImage_.empty()) return {};
  if (previousPyramid_.empty()) buildPyramid(previousImage_, &previousPyramid_);
  if (previousKeypoints_.empty()) {
    showTemporalMatches(previousImage_, previousKeypoints_, previousTracks_, image, {}, cameraIndex_,
                        parameters_.display_temporal_matches);
    return {};
  }

  std::vector<cv::Point2f> oldPoints, newPoints;
  oldPoints.reserve(previousKeypoints_.size());
  for (const auto& key : previousKeypoints_) oldPoints.push_back(key.pt);

  // VINS-Fusion setPrediction(): tracks with a 3D estimate start at their projection
  // into the predicted pose; all others start at their previous position.
  bool hasPrediction = false;
  newPoints = oldPoints;
  if (predictor) {
    for (size_t i = 0; i < previousTracks_.size(); ++i) {
      const auto id = previousTracks_[i].id;
      const auto point = trackPoints_.find(id);
      const Eigen::Vector3d* prediction = point == trackPoints_.end() ? nullptr : &point->second;
      if (!prediction && hints && hints->timestamp == previousTime_) {
        const auto hint = hints->points.find(id);
        if (hint != hints->points.end()) prediction = &hint->second;
      }
      cv::Point2f predicted;
      if (!prediction || !predictor(*prediction, &predicted)
          || !inImage(predicted, image)) continue;
      newPoints[i] = predicted;
      hasPrediction = true;
    }
  }

  std::vector<uchar> status;
  std::vector<float> error;
  auto collectSurvivors = [&](const std::vector<cv::Point2f>& forward,
                              const std::vector<uchar>& forwardStatus) {
    // Reverse check (VINS FLOW_BACK): start from the previous positions, one pyramid level.
    std::vector<cv::Point2f> sanitized = forward;
    for (size_t i = 0; i < forwardStatus.size(); ++i)
      if (!forwardStatus[i] || !std::isfinite(sanitized[i].x) || !std::isfinite(sanitized[i].y))
        sanitized[i] = oldPoints[i];
    std::vector<uchar> reverseStatus;
    std::vector<cv::Point2f> backward = oldPoints;
    cv::calcOpticalFlowPyrLK(pendingPyramid_, previousPyramid_, sanitized, backward, reverseStatus, error,
                             cv::Size(21, 21), 1, lkCriteria(), cv::OPTFLOW_USE_INITIAL_FLOW);
    std::vector<cv::KeyPoint> survivors;
    survivors.reserve(forwardStatus.size());
    for (size_t i = 0; i < forwardStatus.size(); ++i) {
      if (!forwardStatus[i] || !reverseStatus[i]
          || cv::norm(backward[i] - oldPoints[i]) > parameters_.track_max_fb_error
          || !inImage(sanitized[i], image)) continue;
      cv::KeyPoint key = previousKeypoints_[i];
      key.pt = sanitized[i];
      key.class_id = int(i);
      survivors.push_back(key);
    }
    return survivors;
  };

  std::vector<cv::KeyPoint> keys;
  if (hasPrediction) {
    cv::calcOpticalFlowPyrLK(previousPyramid_, pendingPyramid_, oldPoints, newPoints, status, error,
                             cv::Size(21, 21), 1, lkCriteria(), cv::OPTFLOW_USE_INITIAL_FLOW);
    if (size_t(std::count(status.begin(), status.end(), uchar(1))) >= 10)
      keys = collectSurvivors(newPoints, status);
    if (keys.size() < 10) {
      // Fall back to unpredicted 3-level LK if predicted 1-level tracking yielded too few
      // forward or round-trip verified tracks (VINS fallback, hardened against false local minima).
      newPoints.clear();
      cv::calcOpticalFlowPyrLK(previousPyramid_, pendingPyramid_, oldPoints, newPoints, status, error,
                               cv::Size(21, 21), 3);
      keys = collectSurvivors(newPoints, status);
    }
  } else {
    cv::calcOpticalFlowPyrLK(previousPyramid_, pendingPyramid_, oldPoints, newPoints, status, error,
                             cv::Size(21, 21), 3);
    keys = collectSurvivors(newPoints, status);
  }
  std::stable_sort(keys.begin(), keys.end(), [&](const cv::KeyPoint& a, const cv::KeyPoint& b) {
    return previousTracks_.at(a.class_id).length > previousTracks_.at(b.class_id).length;
  });
  showTemporalMatches(previousImage_, previousKeypoints_, previousTracks_, image, keys, cameraIndex_,
                      parameters_.display_temporal_matches);
  return keys;
}

std::vector<FeatureTrack> TemporalFeatureTracker::commit(
    const cv::Mat& image, const Time& timestamp, const std::vector<cv::KeyPoint>& keys) {
  std::vector<FeatureTrack> tracks;
  tracks.reserve(keys.size());
  for (const auto& key : keys) {
    FeatureTrack track;
    if (key.class_id >= 0) {
      track = previousTracks_.at(size_t(key.class_id));
      if (track.length != std::numeric_limits<uint32_t>::max()) ++track.length;
    } else {
      track.id = nextTrackId.fetch_add(1);
      track.length = 1;
    }
    tracks.push_back(track);
    tracks.back().association = FeatureAssociation::None;
  }
  previousImage_ = image;
  if (!pendingPyramid_.empty() && pendingImage_.data == image.data
      && pendingImage_.size() == image.size() && pendingImage_.type() == image.type()) {
    previousPyramid_.swap(pendingPyramid_);
  } else {
    buildPyramid(image, &previousPyramid_);
  }
  pendingImage_.release();
  pendingPyramid_.clear();
  previousTime_ = timestamp;
  previousKeypoints_ = keys;
  previousTracks_ = tracks;
  // Only live tracks keep a prediction source (VINS predicts features seen in the last frame).
  std::map<uint64_t, Eigen::Vector3d> alive;
  for (const auto& track : tracks) {
    const auto point = trackPoints_.find(track.id);
    if (point != trackPoints_.end()) alive.emplace(*point);
  }
  trackPoints_.swap(alive);
  return tracks;
}

size_t refineLightGlueMatches(const cv::Mat& previous, const cv::Mat& current,
                             const std::vector<cv::KeyPoint>& previousMeasurements,
                             const std::vector<HfNetMatch>& matches,
                             const FrontendParameters& params,
                             std::vector<cv::KeyPoint>& measurements,
                             std::vector<FeatureTrack>& tracks) {
  if (previous.empty() || previous.size() != current.size() || previous.type() != CV_8UC1 ||
      current.type() != CV_8UC1 || measurements.size() != tracks.size()) return 0;
  std::vector<cv::Point2f> from, to;
  std::vector<size_t> indices;
  from.reserve(matches.size());
  to.reserve(matches.size());
  indices.reserve(matches.size());
  for (const auto& match : matches) {
    const size_t i = size_t(match.queryIdx), j = size_t(match.trainIdx);
    if (i >= previousMeasurements.size() || j >= measurements.size() ||
        !inImage(previousMeasurements[i].pt, previous) || !inImage(measurements[j].pt, current))
      continue;
    from.push_back(previousMeasurements[i].pt);
    to.push_back(measurements[j].pt);
    indices.push_back(j);
  }
  if (from.empty()) return 0;
  const cv::Size window(params.lightglue_lk_window, params.lightglue_lk_window);
  std::vector<uchar> forward, reverse;
  cv::calcOpticalFlowPyrLK(previous, current, from, to, forward, cv::noArray(),
                           window, 0, lkCriteria(), cv::OPTFLOW_USE_INITIAL_FLOW);
  // Do not pass invalid coordinates to the reverse flow.
  size_t kept = 0;
  for (size_t i = 0; i < from.size(); ++i) {
    if (!forward[i] || !inImage(to[i], current) ||
        cv::norm(to[i] - measurements[indices[i]].pt) > params.lightglue_lk_max_correction)
      continue;
    from[kept] = from[i];
    to[kept] = to[i];
    indices[kept++] = indices[i];
  }
  if (!kept) return 0;
  from.resize(kept);
  to.resize(kept);
  auto back = from;
  cv::calcOpticalFlowPyrLK(current, previous, to, back, reverse, cv::noArray(),
                           window, 0, lkCriteria(), cv::OPTFLOW_USE_INITIAL_FLOW);
  size_t refined = 0;
  for (size_t i = 0; i < kept; ++i) {
    if (!reverse[i] || !inImage(back[i], previous) ||
        cv::norm(back[i] - from[i]) > params.track_max_fb_error) continue;
    measurements[indices[i]].pt = to[i];
    tracks[indices[i]].pixelSigma = params.lightglue_lk_pixel_sigma;
    ++refined;
  }
  return refined;
}

std::vector<FeatureTrack> TemporalFeatureTracker::trackByDescriptors(
    const cv::Mat& image, const Time& timestamp,
    const std::vector<cv::KeyPoint>& currentKeypoints,
    const cv::Mat& currentDescriptors,
    double maxL2Distance,
    const Predictor& predictor,
    std::vector<cv::KeyPoint>* measurements) {
  if (measurements) *measurements = currentKeypoints;
  const bool refine = lightGlue_ && parameters_.lightglue_lk_refinement && measurements;
  if (!previousImage_.empty() && (image.size() != previousImage_.size()
      || timestamp <= previousTime_
      || (timestamp - previousTime_).toSec() > parameters_.track_max_gap)) {
    reset();
  }

  std::vector<FeatureTrack> tracks(currentKeypoints.size());
  if (lightGlue_)
    for (auto& track : tracks) track.pixelSigma = parameters_.superpoint_pixel_sigma;
  std::vector<cv::KeyPoint> matchedVis;

  if (!previousImage_.empty() && !previousKeypoints_.empty() &&
      isHfNetDescriptorMat(previousDescriptors_) &&
      isHfNetDescriptorMat(currentDescriptors) &&
      !currentKeypoints.empty()) {
    std::vector<HfNetMatch> matches;
    if (lightGlue_) {
      matches = lightGlue_->match(image.size(), previousKeypoints_, previousDescriptors_,
                                  currentKeypoints, currentDescriptors);
    } else {
      std::vector<cv::Point2f> predictedPts;
      predictedPts.reserve(previousKeypoints_.size());
      bool anyPredicted = false;
      for (size_t i = 0; i < previousKeypoints_.size(); ++i) {
        cv::Point2f pt = previousKeypoints_[i].pt;
        if (predictor && i < previousTracks_.size()) {
          const auto found = trackPoints_.find(previousTracks_[i].id);
          cv::Point2f proj;
          if (found != trackPoints_.end() && predictor(found->second, &proj) && inImage(proj, image)) {
            pt = proj;
            anyPredicted = true;
          }
        }
        predictedPts.push_back(pt);
      }

      // Spatial gate speeds up matching and rejects repetitive-texture mismatches;
      // fall back to unconstrained mutual-NN if rapid motion moves features outside 150 px.
      constexpr float kTemporalSearchRadiusPx = 150.0f;
      matches = matchHfNetDescriptors(
          previousDescriptors_, currentDescriptors, float(maxL2Distance), 0.85f,
          &predictedPts, &currentKeypoints, kTemporalSearchRadiusPx);
      if (matches.size() < 15 && !anyPredicted) {
        matches = matchHfNetDescriptors(
            previousDescriptors_, currentDescriptors, float(maxL2Distance), 0.85f);
      }
    }

    // Refine from the original detector locations independently for each pair.
    // Feeding a correction back into the next patch would compound drift.
    if (refine) {
      const auto count = refineLightGlueMatches(previousImage_, image, previousKeypoints_,
                                                matches, parameters_, *measurements, tracks);
      LOG_EVERY_N(INFO, 100) << "LightGlue LK refined=" << count << " matched=" << matches.size();
    }
    matchedVis.reserve(matches.size());
    for (const auto& m : matches) {
      if (m.queryIdx < 0 || size_t(m.queryIdx) >= previousTracks_.size() ||
          m.trainIdx < 0 || size_t(m.trainIdx) >= tracks.size()) continue;
      FeatureTrack track = previousTracks_[size_t(m.queryIdx)];
      if (track.length != std::numeric_limits<uint32_t>::max()) ++track.length;
      track.association = FeatureAssociation::None;
      // A track may alternate between refined and raw observations.
      track.pixelSigma = tracks[size_t(m.trainIdx)].pixelSigma;
      tracks[size_t(m.trainIdx)] = track;

      cv::KeyPoint visKp = (refine ? *measurements : currentKeypoints)[size_t(m.trainIdx)];
      visKp.class_id = m.queryIdx;
      matchedVis.push_back(visKp);
    }
    showTemporalMatches(previousImage_, previousKeypoints_, previousTracks_,
                        image, matchedVis, cameraIndex_, parameters_.display_temporal_matches);
  }

  for (auto& track : tracks) {
    if (track.id == 0) {
      track.id = nextTrackId.fetch_add(1);
      track.length = 1;
      track.association = FeatureAssociation::None;
    }
  }

  previousImage_ = image;
  previousPyramid_.clear();
  pendingImage_.release();
  pendingPyramid_.clear();
  previousTime_ = timestamp;
  previousKeypoints_ = currentKeypoints;
  previousDescriptors_ = currentDescriptors.clone();
  previousTracks_ = tracks;

  std::map<uint64_t, Eigen::Vector3d> alive;
  for (const auto& track : tracks) {
    const auto point = trackPoints_.find(track.id);
    if (point != trackPoints_.end()) alive.emplace(*point);
  }
  trackPoints_.swap(alive);
  return tracks;
}

std::vector<int> TemporalFeatureTracker::matchStereoDescriptors(
    const std::vector<cv::KeyPoint>& leftKeypoints,
    const cv::Mat& leftDescriptors,
    const std::vector<cv::KeyPoint>& rightKeypoints,
    const cv::Mat& rightDescriptors,
    double maxL2Distance) {
  std::vector<int> rightToLeft(rightKeypoints.size(), -1);
  if (leftKeypoints.empty() || rightKeypoints.empty() ||
      !isHfNetDescriptorMat(leftDescriptors) || !isHfNetDescriptorMat(rightDescriptors)) {
    return rightToLeft;
  }
  // Vertical band (|dy| <= 64 px) rejects cross-row false matches on horizontal stereo rigs
  // while leaving generous margin for slight stereo pitch / lens distortion.
  constexpr float kStereoMaxVerticalDiffPx = 64.0f;
  const auto matches = matchHfNetDescriptors(
      leftDescriptors, rightDescriptors, float(maxL2Distance), 0.85f,
      nullptr, &rightKeypoints, 0.0f, &leftKeypoints, kStereoMaxVerticalDiffPx);
  for (const auto& m : matches) {
    if (m.queryIdx >= 0 && m.trainIdx >= 0 && size_t(m.trainIdx) < rightToLeft.size()) {
      rightToLeft[size_t(m.trainIdx)] = m.queryIdx;
    }
  }
  return rightToLeft;
}

}  // namespace okvis
