// SPDX-License-Identifier: BSD-3-Clause
#include <okvis/ThreadedSlam.hpp>
#include <okvis/DescriptorMatching.hpp>
#include <okvis/ceres/ImuError.hpp>

#include <chrono>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <glog/logging.h>

namespace okvis {
namespace {
constexpr double kTrackingImuStartupHistory = 0.02;
constexpr size_t kBriskBytes = 48;
}

bool ThreadedSlam::independentTracking() const {
  return parameters_.frontend.independent_tracking && !blocking_.load();
}

void ThreadedSlam::startBackend() {
  if (backendStarted_) return;
  // Lazy start allows dataset applications to select blocking mode after construction.
  backendStarted_ = true;
  try {
    backendThread_ = std::thread(&ThreadedSlam::backendLoop, this);
  } catch (...) {
    backendStarted_ = false;
    throw;
  }
  LOG(INFO) << "Independent tracking enabled: temporal associations with BRISK recovery, immutable local map, one admitted backend "
               "frame at a time; busy candidates remain unadmitted";
}

void ThreadedSlam::stopBackend() {
  if (!backendStarted_) return;
  {
    std::lock_guard<std::mutex> lock(backendQueueMutex_);
    backendStop_ = true;
  }
  backendCondition_.notify_all();
  if (backendThread_.joinable()) backendThread_.join();
  // Keep backendStarted_ true: mode cannot be changed after graph ownership transfer.
}

void ThreadedSlam::backendLoop() {
  try {
    for (;;) {
      {
        std::lock_guard<std::mutex> lock(backendQueueMutex_);
        if (backendStop_) break;
        backendBusy_ = true;
      }
      const bool progressed = processBackendFrame();
      std::unique_lock<std::mutex> lock(backendQueueMutex_);
      if (!progressed && backendDraining_ && activeBackendFrame_.frame) {
        // Do not discard accepted work and report drainage success at EOF.
        throw Exception("Cannot drain admitted backend frame: incomplete IMU/startup coverage");
      }
      backendBusy_ = false;
      backendCondition_.notify_all();
      if (!progressed) {
        // Also poll completed optional loop proposals while cameras are idle.
        backendCondition_.wait_for(lock, std::chrono::milliseconds(2));
      }
    }
  } catch (...) {
    std::lock_guard<std::mutex> lock(backendQueueMutex_);
    backendException_ = std::current_exception();
    backendBusy_ = false;
    backendCondition_.notify_all();
  }
}

void ThreadedSlam::consumeBackendFrame() {
  if (backendStarted_) {
    std::lock_guard<std::mutex> lock(backendQueueMutex_);
    activeBackendFrame_ = BackendFrame{};
  } else {
    std::vector<CameraMeasurement> measurements;
    cameraMeasurementsReceived_.PopBlocking(&measurements);
  }
}

MultiFramePtr ThreadedSlam::copyTrackingFrame(const MultiFramePtr& frame) const {
  auto copy = std::make_shared<MultiFrame>(frame->cameraSystem(), frame->timestamp(), 0);
  for (size_t im = 0; im < frame->numFrames(); ++im) {
    // Images are immutable; keypoints, descriptors and association storage are independent.
    copy->setImage(im, frame->image(im));
    copy->setDepthImage(im, frame->depthImage(im));
    std::vector<cv::KeyPoint> keys;
    const bool isFloat = frame->hasFloatDescriptors(im);
    const size_t rowBytes = descriptorRowBytes(isFloat);
    cv::Mat descriptors(int(frame->numKeypoints(im)), descriptorMatCols(isFloat),
                        descriptorMatType(isFloat));
    for (size_t k = 0; k < frame->numKeypoints(im); ++k) {
      cv::KeyPoint key;
      if (!frame->getCvKeypoint(im, k, key) || !frame->keypointDescriptor(im, k))
        throw Exception("Cannot admit frame with incomplete features");
      keys.push_back(key);
      std::memcpy(descriptors.ptr(int(k)), frame->keypointDescriptor(im, k), rowBytes);
    }
    copy->resetKeypoints(im, keys); // Backend resolves track IDs against its authoritative graph.
    copy->resetDescriptors(im, descriptors);
    if (!frame->globalDescriptor(im).empty()) {
      copy->setGlobalDescriptor(frame->globalDescriptor(im), im);
    }
    for (size_t k = 0; k < keys.size(); ++k) {
      auto track = frame->featureTrack(im, k);
      track.association = FeatureAssociation::None; // Backend records its own association decision.
      copy->setFeatureTrack(im, k, track);
    }
    copy->computeBackProjections(im);
  }
  frontend_.prepareFrameForBackend(copy);
  return copy;
}

bool ThreadedSlam::processTrackingFrame() {
  if (shutdown_) return false;
  startBackend();
  {
    std::lock_guard<std::mutex> lock(backendQueueMutex_);
    if (backendException_) std::rethrow_exception(backendException_);
    if (backendStop_ || backendDraining_) return false;
  }
  timing::FrameTimings timings(frameTimingsEnabled_);
  const auto inputStartedAt = timings.now();
  double extractionThisAttemptMs = 0.0;
  if (!pendingTrackingFrame_) {
    pendingTrackingStart_ = inputStartedAt;
    std::vector<CameraMeasurement> measurements;
    // Pop once, never peek then later pop a possibly replaced raw queue entry.
    if (!cameraMeasurementsReceived_.PopNonBlocking(&measurements)) return false;
    const Time timestamp = measurements.at(0).timeStamp;
    if (haveTrackingImageTime_ && timestamp <= lastTrackingImageTime_) {
      rawImageDrops_.fetch_add(1);
      LOG(ERROR) << "Rejected non-monotonic camera timestamp " << timestamp;
      return true;
    }
    lastTrackingImageTime_ = timestamp;
    haveTrackingImageTime_ = true;
    pendingTrackingFrame_ = std::make_shared<MultiFrame>(
        parameters_.nCameraSystem, measurements.at(0).timeStamp, ++trackingFrameSequence_);
    for (size_t im = 0; im < measurements.size(); ++im) {
      pendingTrackingFrame_->setImage(im, measurements[im].measurement.image);
      pendingTrackingFrame_->setDepthImage(im, measurements[im].measurement.depthImage);
    }
    pendingHfNetFeatures_.clear();
    pendingHfNetExtractionMs_ = 0.0;
    if (parameters_.imu.use && parameters_.frontend.useDeepFeatures()) {
      bool awaitingImu;
      {
        std::lock_guard<std::mutex> lock(trackingImuMutex_);
        awaitingImu = trackingImuMeasurements_.empty()
            || trackingImuMeasurements_.back().timeStamp < timestamp;
      }
      if (awaitingImu) {
        // The IMU producer can continue while HFNet reads this frame's images.
        // Temporal matching waits for the predicted image-time pose below.
        const auto startedAt = timing::FrameTimings::Clock::now();
        pendingHfNetFeatures_ = frontend_.extractHfNetFeatures(*pendingTrackingFrame_);
        extractionThisAttemptMs = timing::FrameTimings::milliseconds(
            timing::FrameTimings::Clock::now() - startedAt);
        pendingHfNetExtractionMs_ = extractionThisAttemptMs;
      }
    }
  }
  const auto frame = pendingTrackingFrame_;
  const Time imageTime = frame->timestamp();
  const auto processingStart = std::chrono::steady_clock::now();
  std::shared_ptr<const TrackingSnapshot> snapshot;
  {
    std::lock_guard<std::mutex> lock(trackingSnapshotMutex_);
    snapshot = trackingSnapshot_;
  }
  ImuMeasurementDeque imu;
  if (parameters_.imu.use) {
    std::lock_guard<std::mutex> lock(trackingImuMutex_);
    if (trackingImuMeasurements_.empty()
        || trackingImuMeasurements_.back().timeStamp < imageTime) return false;
    if ((!snapshot || !snapshot->initialized)
        && trackingImuMeasurements_.front().timeStamp
            >= imageTime - Duration(kTrackingImuStartupHistory)) {
      LOG(WARNING) << "Tracking startup: image precedes available IMU, dropping "
                   << frame->timestamp();
      pendingTrackingFrame_.reset();
      pendingHfNetFeatures_.clear();
      return true;
    }
    // Retain the feedback anchor and its bracketing sample, regardless of backend lag.
    // Before the first feedback arrives its anchor is not known yet. Retain the
    // bootstrap interval too, so delayed initialisation can always be replayed.
    if (snapshot && snapshot->initialized) {
      while (trackingImuMeasurements_.size() > 2
             && trackingImuMeasurements_[1].timeStamp < snapshot->state.timestamp) {
        trackingImuMeasurements_.pop_front();
      }
    } else {
      const uint64_t initTrimNs = initImuTrimTimeNs_.load(std::memory_order_relaxed);
      if (initTrimNs > 0) {
        Time trimBefore;
        trimBefore.fromNSec(initTrimNs);
        const Duration guard(kTrackingImuStartupHistory + 0.02);
        const Time maxTrim = (imageTime > Time(0) + guard) ? (imageTime - guard) : Time(0);
        if (trimBefore > maxTrim) trimBefore = maxTrim;
        while (trackingImuMeasurements_.size() > 2
               && trackingImuMeasurements_[1].timeStamp < trimBefore) {
          trackingImuMeasurements_.pop_front();
        }
      }
    }
    for (const auto& sample : trackingImuMeasurements_) {
      imu.push_back(sample);
      if (sample.timeStamp >= imageTime) break;
    }
  }
  const auto frameStart = pendingTrackingStart_;
  const auto inputReadyAt = timings.now();
  timings.record("prepare_input", timing::FrameTimings::milliseconds(inputReadyAt - inputStartedAt)
                                      - extractionThisAttemptMs);
  timings.record("input_elapsed", timing::FrameTimings::milliseconds(inputReadyAt - frameStart));
  if (!pendingHfNetFeatures_.empty()) timings.record("hfnet_prefetch", pendingHfNetExtractionMs_);

  auto predictionTiming = timings.measure("pose_prediction");
  State prediction{};
  if (!trackingFrontend_->predict(frame->timestamp(), snapshot, imu, &prediction)) {
    prediction.T_WS = kinematics::Transformation();
    if (parameters_.imu.use) {
      if (!ceres::ImuError::initPose(imu, prediction.T_WS)) {
        pendingTrackingFrame_.reset();
        pendingHfNetFeatures_.clear();
        LOG(WARNING) << "Tracking startup: unable to initialise gravity";
        return true;
      }
    } else {
      kinematics::Transformation T_WC;
      T_WC.set(T_WC.r(), T_WC.q() * Eigen::Quaterniond(-std::sqrt(2.), std::sqrt(2.), 0, 0));
      prediction.T_WS = T_WC * parameters_.nCameraSystem.T_SC(0)->inverse();
    }
  }
  predictionTiming.stop();
  auto detectionTiming = timings.measure("detect_describe");
  // Backend frames already contain features and never extract. Camera-aware
  // BRISK initialisation is protected by the corresponding per-camera mutex.
  const auto detect = [&](size_t im) {
    if (!frame->image(im).empty()) {
      const auto& cameras = snapshot && snapshot->initialized ? snapshot->cameras
                                                            : parameters_.nCameraSystem;
      const auto T_WC = prediction.T_WS * (*cameras.T_SC(im));
      if (pendingHfNetFeatures_.empty()) {
        frontend_.detectAndDescribe(im, frame, T_WC, nullptr);
      } else {
        frontend_.associateHfNetFeatures(im, frame, T_WC, pendingHfNetFeatures_);
      }
    }
  };
  const bool stereoTracked = frontend_.stereoTracking(*frame);
  std::vector<std::thread> detectionThreads;
  for (size_t im = 1; im < frame->numFrames(); ++im) {
    if (stereoTracked && im == 1) continue; // Handled in parallel inside detectAndDescribe(0).
    if (parameters_.frontend.parallelise_detection) detectionThreads.emplace_back(detect, im);
    else detect(im);
  }
  detect(0);
  for (auto& thread : detectionThreads) thread.join();
  detectionTiming.stop();

  auto trackingTiming = timings.measure("track_pose");
  auto result = trackingFrontend_->track(frame, snapshot, imu, &timings);
  trackingTiming.stop();
  // Inlier map bindings of this frame seed the next image's LK prediction (VINS).
  if (result.valid) {
    auto timing = timings.measure("update_track_points");
    frontend_.updateTrackPoints(*frame);
  }
  trackingFrames_.fetch_add(1);
  if (!result.valid) trackingLostFrames_.fetch_add(1);
  if (result.valid && frontendStateCallback_) {
    auto timing = timings.measure("pose_callback");
    frontendStateCallback_(result.state, result.tracking, result.feedbackVersion);
  }

  if (parameters_.output.display_matches && displayIntervalMs_.load() >= 0) {
    auto timing = timings.measure("prepare_visualisation");
    auto data = std::make_shared<ViVisualizer::VisualizationData>();
    data->currentFrames = frame; // This frontend-owned frame is immutable after track().
    data->frontendTracking = true;
    data->feedbackVersion = result.feedbackVersion;
    data->T_WS = result.state.T_WS;
    data->trackingQuality = result.tracking.trackingQuality == TrackingQuality::Good
        ? ViVisualizer::VisualizationData::TrackingQuality::Good
        : result.tracking.trackingQuality == TrackingQuality::Marginal
            ? ViVisualizer::VisualizationData::TrackingQuality::Marginal
            : ViVisualizer::VisualizationData::TrackingQuality::Lost;
    data->observations.reserve(frame->numKeypoints());
    for (size_t im = 0; im < frame->numFrames(); ++im) {
      const auto extrinsics = result.state.extrinsics.find(im);
      data->T_SCi.push_back(extrinsics == result.state.extrinsics.end()
          ? *frame->T_SC(im) : extrinsics->second);
      for (size_t k = 0; k < frame->numKeypoints(im); ++k) {
        okvis::Observation observation;
        observation.frameId = frame->id(); observation.cameraIdx = im; observation.keypointIdx = k;
        frame->getKeypoint(im, k, observation.keypointMeasurement);
        frame->getKeypointSize(im, k, observation.keypointSize);
        observation.track = frame->featureTrack(im, k);
        observation.landmarkId = frame->landmarkId(im, k);
        frame->getLandmark(im, k, observation.landmark_W, observation.isInitialized);
        cv::KeyPoint keypoint; frame->getCvKeypoint(im, k, keypoint);
        observation.keypointAngle = keypoint.angle;
        data->observations.push_back(observation);
      }
    }
    trackingVisualisationData_.PushNonBlockingDroppingIfFull(std::move(data), 1);
  }

  // A sparse visual keyframe cadence must not leave a completed LiDAR scan
  // waiting while the backend is idle. Submit an ordinary (non-forced-keyframe)
  // image update only when it can start immediately; never add a LiDAR-only backlog.
  auto admissionTiming = timings.measure("backend_admission");
  bool lidarUpdate = false;
  bool frameAdmitted = false;
  if (!result.requestKeyframe && result.valid && snapshot && snapshot->initialized
      && parameters_.lidar && useAlignmentFactors_) {
    const auto input = lidarMeasurementsReceived_.statistics();
    // A scan wholly before the propagation anchor cannot add live factors;
    // leave it to normal backend drainage rather than scheduling useless work.
    if (input.hasFront && input.frontScanEnd >= snapshot->state.timestamp
        && input.frontScanEnd < frame->timestamp()) {
      std::lock_guard<std::mutex> lock(backendQueueMutex_);
      lidarUpdate = !backendBusy_ && backendFrames_.empty() && !activeBackendFrame_.frame;
    }
  }
  if ((result.requestKeyframe || lidarUpdate) && frame->numKeypoints() >= 15) {
    // Admit fresh candidates only when the backend can take one immediately.
    // Keeping two already accepted old images behind an active solve magnified
    // state lag by the replay rate. Busy candidates remain unadmitted; a later
    // tracked image gets a new opportunity without dropping any accepted job.
    bool capacity;
    {
      std::lock_guard<std::mutex> lock(backendQueueMutex_);
      if (backendException_) std::rethrow_exception(backendException_);
      capacity = !backendBusy_ && backendFrames_.empty() && !activeBackendFrame_.frame
                 && !backendStop_ && !backendDraining_;
    }
    if (capacity) {
      auto copyTiming = timings.measure("copy_backend_frame");
      auto backendFrame = copyTrackingFrame(frame);
      copyTiming.stop();
      bool admitted = false;
      {
        std::lock_guard<std::mutex> lock(backendQueueMutex_);
        if (backendException_) std::rethrow_exception(backendException_);
        if (!backendStop_ && !backendDraining_
            && !backendBusy_ && backendFrames_.empty() && !activeBackendFrame_.frame) {
          backendFrames_.push_back({std::move(backendFrame), frameStart, timings.now()});
          admitted = true;
        }
      }
      if (admitted) {
        frameAdmitted = true;
        backendAcceptedFrames_.fetch_add(1);
        if (result.valid && result.requestKeyframe)
          trackingFrontend_->markKeyframeAccepted(result.state);
        if (lidarUpdate) lidarDrivenBackendFrames_.fetch_add(1);
        backendCondition_.notify_all();
      } else if (result.requestKeyframe) backendRejectedFrames_.fetch_add(1);
    } else if (result.requestKeyframe) {
      backendRejectedFrames_.fetch_add(1);
    }
  }
  // Retaining one image by shared ownership costs no feature copy. It never
  // enters the online FIFO; shutdown may retry it after the active job finishes.
  if (frame->numKeypoints() >= 15)
    finalTrackingFrame_ = frameAdmitted ? BackendFrame{} : BackendFrame{frame, frameStart};
  admissionTiming.stop();
  const auto finishedAt = timing::FrameTimings::Clock::now();
  const double durationMs = timing::FrameTimings::milliseconds(finishedAt - processingStart)
                          + pendingHfNetExtractionMs_;
  timings.logIndependentFrontend(frame->timestamp().toNSec(), frame->id(), result.valid,
                                 frameAdmitted, frameStart, finishedAt);
  trackingDurationsMs_[trackingTimingIndex_] = durationMs;
  trackingTimingIndex_ = (trackingTimingIndex_ + 1) % trackingDurationsMs_.size();
  trackingTimingCount_ = std::min(trackingTimingCount_ + 1, trackingDurationsMs_.size());
  const auto latencyPercentiles = [&]() {
    auto sorted = trackingDurationsMs_;
    std::sort(sorted.begin(), sorted.begin() + trackingTimingCount_);
    const auto percentile = [&](double p) {
      return sorted[size_t(std::ceil(p * double(trackingTimingCount_))) - 1];
    };
    return " frontend p95 ms=" + std::to_string(percentile(.95))
        + " p99 ms=" + std::to_string(percentile(.99));
  };
  LOG_EVERY_N(INFO, 100) << "Tracking frames=" << trackingFrames_.load()
      << " lost=" << trackingLostFrames_.load() << " matches=" << result.matches
      << " inliers=" << result.inliers << " feedback=" << result.feedbackVersion
      << " keyframe overlap=" << result.keyframeOverlap
      << " backend accepted=" << backendAcceptedFrames_.load()
      << " lidar-driven updates=" << lidarDrivenBackendFrames_.load()
      << " candidate rejected=" << backendRejectedFrames_.load()
      << " raw image drops=" << rawImageDrops_.load()
      << " frontend ms=" << durationMs << latencyPercentiles()
      << " feedback lag s=" << (snapshot && snapshot->initialized
             ? (frame->timestamp() - snapshot->state.timestamp).toSec() : -1.0);
  pendingTrackingFrame_.reset();
  pendingHfNetFeatures_.clear();
  return true;
}

void ThreadedSlam::publishTrackingSnapshot() {
  if (!independentTracking()) return;
  auto snapshot = std::make_shared<TrackingSnapshot>();
  snapshot->version = ++trackingSnapshotVersion_;
  snapshot->cameras = parameters_.nCameraSystem;
  snapshot->initialized = frontend_.isInitialized() && estimator_.numFrames() > 0;
  if (snapshot->initialized) {
    const StateId id = estimator_.currentStateId();
    auto& state = snapshot->state;
    state.id = id;
    state.timestamp = estimator_.timestamp(id);
    state.T_WS = estimator_.pose(id);
    const SpeedAndBias sb = estimator_.speedAndBias(id);
    state.v_W = sb.head<3>();
    state.b_g = sb.segment<3>(3);
    state.b_a = sb.tail<3>();
    state.omega_S.setZero();
    state.isKeyframe = estimator_.isKeyframe(id);
    state.isOnlineExtrinsics = parameters_.camera.online_calibration.do_extrinsics;
    for (size_t im = 0; im < snapshot->cameras.numCameras(); ++im) {
      const kinematics::Transformation extrinsics = estimator_.extrinsics(id, uchar(im));
      snapshot->cameras.setExtrinsics(im, extrinsics);
      state.extrinsics[im] = extrinsics;
    }

    // Copy only the live local observation neighbourhood, never scan historical maps.
    std::set<StateId> neighbours;
    estimator_.getObservedIds(id, neighbours);
    std::vector<StateId> frames{id};
    const size_t maxFrames = size_t(std::max(1, parameters_.estimator.num_keyframes
        + parameters_.estimator.num_loop_closure_frames + parameters_.estimator.num_imu_frames));
    for (auto it = neighbours.rbegin(); it != neighbours.rend() && frames.size() < maxFrames; ++it)
      if (*it != id) frames.push_back(*it);
    std::unordered_map<uint64_t, size_t> pointIndices;
    std::set<uint64_t> ambiguousTracks;
    const double radius2 = parameters_.frontend.tracking_map_radius
                         * parameters_.frontend.tracking_map_radius;
    const size_t maxPoints = size_t(parameters_.frontend.tracking_max_landmarks);
    std::vector<KeypointIdentifier> observations;
    for (StateId frameId : frames) {
      const auto frame = estimator_.multiFrame(frameId);
      if (!frame) continue;
      estimator_.getObservedKeypoints(frameId, observations);
      for (const auto& observation : observations) {
        const size_t im = observation.cameraIndex;
        const size_t k = observation.keypointIndex;
        if (im >= frame->numFrames() || k >= frame->numKeypoints(im)) continue;
        const LandmarkId landmarkId(frame->landmarkId(im, k));
        const auto* descriptor = frame->keypointDescriptor(im, k);
        if (!landmarkId.isInitialised() || !descriptor) continue;
        const bool floating = frame->hasFloatDescriptors(im);
        auto existing = pointIndices.find(landmarkId.value());
        if (existing == pointIndices.end()) {
          if (snapshot->points.size() >= maxPoints) continue;
          ViSlamBackend::LandmarkEstimate point;
          if (!estimator_.getLandmarkEstimate(landmarkId, point) || !point.isInitialised
              || !point.point.allFinite() || std::abs(point.point[3]) < 1.e-12) continue;
          const Eigen::Vector3d p = point.point.head<3>() / point.point[3];
          if ((p - state.T_WS.r()).squaredNorm() > radius2) continue;
          existing = pointIndices.emplace(landmarkId.value(), snapshot->points.size()).first;
          auto& copy = snapshot->points.emplace_back();
          copy.id = landmarkId;
          copy.point = point.point;
          const size_t reserve = std::min(size_t(3), point.numObservations);
          if (floating) copy.floatDescriptors.reserve(reserve);
          else copy.descriptors.reserve(reserve);
        }
        const auto track = frame->featureTrack(im, k);
        if (track.id && !ambiguousTracks.count(track.id)) {
          const auto bound = snapshot->trackLandmarks.emplace(track.id, landmarkId);
          if (!bound.second && bound.first->second != landmarkId) {
            snapshot->trackLandmarks.erase(bound.first);
            ambiguousTracks.insert(track.id);
          }
        }
        auto& point = snapshot->points[existing->second];
        if (floating) {
          if (point.floatDescriptors.size() >= 3) continue;
          auto& copy = point.floatDescriptors.emplace_back();
          std::memcpy(copy.data(), descriptor, kHfNetDescriptorBytes);
        } else {
          if (point.descriptors.size() >= 3) continue;
          auto& copy = point.descriptors.emplace_back();
          std::memcpy(copy.data(), descriptor, kBriskBytes);
        }
      }
    }
  }
  // State, calibrated cameras and map coordinates become visible together.
  std::lock_guard<std::mutex> lock(trackingSnapshotMutex_);
  if (!snapshot->initialized && trackingSnapshot_)
    snapshot->state.timestamp = trackingSnapshot_->state.timestamp;
  trackingSnapshot_ = std::move(snapshot);
}

}  // namespace okvis
