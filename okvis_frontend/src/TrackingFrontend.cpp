// SPDX-License-Identifier: BSD-3-Clause
#include <okvis/TrackingFrontend.hpp>
#include <okvis/timing/FrameTimings.hpp>
#include <okvis/DescriptorMatching.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <utility>

#include <ceres/ceres.h>
#include <opencv2/imgproc.hpp>
#include <okvis/cameras/EquidistantDistortion.hpp>
#include <okvis/cameras/EucmCamera.hpp>
#include <okvis/cameras/PinholeCamera.hpp>
#include <okvis/cameras/RadialTangentialDistortion.hpp>
#include <okvis/cameras/RadialTangentialDistortion8.hpp>
#include <okvis/ceres/HomogeneousPointParameterBlock.hpp>
#include <okvis/ceres/ImuError.hpp>
#include <okvis/ceres/PoseParameterBlock.hpp>
#include <okvis/ceres/ReprojectionError.hpp>
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wpedantic"
#include <opengv/absolute_pose/NoncentralAbsoluteAdapter.hpp>
#include <opengv/sac/Ransac.hpp>
#include <opengv/sac_problems/absolute_pose/AbsolutePoseSacProblem.hpp>
#pragma GCC diagnostic pop

namespace okvis {
namespace {
constexpr double kGridCellPixels = 24.0;
constexpr double kSearchRadiusPixels = 30.0;
constexpr double kLostSearchRadiusPixels = 70.0;
constexpr double kMaxRecoverySearchRadiusPixels = 80.0;
constexpr double kFeedbackLagWidenThresholdSec = 0.15;
constexpr double kLargeReprojErrorPixels = 12.0;
constexpr size_t kMaxKeypointsPerCell = 64;
constexpr size_t kMaxCandidatesPerProjection = 128;
constexpr size_t kMaxRecoveryCandidatesPerProjection = 256;
constexpr size_t kMaxDescriptorsPerPoint = 3;
constexpr size_t kMinimumInliers = 8;
constexpr double kCoverageRadius = 0.09;

State emptyState(const Time& timestamp) {
  State state{};
  state.T_WS.setIdentity();
  state.T_GW.setIdentity();
  state.v_W.setZero();
  state.b_g.setZero();
  state.b_a.setZero();
  state.omega_S.setZero();
  state.timestamp = timestamp;
  return state;
}

bool finiteState(const State& state) {
  return state.T_WS.T().allFinite() && state.v_W.allFinite()
      && state.b_g.allFinite() && state.b_a.allFinite()
      && std::abs(state.T_WS.q().squaredNorm() - 1.0) < 1.0e-3;
}

unsigned hamming(const uint8_t* first, const uint8_t* second) {
  // memcpy avoids imposing SIMD/word alignment on copied descriptor arrays.
  unsigned distance = 0;
  for (size_t i = 0; i < 48; i += sizeof(uint64_t)) {
    uint64_t a, b;
    std::memcpy(&a, first + i, sizeof(a));
    std::memcpy(&b, second + i, sizeof(b));
    distance += unsigned(__builtin_popcountll(a ^ b));
  }
  return distance;
}

struct Observation {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  size_t camera = 0;
  size_t keypoint = 0;
  size_t point = 0;
  Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
  double information = 1.0;
  double distance = 0.0;
  FeatureAssociation association = FeatureAssociation::BriskMap;
};

struct ImageCoverage {
  size_t activeCameras = 0;
  double overlap = 0.0;
};

ImageCoverage measureImageCoverage(const MultiFrame& frame,
                                  const cameras::NCameraSystem& cameras,
                                  const AlignedVector<Observation>& observations,
                                  const std::vector<bool>& inliers) {
  std::vector<std::vector<bool>> matched(frame.numFrames());
  for (size_t camera = 0; camera < frame.numFrames(); ++camera)
    matched[camera].resize(frame.numKeypoints(camera), false);
  for (size_t i = 0; i < observations.size(); ++i)
    if (inliers[i]) matched[observations[i].camera][observations[i].keypoint] = true;

  ImageCoverage result;
  size_t detectedArea = 0, matchedArea = 0;
  for (size_t camera = 0; camera < frame.numFrames(); ++camera) {
    if (!cameras.cameraType(camera).isUsed || frame.image(camera).empty()) continue;
    const cv::Size imageSize = frame.image(camera).size();
    const int rows = imageSize.height / 10, cols = imageSize.width / 10;
    if (rows <= 0 || cols <= 0) continue;
    ++result.activeCameras;
    cv::Mat detections = cv::Mat::zeros(rows, cols, CV_8UC1);
    cv::Mat matches = cv::Mat::zeros(rows, cols, CV_8UC1);
    const int radius = int(double(std::min(rows, cols)) * kCoverageRadius);
    for (size_t keypoint = 0; keypoint < frame.numKeypoints(camera); ++keypoint) {
      cv::KeyPoint key;
      if (!frame.getCvKeypoint(camera, keypoint, key)
          || !std::isfinite(key.pt.x) || !std::isfinite(key.pt.y)
          || !std::isfinite(key.size) || key.size <= 0.0f
          || key.pt.x < 0 || key.pt.y < 0
          || key.pt.x >= imageSize.width || key.pt.y >= imageSize.height) continue;
      cv::circle(detections, key.pt * 0.1, radius, cv::Scalar(255), cv::FILLED);
      if (matched[camera][keypoint])
        cv::circle(matches, key.pt * 0.1, radius, cv::Scalar(255), cv::FILLED);
    }
    // Use the same 1/10-resolution circles as the legacy frontend. Inlier
    // circles are a subset of detection circles, so their IoU is this ratio.
    detectedArea += size_t(cv::countNonZero(detections));
    matchedArea += size_t(cv::countNonZero(matches));
  }
  result.overlap = detectedArea ? double(matchedArea) / double(detectedArea) : 0.0;
  return result;
}

bool project(const cameras::NCameraSystem& cameras,
             const kinematics::Transformation& T_WS, size_t camera,
             const Eigen::Vector4d& point, Eigen::Vector2d* pixel) {
  const Eigen::Vector4d p_C = (*cameras.T_SC(camera)).inverse() * T_WS.inverse() * point;
  if (!p_C.allFinite() || std::abs(p_C.w()) < 1.0e-12) return false;
  return cameras.cameraGeometry(camera)->project(p_C.head<3>() / p_C.w(), pixel)
             == cameras::ProjectionStatus::Successful && pixel->allFinite();
}

template<class Camera>
std::shared_ptr<ceres::ReprojectionError2dBase> makeError(
    const cameras::NCameraSystem& cameras, const Observation& observation) {
  auto camera = std::dynamic_pointer_cast<const Camera>(
      cameras.cameraGeometry(observation.camera));
  if (!camera) return nullptr;
  return std::make_shared<ceres::ReprojectionError<Camera>>(
      camera, observation.camera, observation.pixel,
      observation.information * Eigen::Matrix2d::Identity());
}

std::shared_ptr<ceres::ReprojectionError2dBase> makeError(
    const cameras::NCameraSystem& cameras, const Observation& observation) {
  switch (cameras.distortionType(observation.camera)) {
    case cameras::NCameraSystem::RadialTangential:
      return makeError<cameras::PinholeCamera<cameras::RadialTangentialDistortion>>(
          cameras, observation);
    case cameras::NCameraSystem::Equidistant:
      return makeError<cameras::PinholeCamera<cameras::EquidistantDistortion>>(
          cameras, observation);
    case cameras::NCameraSystem::RadialTangential8:
      return makeError<cameras::PinholeCamera<cameras::RadialTangentialDistortion8>>(
          cameras, observation);
    case cameras::NCameraSystem::NoDistortion:
      return makeError<cameras::EucmCamera>(cameras, observation);
    default:
      return nullptr;
  }
}

AlignedVector<Observation> findMatches(const MultiFrame& frame,
                                      const TrackingSnapshot& snapshot,
                                      const State& predicted, const FrontendParameters& params,
                                      const std::map<uint64_t, LandmarkId>& bindings,
                                      double searchRadiusPixels) {
  AlignedVector<Observation> proposals;
  const double threshold = params.matching_threshold;
  const double searchRadiusSq = searchRadiusPixels * searchRadiusPixels;
  const size_t maxCandidates = searchRadiusPixels > kSearchRadiusPixels
      ? kMaxRecoveryCandidatesPerProjection : kMaxCandidatesPerProjection;
  std::map<LandmarkId, size_t> pointIndices;
  if (params.use_temporal_tracking)
    for (size_t i = 0; i < snapshot.points.size(); ++i) pointIndices.emplace(snapshot.points[i].id, i);
  for (size_t camera = 0; camera < frame.numFrames(); ++camera) {
    if (!snapshot.cameras.cameraType(camera).isUsed || frame.image(camera).empty()
        || frame.numKeypoints(camera) == 0)
      continue;
    const auto geometry = snapshot.cameras.cameraGeometry(camera);
    std::set<size_t> linkedKeypoints, linkedPoints;
    if (params.use_temporal_tracking) {
      for (size_t k = 0; k < frame.numKeypoints(camera); ++k) {
        const auto track = frame.featureTrack(camera, k);
        if (!track.mature(params.track_min_length)) continue;
        const auto bound = bindings.find(track.id);
        if (bound == bindings.end()) continue;
        const auto point = pointIndices.find(bound->second);
        if (point == pointIndices.end() || linkedPoints.count(point->second)) continue;
        Eigen::Vector2d pixel, projection;
        double size = 0;
        if (!frame.getKeypoint(camera, k, pixel) || !pixel.allFinite()
            || pixel.x() < 0 || pixel.y() < 0 || pixel.x() >= geometry->imageWidth()
            || pixel.y() >= geometry->imageHeight()
            || !frame.getKeypointSize(camera, k, size) || !std::isfinite(size) || size <= 0
            || !project(snapshot.cameras, predicted.T_WS, camera, snapshot.points[point->second].point, &projection)
            || (pixel - projection).squaredNorm() > searchRadiusSq) continue;
        Observation observation;
        observation.camera = camera; observation.keypoint = k; observation.point = point->second;
        observation.pixel = pixel;
        observation.information = track.reprojectionInformation(size);
        observation.association = FeatureAssociation::TemporalTrack;
        proposals.push_back(observation);
        linkedKeypoints.insert(k); linkedPoints.insert(point->second);
      }
    }
    std::map<std::pair<int, int>, std::vector<size_t>> grid;
    for (size_t keypoint = 0; keypoint < frame.numKeypoints(camera); ++keypoint) {
      if (linkedKeypoints.count(keypoint) || (params.use_temporal_tracking
          && frame.featureTrack(camera, keypoint).reserved(params.track_min_length))) continue;
      Eigen::Vector2d pixel;
      double size = 0.0;
      if (!frame.getKeypoint(camera, keypoint, pixel) || !pixel.allFinite()
          || !frame.getKeypointSize(camera, keypoint, size) || !std::isfinite(size)
          || size <= 0.0 || pixel.x() < 0 || pixel.y() < 0
          || pixel.x() >= geometry->imageWidth() || pixel.y() >= geometry->imageHeight())
        continue;
      const std::pair<int, int> cell(int(pixel.x() / kGridCellPixels),
                                     int(pixel.y() / kGridCellPixels));
      auto& bucket = grid[cell];
      if (bucket.size() < kMaxKeypointsPerCell) bucket.push_back(keypoint);
    }
    // detectAndDescribe guarantees complete BRISK (48B) or HFNet (256F) descriptor rows.
    if (!frame.keypointDescriptor(camera, 0)) continue;
    const bool useFloatDesc = frame.hasFloatDescriptors(camera);
    // Compare squared L2 (2 - 2*dot) for HFNet to avoid std::sqrt inside the hot loop.
    const double descThreshold = descriptorMatchThreshold(threshold, params.hfnet_matching_threshold, useFloatDesc);
    const double ratioFactor = useFloatDesc ? (0.85 * 0.85) : 0.8;
    for (size_t pointIndex = 0; pointIndex < snapshot.points.size(); ++pointIndex) {
      if (linkedPoints.count(pointIndex)) continue;
      const auto& point = snapshot.points[pointIndex];
      const bool hasDesc = useFloatDesc ? !point.floatDescriptors.empty()
                                        : !point.descriptors.empty();
      if (!point.id.isInitialised() || !hasDesc || !point.point.allFinite()
          || std::abs(point.point.w()) < 1.0e-12) continue;
      Eigen::Vector2d projection;
      if (!project(snapshot.cameras, predicted.T_WS, camera, point.point, &projection)) continue;
      const int left = int(std::floor((projection.x() - searchRadiusPixels) / kGridCellPixels));
      const int right = int(std::floor((projection.x() + searchRadiusPixels) / kGridCellPixels));
      const int top = int(std::floor((projection.y() - searchRadiusPixels) / kGridCellPixels));
      const int bottom = int(std::floor((projection.y() + searchRadiusPixels) / kGridCellPixels));
      double best = 1e9, second = 1e9;
      size_t bestIndex = 0, examined = 0;
      for (int y = top; y <= bottom && examined < maxCandidates; ++y) {
        for (int x = left; x <= right && examined < maxCandidates; ++x) {
          const auto cell = grid.find(std::make_pair(x, y));
          if (cell == grid.end()) continue;
          for (const size_t keypoint : cell->second) {
            if (++examined > maxCandidates) break;
            Eigen::Vector2d pixel;
            frame.getKeypoint(camera, keypoint, pixel);
            if ((pixel - projection).squaredNorm() > searchRadiusSq)
              continue;
            double distance = 1e9;
            if (useFloatDesc) {
              const float* descriptor = frame.keypointFloatDescriptor(camera, keypoint);
              for (size_t d = 0; d < std::min(kMaxDescriptorsPerPoint, point.floatDescriptors.size()); ++d)
                distance = std::min(distance, double(hfnetUnitL2DistanceSq256(descriptor, point.floatDescriptors[d].data())));
            } else {
              const auto* descriptor = frame.keypointDescriptor(camera, keypoint);
              for (size_t d = 0; d < std::min(kMaxDescriptorsPerPoint, point.descriptors.size()); ++d)
                distance = std::min(distance, double(hamming(descriptor, point.descriptors[d].data())));
            }
            if (distance < best) {
              second = best;
              best = distance;
              bestIndex = keypoint;
            } else if (distance < second) {
              second = distance;
            }
          }
        }
      }
      if (best >= descThreshold || best >= ratioFactor * second) continue;
      Observation match;
      match.camera = camera;
      match.keypoint = bestIndex;
      match.point = pointIndex;
      match.distance = best;
      frame.getKeypoint(camera, bestIndex, match.pixel);
      double size = 1.0;
      frame.getKeypointSize(camera, bestIndex, size);
      match.information = frame.featureTrack(camera, bestIndex).reprojectionInformation(size);
      proposals.push_back(match);
    }
  }
  std::stable_sort(proposals.begin(), proposals.end(), [](const Observation& a, const Observation& b) {
    return a.distance < b.distance;
  });
  AlignedVector<Observation> matches;
  std::set<std::pair<size_t, size_t>> usedKeypoints;
  std::set<std::pair<size_t, uint64_t>> usedLandmarks;
  for (const auto& proposal : proposals) {
    const auto keypoint = std::make_pair(proposal.camera, proposal.keypoint);
    const auto landmark = std::make_pair(proposal.camera, snapshot.points[proposal.point].id.value());
    if (usedKeypoints.count(keypoint) || usedLandmarks.count(landmark)) continue;
    usedKeypoints.insert(keypoint);
    usedLandmarks.insert(landmark);
    matches.push_back(proposal);
  }
  return matches;
}

double estimateAngularThreshold(const cameras::NCameraSystem& cameras, double pixels) {
  double maxRadPerPixel = 0.0;
  for (size_t c = 0; c < cameras.numCameras(); ++c) {
    if (!cameras.cameraType(c).isUsed) continue;
    const auto geometry = cameras.cameraGeometry(c);
    if (!geometry) continue;
    const Eigen::Vector2d center(0.5 * double(geometry->imageWidth()),
                                 0.5 * double(geometry->imageHeight()));
    Eigen::Vector3d r0, r1;
    if (geometry->backProject(center, &r0)
        && geometry->backProject(center + Eigen::Vector2d(1.0, 0.0), &r1)
        && r0.allFinite() && r1.allFinite()
        && r0.norm() > 1.0e-12 && r1.norm() > 1.0e-12) {
      const double cosAngle = std::max(-1.0, std::min(1.0, r0.normalized().dot(r1.normalized())));
      maxRadPerPixel = std::max(maxRadPerPixel, std::acos(cosAngle));
    }
  }
  const double angle = std::max(0.002, std::min(0.05,
      pixels * (maxRadPerPixel > 1.0e-6 ? maxRadPerPixel : 1.0 / 500.0)));
  return 1.0 - std::cos(angle);
}

bool ransacPoseRecovery(const MultiFrame& frame,
                        const TrackingSnapshot& snapshot,
                        const AlignedVector<Observation>& observations,
                        kinematics::Transformation* poseOut,
                        std::vector<bool>* inliersOut) {
  if (!poseOut || !inliersOut || observations.size() < kMinimumInliers) return false;
  opengv::bearingVectors_t bearings;
  opengv::points_t points;
  std::vector<int> camCorrespondences;
  std::vector<size_t> obsIndices;
  bearings.reserve(observations.size());
  points.reserve(observations.size());
  camCorrespondences.reserve(observations.size());
  obsIndices.reserve(observations.size());

  opengv::translations_t camOffsets;
  opengv::rotations_t camRotations;
  camOffsets.reserve(snapshot.cameras.numCameras());
  camRotations.reserve(snapshot.cameras.numCameras());
  for (size_t c = 0; c < snapshot.cameras.numCameras(); ++c) {
    camOffsets.push_back(snapshot.cameras.T_SC(c)->r());
    camRotations.push_back(snapshot.cameras.T_SC(c)->C());
  }

  for (size_t i = 0; i < observations.size(); ++i) {
    const auto& obs = observations[i];
    const auto& pt = snapshot.points[obs.point].point;
    if (!pt.allFinite() || std::abs(pt.w()) < 1.0e-12) continue;
    Eigen::Vector3d bearing;
    if (!frame.getBackProjection(obs.camera, obs.keypoint, bearing)) {
      if (!snapshot.cameras.cameraGeometry(obs.camera)->backProject(obs.pixel, &bearing))
        continue;
    }
    if (!bearing.allFinite() || bearing.norm() < 1.0e-12) continue;
    bearings.push_back(bearing.normalized());
    points.push_back(pt.head<3>() / pt.w());
    camCorrespondences.push_back(int(obs.camera));
    obsIndices.push_back(i);
  }
  if (obsIndices.size() < kMinimumInliers) return false;

  opengv::absolute_pose::NoncentralAbsoluteAdapter adapter(
      bearings, camCorrespondences, points, camOffsets, camRotations);
  using Problem = opengv::sac_problems::absolute_pose::AbsolutePoseSacProblem;
  opengv::sac::Ransac<Problem> ransac;
  ransac.sac_model_ = std::make_shared<Problem>(adapter, Problem::GP3P, false);
  ransac.threshold_ = estimateAngularThreshold(snapshot.cameras, 6.0);
  ransac.max_iterations_ = 60;
  if (!ransac.computeModel(0)) return false;

  const size_t numInliers = ransac.inliers_.size();
  if (numInliers < kMinimumInliers) return false;
  const double ratio = double(numInliers) / double(obsIndices.size());
  if (!((numInliers >= 10 && ratio > 0.5) || (numInliers >= 20 && ratio > 0.3)))
    return false;

  Eigen::Matrix4d T_WS_mat = Eigen::Matrix4d::Identity();
  T_WS_mat.topLeftCorner<3, 4>() = ransac.model_coefficients_;
  const kinematics::Transformation T_WS(T_WS_mat);
  if (!T_WS.T().allFinite()) return false;

  inliersOut->assign(observations.size(), false);
  for (int idx : ransac.inliers_) {
    if (idx >= 0 && size_t(idx) < obsIndices.size()) {
      (*inliersOut)[obsIndices[size_t(idx)]] = true;
    }
  }
  *poseOut = T_WS;
  return true;
}
}  // namespace

TrackingFrontend::TrackingFrontend(const ViParameters& params) : params_(params) {}

bool TrackingFrontend::selectFeedback(const Time& timestamp,
                                     std::shared_ptr<const TrackingSnapshot> feedback) {
  if (feedback && (!feedback_ || feedback->version > feedback_->version)) {
    if (!feedback->initialized) {
      // A reset is a control message, not a state estimate. In particular, its
      // Eigen state members may never have been initialized. Keep its version
      // as a watermark so a delayed valid snapshot cannot resurrect the old map.
      feedback_ = std::move(feedback);
      haveAcceptedKeyframe_ = false;
      lastTrackValid_ = true;
      trackLandmarks_.clear();
      acceptedKeyframe_ = emptyState(Time(0));
    } else if (feedback->state.timestamp <= timestamp && finiteState(feedback->state)
               && (!feedback_ || !feedback_->initialized
                   || feedback->state.timestamp >= feedback_->state.timestamp)) {
      feedback_ = std::move(feedback);
    }
  }
  return feedback_ && feedback_->initialized && feedback_->state.timestamp <= timestamp;
}

bool TrackingFrontend::predict(const Time& timestamp,
                              std::shared_ptr<const TrackingSnapshot> feedback,
                              const ImuMeasurementDeque& imu, State* output) {
  if (!output) return false;
  // Even an out-of-order image must observe a backend reset immediately.
  const bool haveFeedback = selectFeedback(timestamp, std::move(feedback));
  if (!haveFeedback || (haveTrackedFrame_ && timestamp < lastTrackedTime_)) return false;
  State state = feedback_->state;
  const Time start = state.timestamp;
  if (start < timestamp) {
    const double dt = (timestamp - start).toSec();
    if (params_.imu.use) {
      if (imu.size() < 2 || imu.front().timeStamp > start || imu.back().timeStamp < timestamp)
        return false;
      // The preintegrator requires strictly ordered samples and finite readings.
      for (size_t i = 0; i < imu.size(); ++i) {
        if (!imu[i].measurement.gyroscopes.allFinite()
            || !imu[i].measurement.accelerometers.allFinite()
            || (i && imu[i].timeStamp <= imu[i - 1].timeStamp)) return false;
      }
      SpeedAndBias speedAndBias;
      speedAndBias << state.v_W, state.b_g, state.b_a;
      if (ceres::ImuError::propagation(imu, params_.imu, state.T_WS, speedAndBias,
                                      start, timestamp) <= 0) return false;
      state.v_W = speedAndBias.head<3>();
      state.b_g = speedAndBias.segment<3>(3);
      state.b_a = speedAndBias.tail<3>();
      for (auto measurement = imu.rbegin(); measurement != imu.rend(); ++measurement) {
        if (measurement->timeStamp <= timestamp) {
          state.omega_S = measurement->measurement.gyroscopes - state.b_g;
          break;
        }
      }
    } else {
      state.T_WS.set(state.T_WS.r() + state.v_W * dt,
                     state.T_WS.q() * kinematics::deltaQ(state.omega_S * dt));
    }
  }
  if (!finiteState(state)) return false;
  state.timestamp = timestamp;
  state.isKeyframe = false;
  state.stateChanged = true;
  state.previousImuMeasurements.clear();
  *output = std::move(state);
  return true;
}

void TrackingFrontend::markKeyframeAccepted(const State& state) {
  if (!feedback_ || !feedback_->initialized) return;
  if (!haveAcceptedKeyframe_ || state.timestamp >= acceptedKeyframe_.timestamp) {
    acceptedKeyframe_ = state;
    acceptedKeyframe_.previousImuMeasurements.clear();
    haveAcceptedKeyframe_ = true;
  }
}

bool TrackingFrontend::wantsKeyframe(const State& state, double overlap) const {
  if (!haveAcceptedKeyframe_) return true;
  const auto relative = acceptedKeyframe_.T_WS.inverse() * state.T_WS;
  const double angle = Eigen::AngleAxisd(relative.q()).angle();
  return overlap < params_.frontend.keyframe_overlap
      || relative.r().norm() > params_.frontend.tracking_keyframe_translation
      || angle > params_.frontend.tracking_keyframe_rotation
      || (state.timestamp - acceptedKeyframe_.timestamp).toSec()
             >= params_.frontend.tracking_max_keyframe_interval;
}

TrackingFrontend::Result TrackingFrontend::track(
    const MultiFramePtr& frame, std::shared_ptr<const TrackingSnapshot> feedback,
    const ImuMeasurementDeque& imu, timing::FrameTimings* frameTimings) {
  Result result;
  result.state = emptyState(frame ? frame->timestamp() : Time(0));
  result.tracking.trackingQuality = TrackingQuality::Lost;
  if (!frame) return result;
  timing::FrameTimings disabledTimings(false);
  auto& timings = frameTimings ? *frameTimings : disabledTimings;
  auto predictionTiming = timings.measure("tracking_prediction");
  result.tracking.id = StateId(frame->id());
  result.state.id = StateId(frame->id());
  const bool havePrediction = predict(frame->timestamp(), std::move(feedback), imu, &result.state);
  result.feedbackVersion = feedback_ ? feedback_->version : 0;
  predictionTiming.stop();
  if (!havePrediction) return result;
  result.state.id = StateId(frame->id());
  if (params_.frontend.use_temporal_tracking) {
    auto stage = timings.measure("sync_track_bindings");
    std::map<uint64_t, LandmarkId> liveBindings;
    for (size_t im = 0; im < frame->numFrames(); ++im)
      for (size_t k = 0; k < frame->numKeypoints(im); ++k) {
        const auto track = frame->featureTrack(im, k);
        if (!track.id) continue;
        const auto authoritative = feedback_->trackLandmarks.find(track.id);
        const auto old = trackLandmarks_.find(track.id);
        if (authoritative != feedback_->trackLandmarks.end()) liveBindings.emplace(*authoritative);
        else if (old != trackLandmarks_.end()) liveBindings.emplace(*old);
      }
    trackLandmarks_.swap(liveBindings);
  }
  result.tracking.currentKeyframeId = haveAcceptedKeyframe_ ? acceptedKeyframe_.id : feedback_->state.id;
  lastTrackedTime_ = frame->timestamp();
  haveTrackedFrame_ = true;
  if (!feedback_->initialized || feedback_->points.empty()
      || feedback_->cameras.numCameras() != frame->numFrames()) {
    lastTrackValid_ = false;
    return result;
  }

  // Widen the search window under high feedback lag or after a lost frame so
  // IMU extrapolation drift beyond 30 px does not lock tracking at zero inliers.
  auto matchingTiming = timings.measure("track_map_matching");
  const double feedbackLagSec = std::max(0.0, (frame->timestamp() - feedback_->state.timestamp).toSec());
  double searchRadius = kSearchRadiusPixels;
  if (feedbackLagSec > kFeedbackLagWidenThresholdSec) {
    searchRadius = std::min(kMaxRecoverySearchRadiusPixels,
        kSearchRadiusPixels + 150.0 * (feedbackLagSec - kFeedbackLagWidenThresholdSec));
  }
  if (!lastTrackValid_) {
    searchRadius = std::max(searchRadius, kLostSearchRadiusPixels);
  }

  auto observations = findMatches(*frame, *feedback_, result.state,
      params_.frontend, trackLandmarks_, searchRadius);
  if (observations.size() < kMinimumInliers && searchRadius < kMaxRecoverySearchRadiusPixels) {
    searchRadius = kMaxRecoverySearchRadiusPixels;
    observations = findMatches(*frame, *feedback_, result.state,
        params_.frontend, trackLandmarks_, searchRadius);
  }
  result.matches = observations.size();
  matchingTiming.stop();
  if (observations.size() < kMinimumInliers) {
    lastTrackValid_ = false;
    return result;
  }

  double initReprojSum = 0.0;
  size_t initReprojCount = 0;
  for (const auto& observation : observations) {
    Eigen::Vector2d pixel;
    if (project(feedback_->cameras, result.state.T_WS, observation.camera,
                feedback_->points[observation.point].point, &pixel)) {
      initReprojSum += (pixel - observation.pixel).norm();
      ++initReprojCount;
    }
  }
  const double meanInitReprojError = initReprojCount > 0
      ? initReprojSum / double(initReprojCount) : 0.0;

  struct SolveOutcome {
    bool usable = false;
    kinematics::Transformation pose;
    std::vector<bool> inliers;
    size_t inlierCount = 0;
    std::set<std::pair<size_t, int>> occupiedCells;
  };
  const auto solvePose = [&](const kinematics::Transformation& initialPose,
                             const std::vector<bool>* activeMask,
                             int maxIterations, double maxSolverTimeSec) {
    SolveOutcome outcome;
    ceres::PoseManifold poseManifold;
    ::ceres::CauchyLoss loss(3.0);
    ceres::PoseParameterBlock pose(initialPose, frame->id());
    std::vector<std::shared_ptr<ceres::PoseParameterBlock>> extrinsics;
    std::map<size_t, std::shared_ptr<ceres::HomogeneousPointParameterBlock>> landmarks;
    std::vector<std::shared_ptr<ceres::ReprojectionError2dBase>> errors;
    ::ceres::Problem::Options options;
    options.manifold_ownership = ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
    options.loss_function_ownership = ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
    options.cost_function_ownership = ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
    ::ceres::Problem problem(options);
    problem.AddParameterBlock(pose.parameters(), 7, &poseManifold);
    for (size_t camera = 0; camera < frame->numFrames(); ++camera) {
      auto extrinsic = std::make_shared<ceres::PoseParameterBlock>(
          *feedback_->cameras.T_SC(camera), camera + 1);
      problem.AddParameterBlock(extrinsic->parameters(), 7, &poseManifold);
      problem.SetParameterBlockConstant(extrinsic->parameters());
      extrinsics.push_back(std::move(extrinsic));
    }
    size_t addedResiduals = 0;
    for (size_t i = 0; i < observations.size(); ++i) {
      if (activeMask && !(*activeMask)[i]) continue;
      const auto& observation = observations[i];
      auto error = makeError(feedback_->cameras, observation);
      if (!error) return outcome;
      auto& landmark = landmarks[observation.point];
      if (!landmark) {
        landmark = std::make_shared<ceres::HomogeneousPointParameterBlock>(
            feedback_->points[observation.point].point,
            feedback_->points[observation.point].id.value());
        problem.AddParameterBlock(landmark->parameters(), 4);
        problem.SetParameterBlockConstant(landmark->parameters());
      }
      problem.AddResidualBlock(error.get(), &loss, pose.parameters(), landmark->parameters(),
                               extrinsics[observation.camera]->parameters());
      errors.push_back(std::move(error));
      ++addedResiduals;
    }
    if (addedResiduals < kMinimumInliers) return outcome;
    ::ceres::Solver::Options solverOptions;
    solverOptions.num_threads = 1;
    solverOptions.linear_solver_type = ::ceres::DENSE_QR;
    solverOptions.max_num_iterations = maxIterations;
    solverOptions.max_solver_time_in_seconds = maxSolverTimeSec;
    solverOptions.minimizer_progress_to_stdout = false;
    ::ceres::Solver::Summary summary;
    ::ceres::Solve(solverOptions, &problem, &summary);
    if (!summary.IsSolutionUsable() || !pose.estimate().T().allFinite()) return outcome;

    outcome.usable = true;
    outcome.pose = pose.estimate();
    outcome.inliers.assign(observations.size(), false);
    for (size_t i = 0; i < observations.size(); ++i) {
      const auto& observation = observations[i];
      Eigen::Vector2d pixel;
      if (!project(feedback_->cameras, outcome.pose, observation.camera,
                   feedback_->points[observation.point].point, &pixel)
          || (pixel - observation.pixel).squaredNorm() * observation.information > 9.0) continue;
      outcome.inliers[i] = true;
      ++outcome.inlierCount;
      const auto geometry = feedback_->cameras.cameraGeometry(observation.camera);
      const int x = std::min(3, int(4.0 * observation.pixel.x() / geometry->imageWidth()));
      const int y = std::min(3, int(4.0 * observation.pixel.y() / geometry->imageHeight()));
      outcome.occupiedCells.insert(std::make_pair(observation.camera, 4 * y + x));
    }
    return outcome;
  };

  const auto acceptedOutcome = [&](const SolveOutcome& outcome, bool usedRecovery) {
    if (!outcome.usable || outcome.inlierCount < kMinimumInliers
        || outcome.occupiedCells.size() < 3) return false;
    if (outcome.inlierCount * 2 >= observations.size()) return true;
    // Widened-window recovery admits more outlier proposals; allow recovery when
    // GP3P RANSAC + Ceres still achieves strong tight-inlier consensus.
    return usedRecovery && outcome.inlierCount >= 16
        && outcome.inlierCount * 3 >= observations.size();
  };

  const bool recoveryTriggered = !lastTrackValid_ || searchRadius > kSearchRadiusPixels
      || meanInitReprojError > kLargeReprojErrorPixels;
  bool usedRansacRecovery = false;
  SolveOutcome best;

  if (!recoveryTriggered) {
    auto stage = timings.measure("pose_refinement");
    best = solvePose(result.state.T_WS, nullptr, 4, 0.005);
  }
  if (recoveryTriggered || !acceptedOutcome(best, false)) {
    auto recoveryTiming = timings.measure("ransac_recovery");
    kinematics::Transformation ransacPose;
    std::vector<bool> ransacInliers;
    const bool recoveredPose = ransacPoseRecovery(*frame, *feedback_, observations, &ransacPose,
                                                 &ransacInliers);
    recoveryTiming.stop();
    if (recoveredPose) {
      auto stage = timings.measure("recovery_pose_refinement");
      SolveOutcome recovered = solvePose(ransacPose, &ransacInliers, 6, 0.008);
      if (recovered.usable && recovered.inlierCount > best.inlierCount) {
        best = std::move(recovered);
        usedRansacRecovery = true;
      }
    } else if (recoveryTriggered) {
      auto stage = timings.measure("fallback_pose_refinement");
      best = solvePose(result.state.T_WS, nullptr, 6, 0.006);
    }
  }

  result.inliers = best.inlierCount;
  if (!acceptedOutcome(best, usedRansacRecovery)) {
    lastTrackValid_ = false;
    return result;
  }

  const auto& inliers = best.inliers;
  const auto& occupiedCells = best.occupiedCells;
  auto resultTiming = timings.measure("update_inliers_and_keyframe_decision");

  // Velocity and biases remain the IMU-propagated feedback values. This solve
  // contains no historical poses, inertial factors or mutable map variables.
  result.state.T_WS = best.pose;
  result.valid = true;
  lastTrackValid_ = true;
  const auto imageCoverage = measureImageCoverage(*frame, feedback_->cameras, observations, inliers);
  result.keyframeOverlap = imageCoverage.overlap;
  const double coverage = imageCoverage.activeCameras
      ? double(occupiedCells.size()) / (16.0 * imageCoverage.activeCameras) : 0.0;
  result.tracking.trackingQuality = result.inliers >= 20 && coverage >= 0.3
      ? TrackingQuality::Good : TrackingQuality::Marginal;
  result.requestKeyframe = wantsKeyframe(result.state, result.keyframeOverlap);
  // Erase outlier bindings first, then restore any track that had an inlier in another camera
  // (e.g. shared cam0/cam1 track IDs under VINS-style stereo tracking).
  for (size_t i = 0; i < observations.size(); ++i) {
    if (inliers[i]) continue;
    const auto& observation = observations[i];
    const auto track = frame->featureTrack(observation.camera, observation.keypoint);
    if (track.id) trackLandmarks_.erase(track.id);
  }
  for (size_t i = 0; i < observations.size(); ++i) {
    if (!inliers[i]) continue;
    const auto& observation = observations[i];
    const auto track = frame->featureTrack(observation.camera, observation.keypoint);
    const auto& point = feedback_->points[observation.point];
    frame->setLandmarkId(observation.camera, observation.keypoint, point.id.value(), observation.association);
    frame->setLandmark(observation.camera, observation.keypoint, point.point, true);
    if (track.id) trackLandmarks_[track.id] = point.id;
  }
  return result;
}

}  // namespace okvis
