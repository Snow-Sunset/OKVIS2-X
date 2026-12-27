/**
 * OKVIS2-X - Open Keyframe-based Visual-Inertial SLAM Configurable with Dense 
 * Depth or LiDAR, and GNSS
 *
 * Copyright (c) 2015, Autonomous Systems Lab / ETH Zurich
 * Copyright (c) 2020, Smart Robotics Lab / Imperial College London
 * Copyright (c) 2025, Mobile Robotics Lab / Technical University of Munich 
 * and ETH Zurich
 *
 * SPDX-License-Identifier: BSD-3-Clause, see LICENESE file for details
 */

/**
 * @file Frontend.cpp
 * @brief Source file for the Frontend class.
 * @author Andreas Forster
 * @author Stefan Leutenegger
 */

#include "okvis/assert_macros.hpp"
#include "PlaceRecognitionDb.hpp"
#include "MonocularTriangulation.hpp"
#include "MonocularDepth.hpp"
#include <opencv2/imgcodecs.hpp>
#include <array>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <thread>
#include <unordered_map>
#include <utility>

#include <brisk/brisk.h>

#include <opencv2/imgproc/imgproc.hpp>

#include <glog/logging.h>

// DBoW2
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#include <DBoW2/DBoW2.h>
#pragma GCC diagnostic pop
#include <DBoW2/FBrisk.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <ceres/cost_function.h>
#include <ceres/crs_matrix.h>
#include <ceres/evaluation_callback.h>
#include <ceres/iteration_callback.h>
#include <ceres/loss_function.h>
#include <ceres/manifold.h>
#include <ceres/ordered_groups.h>
#include <ceres/problem.h>
#include <ceres/product_manifold.h>
#include <ceres/sized_cost_function.h>
#include <ceres/solver.h>
#include <ceres/types.h>
#include <ceres/version.h>
#pragma GCC diagnostic pop

#include <okvis/Frontend.hpp>
#include <okvis/timing/FrameTimings.hpp>

#include <unordered_map>

// okvis ceres
#include <okvis/ceres/PoseParameterBlock.hpp>
#include <okvis/ceres/HomogeneousPointParameterBlock.hpp>
#include <okvis/ceres/ReprojectionError.hpp>
#include <okvis/ceres/PoseLocalParameterization.hpp>
#include <okvis/ceres/HomogeneousPointLocalParameterization.hpp>
#include <okvis/ceres/ImuError.hpp>

// cameras and distortions
#include <okvis/cameras/EquidistantDistortion.hpp>
#include <okvis/cameras/PinholeCamera.hpp>
#include <okvis/cameras/RadialTangentialDistortion.hpp>
#include <okvis/cameras/RadialTangentialDistortion8.hpp>
#include <okvis/triangulation/stereo_triangulation.hpp>
#include <okvis/cameras/EucmCamera.hpp>

// Kneip RANSAC
#include <opengv/sac/Ransac.hpp>
#include <opengv/sac_problems/absolute_pose/FrameAbsolutePoseSacProblem.hpp>
#include <opengv/sac_problems/relative_pose/FrameRelativePoseSacProblem.hpp>
#include <opengv/sac_problems/relative_pose/FrameRotationOnlySacProblem.hpp>

#include <okvis/internal/Network.hpp>
#include <okvis/DescriptorMatching.hpp>
#include <okvis/TemporalMatching.hpp>
#ifdef OKVIS_USE_HFNET
#include "VioCuda.hpp"
#include <type_traits>
#endif

/// \brief okvis Main namespace of this package.
namespace okvis {

static const double kptrad = 0.09;
//cv::Ptr<cv::CLAHE> mClahe;

// Constructor.
Frontend::Frontend(size_t numCameras, std::string dBowVocDir)
    : isInitialized_(false),
      numCameras_(numCameras),
      briskDetectionOctaves_(0),
      briskDetectionThreshold_(40.0),
      briskDetectionAbsoluteThreshold_(200.0),
      briskDetectionMaximumKeypoints_(450),
      briskDescriptionRotationInvariance_(true),
      briskDescriptionScaleInvariance_(false),
      briskMatchingThreshold_(60.0),
      keyframeInsertionOverlapThreshold_(0.55f),
      dBow_(new DBoW(dBowVocDir))
{
  // create mutexes for feature detectors and descriptor extractors
  for (size_t i = 0; i < numCameras_; ++i) {
    featureDetectorMutexes_.push_back(std::unique_ptr<std::mutex>(new std::mutex()));
  }
  trackingLost_ = false;
  initialiseBriskFeatureDetectors();
  configureTemporalTracking(temporalParameters_);

#ifdef OKVIS_USE_NN
  // Deserialize the ScriptModule from a file using torch::jit::load().
  networks_.resize(numCameras);
  for (size_t i = 0; i < numCameras_; ++i) {
#ifdef OKVIS_USE_GPU
#ifdef OKVIS_USE_MPS
    networks_[i].reset(new Network(torch::jit::load(dBowVocDir+"/fast-scnn.pt", torch::kCPU)));
    networks_[i]->to(torch::kMPS);
#else
    networks_[i].reset(new Network(torch::jit::load(dBowVocDir+"/fast-scnn.pt", torch::kCUDA)));
    networks_[i]->to(torch::kCUDA);
#endif
#else
    networks_[i].reset(new Network(torch::jit::load(dBowVocDir+"/fast-scnn.pt", torch::kCPU)));
    networks_[i]->to(torch::kCPU);
#endif
  }

#endif
}

Frontend::~Frontend() {
  stopPlaceRecognition(false);
  endCnnThreads();
}

void Frontend::configureTemporalTracking(const FrontendParameters& parameters,
                                         std::optional<bool> enableCuda) {
  OKVIS_ASSERT_TRUE(Exception, parameters.track_min_length >= 2
      && std::isfinite(parameters.track_min_distance) && parameters.track_min_distance > 0
      && std::isfinite(parameters.track_max_fb_error) && parameters.track_max_fb_error > 0
      && std::isfinite(parameters.track_max_gap) && parameters.track_max_gap > 0,
      "Invalid temporal tracking parameters")
  temporalParameters_ = parameters;
  monocularDepth_.reset();
  if (!parameters.moge_model.empty()) monocularDepth_ = std::make_unique<MonocularDepth>(parameters);
  frameTimingsEnabled_ = enableCuda.value_or(timing::FrameTimings::loggingEnabled());
  pendingTrackPointFeedback_.assign(numCameras_, nullptr);
  pendingDepthHints_.reset();
  temporalTrackers_.clear();
  for (size_t i = 0; i < numCameras_; ++i)
    temporalTrackers_.emplace_back(new TemporalFeatureTracker(parameters, i));

  if (parameters.useDeepFeatures()) {
    HfNetConfig cfg;
    cfg.superPoint = parameters.useSuperPoint();
    cfg.localEnginePath = cfg.superPoint ? parameters.superpoint_engine : parameters.hfnet_local_engine;
    if (!cfg.superPoint) cfg.globalEnginePath = parameters.hfnet_global_engine;
    cfg.inputWidth = parameters.hfnet_input_width;
    cfg.inputHeight = parameters.hfnet_input_height;
    cfg.keypointThreshold = float(parameters.hfnet_keypoint_threshold);
    cfg.nmsRadius = parameters.hfnet_nms_radius;
    cfg.cudaPostprocessing = enableCuda;
    hfNetExtractor_ = std::make_shared<HfNetExtractor>(cfg);
    if (cfg.superPoint) {
      if (!hfNetExtractor_->hasLocalEngine()) throw Exception("Failed to load SuperPoint TensorRT engine");
      LOG(INFO) << "SuperPoint + LightGlue temporal tracking enabled";
    } else if (!HfNetExtractor::isCompiledWithTensorRT()) {
      LOG(ERROR) << "use_hfnet=true requested, but OKVIS2-X was built without -DUSE_HFNET=ON (TensorRT).";
    } else {
      LOG(INFO) << "HFNet configured: localEngine=" << (hfNetExtractor_->hasLocalEngine() ? "ready" : "missing")
                << ", globalEngine=" << (hfNetExtractor_->hasGlobalEngine() ? "ready" : "missing");
    }
  } else {
    hfNetExtractor_.reset();
  }
}

bool Frontend::loadComponent(std::string filename,
                             const ImuParameters &imuParameters,
                             const cameras::NCameraSystem &nCameraSystem,
                             bool componentFixed)
{
  if (placeRecognition_) throw Exception("Load components before starting place recognition");
  // create component
  components_.emplace_back(Component(imuParameters, nCameraSystem));
  componentsFixed_.push_back(componentFixed);

  // load it
  if (!components_.back().load(filename)) {
    return false;
  }

  // create component DBoW
  componentDBows_.emplace_back(std::unique_ptr<DBoW>(new DBoW(dBow_->vocabulary)));

  // fill component DBoW
  for (const auto &multiFrame : components_.back().multiFrames_) {
    // first get features
    std::vector<std::vector<uchar>> features(multiFrame.second->numKeypoints());
    int offset = 0;
    for (size_t im = 0; im < numCameras_; ++im) {
      for (size_t k = 0; k < multiFrame.second->numKeypoints(im); ++k) {
        features.at(k + offset).resize(48); // TODO: get 48 from feature
        memcpy(features.at(k + offset).data(),
               multiFrame.second->keypointDescriptor(im, k),
               48 * sizeof(uchar));

      }
      offset += multiFrame.second->numKeypoints(im);
    }
    // ... and add:
    componentDBows_.back()->database.add(features);
    componentDBows_.back()->poseIds.push_back(multiFrame.second->id());
  }

  return true;
}

namespace {
// Lightweight persistent worker pool eliminating per-frame std::thread creation/destruction.
// Callers execute task 0 inline while workers execute tasks 1..N-1; concurrent callers wait
// only on their own stack-local completion counter so frontend and backend never deadlock.
class FrontendWorkerPool {
 public:
  explicit FrontendWorkerPool(size_t workerCount) {
    workers_.reserve(workerCount);
    for (size_t i = 0; i < workerCount; ++i) {
      workers_.emplace_back([this]() { workerLoop(); });
    }
  }

  ~FrontendWorkerPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& worker : workers_) {
      if (worker.joinable()) worker.join();
    }
  }

  template <typename Fn>
  void runParallel(size_t numTasks, const Fn& fn) {
    if (numTasks == 0) return;
    if (numTasks == 1 || workers_.empty()) {
      for (size_t i = 0; i < numTasks; ++i) fn(i);
      return;
    }
    std::mutex doneMutex;
    std::condition_variable doneCv;
    size_t remaining = numTasks - 1;
    std::exception_ptr firstException;
    std::mutex excMutex;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (size_t i = 1; i < numTasks; ++i) {
        tasks_.emplace_back([&, i]() {
          try {
            fn(i);
          } catch (...) {
            std::lock_guard<std::mutex> elock(excMutex);
            if (!firstException) firstException = std::current_exception();
          }
          {
            std::lock_guard<std::mutex> dlock(doneMutex);
            --remaining;
            doneCv.notify_one();
          }
        });
      }
    }
    cv_.notify_all();
    try {
      fn(0);
    } catch (...) {
      std::lock_guard<std::mutex> elock(excMutex);
      if (!firstException) firstException = std::current_exception();
    }
    {
      std::unique_lock<std::mutex> dlock(doneMutex);
      doneCv.wait(dlock, [&]() { return remaining == 0; });
    }
    if (firstException) std::rethrow_exception(firstException);
  }

 private:
  void workerLoop() {
    while (true) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&]() { return stop_ || !tasks_.empty(); });
        if (stop_ && tasks_.empty()) return;
        task = std::move(tasks_.front());
        tasks_.pop_front();
      }
      task();
    }
  }

  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> tasks_;
  bool stop_ = false;
  std::vector<std::thread> workers_;
};

// Dedicated 1-worker pool for cam0->cam1 stereo extraction so frontend never contends with backend.
FrontendWorkerPool& stereoWorkerPool() {
  static FrontendWorkerPool pool(1);
  return pool;
}

// Reusable worker pool for backend multi-threaded descriptor matching.
FrontendWorkerPool& matchingWorkerPool() {
  static const size_t hw = std::thread::hardware_concurrency();
  static FrontendWorkerPool pool(std::max<size_t>(3, std::min<size_t>(7, hw > 1 ? hw - 1 : 3)));
  return pool;
}

// VINS-Fusion stereo tracking: cam1 points are LK-tracked from cam0 and share its IDs.
bool stereoTrackingPair(const FrontendParameters& parameters, const MultiFrame& frame) {
  if (!parameters.use_temporal_tracking || !parameters.use_stereo_tracking
      || frame.numFrames() < 2) return false;
  const auto& cameras = frame.cameraSystem();
  return cameras.cameraType(0).isUsed && cameras.cameraType(1).isUsed && frame.hasOverlap(0, 1);
}
bool stereoTrackingEnabled(const FrontendParameters& parameters, const MultiFrame& frame) {
  return stereoTrackingPair(parameters, frame) && !frame.image(0).empty() && !frame.image(1).empty();
}
}  // namespace

bool Frontend::stereoTracking(const MultiFrame& frame) const {
  return !temporalTrackers_.empty() && stereoTrackingEnabled(temporalParameters_, frame);
}

void Frontend::applyTrackPointFeedback(size_t cameraIndex) {
  std::shared_ptr<const TrackPoints> points;
  {
    std::lock_guard<std::mutex> lock(trackPointFeedbackMutex_);
    points.swap(pendingTrackPointFeedback_[cameraIndex]);
  }
  if (points) temporalTrackers_[cameraIndex]->setTrackPoints(*points);
}

void Frontend::updateTrackPoints(const MultiFrame& frame) {
  if (!temporalParameters_.use_temporal_tracking) return;
  TrackPoints points;
  for (size_t im = 0; im < frame.numFrames(); ++im)
    for (size_t k = 0; k < frame.numKeypoints(im); ++k) {
      const auto track = frame.featureTrack(im, k);
      Eigen::Vector4d hp_W;
      bool initialised = false;
      if (!track.id || !frame.landmarkId(im, k)
          || !frame.getLandmark(im, k, hp_W, initialised) || !initialised
          || !hp_W.allFinite() || std::abs(hp_W[3]) < 1.e-12) continue;
      points[track.id] = hp_W.head<3>() / hp_W[3];
    }
  if (points.empty()) return;
  for (size_t im = 0; im < temporalTrackers_.size(); ++im) {
    std::lock_guard<std::mutex> lock(*featureDetectorMutexes_[im]);
    applyTrackPointFeedback(im);
    temporalTrackers_[im]->setTrackPoints(points);
  }
}

void Frontend::prepareExtractor(size_t i, const std::shared_ptr<okvis::MultiFrame>& frameOut,
                                const okvis::kinematics::Transformation& T_WC) {
  // Each extractor belongs to its camera mutex. Initialising other cameras here
  // would race their first parallel extraction (including when camera zero is absent).
  if(!std::static_pointer_cast<cv::BriskDescriptorExtractor>(
       descriptorExtractors_.at(i))->isCameraAware()) {
    cv::Mat rays;
    cv::Mat imageJacobians;
    bool success = frameOut->geometry(i)->getCameraAwarenessMaps(rays, imageJacobians);
    OKVIS_ASSERT_TRUE(Exception, success, "camera awareness maps not initialised");
    if (std::strcmp(frameOut->geometry(i)->type().c_str(), "EUCMCamera") == 0){
      std::static_pointer_cast<cv::BriskDescriptorExtractor>(descriptorExtractors_.at(i))->setCameraProperties(
              rays, imageJacobians, float(std::static_pointer_cast<const cameras::EucmCamera>(frameOut->geometry(i))->focalLengthU()));
    }
    else{
      std::static_pointer_cast<cv::BriskDescriptorExtractor>(descriptorExtractors_.at(i))->setCameraProperties(
              rays, imageJacobians, float(std::static_pointer_cast<const cameras::PinholeCameraBase>(frameOut->geometry(i))->focalLengthU()));
    }
  }

  // ExtractionDirection == gravity direction in camera frame
  Eigen::Vector3d g_in_W(0, 0, -1);
  Eigen::Vector3d extractionDir = T_WC.inverse().C() * g_in_W;
  std::static_pointer_cast<cv::BriskDescriptorExtractor>(descriptorExtractors_[i])
      ->setExtractionDirection(
        cv::Vec3f(float(extractionDir[0]),float(extractionDir[1]),float(extractionDir[2])));

  frameOut->setDetector(i, featureDetectors_[i]);
  frameOut->setExtractor(i, descriptorExtractors_[i]);
#ifdef OKVIS_USE_NN
  frameOut->setNetwork(i, networks_[i]);
#endif
}

// Detection and descriptor extraction on a per image basis.
bool Frontend::detectAndDescribe(size_t cameraIndex, std::shared_ptr<okvis::MultiFrame> frameOut,
                                 const okvis::kinematics::Transformation& T_WC,
                                 const std::vector<cv::KeyPoint>* keypoints) {
  OKVIS_ASSERT_TRUE(Exception, keypoints == nullptr, "external keypoints currently not supported")
  return detectAndDescribeImpl(cameraIndex, frameOut, T_WC, nullptr);
}

Frontend::HfNetImageFeatures Frontend::extractHfNetImage(const cv::Mat& image) const {
  OKVIS_ASSERT_TRUE(Exception, hfNetExtractor_ && hfNetExtractor_->hasLocalEngine(),
                    "use_hfnet=true but HFNet local TensorRT engine is not loaded. "
                    "Build with -DUSE_HFNET=ON and set frontend_parameters.hfnet_local_engine.")
  HfNetImageFeatures features;
  if (!hfNetExtractor_->extractLocal(image, int(briskDetectionMaximumKeypoints_),
      float(temporalParameters_.track_min_distance), features.keypoints, features.descriptors)) {
    throw Exception("TensorRT keypoint and local descriptor extraction failed");
  }
  return features;
}

std::vector<Frontend::HfNetImageFeatures> Frontend::extractHfNetFeatures(
    const MultiFrame& frame) const {
  std::vector<HfNetImageFeatures> features(frame.numFrames());
  for (size_t im = 0; im < features.size(); ++im) {
    if (!frame.image(im).empty()) features[im] = extractHfNetImage(frame.image(im));
  }
  return features;
}

bool Frontend::associateHfNetFeatures(size_t cameraIndex, const MultiFramePtr& frame,
                                     const kinematics::Transformation& T_WC,
                                     const std::vector<HfNetImageFeatures>& features) {
  OKVIS_ASSERT_TRUE_DBG(Exception, features.size() == frame->numFrames(),
                        "Missing precomputed HFNet camera features")
  return detectAndDescribeImpl(cameraIndex, frame, T_WC, &features);
}

bool Frontend::detectAndDescribeImpl(size_t cameraIndex, const MultiFramePtr& frameOut,
                                     const kinematics::Transformation& T_WC,
                                     const std::vector<HfNetImageFeatures>* features) {
  OKVIS_ASSERT_TRUE_DBG(Exception, cameraIndex < numCameras_,
                        "Camera index exceeds number of cameras.")

  // VINS stereo: cam1 has no own detection/temporal tracks; cam0's call fills it.
  const bool stereo = stereoTracking(*frameOut);
  if (stereo && cameraIndex == 1) return true;

  timing::FrameTimings featureTimings(frameTimingsEnabled_);
  const auto startedAt = featureTimings.now();
  auto detectorLockTiming = featureTimings.measure("wait_detector_lock");
  std::lock_guard<std::mutex> lock(*featureDetectorMutexes_[cameraIndex]);
  detectorLockTiming.stop();
  {
    auto stage = featureTimings.measure("apply_map_track_points");
    applyTrackPointFeedback(cameraIndex);
  }

  if (temporalParameters_.useDeepFeatures()) {
    const auto tStart = std::chrono::steady_clock::now();
    const bool useTemporal = temporalParameters_.use_temporal_tracking && !temporalTrackers_.empty();
    const bool runStereoWithCam0 = useTemporal && stereo && cameraIndex == 0;
    const auto& image = frameOut->image(cameraIndex);

    HfNetImageFeatures extracted0;
    const auto& [keys0, descs0] = features ? (*features)[cameraIndex]
                                         : (extracted0 = extractHfNetImage(image));
    const auto tExtract0 = std::chrono::steady_clock::now();
    std::vector<cv::KeyPoint> refined;
    const bool refine = useTemporal && temporalParameters_.lightglue_lk_refinement;

    std::vector<FeatureTrack> cam0Tracks;
    size_t tracked0Count = 0;
    if (useTemporal) {
      const auto geometry = frameOut->geometry(cameraIndex);
      const kinematics::Transformation T_CW = T_WC.inverse();
      TemporalFeatureTracker::Predictor predictor;
      if (temporalParameters_.track_use_prediction) {
        predictor = [&](const Eigen::Vector3d& p_W, cv::Point2f* pixel) {
          Eigen::Vector4d hp_W;
          hp_W << p_W, 1.0;
          const Eigen::Vector4d hp_C = T_CW * hp_W;
          if (hp_C[2] <= 0.0) return false;
          Eigen::Vector2d projection;
          if (geometry->projectHomogeneous(hp_C, &projection) != cameras::ProjectionStatus::Successful
              || !projection.allFinite()) return false;
          *pixel = cv::Point2f(float(projection.x()), float(projection.y()));
          return true;
        };
      }
      cam0Tracks = temporalTrackers_[cameraIndex]->trackByDescriptors(
          image, frameOut->timestamp(), keys0, descs0,
          temporalParameters_.hfnet_matching_threshold, predictor, refine ? &refined : nullptr);
    }
    // resetKeypoints clears track metadata. Install the final measurement before
    // computing rays or assigning track identities, including for pre-extracted frames.
    frameOut->resetKeypoints(cameraIndex, refine ? refined : keys0);
    frameOut->resetDescriptors(cameraIndex, descs0);
    frameOut->computeBackProjections(cameraIndex);
    if (useTemporal) {
      for (size_t k = 0; k < cam0Tracks.size(); ++k) {
        frameOut->setFeatureTrack(cameraIndex, k, cam0Tracks[k]);
        if (cam0Tracks[k].length > 1) ++tracked0Count;
      }
    }
    const auto tTrack0 = std::chrono::steady_clock::now();

    size_t keys1Count = 0;
    size_t stereoMatchedCount = 0;
    auto tExtract1 = tTrack0;
    auto tStereoMatch = tTrack0;
    auto tFinishStereo = tTrack0;
    if (runStereoWithCam0) {
      std::lock_guard<std::mutex> rightLock(*featureDetectorMutexes_[1]);
      temporalTrackers_[1]->reset();
      HfNetImageFeatures extracted1;
      const auto& [keys1, descs1] = features ? (*features)[1]
                                           : (extracted1 = extractHfNetImage(frameOut->image(1)));
      tExtract1 = std::chrono::steady_clock::now();
      keys1Count = keys1.size();
      frameOut->resetKeypoints(1, keys1);
      frameOut->resetDescriptors(1, descs1);
      const std::vector<int> rightToLeft = TemporalFeatureTracker::matchStereoDescriptors(
          keys0, descs0, keys1, descs1, temporalParameters_.hfnet_matching_threshold);
      tStereoMatch = std::chrono::steady_clock::now();
      for (size_t k1 = 0; k1 < rightToLeft.size(); ++k1) {
        const int k0 = rightToLeft[k1];
        if (k0 >= 0 && size_t(k0) < cam0Tracks.size()) {
          FeatureTrack track = cam0Tracks[size_t(k0)];
          track.association = FeatureAssociation::None;
          frameOut->setFeatureTrack(1, k1, track);
          ++stereoMatchedCount;
        }
      }
      frameOut->computeBackProjections(1);
      tFinishStereo = featureTimings.now();
    }
    if (cameraIndex == 0) {
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      LOG_EVERY_N(INFO, 50) << (temporalParameters_.useSuperPoint() ? "SuperPoint+LightGlue" : "HFNet")
                            << " frontend: kpts0=" << keys0.size()
                            << " tracked0=" << tracked0Count
                            << " kpts1=" << keys1Count
                            << " stereo_matched=" << stereoMatchedCount
                            << " | extract0=" << ms(tStart, tExtract0) << "ms"
                            << " track0=" << ms(tExtract0, tTrack0) << "ms"
                            << " extract1=" << ms(tTrack0, tExtract1) << "ms"
                            << " stereo_match=" << ms(tExtract1, tStereoMatch) << "ms"
                            << " total=" << ms(tStart, std::chrono::steady_clock::now()) << "ms";
    }
#ifdef OKVIS_USE_NN
    frameOut->setNetwork(cameraIndex, networks_[cameraIndex]);
    if (runStereoWithCam0) frameOut->setNetwork(1, networks_[1]);
#endif
    if (featureTimings.enabled()) {
      using Timings = timing::FrameTimings;
      featureTimings.record("extract_primary", Timings::milliseconds(tExtract0 - tStart));
      featureTimings.record("primary_backproject_and_track", Timings::milliseconds(tTrack0 - tExtract0));
      if (runStereoWithCam0) {
        featureTimings.record("extract_stereo", Timings::milliseconds(tExtract1 - tTrack0));
        featureTimings.record("match_stereo", Timings::milliseconds(tStereoMatch - tExtract1));
        featureTimings.record("finish_stereo", Timings::milliseconds(tFinishStereo - tStereoMatch));
      }
      featureTimings.logHfNetFeatures(frameOut->timestamp().toNSec(), cameraIndex,
                                      bool(features), startedAt, temporalParameters_.useSuperPoint());
    }
    return true;
  }

  auto setupTiming = featureTimings.measure("prepare_extractor");
  prepareExtractor(cameraIndex, frameOut, T_WC);
  setupTiming.stop();

  // Preserve long image tracks first, then replenish outside their circular masks.
  const bool useTemporal = temporalParameters_.use_temporal_tracking && !temporalTrackers_.empty();
  const bool runStereoWithCam0 = useTemporal && stereo && cameraIndex == 0;
  std::vector<int> candidateOldClassIds;
  std::vector<cv::KeyPoint> candidateKeys;
  std::vector<cv::Mat> leftPyramid;
  if (useTemporal) {
    auto trackTiming = featureTimings.measure("temporal_optical_flow");
    const auto& image = frameOut->image(cameraIndex);
    // VINS predictPtsInNextFrame(): project the latest 3D estimate of each live track
    // with the predicted (IMU-propagated) camera pose as the LK initial flow.
    const auto geometry = frameOut->geometry(cameraIndex);
    const kinematics::Transformation T_CW = T_WC.inverse();
    TemporalFeatureTracker::Predictor predictor;
    if (temporalParameters_.track_use_prediction) {
      predictor = [&](const Eigen::Vector3d& p_W, cv::Point2f* pixel) {
        Eigen::Vector4d hp_W;
        hp_W << p_W, 1.0;
        const Eigen::Vector4d hp_C = T_CW * hp_W;
        if (hp_C[2] <= 0.0) return false;
        Eigen::Vector2d projection;
        if (geometry->projectHomogeneous(hp_C, &projection) != cameras::ProjectionStatus::Successful
            || !projection.allFinite()) return false;
        *pixel = cv::Point2f(float(projection.x()), float(projection.y()));
        return true;
      };
    }
    std::optional<TemporalFeatureTracker::PredictionHints> hints;
    if (monocularDepth_ && frameOut->cameraSystem().cameraType(cameraIndex).isUsed) {
      std::lock_guard<std::mutex> lock(trackPointFeedbackMutex_);
      hints.swap(pendingDepthHints_);
    }
    auto tracked = temporalTrackers_[cameraIndex]->propose(
        image, frameOut->timestamp(), predictor, hints ? &*hints : nullptr);
    trackTiming.stop();
    auto detectTiming = featureTimings.measure("replenish_keypoints");
    cv::Mat mask(image.size(), CV_8UC1, cv::Scalar(255));
    std::vector<cv::KeyPoint> keys;
    const int radius = int(std::ceil(temporalParameters_.track_min_distance));
    const auto append = [&](const cv::KeyPoint& key) {
      const int x = cvRound(key.pt.x), y = cvRound(key.pt.y);
      if (x < 0 || y < 0 || x >= mask.cols || y >= mask.rows || !mask.at<uchar>(y, x)
          || keys.size() >= briskDetectionMaximumKeypoints_) return;
      keys.push_back(key);
      cv::circle(mask, key.pt, radius, cv::Scalar(0), cv::FILLED);
    };
    for (const auto& key : tracked) append(key);
    if (keys.size() < briskDetectionMaximumKeypoints_) {
      std::vector<cv::KeyPoint> detected;
      featureDetectors_[cameraIndex]->detect(image, detected);
      for (auto key : detected) {
        key.class_id = -1;
        append(key);
      }
    }
    if (runStereoWithCam0) {
      // Tag each candidate with its index so cam0 descriptor extraction and cam0->cam1
      // stereo LK + cam1 descriptor extraction can run in parallel and reconcile surviving IDs.
      candidateOldClassIds.resize(keys.size());
      for (size_t i = 0; i < keys.size(); ++i) {
        candidateOldClassIds[i] = keys[i].class_id;
        keys[i].class_id = int(i);
      }
      candidateKeys = keys;
      leftPyramid = temporalTrackers_[0]->pendingPyramid();
    }
    frameOut->resetKeypoints(cameraIndex, keys);
  } else {
    auto detectTiming = featureTimings.measure("detect_keypoints");
    frameOut->detect(cameraIndex);
  }

  timing::FrameTimings stereoTimings(featureTimings.enabled());
  auto processRightCamera = [&]() {
    // Left-to-right LK; right features inherit the left track identity (VINS ids_right = ids).
    std::lock_guard<std::mutex> rightLock(*featureDetectorMutexes_[1]);
    temporalTrackers_[1]->reset();
    const kinematics::Transformation T_WC1 =
        T_WC * frameOut->T_SC(0)->inverse() * (*frameOut->T_SC(1));
    prepareExtractor(1, frameOut, T_WC1);
    auto stereoTiming = stereoTimings.measure("stereo_optical_flow");
    const auto rightKeys = TemporalFeatureTracker::trackStereo(
        leftPyramid, frameOut->image(0).size(), frameOut->image(1),
        candidateKeys, temporalParameters_.track_max_fb_error);
    frameOut->resetKeypoints(1, rightKeys);
    stereoTiming.stop();
    auto descriptorTiming = stereoTimings.measure("describe_stereo");
    frameOut->describe(1);
    frameOut->computeBackProjections(1);
  };

  std::vector<FeatureTrack> cam0Tracks;
  std::vector<int> candidateToCam0;
  auto processPrimaryCamera = [&]() {
    auto descriptorTiming = featureTimings.measure("describe_primary");
    frameOut->describe(cameraIndex);
    descriptorTiming.stop();
    if (useTemporal) {
      auto stage = featureTimings.measure("commit_tracks");
      std::vector<cv::KeyPoint> keys;
      keys.reserve(frameOut->numKeypoints(cameraIndex));
      if (runStereoWithCam0) candidateToCam0.assign(candidateKeys.size(), -1);
      for (size_t k = 0; k < frameOut->numKeypoints(cameraIndex); ++k) {
        cv::KeyPoint key;
        frameOut->getCvKeypoint(cameraIndex, k, key);
        if (runStereoWithCam0) {
          const int origIdx = key.class_id;
          if (origIdx >= 0 && size_t(origIdx) < candidateOldClassIds.size()) {
            candidateToCam0[size_t(origIdx)] = int(k);
            key.class_id = candidateOldClassIds[size_t(origIdx)];
          } else {
            key.class_id = -1;
          }
        }
        keys.push_back(key);
      }
      cam0Tracks = temporalTrackers_[cameraIndex]->commit(
          frameOut->image(cameraIndex), frameOut->timestamp(), keys);
      for (size_t k = 0; k < cam0Tracks.size(); ++k)
        frameOut->setFeatureTrack(cameraIndex, k, cam0Tracks[k]);
    }
    auto backProjectTiming = featureTimings.measure("backproject_primary");
    frameOut->computeBackProjections(cameraIndex);
  };

  if (runStereoWithCam0 && temporalParameters_.parallelise_detection) {
    stereoWorkerPool().runParallel(2, [&](size_t taskIdx) {
      if (taskIdx == 0) processPrimaryCamera();
      else processRightCamera();
    });
  } else {
    processPrimaryCamera();
    if (runStereoWithCam0) processRightCamera();
  }

  if (runStereoWithCam0) {
    auto stage = featureTimings.measure("reconcile_stereo_tracks");
    const size_t rightCount = frameOut->numKeypoints(1);
    std::vector<size_t> keptRight;
    keptRight.reserve(rightCount);
    std::vector<FeatureTrack> rightTracks;
    rightTracks.reserve(rightCount);
    for (size_t k1 = 0; k1 < rightCount; ++k1) {
      cv::KeyPoint key;
      frameOut->getCvKeypoint(1, k1, key);
      const int origIdx = key.class_id;
      const int k0 = (origIdx >= 0 && size_t(origIdx) < candidateToCam0.size())
          ? candidateToCam0[size_t(origIdx)] : -1;
      if (k0 < 0) continue;
      FeatureTrack track = cam0Tracks[size_t(k0)];
      track.association = FeatureAssociation::None;
      keptRight.push_back(k1);
      rightTracks.push_back(track);
    }
    if (keptRight.size() == rightCount) {
      for (size_t k1 = 0; k1 < rightTracks.size(); ++k1)
        frameOut->setFeatureTrack(1, k1, rightTracks[k1]);
    } else {
      std::vector<cv::KeyPoint> filteredKeys;
      filteredKeys.reserve(keptRight.size());
      cv::Mat filteredDescriptors(int(keptRight.size()), 48, CV_8UC1);
      for (size_t idx = 0; idx < keptRight.size(); ++idx) {
        const size_t src = keptRight[idx];
        cv::KeyPoint key;
        frameOut->getCvKeypoint(1, src, key);
        filteredKeys.push_back(key);
        if (const unsigned char* desc = frameOut->keypointDescriptor(1, src))
          std::memcpy(filteredDescriptors.ptr(int(idx)), desc, 48);
      }
      frameOut->resetKeypoints(1, filteredKeys);
      frameOut->resetDescriptors(1, filteredDescriptors);
      for (size_t idx = 0; idx < rightTracks.size(); ++idx)
        frameOut->setFeatureTrack(1, idx, rightTracks[idx]);
      frameOut->computeBackProjections(1);
    }
  }

  featureTimings.logBriskFeatures(frameOut->timestamp().toNSec(), cameraIndex,
                                  startedAt, stereoTimings);
  return true;
}

void Frontend::prepareFrameForBackend(const std::shared_ptr<MultiFrame>& frame) const {
#ifdef OKVIS_USE_NN
  for (size_t im = 0; im < numCameras_; ++im) frame->setNetwork(im, networks_.at(im));
#else
  (void)frame;
#endif
}

bool Frontend::verifyRecognisedPlace(const Estimator &estimator,
                                     const okvis::ViParameters &params,
                                     const std::shared_ptr<const MultiFrame>framesInOut,
                                     const std::shared_ptr<const MultiFrame> oldFrame,
                                     kinematics::Transformation &T_Sold_Snew,
                                     Eigen::Matrix<double, 6, 6>& H,
                                     int minInliers)
{
  AlignedVector<kinematics::Transformation> extrinsics;
  for (size_t im = 0; im < framesInOut->numFrames(); ++im)
    extrinsics.push_back(estimator.extrinsics(StateId(framesInOut->id()), uchar(im)));
  return verifyPlaceRecognitionSnapshot(params, framesInOut, oldFrame, extrinsics,
      briskMatchingThreshold_, T_Sold_Snew, H, minInliers);
}

bool Frontend::verifyPlaceRecognitionSnapshot(const ViParameters& params,
    const std::shared_ptr<const MultiFrame>& framesInOut,
    const std::shared_ptr<const MultiFrame>& oldFrame,
    const AlignedVector<kinematics::Transformation>& cameraExtrinsics, double matchingThreshold,
    kinematics::Transformation& T_Sold_Snew, Eigen::Matrix<double, 6, 6>& H, int minInliers, bool recordTiming) {
  // The legacy global timer accumulator is not safe for concurrent updates.
  // Background timings are recorded by the actor instead.
  const auto timer = [recordTiming](const char* tag) {
    return recordTiming ? std::make_unique<TimerSwitchable>(tag) : nullptr;
  };
  // geometric verification:
  cameras::NCameraSystem::DistortionType distortionType = params.nCameraSystem.distortionType(0);
  std::map<LandmarkId, std::vector<const uchar *>> descriptors;
  AlignedMap<LandmarkId, Eigen::Vector4d> landmarks;
  int ctr = 0;
  opengv::absolute_pose::LoopclosureNoncentralAbsoluteAdapter::Points points;
  std::map<KeypointIdentifier, uint64_t> matches;

  // find matchable points
  auto loopClosureDescriptorMatchingTimer = timer("2.04 loop closure descriptor matching");
  for (size_t im = 0; im < params.nCameraSystem.numCameras(); ++im) {
    for (size_t kOld = 0; kOld < oldFrame->numKeypoints(im); ++kOld) {
      uint64_t lmId = oldFrame->landmarkId(im, kOld);
      if (lmId == 0) {
        continue;
      }
      // get the 3D points / descriptors from old frame
      const uchar *oldDescripor = oldFrame->keypointDescriptor(im, kOld);
      Eigen::Vector4d landmark;
      bool isInitialised = false;
      oldFrame->getLandmark(im, kOld, landmark, isInitialised);
      if (!isInitialised)
        continue;
      if (landmark.norm() < 1.0e-12) {
        continue; // bit of a hack, signals there was no associated 3d point
      }
#ifdef OKVIS_USE_NN
      if (params.frontend.use_cnn && oldFrame->isClassified(im)) {
        // make sure not to use sky or person points here
        cv::Mat classification;
        oldFrame->getClassification(im, kOld, classification);
        if (classification.at<float>(10) > 3.5f) { // Sky
          continue;
        }
        if (classification.at<float>(11) > 53.5f) { // Person
          continue;
        }
      }
#endif
      auto iter = descriptors.find(LandmarkId(lmId));
      if (iter != descriptors.end()) {
        // just add descriptor
        iter->second.push_back(oldDescripor);
      } else {
        descriptors[LandmarkId(lmId)].push_back(oldDescripor);
        landmarks[LandmarkId(lmId)] = landmark;
      }
    }
  }

  // match
  const bool useFloatDesc = framesInOut->numFrames() > 0 && oldFrame->numFrames() > 0 &&
                            framesInOut->hasFloatDescriptors(0) && oldFrame->hasFloatDescriptors(0);
  const double effThreshold = descriptorMatchThreshold(
      matchingThreshold, params.frontend.hfnet_matching_threshold, useFloatDesc);
  const size_t rowBytes = descriptorRowBytes(useFloatDesc);
  for (auto iter = landmarks.begin(); iter != landmarks.end(); ++iter) {
    for (size_t im = 0; im < params.nCameraSystem.numCameras(); ++im) {

      if(framesInOut->numKeypoints(im) == 0) {
        continue;
      }
      
      const uchar *ddata = framesInOut->keypointDescriptor(im, 0);
      const size_t K = framesInOut->numKeypoints(im);
      double distMin = effThreshold;
      size_t kMin = 0;
      for (const unsigned char* oldDescripor : descriptors.at(iter->first)) {
        for (size_t k = 0; k < K; ++k) {
          const double dist = descriptorMatchMetric(ddata + rowBytes * k, oldDescripor, useFloatDesc);
          if (dist < distMin) {
            distMin = dist;
            kMin = k;
          }
        }
      }
      // now get best match
      if (distMin < effThreshold) {
        ctr++;
        const KeypointIdentifier kid(framesInOut->id(), im, kMin);
        points[iter->first.value()] = iter->second;
        matches[kid] = iter->first.value();
      }
    }
  }

  if (loopClosureDescriptorMatchingTimer) loopClosureDescriptorMatchingTimer->stop();

  if (ctr < minInliers || points.size() < 8) {
    return false;
  }

  // run 3d2d RANSAC
  // create a AbsolutePoseSac problem and RANSAC
  opengv::absolute_pose::LoopclosureNoncentralAbsoluteAdapter adapter(points,
                                                                      matches,
                                                                      framesInOut->cameraSystem(),
                                                                      framesInOut);
  typedef opengv::sac_problems::absolute_pose::FrameAbsolutePoseSacProblem<
    opengv::absolute_pose::LoopclosureNoncentralAbsoluteAdapter>
    LoopclosureAbsoluteModel;
  opengv::sac::Ransac<LoopclosureAbsoluteModel> ransac;
  std::shared_ptr<LoopclosureAbsoluteModel> absposeproblem_ptr(
    new LoopclosureAbsoluteModel(adapter, LoopclosureAbsoluteModel::Algorithm::GP3P));
  ransac.sac_model_ = absposeproblem_ptr;
  ransac.threshold_ = 16;
  ransac.max_iterations_ = 50;
  // initial guess not needed...
  // run the ransac
  if (adapter.getNumberCorrespondences() < 7) {
    return false;
  }
  auto ransacLoopClosureTimer = timer("2.05 loop closure ransacking");
  ransac.computeModel(0);
  const int numInliers = int(ransac.inliers_.size());
  const double inlierRatio = double(ransac.inliers_.size())
                             / double(adapter.getNumberCorrespondences());

  if (ransacLoopClosureTimer) ransacLoopClosureTimer->stop();
  if (numInliers < minInliers || inlierRatio < 0.7) {
    return false;
  }
  // remember inliers
  const size_t numCorrespondences = adapter.getNumberCorrespondences();
  std::vector<bool> inliers(numCorrespondences, false);
  for (size_t i = 0; i < ransac.inliers_.size(); ++i) {
    inliers.at(size_t(ransac.inliers_.at(i))) = true;
  }

  // check distinciveness of survived matches (BRISK binary bit variance check)
  if (!useFloatDesc) {
    float sum = 0.0;
    for (size_t im = 0; im < numCameras_; ++im) {
      Eigen::Matrix<float, Eigen::Dynamic, 48 * 8> descriptorMatrix(ransac.inliers_.size(), 48 * 8);
      int inlierCtr = 0;
      int ctr2 = 0;
      for (const auto &match : matches) {
        if (match.first.cameraIndex != im) {
          ctr2++;
          continue;
        }
        const uchar *desc = framesInOut->keypointDescriptor(match.first.cameraIndex,
                                                            match.first.keypointIndex);
        if (inliers[ctr2]) {
          for (size_t b = 0; b < 48; b++) {
            for (size_t c = 0; c < 8; c++) {
              if (desc[b] & (1 << c)) {
                descriptorMatrix(inlierCtr, b * 8 + c) = 1.0;
              } else {
                descriptorMatrix(inlierCtr, b * 8 + c) = 0.0;
              }
            }
          }
          inlierCtr++;
        }
        ctr2++;
      }
      if (inlierCtr > 0) {
        descriptorMatrix.conservativeResize(inlierCtr, 48 * 8);
        Eigen::Matrix<float, 1, 48 * 8> stdev
          = ((descriptorMatrix.rowwise() - descriptorMatrix.colwise().mean()).colwise().squaredNorm()
             / (descriptorMatrix.rows() - 1))
              .cwiseSqrt();
        sum += float(inlierCtr) * stdev.sum();
      }
    }

    const float avg = sum / float(ransac.inliers_.size());
    if (avg < 182.0 && ransac.inliers_.size() < 20) {
      LOG(INFO) << framesInOut->id() << "->" << oldFrame->id() << " : "
                << "Rejecting loop closure due to indistincive descriptors (" << avg << ")";
      return false;
    }
  }

  // refine
  auto loopClosureRefinementTimer = timer("2.06 loop closure pose refinement");
  const uint64_t frameId = framesInOut->id();
  Eigen::Matrix4d T_Sold_Snew_mat = Eigen::Matrix4d::Identity();
  T_Sold_Snew_mat.topLeftCorner<3, 4>() = ransac.model_coefficients_;
  T_Sold_Snew = kinematics::Transformation(T_Sold_Snew_mat);

  // set up ceres problem
  ::ceres::Problem::Options problemOptions;
  problemOptions.manifold_ownership = ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
  problemOptions.loss_function_ownership = ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
  problemOptions.cost_function_ownership = ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
  ::ceres::Problem quickSolver(problemOptions);
  ::ceres::CauchyLoss cauchyLoss(3);
  ceres::PoseManifold pose6dParameterisation;
  ceres::HomogeneousPointManifold homogeneousPointParameterisation;

  // parameters: sensor pose and extrinsics
  std::shared_ptr<ceres::PoseParameterBlock> pose(new ceres::PoseParameterBlock(T_Sold_Snew, 1));
  quickSolver.AddParameterBlock(pose->parameters(), 7, &pose6dParameterisation);
  std::vector<std::shared_ptr<ceres::PoseParameterBlock>> extrinsics;
  for (size_t i = 0; i < framesInOut->numFrames(); ++i) {
    kinematics::Transformation T_SC = cameraExtrinsics.at(i);
    extrinsics.push_back(
      std::shared_ptr<ceres::PoseParameterBlock>(new ceres::PoseParameterBlock(T_SC, i + 2)));
    quickSolver.AddParameterBlock(extrinsics.back()->parameters(), 7, &pose6dParameterisation);
    quickSolver.SetParameterBlockConstant(extrinsics.back()->parameters());
  }
  const size_t landmarkIdOffset = framesInOut->numFrames() + 2;
  std::map<size_t, std::shared_ptr<ceres::ParameterBlock>> lms;
  std::vector<std::shared_ptr<ceres::ReprojectionError2dBase>> reprojectionErrors;
  std::vector<std::pair<const double *, const double *>> extrinsicsAndLandmarks;

  // add error terms and create landmarks if necessary
  for (size_t k = 0; k < numCorrespondences; ++k) {
    if (inliers[k]) {
      // get the landmark id:
      size_t camIdx = size_t(adapter.camIndex(k));
      size_t keypointIdx = size_t(adapter.keypointIndex(k));
      KeypointIdentifier kid(frameId, camIdx, keypointIdx);
      uint64_t lmId = matches.at(kid);
      std::shared_ptr<ceres::ParameterBlock> landmark;
      if (!lms.count(lmId + landmarkIdOffset)) {
        landmark.reset(
          new ceres::HomogeneousPointParameterBlock(points.at(lmId), lmId + landmarkIdOffset));
        quickSolver.AddParameterBlock(landmark->parameters(), 4, &homogeneousPointParameterisation);
        quickSolver.SetParameterBlockConstant(landmark->parameters());
        lms[lmId + landmarkIdOffset] = landmark;
      } else {
        landmark = lms.at(lmId + landmarkIdOffset);
      }
      Eigen::Vector2d kp;
      if (framesInOut->getKeypoint(camIdx, keypointIdx, kp)) {
        double size = 1.0;
        framesInOut->getKeypointSize(camIdx, keypointIdx, size);
        const double information = framesInOut->featureTrack(camIdx, keypointIdx)
                                       .reprojectionInformation(size);
        switch (distortionType) {
        case okvis::cameras::NCameraSystem::RadialTangential: {
          std::shared_ptr<
            ceres::ReprojectionError<cameras::PinholeCamera<cameras::RadialTangentialDistortion>>>
            reprojectionError(new ceres::ReprojectionError<
                              cameras::PinholeCamera<cameras::RadialTangentialDistortion>>(
              framesInOut->geometryAs<cameras::PinholeCamera<cameras::RadialTangentialDistortion>>(
                camIdx),
              camIdx,
              kp,
              information * Eigen::Matrix2d::Identity()));
          reprojectionErrors.push_back(reprojectionError);
          quickSolver.AddResidualBlock(reprojectionError.get(),
                                       &cauchyLoss,
                                       pose->parameters(),
                                       landmark->parameters(),
                                       extrinsics[camIdx]->parameters());
          break;
        }
        case okvis::cameras::NCameraSystem::Equidistant: {
          std::shared_ptr<
            ceres::ReprojectionError<cameras::PinholeCamera<cameras::EquidistantDistortion>>>
            reprojectionError(
              new ceres::ReprojectionError<cameras::PinholeCamera<cameras::EquidistantDistortion>>(
                framesInOut->geometryAs<cameras::PinholeCamera<cameras::EquidistantDistortion>>(
                  camIdx),
                camIdx,
                kp,
                information * Eigen::Matrix2d::Identity()));
          reprojectionErrors.push_back(reprojectionError);
          quickSolver.AddResidualBlock(reprojectionError.get(),
                                       &cauchyLoss,
                                       pose->parameters(),
                                       landmark->parameters(),
                                       extrinsics[camIdx]->parameters());
          break;
        }
        case okvis::cameras::NCameraSystem::RadialTangential8: {
          std::shared_ptr<
            ceres::ReprojectionError<cameras::PinholeCamera<cameras::RadialTangentialDistortion8>>>
            reprojectionError(new ceres::ReprojectionError<
                              cameras::PinholeCamera<cameras::RadialTangentialDistortion8>>(
              framesInOut->geometryAs<cameras::PinholeCamera<cameras::RadialTangentialDistortion8>>(
                camIdx),
              camIdx,
              kp,
              information * Eigen::Matrix2d::Identity()));
          reprojectionErrors.push_back(reprojectionError);
          quickSolver.AddResidualBlock(reprojectionError.get(),
                                       &cauchyLoss,
                                       pose->parameters(),
                                       landmark->parameters(),
                                       extrinsics[camIdx]->parameters());
          break;
        }
        default:
          OKVIS_THROW(Exception, "Unsupported distortion type.")
          break;
        }
        extrinsicsAndLandmarks.push_back(
          std::pair<const double *, const double *>(landmark->parameters(),
                                                    extrinsics[camIdx]->parameters()));
      }
    }
  }

  // get solution
  ::ceres::Solver::Options solverOptions;
  ::ceres::Solver::Summary summary;
  solverOptions.num_threads = params.estimator.realtime_num_threads;
  solverOptions.max_num_iterations = params.estimator.realtime_max_iterations;
  solverOptions.minimizer_progress_to_stdout = false;
  ::ceres::Solve(solverOptions, &quickSolver, &summary);
  T_Sold_Snew = pose->estimate();

  // get uncertainty: lhs to be filled on the fly
  H = Eigen::Matrix<double, 6, 6>::Zero();
  int additionalOutliers = 0;
  for (size_t e = 0; e < reprojectionErrors.size(); ++e) {
    // fill lhs Hessian
    const double *pars[3];
    pars[0] = pose->parameters();
    pars[1] = extrinsicsAndLandmarks.at(e).first;
    pars[2] = extrinsicsAndLandmarks.at(e).second;
    const auto &reprojectionError = reprojectionErrors.at(e);
    double *jacobians[3];
    double *jacobiansMinimal[3];
    Eigen::Vector2d err;
    Eigen::Matrix<double, 2, 7> jacobian;
    Eigen::Matrix<double, 2, 6> jacobianMinimal;
    jacobians[0] = jacobian.data();
    jacobiansMinimal[0] = jacobianMinimal.data();
    jacobians[1] = nullptr;
    jacobiansMinimal[1] = nullptr;
    jacobians[2] = nullptr;
    jacobiansMinimal[2] = nullptr;
    reprojectionError->EvaluateWithMinimalJacobians(pars, err.data(), jacobians, jacobiansMinimal);  
    if (err.norm() > 3.0) {
      additionalOutliers++;
    } else {
      H += jacobianMinimal.transpose() * jacobianMinimal;
    }
  }

  const int numFinalInliers = int(ransac.inliers_.size())-additionalOutliers;
  const double finalInlierRatio = double(numFinalInliers)
                             / double(adapter.getNumberCorrespondences());
  if (numFinalInliers < minInliers || finalInlierRatio < 0.7) {
    return false;
  }

  if (loopClosureRefinementTimer) loopClosureRefinementTimer->stop();
  return true;
}

// filtered DBoW query result
int Frontend::getFilteredDBoWResult(const std::unique_ptr<DBoW> &dBow,
                                    const std::vector<std::vector<uchar>> &features,
                                    std::vector<std::pair<StateId, double>> &stateIds) const
{
  DBoW2::QueryResults matches;
  dBow->database.query(features, matches, -1);
  std::map<unsigned int, double> scores;
  for (const auto& match : matches) scores.emplace(match.Id, match.Score);
  std::set<unsigned int> selected, suppressed;
  constexpr unsigned int radius = 5;
  for (const auto& match : matches) {
    if (match.Score < 0.375) break;
    if (suppressed.count(match.Id)) continue;
    const auto lower = match.Id > radius ? match.Id - radius : 0;
    const auto upper = match.Id + radius;
    bool maximum = true;
    for (auto it = scores.lower_bound(lower); it != scores.end() && it->first <= upper; ++it)
      if (it->second > match.Score) { maximum = false; break; }
    if (!maximum) continue;
    selected.insert(match.Id);
    for (auto it = scores.lower_bound(lower); it != scores.end() && it->first <= upper; ++it)
      suppressed.insert(it->first);
  }
  stateIds.clear();
  for (const auto id : selected) {
    if (id < dBow->poseIds.size())
      stateIds.emplace_back(StateId(dBow->poseIds.at(id)), scores.at(id));
  }
  return int(stateIds.size());
}


bool Frontend::applyPlaceRecognitionResults(Estimator& estimator, const ViParameters& params,
    const MultiFramePtr& framesInOut, bool kfPrior, bool* asKeyframe) {
  if (estimator.isLoopClosing() || estimator.isLoopClosureAvailable()
      || estimator.needsFullGraphOptimisation()) return false;
  auto results = takePlaceRecognitionResults();
  const auto distortionType = params.nCameraSystem.distortionType(0);
  bool applied = false;
  for (const auto& result : results) {
    if (result.component >= 0) {
      const size_t c = size_t(result.component);
      kinematics::Transformation relativePose;
      Eigen::Matrix<double, 6, 6> information;
      // Revalidate against the current image rather than transplanting the old
      // query's transform/information matrix onto a different graph endpoint.
      if (verifyRecognisedPlace(estimator, params, framesInOut,
          components_.at(c).multiFrames_.at(result.candidateId), relativePose, information, 40)) {
        estimator.T_AiS_[StateId(framesInOut->id())][c] =
            components_.at(c).fullGraph_->pose(result.candidateId) * relativePose;
        applied = true;
      }
      continue;
    }
    if (!params.estimator.do_loop_closures) continue;
    const auto id = std::make_pair(result.candidateId, result.score);
    // Previous candidate references have expired; bound reloaded historical payloads.
    estimator.trimFramePayloadCache();
    // start with oldest keyframe match
    const double p = id.second;
    // get old multiframe
    if (id.first.value() >= framesInOut->id()) continue;
    if(p > params.estimator.p_dbow) {

      const std::shared_ptr<const MultiFrame> oldFrame = estimator.multiFrame(id.first);
      // Recheck graph eligibility without exposing graph containers to the worker.
      if (!estimator.isPoseGraphFrame(id.first) || estimator.isLoopClosureFrame(id.first)
          || estimator.isRecentLoopClosureFrame(id.first) || !estimator.isPlaceRecognitionFrame(id.first)) {
        excludePlaceRecognitionFrame(id.first);
        if (estimator.isPlaceRecognitionFrame(id.first)) pendingPlaceRecognitionFrames_.insert(id.first);
        continue;
      }
      // A query proposal can be older than this graph endpoint. Revalidate it
      // against the current image instead of reusing its old transform.
      TimerSwitchable revalidationTimer("2.11 revalidate loop proposal");
      kinematics::Transformation T_Sold_Snew;
      Eigen::Matrix<double, 6, 6> H;
      if (!verifyRecognisedPlace(estimator, params, framesInOut, oldFrame, T_Sold_Snew, H, 10)) {
        continue;
      }
      revalidationTimer.stop();
      // enforce relative transformation
      TimerSwitchable attemptLoopClosureTimer("2.07 attempt loop closure");
      bool skipFullGraphOptimisation = false;
      const uint64_t frameId = framesInOut->id();
      bool loopClosureAttemptSuccessful =
          estimator.attemptLoopClosure(
            StateId(oldFrame->id()), StateId(frameId), T_Sold_Snew, H,
            skipFullGraphOptimisation,
            params.estimator.drift_percentage_heuristic);
      if(!loopClosureAttemptSuccessful) {
        LOG(INFO) << "unsuccessful loop closure frame "<< id.first.value();
        attemptLoopClosureTimer.stop();
        continue;
      }
      attemptLoopClosureTimer.stop();
      // bring back old landmarks
      TimerSwitchable addLoopClosureTimer("2.08 add loop closure");
      std::set<LandmarkId> loopClosureLandmarks;
      estimator.addLoopClosureFrame(StateId(oldFrame->id()), loopClosureLandmarks,
                                    skipFullGraphOptimisation);
      addLoopClosureTimer.stop();
      excludePlaceRecognitionFrame(id.first);
      pendingPlaceRecognitionFrames_.insert(id.first);
      // properly match against all loopClosure frame points
      TimerSwitchable matchLoopClosureTimer("2.09 match loop closure");
      int loopClosureMatches = 0;
      switch (distortionType) {
        case okvis::cameras::NCameraSystem::RadialTangential: {
          loopClosureMatches =
              matchToMap<cameras::PinholeCamera<cameras::RadialTangentialDistortion>>(
                  estimator, params, framesInOut->id(), &loopClosureLandmarks);
          break;
        }
        case okvis::cameras::NCameraSystem::Equidistant: {
          loopClosureMatches = matchToMap<cameras::PinholeCamera<cameras::EquidistantDistortion>>(
              estimator, params, framesInOut->id(), &loopClosureLandmarks);
          break;
        }
        case okvis::cameras::NCameraSystem::RadialTangential8: {
          loopClosureMatches =
              matchToMap<cameras::PinholeCamera<cameras::RadialTangentialDistortion8>>(
                  estimator, params, framesInOut->id(), &loopClosureLandmarks);
          break;
        }
        case okvis::cameras::NCameraSystem::NoDistortion: {
          loopClosureMatches = matchToMap<cameras::EucmCamera>(
                  estimator, params, framesInOut->id(), &loopClosureLandmarks);
          break;
        }
        default:
          OKVIS_THROW(Exception, "Unsupported distortion type.")
          break;
      }
      LOG(INFO) << "LOOP CLOSURE: current frame " << framesInOut->id()
                << ", matching to keyframe " << oldFrame->id() << ", "
                << loopClosureMatches << " matches, p=" << p << ".";

      matchLoopClosureTimer.stop();
      // re-decide keyframe:
      if(kfPrior){
        *asKeyframe = true;
      }
      else{
        *asKeyframe = doWeNeedANewKeyframe(estimator, framesInOut);
      }

      applied = true;
      break; // Apply at most one local loop per estimator safe point.
    }
  }
  return applied;
}

bool Frontend::processPendingLoopClosures(Estimator& estimator, const ViParameters& params) {
  if (!estimator.numFrames()) return false;
  auto frame = estimator.multiFrame(estimator.currentStateId());
  bool asKeyframe = estimator.isKeyframe(estimator.currentStateId());
  return applyPlaceRecognitionResults(estimator, params, frame, true, &asKeyframe);
}

// Matching as well as initialization of landmarks and state.
bool Frontend::dataAssociationAndInitialization(
    Estimator &estimator, const okvis::ViParameters& params,
    std::shared_ptr<okvis::MultiFrame> framesInOut, bool kfPrior, bool* asKeyframe) {
  timing::FrameTimings timings(frameTimingsEnabled_);

  // match new keypoints to existing landmarks/keypoints
  // initialise new landmarks (states)
  // outlier rejection by consistency check
  // RANSAC (2D2D / 3D2D)
  // decide keyframe
  // left-right stereo match & init

  // find distortion type
  cameras::NCameraSystem::DistortionType distortionType = params.nCameraSystem.distortionType(0);
  for (size_t i = 1; i < params.nCameraSystem.numCameras(); ++i) {
    OKVIS_ASSERT_TRUE(Exception, distortionType == params.nCameraSystem.distortionType(i),
                      "mixed frame types are not supported yet")
  }
  int num3dMatches = 0;

  // first frame? (did do addStates before, so 1 frame minimum in estimator)
  double trackingQuality = 1.0;
  if (estimator.numFrames() > 1) {

    // match to all landmarks
    auto mapTiming = timings.measure("match_local_map");
    TimerSwitchable matchMapTimer("2.01 match to map");
    switch (distortionType) {
      case okvis::cameras::NCameraSystem::RadialTangential: {
        num3dMatches = matchToMap<cameras::PinholeCamera<cameras::RadialTangentialDistortion>>(
            estimator, params, framesInOut->id(), nullptr, &timings);
        break;
      }
      case okvis::cameras::NCameraSystem::Equidistant: {
        num3dMatches = matchToMap<cameras::PinholeCamera<cameras::EquidistantDistortion>>(
            estimator, params, framesInOut->id(), nullptr, &timings);
        break;
      }
      case okvis::cameras::NCameraSystem::RadialTangential8: {
        num3dMatches = matchToMap<cameras::PinholeCamera<cameras::RadialTangentialDistortion8>>(
            estimator, params, framesInOut->id(), nullptr, &timings);
        break;
      }
      case okvis::cameras::NCameraSystem::NoDistortion: {
        num3dMatches = matchToMap<cameras::EucmCamera>(
            estimator, params, framesInOut->id(), nullptr, &timings);
        break;
      }
      default:
        OKVIS_THROW(Exception, "Unsupported distortion type.")
        break;
    }
    matchMapTimer.stop();
    mapTiming.stop();

    // check tracking quality
    trackingQuality = estimator.trackingQuality(StateId(framesInOut->id()));
    if (trackingQuality < 0.01) {
      if(estimator.numFrames() == 2 && params.nCameraSystem.numCameras()==1) {
        // mono. we can't have matches at this point, so don't warn
      } else {
        if (num3dMatches >= 3) {
          LOG(WARNING) << "3d2d tracking weak: quality=" << trackingQuality
                       << ". Number of 3d2d-matches: " << num3dMatches;
        } else {
          LOG(WARNING) << "3d2d tracking lost. Number of 3d2d-matches: " << num3dMatches;
        }
      }
    }

    // do motion stereo
    if(!trackingLost_ || !isInitialized_) {
      auto stage = timings.measure("match_motion_stereo");
      bool rotationOnly = false;
      TimerSwitchable matchMotionStereoTimer("2.02 match motion stereo");
      switch (distortionType) {
        case okvis::cameras::NCameraSystem::RadialTangential: {
          matchMotionStereo<cameras::PinholeCamera<cameras::RadialTangentialDistortion>>(
              estimator, params, framesInOut->id(), rotationOnly, timings);
          break;
        }
        case okvis::cameras::NCameraSystem::Equidistant: {
          matchMotionStereo<cameras::PinholeCamera<cameras::EquidistantDistortion>>(
              estimator, params, framesInOut->id(), rotationOnly, timings);
          break;
        }
        case okvis::cameras::NCameraSystem::RadialTangential8: {
          matchMotionStereo<cameras::PinholeCamera<cameras::RadialTangentialDistortion8>>(
              estimator, params, framesInOut->id(), rotationOnly, timings);
          break;
        }
        case okvis::cameras::NCameraSystem::NoDistortion: {
          matchMotionStereo<cameras::EucmCamera>(estimator, params, framesInOut->id(), rotationOnly, timings);
          break;
        }
        default:
          OKVIS_THROW(Exception, "Unsupported distortion type.")
          break;
      }
      if(!rotationOnly || num3dMatches>5) {
        if(!isInitialized_) {
          isInitialized_ = true;
          LOG(INFO) << "Initialized!";
        }
      }
      trackingQuality = estimator.trackingQuality(StateId(framesInOut->id()));
      matchMotionStereoTimer.stop();
    }
    //OKVIS_ASSERT_TRUE(Exception, estimator.areLandmarksInFrontOfCameras(), "after match motion stereo")

    // keyframe decision, at the moment only landmarks that match with keyframe are initialised
    auto keyframeTiming = timings.measure("select_keyframe");
    if(kfPrior){
      *asKeyframe = true;
     }
    else{
      *asKeyframe = doWeNeedANewKeyframe(estimator, framesInOut);
    }
  } else {
    *asKeyframe = true;  // first frame needs to be keyframe
  }

  // Results contain no graph references. Only this owner thread applies them,
  // after fresh geometric verification against the current camera frame.
  auto loopTiming = timings.measure("apply_place_recognition_results");
  applyPlaceRecognitionResults(estimator, params, framesInOut, kfPrior, asKeyframe);
  loopTiming.stop();


#ifdef OKVIS_USE_NN
  // This needs to be after keyframe re-decision, otherwise we might delete a frame before the CNN
  // finishes. This could obviously be done in a smarter way though.
  if(params.frontend.use_cnn && isInitialized_) {
    if(*asKeyframe) {
      // clean up threads if still running
      std::set<StateId> toDelete;
      for(auto threads = cnnThreads_.begin(); threads != cnnThreads_.end(); ++threads) {
        bool deleting = true;
        for(size_t i=0; i<threads->second.size(); ++i) {
          //if(threads->second[i] && estimator.multiFrame(StateId(threads->first))->isClassified(i)) {
            threads->second[i]->join();
            delete threads->second[i];
            threads->second[i] = nullptr;
          //} else {
          //  deleting = false;
          //}
        }
        if(deleting) {
          toDelete.insert(StateId(threads->first));
        }
      }
      for(const auto & deleting : toDelete) {
        cnnThreads_.erase(deleting);
      }

      // launch classification in background
      cnnThreads_[StateId(framesInOut->id())] = std::vector<std::thread*>(
            params.nCameraSystem.numCameras(), nullptr);
      for (size_t i = 0; i < params.nCameraSystem.numCameras(); ++i) {
        cnnThreads_[StateId(framesInOut->id())].at(i) =
            new std::thread(&MultiFrame::computeClassifications,framesInOut.get(), i,
                      64*(framesInOut->image(i).cols/64), 64*(framesInOut->image(i).rows/64));
      }
    }
  }
#else
  OKVIS_ASSERT_TRUE(Exception, !params.frontend.use_cnn,
                    "Requested CNN classification, but not compiled with USE_NN option.")
#endif

  // do stereo match -- get new landmarks only when this is a keyframe
  if(*asKeyframe) {
    auto stage = timings.measure("match_stereo");
    TimerSwitchable matchStereoTimer("2.10 match stereo");
    switch (distortionType) {
      case okvis::cameras::NCameraSystem::RadialTangential: {
        matchStereo<cameras::PinholeCamera<cameras::RadialTangentialDistortion>>(
              estimator, framesInOut, params, *asKeyframe);
        break;
      }
      case okvis::cameras::NCameraSystem::Equidistant: {
        matchStereo<cameras::PinholeCamera<cameras::EquidistantDistortion>>(
              estimator, framesInOut, params, *asKeyframe);
        break;
      }
      case okvis::cameras::NCameraSystem::RadialTangential8: {
        matchStereo<okvis::cameras::PinholeCamera<cameras::RadialTangentialDistortion8>>(
              estimator, framesInOut, params, *asKeyframe);
        break;
      }
      case okvis::cameras::NCameraSystem::NoDistortion: {
        matchStereo<okvis::cameras::EucmCamera>(
                estimator, framesInOut, params, *asKeyframe);
        break;
        }
      default:
        OKVIS_THROW(Exception, "Unsupported distortion type.")
        break;
    }
    matchStereoTimer.stop();
    //OKVIS_ASSERT_TRUE(Exception, estimator.areLandmarksInFrontOfCameras(), "after stereo")

  }

  // remove outliers, as the last matching step may have introduced some:
  auto outlierTiming = timings.measure("remove_outliers");
  switch (distortionType) {
  case okvis::cameras::NCameraSystem::RadialTangential: {
    removeOutliers<cameras::PinholeCamera<cameras::RadialTangentialDistortion>>(
      estimator, params.nCameraSystem, framesInOut);
    break;
  }
  case okvis::cameras::NCameraSystem::Equidistant: {
    removeOutliers<cameras::PinholeCamera<cameras::EquidistantDistortion>>(
      estimator, params.nCameraSystem, framesInOut);
    break;
  }
  case okvis::cameras::NCameraSystem::RadialTangential8: {
    removeOutliers<okvis::cameras::PinholeCamera<cameras::RadialTangentialDistortion8>>(
      estimator, params.nCameraSystem, framesInOut);
    break;
  }
  default:
    OKVIS_THROW(Exception, "Unsupported distortion type.")
    break;
  } //ToDo:EUCM
  outlierTiming.stop();

#ifdef OKVIS_USE_NN
  if(params.frontend.use_cnn) {
    // remove matches into dynamic areas
    // get all landmarks
    MapPoints pointMap;
    estimator.getLandmarks(pointMap);
    for(MapPoints::iterator it = pointMap.begin(); it != pointMap.end(); ++it) {
      bool remove = false;
      if(it->second.classification == 10 || it->second.classification == 11) {
        remove = true;
      } else {
      for(auto& obs : it->second.observations) {
        if(!estimator.isKeyframe(StateId(obs.frameId))) continue;
        auto frame = estimator.multiFrame(StateId(obs.frameId));
        if(!frame->isClassified(obs.cameraIndex)) continue;
        cv::Mat classification;
        if(frame->getClassification(obs.cameraIndex, obs.keypointIndex, classification)) {
          if(classification.at<float>(10) > 3.5f) { // Sky
            remove = true;
            Eigen::Vector2d kpt;
            frame->getKeypoint(obs.cameraIndex, obs.keypointIndex, kpt);
            estimator.setLandmarkClassification(it->first, 10);
            break;
          }
          if(classification.at<float>(11) > 53.5f) { // Person
            remove = true;
            estimator.setLandmarkClassification(it->first, 11);
            break;
          }
        }
      }
      }
      if(remove) {
        std::set<KeypointIdentifier> observations = it->second.observations;
        for(auto& obs : observations) {
          estimator.setObservationInformation(
                StateId(obs.frameId), obs.cameraIndex, obs.keypointIndex,
                Eigen::Matrix2d::Identity()*0.0001);
        }
      }
    }
  }
#endif
  auto cleanTiming = timings.measure("clean_unobserved_landmarks");
  estimator.cleanUnobservedLandmarks();
  cleanTiming.stop();

  // VINS predictPtsInNextFrame(): latest 3D estimates of this frame's tracks seed the
  // next image's LK initial flow.
  if (params.frontend.use_temporal_tracking) {
    auto stage = timings.measure("update_map_track_points");
    TrackPoints trackPoints;
    std::vector<KeypointIdentifier> observations;
    estimator.getObservedKeypoints(StateId(framesInOut->id()), observations);
    for (const auto& observation : observations) {
      const size_t im = observation.cameraIndex;
      const size_t k = observation.keypointIndex;
      if (im >= framesInOut->numFrames() || k >= framesInOut->numKeypoints(im)) continue;
      const auto track = framesInOut->featureTrack(im, k);
      const LandmarkId landmark(framesInOut->landmarkId(im, k));
      if (!track.id || !landmark.isInitialised()) continue;
      Estimator::LandmarkEstimate point;
      if (!estimator.getLandmarkEstimate(landmark, point) || !point.isInitialised
          || !point.point.allFinite() || std::abs(point.point[3]) < 1.e-12) continue;
      trackPoints[track.id] = point.point.head<3>() / point.point[3];
    }
    if (!trackPoints.empty()) {
      // Publish the latest estimate without waiting for image extraction.
      auto points = std::make_shared<const TrackPoints>(std::move(trackPoints));
      std::vector<std::shared_ptr<const TrackPoints>> feedback(numCameras_, points);
      std::lock_guard<std::mutex> lock(trackPointFeedbackMutex_);
      pendingTrackPointFeedback_.swap(feedback);
    }
  }

  if (*asKeyframe && isInitialized_
      && (params.estimator.do_loop_closures || !componentDBows_.empty())) {
    auto stage = timings.measure("submit_place_recognition");
    submitPlaceRecognitionKeyframe(estimator, params, framesInOut);
  }

  timings.logVisualAssociation(framesInOut->timestamp().toNSec(), framesInOut->id());

  // Monocular tracks need several images and parallax before they can enter the map.
  // Keep the bootstrap alive while image tracking is healthy, including pure rotation.
  if (params.frontend.use_temporal_tracking && !isInitialized_) {
    size_t continuing = 0;
    for (size_t im = 0; im < framesInOut->numFrames(); ++im)
      for (size_t k = 0; k < framesInOut->numKeypoints(im); ++k)
        if (framesInOut->featureTrack(im, k).length > 1) ++continuing;
    if (continuing >= 15) return true;
  }
  return trackingQuality >= 0.01;
}

// Propagates pose, speeds and biases with given IMU measurements.
bool Frontend::propagation(
    const okvis::ImuMeasurementDeque& imuMeasurements, const okvis::ImuParameters& imuParams,
    okvis::kinematics::Transformation& T_WS_propagated, okvis::SpeedAndBias& speedAndBiases,
    const okvis::Time& t_start, const okvis::Time& t_end, Eigen::Matrix<double, 15, 15>* covariance,
    Eigen::Matrix<double, 15, 15>* jacobian) const {

  if (imuMeasurements.size() < 2) {
    LOG(WARNING) << "- Skipping propagation as only one IMU measurement has been given to frontend."
                 << " Normal when starting up.";
    return 0;
  }
  int measurements_propagated =
      okvis::ceres::ImuError::propagation(imuMeasurements, imuParams, T_WS_propagated,
                                          speedAndBiases, t_start, t_end, covariance, jacobian);

  return measurements_propagated > 0;
}

void Frontend::endCnnThreads() {
  for(auto & threads : cnnThreads_) {
    for(auto & thread : threads.second) {
      if(thread) {
        thread->join();
        delete thread;
        thread = nullptr;
      }
    }
  }
}

void Frontend::clear()
{
  if (monocularDepth_) monocularDepth_->reset();
  stopPlaceRecognition(false);
  placeRecognition_.reset();
  pendingPlaceRecognitionFrames_.clear();
  endCnnThreads();
  isInitialized_ = false;        // Is the pose initialised?
  dBow_->database.clear();
  dBow_->poseIds.clear(); // Store the multiframe IDs corresponsind to the dBow ones
  trackingLost_ = false; // Is the tracking currently lost?
  for (size_t im = 0; im < temporalTrackers_.size(); ++im) {
    std::lock_guard<std::mutex> lock(*featureDetectorMutexes_[im]);
    {
      std::lock_guard<std::mutex> feedbackLock(trackPointFeedbackMutex_);
      pendingTrackPointFeedback_[im].reset();
      pendingDepthHints_.reset();
    }
    temporalTrackers_[im]->reset();
  }
}

// Decision whether a new frame should be keyframe or not.
bool Frontend::doWeNeedANewKeyframe(const Estimator &estimator,
                                    std::shared_ptr<okvis::MultiFrame> currentFrame) {
  if (estimator.numFrames() < 4) {
    // just starting, so yes, we need this as a new keyframe
    return true;
  }

  if (!isInitialized_) return false;

  int intersectionCount = 0;
  int unionCount = 0;

  size_t numKeypoints = 0;

  // go through all the frames and try to match the initialized keypoints
  std::set<uint64_t> lmIds;
  for (size_t im = 0; im < currentFrame->numFrames(); ++im) {
    const int rows = currentFrame->imageSize(im).height/10;
    const int cols = currentFrame->imageSize(im).width/10;

    cv::Mat matches = cv::Mat::zeros(rows, cols, CV_8UC1);
    cv::Mat detections = cv::Mat::zeros(rows, cols, CV_8UC1);

    const size_t numB = currentFrame->numKeypoints(im);
    numKeypoints += numB;
    const double radius = double(std::min(rows,cols))*kptrad;
    cv::KeyPoint keypoint;
    for (size_t k = 0; k < numB; ++k) {
      currentFrame->getCvKeypoint(im, k, keypoint);
      cv::circle(detections, keypoint.pt*0.1, int(radius), cv::Scalar(255), cv::FILLED);
      uint64_t lmId = currentFrame->landmarkId(im, k);
      if (lmId != 0) {
        cv::circle(matches, keypoint.pt*0.1, int(radius), cv::Scalar(255), cv::FILLED);
        lmIds.insert(lmId);
      }
    }

    // IoU
    cv::Mat intersectionMask, unionMask;
    cv::bitwise_and(matches, detections, intersectionMask);
    cv::bitwise_or(matches, detections, unionMask);
    intersectionCount += cv::countNonZero(intersectionMask);
    unionCount += cv::countNonZero(unionMask);
  }

  double overlap = double(intersectionCount)/double(unionCount);

  std::set<StateId> allFrames = estimator.keyFrames();
  allFrames.insert(estimator.loopClosureFrames().begin(), estimator.loopClosureFrames().end());
  for(size_t age = 0; age < estimator.numFrames(); ++age) {
    auto id = estimator.stateIdByAge(age);
    if(!estimator.isInImuWindow(id)) {
      break;
    }
    if(estimator.isKeyframe(id)) {
      allFrames.insert(id);
    }
  }
  double overlapOthers = 0.0;
  for(auto frame : allFrames) {
    int intersectionCount = 0;
    int unionCount = 0;

    // go through all the frames and try to match the initialized keypoints
    auto otherFrame = estimator.multiFrame(frame);
    for (size_t im = 0; im < otherFrame->numFrames(); ++im) {
      const int rows = otherFrame->imageSize(im).height/10;
      const int cols = otherFrame->imageSize(im).width/10;

      cv::Mat matches = cv::Mat::zeros(rows, cols, CV_8UC1);
      cv::Mat detections = cv::Mat::zeros(rows, cols, CV_8UC1);

      const size_t numB = otherFrame->numKeypoints(im);

      const double radius = double(std::min(rows,cols))*kptrad;
      cv::KeyPoint keypoint;
      for (size_t k = 0; k < numB; ++k) {
        otherFrame->getCvKeypoint(im, k, keypoint);
        cv::circle(detections, keypoint.pt*0.1, int(radius), cv::Scalar(255), cv::FILLED);
        uint64_t lmId = otherFrame->landmarkId(im, k);
        if (lmId != 0 && lmIds.count(lmId)) {
          cv::circle(matches, keypoint.pt*0.1, int(radius), cv::Scalar(255), cv::FILLED);
        }
      }

      // IoU
      cv::Mat intersectionMask, unionMask;
      cv::bitwise_and(matches, detections, intersectionMask);
      cv::bitwise_or(matches, detections, unionMask);
      intersectionCount += cv::countNonZero(intersectionMask);
      unionCount += cv::countNonZero(unionMask);
    }

    overlapOthers = std::max(overlapOthers, double(intersectionCount)/double(unionCount));
  }

  overlap = std::min(overlapOthers, overlap);

  // take a decision
  if(numKeypoints < 7 * currentFrame->numFrames()) {
    // a respectable keyframe needs some detections...
    return false;
  }
  if (float(overlap) > keyframeInsertionOverlapThreshold_
      /*&& double(numMatches)/double(numKeypoints) > 0.35*/) {
    return false;
  } else {
    return true;
  }
}

// Match a new multiframe to existing keyframes
template <class CAMERA_GEOMETRY>
int Frontend::matchToMap(Estimator &estimator, const okvis::ViParameters& params,
                         const uint64_t currentFrameId,
                         const std::set<LandmarkId>* loopClosureLandmarksToUseExclusively,
                         timing::FrameTimings* frameTimings) {

  if (estimator.numFrames() < 2) {
    // just starting, so yes, we need this as a new keyframe
    return 0;
  }

  timing::FrameTimings disabledTimings(false);
  auto& timings = frameTimings ? *frameTimings : disabledTimings;
  using Duration = timing::FrameTimings::Clock::duration;
  const auto record = [&](const char* name, Duration elapsed) {
    timings.record(name, timing::FrameTimings::milliseconds(elapsed));
  };

  auto copyTiming = timings.measure("map_copy_landmarks");
  TimerSwitchable mapCopyTimer("2.01.1 Copy map landmarks");
  // get all landmarks
  std::vector<Estimator::LandmarkForMatching> pointMap;
  std::vector<KeypointIdentifier> observations;
  estimator.getLandmarkMatchingData(pointMap, observations);
  mapCopyTimer.stop();
  copyTiming.stop();
  if (pointMap.empty() && params.frontend.use_temporal_tracking
      && !loopClosureLandmarksToUseExclusively) return 0;

  // these may be needed for loop-closure map fusion
  std::vector<LandmarkId> oldIds, newIds;

  // store the map to be matched
  std::vector<AlignedMap<LandmarkId, LandmarkToMatch>>
      landmarksToMatchVec(params.nCameraSystem.numCameras());

  // match
  int ctr = 0;
  // Resolve identities from live backend observations on every admitted frame.
  // Graph merges/outlier removal are authoritative; image tracks never retain graph pointers.
  const StateId currentId(currentFrameId);
  const auto current = estimator.multiFrame(currentId);
  if (params.frontend.use_temporal_tracking && !loopClosureLandmarksToUseExclusively) {
    auto indexTiming = timings.measure("map_index_temporal_bindings");
    struct Binding {
      LandmarkId landmark;
      bool ambiguous = false;
    };
    std::unordered_map<uint64_t, Binding> bindings;
    for (size_t im = 0; im < current->numFrames(); ++im) {
      for (size_t k = 0; k < current->numKeypoints(im); ++k) {
        const auto track = current->featureTrack(im, k);
        if (track.mature(params.frontend.track_min_length) && !current->landmarkId(im, k)) {
          bindings.try_emplace(track.id);
        }
      }
    }
    std::set<StateId> live(estimator.keyFrames().begin(), estimator.keyFrames().end());
    live.insert(estimator.imuFrames().begin(), estimator.imuFrames().end());
    // Track IDs are global; with VINS stereo tracking cam1 inherits cam0 IDs, so a binding
    // observed in any camera identifies the same physical point in every camera.
    for (const auto& id : live) {
      if (id == currentId) continue;
      const auto older = estimator.multiFrame(id);
      for (size_t im = 0; im < older->numFrames(); ++im) {
        for (size_t k = 0; k < older->numKeypoints(im); ++k) {
          const auto bound = bindings.find(older->featureTrack(im, k).id);
          if (bound == bindings.end() || bound->second.ambiguous) continue;
          const LandmarkId landmark(older->landmarkId(im, k));
          auto& binding = bound->second;
          Estimator::LandmarkEstimate estimate;
          if (!landmark.isInitialised() || landmark == binding.landmark
              || !estimator.getLandmarkEstimate(landmark, estimate) || !estimate.isInitialised
              || !estimator.isObserved(KeypointIdentifier{id.value(), im, k})) continue;
          if (binding.landmark.isInitialised()) binding.ambiguous = true;
          else binding.landmark = landmark;
        }
      }
    }
    indexTiming.stop();
    auto bindTiming = timings.measure("map_bind_temporal_observations");
    for (size_t im = 0; im < current->numFrames(); ++im) {
      std::set<LandmarkId> used;
      const auto camera = current->geometryAs<CAMERA_GEOMETRY>(im);
      const auto T_CW = (estimator.pose(currentId) * estimator.extrinsics(currentId, im)).inverse();
      const double f = .5 * (camera->focalLengthU() + camera->focalLengthV());
      double threshold = 3.0 + f * (params.imu.use ? .06 : .34);
      const bool checkPrediction = params.frontend.useSuperPoint() &&
          params.frontend.track_use_prediction && params.imu.use && isInitialized_;
      struct Candidate {
        size_t key;
        LandmarkId landmark;
        uint32_t length;
        double error;
      };
      std::vector<Candidate> candidates;
      std::vector<double> predictionErrors;
      const auto bind = [&](size_t k, LandmarkId landmark) {
        if (!used.insert(landmark).second) return;
        current->setLandmarkId(im, k, landmark.value(), FeatureAssociation::TemporalTrack);
        estimator.addObservation<CAMERA_GEOMETRY>(landmark, currentId, im, k);
        ++ctr;
      };
      for (size_t k = 0; k < current->numKeypoints(im); ++k) {
        const auto track = current->featureTrack(im, k);
        if (!track.mature(params.frontend.track_min_length) || current->landmarkId(im, k)) continue;
        const auto bound = bindings.find(track.id);
        if (bound == bindings.end() || bound->second.ambiguous) continue;
        const LandmarkId landmark = bound->second.landmark;
        Estimator::LandmarkEstimate point;
        if (!estimator.getLandmarkEstimate(landmark, point)
            || point.classification == 10 || point.classification == 11) continue;
        Eigen::Vector2d measured, projected;
        if (!current->getKeypoint(im, k, measured) || !measured.allFinite()) continue;
        if (camera->projectHomogeneous(T_CW * Eigen::Vector4d(point.point), &projected)
                != cameras::ProjectionStatus::Successful
            || !projected.allFinite()) continue;
        const double error = (measured - projected).norm();
        if (!checkPrediction) {
          if (error <= threshold) bind(k, landmark);
          continue;
        }
        if (point.numObservations >= 3) predictionErrors.push_back(error);
        if (error <= threshold) candidates.push_back({k, landmark, track.length, error});
      }
      if (checkPrediction) {
        threshold = temporalPredictionGate(std::move(predictionErrors), threshold);
        // When two tracks refer to the same landmark, prefer the longer one
        // among geometrically admissible candidates. Preserve graph insertion order.
        std::map<LandmarkId, uint32_t> longest;
        for (const auto& c : candidates)
          if (c.error <= threshold) longest[c.landmark] = std::max(longest[c.landmark], c.length);
        for (const auto& c : candidates)
          if (c.error <= threshold && c.length == longest.at(c.landmark)) bind(c.key, c.landmark);
      }
    }
  }
  std::vector<cv::Mat> descriptorPool(params.nCameraSystem.numCameras());
  kinematics::Transformation T_WS1 = estimator.pose(StateId(currentFrameId));
  double reprErr = 0.0;
  // Pose/extrinsics do not change during descriptor preparation and the first
  // matching pass. Reuse each observation camera pose across landmarks/cameras.
  // This cache is call-local: the later pose refinement cannot leave stale
  // transforms for the next frame, loop correction or online calibration.
  AlignedMap<std::pair<StateId, size_t>, kinematics::Transformation> observationCameraPoses;
  size_t observationVisits = 0;
  Duration descriptorTime{}, descriptorMatchTime{}, initialisedInsertTime{};
  for (size_t im = 0; im < params.nCameraSystem.numCameras(); ++im) {

    // the current frame to match
    const MultiFramePtr multiFrame = estimator.multiFrame(StateId(currentFrameId));

    const double f = 0.5*(multiFrame->geometryAs<CAMERA_GEOMETRY>(im)->focalLengthU()
                            + multiFrame->geometryAs<CAMERA_GEOMETRY>(im)->focalLengthV());
    const double reprThreshold = params.imu.use ? 3.0+f*0.06 : 3.0+f*0.34;

    const size_t numKeypoints = multiFrame->numKeypoints(im);
    if(numKeypoints == 0) {
      continue; // no points -- bad!
    }

    // for checks if in image
    const double maxU = multiFrame->geometryAs<CAMERA_GEOMETRY>(im)->imageWidth() + reprThreshold;
    const double maxV = multiFrame->geometryAs<CAMERA_GEOMETRY>(im)->imageHeight() + reprThreshold;

    const auto descriptorStart = timings.now();
    TimerSwitchable descriptorTimer("2.01.2 Prepare map descriptors");
    // Build directly in the owning container used by both matching passes.
    // Avoid copying every map node and its Eigen observation matrices.
    auto& landmarksToMatch = landmarksToMatchVec[im];
    const kinematics::Transformation T_SC = *multiFrame->T_SC(im);
    const kinematics::Transformation T_WC1 = T_WS1 * T_SC;
    const kinematics::Transformation T_CW1 = T_WC1.inverse();

    const double focalLength =
        multiFrame->geometryAs<CAMERA_GEOMETRY>(im)->focalLengthU()
        + multiFrame->geometryAs<CAMERA_GEOMETRY>(im)->focalLengthV();

    std::set<LandmarkId> linkedLandmarks;
    if (params.frontend.use_temporal_tracking && !loopClosureLandmarksToUseExclusively)
      for (size_t k = 0; k < numKeypoints; ++k)
        if (multiFrame->landmarkId(im, k)) linkedLandmarks.insert(LandmarkId(multiFrame->landmarkId(im, k)));

    // go through all landmarks
    const size_t numDescriptorsToKeep = 3; // use only best 3
    const bool useFloatDesc = multiFrame->hasFloatDescriptors(im);
    const size_t descRowBytes = descriptorRowBytes(useFloatDesc);
    const int descCols = descriptorMatCols(useFloatDesc);
    const int descType = descriptorMatType(useFloatDesc);
    descriptorPool[im] = cv::Mat(
        int(numDescriptorsToKeep) * int(pointMap.size()), descCols, descType);
    uchar* dataPtr = descriptorPool[im].data;
#ifdef OKVIS_USE_HFNET
    const vio_cuda::Pixel* projected = nullptr;
    if constexpr (std::is_same_v<CAMERA_GEOMETRY,
                  cameras::PinholeCamera<cameras::RadialTangentialDistortion>>) {
      if (pointMap.size() >= 256 && vio_cuda::enabled("OKVIS_CUDA_MAP")) {
        Eigen::VectorXd intrinsics;
        multiFrame->geometryAs<CAMERA_GEOMETRY>(im)->getIntrinsics(intrinsics);
        if (intrinsics.size() == 8) {
          vio_cuda::Calibration calibration;
          std::copy_n(intrinsics.data(), 8, calibration.k);
          std::vector<vio_cuda::Point> points;
          points.reserve(pointMap.size());
          for (const auto& lm : pointMap) {
            const Eigen::Vector4d p = T_CW1 * Eigen::Vector4d(lm.estimate.point);
            points.push_back({p.x(), p.y(), p.z(), p.w()});
          }
          projected = vio_cuda::project(points.data(), int(points.size()), calibration);
          if (projected) { LOG_FIRST_N(INFO, 1) << "CUDA RadTan projection active"; }
        }
      }
    }
#endif
    for (const auto& landmark : pointMap) {
      const LandmarkId landmarkId = landmark.id;
      if (linkedLandmarks.count(landmarkId)) continue;
      if(loopClosureLandmarksToUseExclusively) {
        if(!loopClosureLandmarksToUseExclusively->count(landmarkId)) {
          continue; // skip non-loop-closure points in this case
        }
      }
      // create landmark
      LandmarkToMatch landmarkToMatch;
      landmarkToMatch.is3d = false;

      // FoV check
      const Eigen::Vector4d hp_W = landmark.estimate.point;
      landmarkToMatch.p_W = hp_W.head<3>()/hp_W[3];
      const Eigen::Vector3d r_W = landmarkToMatch.p_W- T_WC1.r();
      const Eigen::Vector3d e_W = r_W.normalized();
      const double r = std::max(0.01, r_W.norm());

      Eigen::Vector2d kp;
#ifdef OKVIS_USE_HFNET
      const auto* pixel = projected ? projected + (&landmark - pointMap.data()) : nullptr;
      if (pixel && std::isfinite(pixel->u) && std::isfinite(pixel->v)) {
        kp << pixel->u, pixel->v;
      } else
#endif
      {
        const auto status = multiFrame->geometryAs<CAMERA_GEOMETRY>(im)
                              ->projectHomogeneous(T_CW1*hp_W, &kp);
        if (status == cameras::ProjectionStatus::Invalid ||
            status == cameras::ProjectionStatus::Behind) continue;
      }

      if (kp[0] < -reprThreshold)
        continue;
      if (kp[1] < -reprThreshold)
        continue;
      if (kp[0] > maxU)
        continue;
      if (kp[1] > maxV)
        continue;

      landmarkToMatch.projection = kp;

      // distinguish whether to consider as 3D point or not.
      const double quality = landmark.estimate.quality;

      // obtain map point descriptor, and do some pruning.
      std::array<double, numDescriptorsToKeep> bestScores{1.0, 1.0, 1.0};
      landmarkToMatch.descriptors = cv::Mat(
          int(numDescriptorsToKeep), descCols, descType, dataPtr);
      landmarkToMatch.e_W.resize(3,numDescriptorsToKeep);
      landmarkToMatch.r_W.resize(3,numDescriptorsToKeep);
      size_t storedRows = 0;
      for (size_t end = landmark.firstObservation + landmark.estimate.numObservations;
           end > landmark.firstObservation; --end) {
        const KeypointIdentifier& kid = observations[end - 1];
        ++observationVisits;

        // remove some descriptors that are unlikely to match
        const auto cameraKey = std::make_pair(StateId(kid.frameId), size_t(kid.cameraIndex));
        auto cameraPose = observationCameraPoses.find(cameraKey);
        if (cameraPose == observationCameraPoses.end()) {
          const kinematics::Transformation T_WS_old = estimator.pose(cameraKey.first);
          cameraPose = observationCameraPoses.emplace(
              cameraKey, T_WS_old * (*multiFrame->T_SC(kid.cameraIndex))).first;
        }
        const auto& T_WC_old = cameraPose->second;
        const Eigen::Vector3d r_W_old = landmarkToMatch.p_W - T_WC_old.r();

        // check if 3D
        if(!landmarkToMatch.is3d) {
          const Eigen::Vector3d r_close_W = r_W-(0.2/focalLength/quality*r_W_old);
          const double cosA = e_W.dot(r_close_W.normalized());
          if(cosA > cos(10.0/focalLength)) {
            landmarkToMatch.is3d = true;
          }
        }

        // over 35 degree viewpoint change
        const double cosViewpointChnage = e_W.dot(r_W_old.normalized());
        if(cosViewpointChnage < cos(0.6)
            && !loopClosureLandmarksToUseExclusively) {
          continue;
        }

        // scale change over 50%
        const double scaleChange = fabs(r-r_W_old.norm())/r;
        if((scaleChange > 0.5)
            && !loopClosureLandmarksToUseExclusively) {
          continue;
        }

        const double score = 0.5*(acos(cosViewpointChnage)/0.6+scaleChange/0.5);
        double worstScore = 0.0;
        size_t worstIdx = 0;
        // find location in buffer to write to
        for(size_t n=0; n<numDescriptorsToKeep; ++n) {
          if(bestScores[n] > worstScore) {
            worstScore = bestScores[n];
            worstIdx = n;
          }
        }
        // store if better
        if(score<bestScores[worstIdx]) {
          // copy over descriptors
          const MultiFramePtr oldFrame =
              estimator.multiFrame(StateId(kid.frameId));
          std::memcpy(
              landmarkToMatch.descriptors.data + descRowBytes * worstIdx,
              oldFrame->keypointDescriptor(
                  kid.cameraIndex, kid.keypointIndex), descRowBytes);

          // remember some other stuff for efficiency
          Eigen::Vector3d e_C;
          oldFrame->getBackProjection(kid.cameraIndex, kid.keypointIndex, e_C);
          landmarkToMatch.e_W.col(worstIdx) = T_WC_old.C()*e_C.normalized();
          landmarkToMatch.r_W.col(worstIdx) = T_WC_old.r();

          // remember which were used
          storedRows = std::max(storedRows, worstIdx + 1);
          bestScores[worstIdx] = score;
        }
      }

      // All observations can be pruned. In that case neither descriptors nor
      // rays have been written, so the next landmark can reuse this storage.
      if (!storedRows) continue;
      landmarkToMatch.descriptors = landmarkToMatch.descriptors.rowRange(0, int(storedRows));
      landmarkToMatch.e_W.conservativeResize(3, storedRows);
      landmarkToMatch.r_W.conservativeResize(3, storedRows);
      dataPtr += storedRows * descRowBytes;

      // check classification
      if (landmark.estimate.classification == 10 || landmark.estimate.classification == 11) {
        landmarkToMatch.ignore = true;
      }

      // insert
      landmarksToMatch[landmarkId] = std::move(landmarkToMatch);
    }
    descriptorTimer.stop();
    descriptorTime += timings.now() - descriptorStart;

    // multithreaded matching
    const auto matchStart = timings.now();
    TimerSwitchable matchingTimer("2.01.3 Match initialised map points");
    const size_t num_matching_threads = size_t(params.frontend.num_matching_threads);

    std::vector<double> distances(
        numKeypoints,
        descriptorMatchThreshold(briskMatchingThreshold_, params.frontend.hfnet_matching_threshold, useFloatDesc));
    std::vector<LandmarkId> lmIds(numKeypoints);
    AlignedVector<Eigen::Vector4d> hps_W(numKeypoints, Eigen::Vector4d::Zero());
    std::vector<size_t> ctrs(num_matching_threads);
    std::vector<double> reprErrors(num_matching_threads);

    matchingWorkerPool().runParallel(num_matching_threads, [&](size_t t) {
      matchToMapByThread<CAMERA_GEOMETRY>(
          t, num_matching_threads, estimator, params, currentFrameId,
          loopClosureLandmarksToUseExclusively, T_WS1, landmarksToMatch,
          numKeypoints, im, multiFrame, distances, lmIds, hps_W,
          ctrs, reprErrors);
    });
    for(size_t t = 0; t<num_matching_threads; ++t) {
      reprErr += reprErrors[t];
    }
    matchingTimer.stop();
    descriptorMatchTime += timings.now() - matchStart;

    // now insert observations
    const auto insertStart = timings.now();
    for(size_t k = 0; k < numKeypoints; ++k) {
      uint64_t previousId = multiFrame->landmarkId(im,k);
      if(lmIds[k].isInitialised()) {

        if(previousId && loopClosureLandmarksToUseExclusively) {
          // remove
          estimator.removeObservation(StateId(currentFrameId), im, k);
          oldIds.push_back(LandmarkId(previousId));
          newIds.push_back(lmIds[k]);
        }

        multiFrame->setLandmarkId(im, k, lmIds[k].value(), loopClosureLandmarksToUseExclusively
            ? FeatureAssociation::LoopClosure : FeatureAssociation::BriskMap);
        estimator.addObservation<CAMERA_GEOMETRY>(
              lmIds[k], StateId(currentFrameId), im, k);
        if (landmarksToMatch.at(lmIds[k]).ignore) {
          estimator.setObservationInformation(StateId(currentFrameId), im, k,
                                              Eigen::Matrix2d::Identity()*0.00001);
        }
        ctr++;
      }
    }
    initialisedInsertTime += timings.now() - insertStart;
  }
  record("map_prepare_descriptors", descriptorTime);
  record("map_match_initialised", descriptorMatchTime);
  record("map_insert_initialised", initialisedInsertTime);
  LOG_EVERY_N(INFO, 100) << "Backend map matching v2: landmarks=" << pointMap.size()
      << ", observation visits=" << observationVisits
      << ", cached observation camera poses=" << observationCameraPoses.size()
      << ", loop subset=" << bool(loopClosureLandmarksToUseExclusively);
  //OKVIS_ASSERT_TRUE(Exception, estimator.areLandmarksInFrontOfCameras(), "before ransac")
  TimerSwitchable refinementTimer("2.01.4 Initial pose refinement");
  reprErr /= double(params.frontend.num_matching_threads * params.nCameraSystem.numCameras());

  // remove outliers -- initialise pose only without IMU or when matching with large repr. err.
  MultiFramePtr multiFrame = estimator.multiFrame(StateId(currentFrameId));
  int numInitIter = 2;
  const bool ransacRemoveOutliers = true;
  bool runRansac = !params.imu.use;
  const double f = 0.5*(multiFrame->geometryAs<CAMERA_GEOMETRY>(0)->focalLengthU()
                        + multiFrame->geometryAs<CAMERA_GEOMETRY>(0)->focalLengthV());
  const double strictReprThreshold = 3.0 + f*0.006;
  if (reprErr > strictReprThreshold) {
    if (params.imu.use) {
      LOG(INFO) << "large reprojection error (" << reprErr << "): run RANSAC";
      runRansac = true;
    }
    numInitIter += 2;
  }
  // These steps can repeat during pose polishing or recovery.
  Duration inlierTime{}, poseSetupTime{}, poseSolveTime{}, outlierTime{}, newestSolveTime{};
  const auto countVisualInliers = [&](const kinematics::Transformation& T_WS_check) {
    const auto start = timings.now();
    int inliers = 0;
    for (size_t im = 0; im < multiFrame->numFrames(); ++im) {
      const kinematics::Transformation T_CiW = (T_WS_check * (*multiFrame->T_SC(im))).inverse();
      const auto camera = multiFrame->geometryAs<CAMERA_GEOMETRY>(im);
      for (size_t k = 0; k < multiFrame->numKeypoints(im); ++k) {
        const uint64_t lmId = multiFrame->landmarkId(im, k);
        if (!lmId) continue;
        Eigen::Vector2d pt, proj;
        Estimator::LandmarkEstimate lm;
        if (!multiFrame->getKeypoint(im, k, pt)
            || !estimator.getLandmarkEstimate(LandmarkId(lmId), lm))
          continue;
        if (camera->projectHomogeneous(T_CiW * Eigen::Vector4d(lm.point), &proj)
                == cameras::ProjectionStatus::Successful
            && (proj - pt).norm() <= 4.0) {
          ++inliers;
        }
      }
    }
    inlierTime += timings.now() - start;
    return inliers;
  };
  const auto pruneOutliers = [&] {
    const auto start = timings.now();
    const int remaining = removeOutliers<CAMERA_GEOMETRY>(estimator, params.nCameraSystem, multiFrame);
    outlierTime += timings.now() - start;
    return remaining;
  };

  bool secondRansac = false;
  bool firstRansacSuccess = false;
  kinematics::Transformation T_WS_ransac;
  int firstRansacInliers = 0;
  if(runRansac) {
    {
      auto stage = timings.measure("map_initial_ransac");
      firstRansacSuccess = runRansac3d2d(estimator, multiFrame->cameraSystem(), multiFrame,
                                         runRansac, ransacRemoveOutliers);
    }
    T_WS1 = estimator.pose(StateId(currentFrameId));
    if (firstRansacSuccess) {
      T_WS_ransac = T_WS1;
      firstRansacInliers = countVisualInliers(T_WS_ransac);
    } else {
      numInitIter += 4;
      secondRansac = true;
    }
  }

  const auto refinePoseOnly = [&](const kinematics::Transformation& initialPose,
                                  int maxIter,
                                  kinematics::Transformation* poseOut) {
    if (!poseOut) return false;
    const auto setupStart = timings.now();
    ceres::PoseManifold poseManifold;
    ::ceres::CauchyLoss loss(3.0);
    ceres::PoseParameterBlock pose(initialPose, currentFrameId);
    std::vector<std::shared_ptr<ceres::PoseParameterBlock>> extrinsics;
    std::map<uint64_t, std::shared_ptr<ceres::HomogeneousPointParameterBlock>> landmarks;
    std::vector<std::shared_ptr<ceres::ReprojectionError<CAMERA_GEOMETRY>>> errors;
    ::ceres::Problem::Options options;
    options.manifold_ownership = ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
    options.loss_function_ownership = ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
    options.cost_function_ownership = ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
    ::ceres::Problem problem(options);
    problem.AddParameterBlock(pose.parameters(), 7, &poseManifold);
    extrinsics.reserve(multiFrame->numFrames());
    for (size_t im = 0; im < multiFrame->numFrames(); ++im) {
      auto extrinsic = std::make_shared<ceres::PoseParameterBlock>(
          estimator.extrinsics(StateId(currentFrameId), im), im + 1);
      problem.AddParameterBlock(extrinsic->parameters(), 7, &poseManifold);
      problem.SetParameterBlockConstant(extrinsic->parameters());
      extrinsics.push_back(std::move(extrinsic));
    }
    size_t residualCount = 0;
    for (size_t im = 0; im < multiFrame->numFrames(); ++im) {
      const auto camera = multiFrame->geometryAs<CAMERA_GEOMETRY>(im);
      for (size_t k = 0; k < multiFrame->numKeypoints(im); ++k) {
        const uint64_t lmId = multiFrame->landmarkId(im, k);
        if (!lmId) continue;
        Estimator::LandmarkEstimate lm;
        if (!estimator.getLandmarkEstimate(LandmarkId(lmId), lm) || !lm.isInitialised) continue;
        const Eigen::Vector4d hp(lm.point);
        if (!hp.allFinite() || std::abs(hp[3]) < 1.0e-12) continue;
        Eigen::Vector2d pixel;
        double kpSize = 1.0;
        if (!multiFrame->getKeypoint(im, k, pixel) || !pixel.allFinite()
            || !multiFrame->getKeypointSize(im, k, kpSize) || !std::isfinite(kpSize)
            || kpSize <= 0.0) continue;
        double infoWeight = multiFrame->featureTrack(im, k).reprojectionInformation(kpSize);
        if (lm.classification == 10 || lm.classification == 11) infoWeight = 0.00001;
        auto& landmark = landmarks[lmId];
        if (!landmark) {
          landmark = std::make_shared<ceres::HomogeneousPointParameterBlock>(hp, lmId);
          problem.AddParameterBlock(landmark->parameters(), 4);
          problem.SetParameterBlockConstant(landmark->parameters());
        }
        auto error = std::make_shared<ceres::ReprojectionError<CAMERA_GEOMETRY>>(
            camera, im, pixel, infoWeight * Eigen::Matrix2d::Identity());
        problem.AddResidualBlock(error.get(), &loss, pose.parameters(),
                                 landmark->parameters(), extrinsics[im]->parameters());
        errors.push_back(std::move(error));
        ++residualCount;
      }
    }
    poseSetupTime += timings.now() - setupStart;
    if (residualCount < 12) return false;
    ::ceres::Solver::Options solverOptions;
    solverOptions.num_threads = 1;
    solverOptions.linear_solver_type = ::ceres::DENSE_QR;
    solverOptions.max_num_iterations = std::max(2, maxIter);
    if (params.estimator.enforce_realtime || !params.frontend.use_monocular_multiview ||
        multiFrame->numFrames() != 1) {
      solverOptions.max_solver_time_in_seconds = 0.004;
    }
    solverOptions.minimizer_progress_to_stdout = false;
    ::ceres::Solver::Summary summary;
    const auto solveStart = timings.now();
    ::ceres::Solve(solverOptions, &problem, &summary);
    poseSolveTime += timings.now() - solveStart;
    if (!summary.IsSolutionUsable() || !pose.estimate().T().allFinite()) return false;
    *poseOut = pose.estimate();
    return true;
  };

  // do optimisation
  std::vector<StateId> updatedStatesRealtime;
  const auto optimiseNewest = [&](int numIterations) {
    const auto start = timings.now();
    estimator.optimiseRealtimeGraph(numIterations, updatedStatesRealtime,
                                    params.estimator.realtime_num_threads, false, true, isInitialized_);
    newestSolveTime += timings.now() - start;
  };
  if(!loopClosureLandmarksToUseExclusively && ctr > 3) {
    bool fastRefined = false;
    if (isInitialized_ && ctr >= 15) {
      // Lightweight pose-only DENSE_QR solve avoids freezing/unfreezing all sliding-window
      // landmarks twice per frame; full-graph 3 Optimise still jointly refines velocity/bias/IMU/LiDAR.
      kinematics::Transformation refinedPose;
      if (refinePoseOnly(T_WS1, numInitIter + 2, &refinedPose)) {
        const int postOptInliers = countVisualInliers(refinedPose);
        if (firstRansacSuccess && firstRansacInliers >= 12
            && postOptInliers < std::max(12, firstRansacInliers / 2)) {
          estimator.setPose(StateId(currentFrameId), T_WS_ransac);
          pruneOutliers();
          T_WS1 = T_WS_ransac;
          fastRefined = true;
        } else if (postOptInliers >= 12) {
          estimator.setPose(StateId(currentFrameId), refinedPose);
          const int remaining = pruneOutliers();
          if (remaining < ctr && remaining >= 12) {
            kinematics::Transformation polishedPose;
            if (refinePoseOnly(refinedPose, 2, &polishedPose)
                && countVisualInliers(polishedPose) >= remaining) {
              estimator.setPose(StateId(currentFrameId), polishedPose);
            }
          }
          T_WS1 = estimator.pose(StateId(currentFrameId));
          fastRefined = true;
        }
      }
    }
    if (!fastRefined) {
      optimiseNewest(numInitIter);
      const kinematics::Transformation T_WS_opt = estimator.pose(StateId(currentFrameId));
      const int postOptInliers = firstRansacSuccess ? countVisualInliers(T_WS_opt) : 0;
      if (firstRansacSuccess && firstRansacInliers >= 12
          && postOptInliers < std::max(12, firstRansacInliers / 2)) {
        // Frozen previous states' IMU/LiDAR priors pulled the pose away from the GP3P visual
        // consensus. Keep the RANSAC pose and verified visual observations so the subsequent
        // full-window optimisation (with unfrozen velocity/bias) can jointly recover.
        estimator.setPose(StateId(currentFrameId), T_WS_ransac);
        pruneOutliers();
        T_WS1 = T_WS_ransac;
      } else {
        pruneOutliers();
        optimiseNewest(2);
        T_WS1 = estimator.pose(StateId(currentFrameId));
      }
    }
  }
  if (ctr <= 3 && isInitialized_) {
    secondRansac = true;
  }
  refinementTimer.stop();

  // now the non-initialised ones
  TimerSwitchable uninitialisedTimer("2.01.5 Match uninitialised map points");
  Duration immatureMatchTime{}, immatureInsertTime{};
  for (size_t im = 0; im < params.nCameraSystem.numCameras(); ++im) {
    // the current frame to match
    const MultiFramePtr multiFrame = estimator.multiFrame(StateId(currentFrameId));
    const size_t numKeypoints = multiFrame->numKeypoints(im);
    if(numKeypoints == 0) {
      continue; // no points -- bad!
    }

    // prepare landmarks as visible in this frame
    const auto& landmarksToMatch = landmarksToMatchVec[im];
    const kinematics::Transformation T_SC = *multiFrame->T_SC(im);
    const kinematics::Transformation T_WC1 = T_WS1 * T_SC;
    const kinematics::Transformation T_CW1 = T_WC1.inverse();

    // multithreaded matching
    const size_t num_matching_threads = size_t(params.frontend.num_matching_threads);

    std::vector<double> distances(numKeypoints, descriptorMatchThreshold(
        briskMatchingThreshold_, params.frontend.hfnet_matching_threshold,
        multiFrame->hasFloatDescriptors(im)));
    std::vector<LandmarkId> lmIds(numKeypoints);
    AlignedVector<Eigen::Vector4d> hps_W(numKeypoints, Eigen::Vector4d::Zero());
    std::vector<size_t> ctrs(num_matching_threads);

    const auto matchStart = timings.now();
    matchingWorkerPool().runParallel(num_matching_threads, [&](size_t t) {
      matchToMapByThreadUnitialised<CAMERA_GEOMETRY>(
          t, num_matching_threads, estimator, params, currentFrameId,
          loopClosureLandmarksToUseExclusively, T_WS1, landmarksToMatch,
          numKeypoints, im, multiFrame, distances, lmIds, hps_W, ctrs);
    });
    immatureMatchTime += timings.now() - matchStart;

    // now insert observations
    const auto insertStart = timings.now();
    for(size_t k = 0; k < numKeypoints; ++k) {
      uint64_t previousId = multiFrame->landmarkId(im,k);
      if(lmIds[k].isInitialised()) {

        if(previousId && loopClosureLandmarksToUseExclusively) {
          // remove
          estimator.removeObservation(StateId(currentFrameId), im, k);
          oldIds.push_back(LandmarkId(previousId));
          newIds.push_back(lmIds[k]);
        }

        // check bad reprojections into existing frames
        MapPoint2 mpt;
        estimator.getLandmark(lmIds[k], mpt);
        if (hps_W[k].norm() > 1.0e-22) {
          bool badReprojections = false;
          for (const auto &obs : mpt.observations) {
            Eigen::Vector2d ptp;
            Eigen::Vector2d pt;
            const auto &mf = estimator.multiFrame(StateId(obs.frameId));
            mf->getKeypoint(obs.cameraIndex, obs.keypointIndex, pt);
            const auto &cam = mf->geometryAs<CAMERA_GEOMETRY>(obs.cameraIndex);
            const kinematics::Transformation T_WS = estimator.pose(StateId(obs.frameId));
            const kinematics::Transformation T_SC = estimator.extrinsics(StateId(obs.frameId),
                                                                         obs.cameraIndex);
            //Eigen::Vector4d hpW = mpt.point;
            Eigen::Vector4d hpC = T_SC.inverse() * T_WS.inverse() * hps_W[k];
            auto s = cam->projectHomogeneous(hpC, &ptp);
            if (!(s == cameras::ProjectionStatus::Successful && (pt - ptp).norm() < 4.0)) {
              badReprojections = true;
              break;
            }
          }
          if (badReprojections) {
            continue;
          }
        }

        Eigen::Vector2d pt1;
        Eigen::Vector2d pt1p;
        multiFrame->getKeypoint(im, k, pt1);
        const auto &cam1 = multiFrame->geometryAs<CAMERA_GEOMETRY>(im);
        if (hps_W[k].norm() > 1.0e-22 && !estimator.isLandmarkInitialised(lmIds[k])) { //ugly
          // check current reprojection
          auto s1 = cam1->projectHomogeneous(T_WC1.inverse() * hps_W[k], &pt1p);
          if (!(s1 == cameras::ProjectionStatus::Successful && (pt1 - pt1p).norm() < 4.0)) {
            continue;
          }

          // accept and set position
          estimator.setLandmark(lmIds[k], hps_W[k], true);
        } else {
          auto s1 = cam1->projectHomogeneous(T_WC1.inverse() * Eigen::Vector4d(mpt.point), &pt1p);
          if (!(s1 == cameras::ProjectionStatus::Successful && (pt1 - pt1p).norm() < 4.0)) {
            continue;
          }
        }

        // accept and set observation
        multiFrame->setLandmarkId(im, k, lmIds[k].value(), loopClosureLandmarksToUseExclusively
            ? FeatureAssociation::LoopClosure : FeatureAssociation::BriskMap);
        estimator.addObservation<CAMERA_GEOMETRY>(
            lmIds[k], StateId(currentFrameId), im, k);
        if (landmarksToMatch.at(lmIds[k]).ignore) {
          estimator.setObservationInformation(StateId(currentFrameId), im, k,
                                              Eigen::Matrix2d::Identity()*0.00001);
        }
        ctr++;
      }
    }
    immatureInsertTime += timings.now() - insertStart;
  }
  //OKVIS_ASSERT_TRUE(Exception, estimator.areLandmarksInFrontOfCameras(), "after non-initialised match to map")
  uninitialisedTimer.stop();
  record("map_match_uninitialised", immatureMatchTime);
  record("map_verify_and_insert_uninitialised", immatureInsertTime);

  // merge landmarks, if loop-closure matching
  if(loopClosureLandmarksToUseExclusively) {
    estimator.mergeLandmarks(oldIds, newIds);
  }

  // final two steps optimisation
  if (secondRansac) {
    TimerSwitchable recoveryTimer("2.01.6 Recovery pose refinement");
    LOG(INFO) << "Running RANSAC also with uninitialised landmarks";
    bool ransacSuccess;
    {
      auto stage = timings.measure("map_recovery_ransac");
      ransacSuccess = runRansac3d2d(estimator, multiFrame->cameraSystem(), multiFrame,
                                     secondRansac, ransacRemoveOutliers);
    }
    T_WS1 = estimator.pose(StateId(currentFrameId));
    const kinematics::Transformation T_WS_secondRansac = T_WS1;
    const int secondRansacInliers = ransacSuccess ? countVisualInliers(T_WS_secondRansac) : 0;
    if (!ransacSuccess) {
      numInitIter += 4;
    }
    optimiseNewest(numInitIter);
    if (ransacSuccess && secondRansacInliers >= 12) {
      const int postRecoveryInliers = countVisualInliers(estimator.pose(StateId(currentFrameId)));
      if (postRecoveryInliers < std::max(12, secondRansacInliers / 2)) {
        estimator.setPose(StateId(currentFrameId), T_WS_secondRansac);
        T_WS1 = T_WS_secondRansac;
      }
    }
  }
  //OKVIS_ASSERT_TRUE(Exception, estimator.areLandmarksInFrontOfCameras(), "after match to map")

  record("map_count_inliers", inlierTime);
  record("map_pose_problem_setup", poseSetupTime);
  record("map_pose_solve", poseSolveTime);
  record("map_prune_outliers", outlierTime);
  record("map_optimise_newest_state", newestSolveTime);

  return ctr;
}

// Match a new multiframe to existing keyframes:
template <class CAMERA_GEOMETRY>
void Frontend::matchToMapByThread(
    size_t threadIdx, size_t numThreads, const Estimator &estimator,
    const okvis::ViParameters& params, const uint64_t currentFrameId,
    const std::set<LandmarkId>* loopClosureLandmarksToUseExclusively,
    const kinematics::Transformation& T_WS1,
    const AlignedMap<LandmarkId, LandmarkToMatch>& landmarksToMatch,
    size_t numKeypoints,
    size_t im, const MultiFramePtr&  multiFrame, std::vector<double>& distances,
    std::vector<LandmarkId>& lmIds, AlignedVector<Eigen::Vector4d>& hps_W,
    std::vector<size_t>& ctrs,
    std::vector<double>& reprErrors) const {

  const kinematics::Transformation T_SC = *multiFrame->T_SC(im);
  const kinematics::Transformation T_WC1 = T_WS1 * T_SC;
  const kinematics::Transformation T_CW1 = T_WC1.inverse();

  const double f = 0.5*(multiFrame->geometryAs<CAMERA_GEOMETRY>(im)->focalLengthU()
                   + multiFrame->geometryAs<CAMERA_GEOMETRY>(im)->focalLengthV());

  const double reprojectionThreshold = params.imu.use ? 3.0+f*0.06 : 3.0+f*0.34;
  const double reprojectionThresholdSq = reprojectionThreshold * reprojectionThreshold;

  ctrs[threadIdx] = 0;

  // go through all landmarks
  const size_t segment = numKeypoints/numThreads;
  const size_t startK = segment*threadIdx;
  const size_t endK = threadIdx+1 == numThreads ? numKeypoints : startK + segment;
  const uchar* ddata = multiFrame->keypointDescriptor(im, 0);
  Eigen::Matrix2Xd keypoints(2,numKeypoints);
  std::vector<bool> use(numKeypoints, true);
  for(size_t k = startK; k < endK; k++) {
    Eigen::Vector2d keypoint;
    multiFrame->getKeypoint(im, k, keypoint);
    keypoints.col(k) = keypoint;
    const uint64_t previousId = multiFrame->landmarkId(im,k);
    if (!loopClosureLandmarksToUseExclusively && params.frontend.use_temporal_tracking
        && multiFrame->featureTrack(im, k).reserved(params.frontend.track_min_length)) {
      use[k] = false;
      continue;
    }
    if(previousId&&!loopClosureLandmarksToUseExclusively) {
      use[k] = false; // I don't remember why this could happen -- just being paranoid.
      continue; // already matched
    }
  }
  const bool useFloatDesc = multiFrame->hasFloatDescriptors(im);
  const size_t descRowBytes = descriptorRowBytes(useFloatDesc);
  const size_t spanK = endK > startK ? (endK - startK) : 0;
  std::vector<double> secondBest(spanK, 1e9);
  std::vector<double> bestRepr(spanK, 0.0);
  const double initialMaxDist = spanK > 0 ? distances[startK] : 1e9;
  bool matched = false;
#ifdef OKVIS_USE_HFNET
  if (useFloatDesc && numThreads == 1 && landmarksToMatch.size() >= 64 &&
      vio_cuda::enabled("OKVIS_CUDA_MAP")) {
    std::vector<vio_cuda::Pixel> keys(numKeypoints);
    for (size_t k = 0; k < numKeypoints; ++k)
      keys[k] = {use[k] ? keypoints(0, k) : NAN, keypoints(1, k)};
    std::vector<LandmarkId> ids;
    std::vector<vio_cuda::Landmark> map;
    std::vector<float> train;
    train.reserve(3 * landmarksToMatch.size() * kHfNetDescriptorDim);
    int rows = 0;
    for (const auto& [id, lm] : landmarksToMatch) {
      if (!lm.is3d || (loopClosureLandmarksToUseExclusively &&
                       !loopClosureLandmarksToUseExclusively->count(id))) continue;
      const auto& d = lm.descriptors;
      if (d.step[0] != descRowBytes) {
        map.clear();
        break;
      }
      const int first = rows;
      const auto* values = d.ptr<float>();
      train.insert(train.end(), values, values + d.total());
      map.push_back({{lm.projection.x(), lm.projection.y()}, first, d.rows});
      rows += d.rows;
      ids.push_back(id);
    }
    if (!map.empty()) {
      const auto* result = vio_cuda::search(keys.data(), reinterpret_cast<const float*>(ddata),
          int(numKeypoints), map.data(), int(map.size()), train.data(),
          rows, reprojectionThresholdSq, initialMaxDist);
      if (result) {
        LOG_FIRST_N(INFO, 1) << "CUDA map descriptor search active";
        matched = true;
        for (size_t k = 0; k < numKeypoints; ++k) {
          if (result[k].index < 0) continue;
          distances[k] = result[k].best;
          lmIds[k] = ids.at(result[k].index);
          bestRepr[k] = result[k].reprojection;
          secondBest[k] = result[k].second;
        }
      }
    }
  }
#endif
  if (!matched) {
    for(auto it = landmarksToMatch.begin(); it != landmarksToMatch.end(); ++it) {

      if(!it->second.is3d) {
        continue;
      }

      if(loopClosureLandmarksToUseExclusively) {
        if(!loopClosureLandmarksToUseExclusively->count(it->first)) {
          continue; // skip non-loop-closure points in this case
        }
      }

      // match all present descriptors
      const Eigen::Vector2d projection = it->second.projection;
      for(size_t k = startK; k < endK; k++) {

        if(!use[k]) {
          continue;
        }

        // also check image distance, unless tracking lost.
        const Eigen::Vector2d reprDist = projection - keypoints.col(k);
        const double reprDistSq = reprDist.dot(reprDist);
        if (reprDistSq > reprojectionThresholdSq) {
          continue;
        }

        const uchar* descriptorK = ddata + k * descRowBytes;
        double lmMinDist = 1e9;
        for(int d = 0; d<it->second.descriptors.rows; ++d) {
          const double dist = descriptorMatchMetric(
              descriptorK,
              it->second.descriptors.ptr(d), useFloatDesc);
          if(dist < lmMinDist) {
            lmMinDist = dist;
          }
        }
        const size_t localIdx = k - startK;
        if(lmMinDist < distances[k]) {
          if (lmIds[k].isInitialised() && distances[k] < secondBest[localIdx]) {
            secondBest[localIdx] = distances[k];
          }
          distances[k] = lmMinDist;
          lmIds[k] = it->first;
          bestRepr[localIdx] = std::sqrt(reprDistSq);
        } else if (lmMinDist < secondBest[localIdx]) {
          secondBest[localIdx] = lmMinDist;
        }
      }
    }
  }
  // Apply Lowe's ratio test for HFNet float32 descriptors to suppress repetitive-texture outliers.
  constexpr double kHfNetRatioSq = 0.85 * 0.85;
  for (size_t k = startK; k < endK; ++k) {
    if (!lmIds[k].isInitialised()) continue;
    const size_t localIdx = k - startK;
    if (useFloatDesc && secondBest[localIdx] < initialMaxDist
        && distances[k] >= kHfNetRatioSq * secondBest[localIdx]) {
      lmIds[k] = LandmarkId();
      continue;
    }
    ctrs[threadIdx]++;
    reprErrors[threadIdx] += bestRepr[localIdx];
  }
  if (ctrs[threadIdx] > 0) {
    reprErrors[threadIdx] /= double(ctrs[threadIdx]);
  }
}

// Match a new multiframe to existing keyframes:
template <class CAMERA_GEOMETRY>
void Frontend::matchToMapByThreadUnitialised(
    size_t threadIdx, size_t numThreads, const Estimator &estimator,
    const okvis::ViParameters& params, const uint64_t currentFrameId,
    const std::set<LandmarkId>* loopClosureLandmarksToUseExclusively,
    const kinematics::Transformation& T_WS1,
    const AlignedMap<LandmarkId, LandmarkToMatch>& landmarksToMatch,
    size_t numKeypoints,
    size_t im, const MultiFramePtr&  multiFrame, std::vector<double>& distances,
    std::vector<LandmarkId>& lmIds, AlignedVector<Eigen::Vector4d>& hps_W,
    std::vector<size_t>& ctrs) const {

  const kinematics::Transformation T_SC = *multiFrame->T_SC(im);
  const kinematics::Transformation T_WC1 = T_WS1 * T_SC;
  const kinematics::Transformation T_CW1 = T_WC1.inverse();

  ctrs[threadIdx] = 0;

  const double focalLength =
      0.5*(multiFrame->geometryAs<CAMERA_GEOMETRY>(im)->focalLengthU()
      + multiFrame->geometryAs<CAMERA_GEOMETRY>(im)->focalLengthV());

  // go through all landmarks
  const size_t segment = numKeypoints/numThreads;
  const size_t startK = segment*threadIdx;
  const size_t endK = threadIdx+1 == numThreads ? numKeypoints : startK + segment;
  const uchar* ddata = multiFrame->keypointDescriptor(im, 0);
  Eigen::Matrix3Xd e_Ws(3,numKeypoints);
  std::vector<uint64_t> previousIds(numKeypoints,0);
  std::vector<bool> use(numKeypoints,false);
  for(size_t k = startK; k < endK; k++) {
    Eigen::Vector3d e1_C;
    if(multiFrame->getBackProjection(im, k, e1_C)){
      const Eigen::Vector3d e1_W = T_WC1.C()*e1_C.normalized();
      e_Ws.col(k) = e1_W;
      const uint64_t previousId = multiFrame->landmarkId(im,k);
      previousIds[k] = previousId;
      if (!loopClosureLandmarksToUseExclusively && params.frontend.use_temporal_tracking
          && multiFrame->featureTrack(im, k).reserved(params.frontend.track_min_length)) continue;
      if(previousId&&!loopClosureLandmarksToUseExclusively) {
        continue; // already matched
      }
      use[k] = true;
    }
  }
  const double sigma = 1.0/focalLength;
  const double cos6Sigma = cos(6.0*sigma);
  for(auto it = landmarksToMatch.begin(); it != landmarksToMatch.end(); ++it) {

    if(it->second.is3d) {
      continue;
    }

    if(loopClosureLandmarksToUseExclusively) {
      if(!loopClosureLandmarksToUseExclusively->count(it->first)) {
        continue; // skip non-loop-closure points in this case
      }
    }

    // match all present descriptors
    for(size_t k = startK; k < endK; k++) {

      if(!use[k]) {
        continue;
      }

      // also check epipolar distance (later)
      const Eigen::Vector3d e1_W=e_Ws.col(k);
      const bool useFloatDesc = multiFrame->hasFloatDescriptors(im);
      const size_t descRowBytes = descriptorRowBytes(useFloatDesc);
      const uchar* descriptorK = ddata + k * descRowBytes;
      for(int d = 0; d<it->second.descriptors.rows; ++d) {
        const double dist = descriptorMatchMetric(
            descriptorK, it->second.descriptors.ptr(d), useFloatDesc);

        if(dist < distances[k]) {

          // epipolar distance check
          const Eigen::Vector3d e0_W = it->second.e_W.col(d);
          const Eigen::Vector3d r0_W = it->second.r_W.col(d);

          if(e0_W.dot(e1_W)<cos6Sigma) { // otherwise parallel... will be OK.
            const Eigen::Vector3d et_W = (T_WC1.r() - r0_W).normalized();
            const Eigen::Vector3d n0_W = e0_W.cross(et_W).normalized();
            const Eigen::Vector3d n1_W = e1_W.cross(et_W).normalized();
            if((n0_W.dot(n1_W) < cos6Sigma)) {
              continue; // not in epipolar plane
            }
            if((e0_W.cross(e1_W)).dot((n0_W + n0_W).normalized())>0.0) {
              continue; // divergent rays
            }
          }

          // try triangulation
          bool isValid = false;
          bool isParallel = false;
          Eigen::Vector4d hp_W = triangulation::triangulateFast(
              r0_W, e0_W, T_WC1.r(), e1_W, sigma, isValid, isParallel);

          if(!isValid) {
            continue;
          }

          // check if too close (out of focus)
          const Eigen::Vector3d p_W = hp_W.head<3>()/hp_W[3];
          if((p_W-r0_W).norm() < 0.2) {
            isValid = false;
          }
          if((p_W-T_WC1.r()).norm() < 0.2) {
            isValid = false;
          }
          if(!isValid) {
            continue;
          }

          if(it->first.value()==previousIds[k]) {
            ctrs[threadIdx]++; // still counts, already correct match...
            break; // the match is already done...
          }

          distances[k] = dist;
          lmIds[k] = it->first;
          ctrs[threadIdx]++;
          // A better parallel match must not inherit the previous candidate's point.
          if (isParallel) hps_W[k].setZero();
          else hps_W[k] = hp_W;
        }
      }
    }
  }
}

/// \brief Temporary match info storage.
struct MatchInfo {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  Eigen::Vector4d hp_W; ///< 3D point.
  size_t k1 = 0; ///< Match idx.
  bool matching = false; ///< Does it match?
  bool initialisable = false; ///< Initialisable?
  double quality = 0.0; ///< 3D quality.
};

#include "FrontendTemporal.hpp"

template <class CAMERA_GEOMETRY>
int Frontend::matchMotionStereo(Estimator& estimator, const ViParameters &params,
                                 const uint64_t currentFrameId, bool& rotationOnly,
                                 timing::FrameTimings& timings) {
  if (params.frontend.use_temporal_tracking)
    return matchTemporalTracks<CAMERA_GEOMETRY>(estimator, params, currentFrameId,
                                                rotationOnly, timings);
  int retCtr = 0;
  rotationOnly = true;

  kinematics::Transformation T_WS1 = estimator.pose(StateId(currentFrameId));

  // find close frames
  TimerSwitchable matchMotionStereoTimer2("2.02.1 match motion stereo: prepare");
  std::set<StateId> allFrames;
  allFrames.insert(estimator.keyFrames().begin(), estimator.keyFrames().end());
  allFrames.insert(estimator.imuFrames().begin(), estimator.imuFrames().end());
  for(const auto & id : estimator.imuFrames()) {
    if(!estimator.isKeyframe(id)) {
      allFrames.erase(id);
    }
  }
  StateId previousFrameId = estimator.stateIdByAge(1);
  std::vector<std::pair<double, StateId>> overlaps;
  for(auto & id : allFrames) {
    if(id == previousFrameId) {
      overlaps.push_back(std::pair<double, StateId>(1.0, id));
      continue;
    }
    const double overlap = estimator.overlapFraction(
          estimator.multiFrame(previousFrameId),estimator.multiFrame(id));
    overlaps.push_back(std::pair<double, StateId>(overlap, id));
  }
  std::sort(overlaps.begin(), overlaps.end());
  std::vector<StateId> matchFrameIds;

  for(size_t i=0; i<overlaps.size(); ++i) {
    if(overlaps[overlaps.size()-i-1].first <= 1.0e-8) break;
    matchFrameIds.push_back(overlaps[overlaps.size()-i-1].second);
  }

  matchMotionStereoTimer2.stop();

  kinematics::Transformation T_WS0;
  bool firstFrame = true;
  for (auto olderFrameId : matchFrameIds) {
    T_WS0 = estimator.pose(olderFrameId);
    for (size_t im = 0; im < params.nCameraSystem.numCameras(); ++im) {
      const kinematics::Transformation T_SC0 = estimator.extrinsics(StateId(olderFrameId), im);
      const kinematics::Transformation T_SC1 = estimator.extrinsics(StateId(currentFrameId), im);
      const kinematics::Transformation T_WC0 = T_WS0 * T_SC0;
      const kinematics::Transformation T_WC1 = T_WS1 * T_SC1;
      // match
      MultiFramePtr multiFrame0 = estimator.multiFrame(olderFrameId);
      MultiFramePtr multiFrame1 = estimator.multiFrame(StateId(currentFrameId));
      const size_t k0Size = multiFrame0->numKeypoints(im);
      const size_t k1Size = multiFrame1->numKeypoints(im);
      const auto camera = multiFrame0->geometryAs<CAMERA_GEOMETRY>(im);
      const double f0 = 0.5* (camera->focalLengthU() + camera->focalLengthV());

      // preprocess matchable set, get descriptors close in memory
      const bool useFloatDesc = multiFrame0->hasFloatDescriptors(im) && multiFrame1->hasFloatDescriptors(im);
      const size_t descRowBytes = descriptorRowBytes(useFloatDesc);
      const int descCols = descriptorMatCols(useFloatDesc);
      const int descType = descriptorMatType(useFloatDesc);
      std::vector<size_t> k1s;
      k1s.reserve(k1Size);
      cv::Mat desc1(int(k1Size), descCols, descType);
      for(size_t k1 = 0; k1 < k1Size; ++k1) {
        const uint64_t id1 = multiFrame1->landmarkId(im, k1);
        if(id1) {
          continue; // already matched
        }
        std::memcpy(
            desc1.ptr(int(k1s.size())),
            multiFrame1->keypointDescriptor(im, k1), descRowBytes);
        k1s.push_back(k1);
      }
      desc1 = desc1(cv::Rect(0, 0, descCols, int(k1s.size())));

      AlignedVector<MatchInfo> matchInfos(k0Size);

      matchingWorkerPool().runParallel(size_t(params.frontend.num_matching_threads), [&](size_t t) {
        for(size_t k0 = t; k0 < k0Size; k0 += size_t(params.frontend.num_matching_threads)) {
          uint64_t id0 = multiFrame0->landmarkId(im, k0);
          if(id0) {
            if(!estimator.isLandmarkAdded(LandmarkId(id0))) {
              continue; // weird
            }
            if(estimator.isLandmarkInitialised(LandmarkId(id0))) {
              continue; // already matched
            }
          }

          double distances = descriptorMatchThreshold(
              briskMatchingThreshold_, params.frontend.hfnet_matching_threshold, useFloatDesc);
          bool initialisable = false;
          double quality = 0.0;
          Eigen::Vector4d hps_W(0,0,0,0);
          size_t k1_max=1000;

          // pre-fetch frame 0 stuff
          const uchar* d0 = multiFrame0->keypointDescriptor(im, k0);
          double size0;
          multiFrame0->getKeypointSize(im, k0, size0);
          Eigen::Vector2d pt0;
          multiFrame0->getKeypoint(im, k0, pt0);
          Eigen::Vector3d e0_C;
          if(!multiFrame0->getBackProjection(im, k0, e0_C)) continue;
          const Eigen::Vector3d e0_W = (T_WC0.C()*e0_C).normalized();
          const double sigma = size0/f0 * 0.125;

          if(estimator.isObserved(KeypointIdentifier{olderFrameId.value(), im, k0})) {
            continue; // already matched
          }

          for(size_t kk = 0; kk < k1s.size(); ++kk) {
            const size_t k1 = k1s[kk];
            const double dist = descriptorMatchMetric(
                d0, desc1.ptr(int(kk)), useFloatDesc);
            if(dist < distances) {
              // it's a match!

              // triangulate
              bool isValid = false;
              bool isParallel = false;
              Eigen::Vector3d e1_C;
              if(!multiFrame1->getBackProjection(im, k1, e1_C)) continue;
              const Eigen::Vector3d e1_W = (T_WC1.C()*e1_C).normalized();
              if(e0_W.dot(e1_W) < 0.5) continue;

              Eigen::Vector4d hp_W = triangulation::triangulateFast(
                    T_WC0.r(), e0_W, T_WC1.r(), e1_W, sigma, isValid, isParallel);

              if(!isValid) {
                continue;
              }

              // check if too close (out of focus)
              const Eigen::Vector4d hp_C0 = (T_WC0.inverse()*hp_W);
              const Eigen::Vector4d hp_C1 = (T_WC1.inverse()*hp_W);

              if(e0_W.transpose()*e1_W < 0.8) {
                isValid = false;
              }

              hp_W = hp_W/hp_W[3];
              if(hp_C0[2]/hp_C0[3] < 0.2) {
                isValid = false;
              }
              if(hp_C1[2]/hp_C1[3] < 0.2) {
                isValid = false;
              }

              // remember
              if(/*dist<distances && */isValid) {
                k1_max = k1;
                distances=dist;
                quality = acos((hp_W.head<3>()-T_WC0.r()).normalized()
                               .dot((hp_W.head<3>()-T_WC1.r()).normalized()));
                hps_W = hp_W;
                initialisable = !isParallel;
              }
            }
          }

          // add observations and initialise
          if(distances < briskMatchingThreshold_) {
            Eigen::Vector2d pt1p;
            Eigen::Vector2d pt1;
            multiFrame1->getKeypoint(im, k1_max, pt1);
            auto s1 = camera->projectHomogeneous(T_WC1.inverse()*hps_W, &pt1p);
            if(s1 == cameras::ProjectionStatus::Successful && (pt1-pt1p).norm()<4.0) {
              matchInfos[k0] = MatchInfo{hps_W, k1_max, true, initialisable, quality};
            }
          }
        }
      });

      // finally insert the actual matches
      for(size_t k0=0; k0<k0Size; ++k0) {
        const MatchInfo & mInfo = matchInfos.at(k0);
        uint64_t id0 = multiFrame0->landmarkId(im, k0);
        if(!mInfo.matching) {
          continue;
        }

        if(id0) {
          if(estimator.isLandmarkInitialised(LandmarkId(id0))) {
            continue; // already matched
          }
          if(!estimator.isLandmarkAdded(LandmarkId(id0))) {
            continue; // weird!
          }
        }
        if(estimator.isObserved(KeypointIdentifier{olderFrameId.value(), im, k0})) {
          continue; // already matched
        }

        const uint64_t id1 = multiFrame1->landmarkId(im, mInfo.k1);
        if(id1) {
          continue; // already matched
        }

        if(id0){
          MapPoint2 lm;
          estimator.getLandmark(LandmarkId(id0), lm);
          if(lm.quality<mInfo.quality) {
            estimator.setLandmark(LandmarkId(id0), mInfo.hp_W, mInfo.initialisable);
          }
        } else {
          id0 = estimator.addLandmark(mInfo.hp_W, mInfo.initialisable).value();
          multiFrame0->setLandmarkId(im, k0, id0, FeatureAssociation::MotionStereo);
          OKVIS_ASSERT_TRUE_DBG(Exception, estimator.isLandmarkAdded(LandmarkId(id0)),
                              id0<<" not added, bug")
          estimator.addObservation<CAMERA_GEOMETRY>(LandmarkId(id0), StateId(olderFrameId), im, k0);
        }

        multiFrame1->setLandmarkId(im, mInfo.k1, id0, FeatureAssociation::MotionStereo);
        estimator.addObservation<CAMERA_GEOMETRY>(
              LandmarkId(id0), StateId(currentFrameId), im, mInfo.k1);
        retCtr++;
      }
    }

    bool rotationOnly_tmp = false;
    static const bool removeOutliers = true;

    // do RANSAC 2D2D for initialization only
    const bool initialisePose =  (!isInitialized_);
    if(!isInitialized_) {
      runRansac2d2d(estimator, params, currentFrameId, olderFrameId.value(), initialisePose,
                    removeOutliers, rotationOnly_tmp);
    }

    if (firstFrame) {
      rotationOnly = rotationOnly_tmp;
      firstFrame = false;
    }
  }

  return retCtr;
}

// Match the frames inside the multiframe to each other to initialise new landmarks.
template <class CAMERA_GEOMETRY>
void Frontend::matchStereo(Estimator &estimator, std::shared_ptr<okvis::MultiFrame> multiFrame,
                           const okvis::ViParameters& params, bool asKeyframe) {
  const size_t camNumber = multiFrame->numFrames();
  const uint64_t mfId = multiFrame->id();

  // needed later:
  kinematics::Transformation T_WS = estimator.pose(StateId(mfId));

  for (size_t im0 = 0; im0 < camNumber; im0++) {
    const kinematics::Transformation T_SC0 = *multiFrame->T_SC(im0);

    for (size_t im1 = im0 + 1; im1 < camNumber; im1++) {
      // first, check the possibility for overlap
      // FIXME: implement this in the Multiframe...!!

      // check overlap
      if (!multiFrame->hasOverlap(im0, im1)) {
        continue;
      }

      // useful later:
      const kinematics::Transformation T_SC1 = *multiFrame->T_SC(im1);
      const kinematics::Transformation T_WC0 = T_WS * T_SC0;
      const kinematics::Transformation T_WC1 = T_WS * T_SC1;

      {
        // match
        MultiFramePtr multiFrame = estimator.multiFrame(StateId(mfId));
        const size_t k0Size = multiFrame->numKeypoints(im0);
        const size_t k1Size = multiFrame->numKeypoints(im1);
        const auto camera0 = multiFrame->geometryAs<CAMERA_GEOMETRY>(im0);
        const auto camera1 = multiFrame->geometryAs<CAMERA_GEOMETRY>(im1);
        const double f0 = 0.5* (camera0->focalLengthU() + camera0->focalLengthV());
        const double f1 = 0.5* (camera1->focalLengthU() + camera1->focalLengthV());
        // VINS stereo: cam0/cam1 correspondences come from left-right LK (shared track
        // IDs) instead of BRISK descriptor matching. Other camera pairs keep BRISK.
        const bool lkPair = im0 == 0 && im1 == 1
            && stereoTrackingPair(params.frontend, *multiFrame);
        std::map<uint64_t, size_t> rightByTrack;
        if (lkPair)
          for (size_t k1 = 0; k1 < k1Size; ++k1)
            if (const uint64_t track = multiFrame->featureTrack(im1, k1).id)
              rightByTrack.emplace(track, k1);

        // Triangulate one candidate correspondence with the original OKVIS checks.
        const auto triangulatePair = [&](size_t k0, size_t k1, Eigen::Vector4d& hp_out,
                                         bool& initialisableOut) {
          double size0, size1;
          multiFrame->getKeypointSize(im0, k0, size0);
          multiFrame->getKeypointSize(im1, k1, size1);
          const double sigma = std::max(size0/f0, size1/f1) * 0.125;

          // triangulate
          bool isValid = false;
          bool isParallel = false;
          Eigen::Vector3d e0_C, e1_C;
          if(!multiFrame->getBackProjection(im0, k0, e0_C)) return false;
          if(!multiFrame->getBackProjection(im1, k1, e1_C)) return false;
          Eigen::Vector3d e0_W = (T_WC0.C()*e0_C).normalized();
          Eigen::Vector3d e1_W = (T_WC1.C()*e1_C).normalized();
          Eigen::Vector4d hp_W = triangulation::triangulateFast(
                T_WC0.r(), e0_W, T_WC1.r(), e1_W, sigma, isValid, isParallel);
          if (!isValid || !hp_W.allFinite() || std::abs(hp_W[3]) < 1.e-12) return false;

          // check if too close
          const Eigen::Vector4d hp_C0 = (T_WC0.inverse()*hp_W);
          const Eigen::Vector4d hp_C1 = (T_WC1.inverse()*hp_W);

          hp_W = hp_W/hp_W[3];

          if(hp_C0[2]/hp_C0[3] < 0.1) {
            isValid = false;
          }
          if(hp_C1[2]/hp_C1[3] <  0.1) {
            isValid = false;
          }

          if(e0_W.transpose()*e1_W < 0.8) {
            isValid = false;
          }
          if (isValid) {
            hp_out = hp_W;
            initialisableOut = !isParallel;
          }
          return isValid;
        };

        for(size_t k0 = 0; k0 < k0Size; ++k0) {
          if (params.frontend.use_temporal_tracking
              && multiFrame->featureTrack(im0, k0).reserved(params.frontend.track_min_length)) continue;

          bool initialisable=  false;
          Eigen::Vector4d hps_W;
          size_t k1_match = 0;
          bool matched = false;

          if (lkPair) {
            const auto right = rightByTrack.find(multiFrame->featureTrack(im0, k0).id);
            if (multiFrame->featureTrack(im0, k0).id && right != rightByTrack.end()
                && triangulatePair(k0, right->second, hps_W, initialisable)) {
              k1_match = right->second;
              matched = true;
            }
          } else {
            const bool useFloatDesc = multiFrame->hasFloatDescriptors(im0) && multiFrame->hasFloatDescriptors(im1);
            double distances = descriptorMatchThreshold(
                briskMatchingThreshold_, params.frontend.hfnet_matching_threshold, useFloatDesc);
            for(size_t k1 = 0; k1 < k1Size; ++k1) {
              if (params.frontend.use_temporal_tracking
                  && multiFrame->featureTrack(im1, k1).reserved(params.frontend.track_min_length)) continue;
              const double dist = descriptorMatchMetric(
                  multiFrame->keypointDescriptor(im0, k0),
                  multiFrame->keypointDescriptor(im1, k1), useFloatDesc);
              if(dist < distances && triangulatePair(k0, k1, hps_W, initialisable)) {
                // it's a match!
                distances = dist;
                k1_match = k1;
                matched = true;
              }
            }
          }

          if(matched) {
            Eigen::Vector2d pt0, pt1;
            multiFrame->getKeypoint(im0, k0, pt0);
            multiFrame->getKeypoint(im1, k1_match, pt1);
            uint64_t lmId = 0;
            const uint64_t id0 = multiFrame->landmarkId(im0, k0); // may change!!
            uint64_t id1 = multiFrame->landmarkId(im1, k1_match);
            bool add0 = false;
            bool add1 = false;
            if(id0 && id1) {
              if (id0 != id1) {
                estimator.mergeLandmark(LandmarkId(id1), LandmarkId(id0));
                id1 = id0;
              }
              if(!estimator.isLandmarkInitialised(LandmarkId(id0))) {
                // only re-assess initialisation
                if(initialisable) {
                  //estimator.setLandmarkInitialized(id0, initialiseable);
                  estimator.setLandmark(LandmarkId(id0), hps_W, true); /// \todo check true
                }
              } // else we do nothing, because already initialised and matched.
            } else if(id1) {
              // only add observation into frame0
              lmId = id1;
              add0 = true;

            } else if(id0) {
              // only add observation into frame1
              lmId = id0;
              add1 = true;
            } else {
              if(!asKeyframe){
                continue; // we don't want to create new stuff from non-keyframes
              }
              add0 = true;
              add1 = true;
              // need new point

              lmId = estimator.addLandmark(hps_W, initialisable).value();
              OKVIS_ASSERT_TRUE_DBG(
                  Exception, estimator.isLandmarkAdded(LandmarkId(lmId)),
                  lmId<<" not added, bug")
            }
            if(add0) {
              // verify (again, because landmark may not have been reset)
              Eigen::Vector2d pt0p;
              MapPoint2 mapPoint;
              estimator.getLandmark(LandmarkId(lmId), mapPoint);
              Eigen::Vector4d hp_eff_W = mapPoint.point;
              auto s0 = camera0->projectHomogeneous(T_WC0.inverse()*hp_eff_W, &pt0p);
              if(s0 == cameras::ProjectionStatus::Successful && (pt0-pt0p).norm()<4.0) {
                // safe to add.
                multiFrame->setLandmarkId(im0, k0, lmId, FeatureAssociation::Stereo);
                estimator.addObservation<CAMERA_GEOMETRY>(LandmarkId(lmId), StateId(mfId), im0, k0);
              }
            }
            if(add1) {
              // verify (again, because landmark may not have been reset)
              Eigen::Vector2d pt1p;
              MapPoint2 mapPoint;
              estimator.getLandmark(LandmarkId(lmId), mapPoint);
              Eigen::Vector4d hp_eff_W = mapPoint.point;
              auto s1 = camera1->projectHomogeneous(T_WC1.inverse()*hp_eff_W, &pt1p);
              if(s1 == cameras::ProjectionStatus::Successful && (pt1-pt1p).norm()<4.0) {
                multiFrame->setLandmarkId(im1, k1_match, lmId, FeatureAssociation::Stereo);
                estimator.addObservation<CAMERA_GEOMETRY>(
                  LandmarkId(lmId), StateId(mfId), im1, k1_match);
              }
            }
          }
        }
      }
    }
  }

  // TODO: for more than 2 cameras check that there were no duplications!

  // TODO: ensure 1-1 matching.
}
template<class CAMERA_GEOMETRY>
int Frontend::removeOutliers(Estimator &estimator,
                             const okvis::cameras::NCameraSystem &nCameraSystem,
                             std::shared_ptr<okvis::MultiFrame> currentFrame)
{
  const size_t camNumber = currentFrame->numFrames();
  const uint64_t mfId = currentFrame->id();

  // needed later:
  kinematics::Transformation T_WS = estimator.pose(StateId(mfId));

  int ctr = 0;

  for (size_t im = 0; im < camNumber; im++) {
    const kinematics::Transformation T_SC = *currentFrame->T_SC(im);
    const kinematics::Transformation T_WCi = T_WS * T_SC;
    const kinematics::Transformation T_CiW = T_WCi.inverse();
    const size_t kSize = currentFrame->numKeypoints(im);
    for (size_t k = 0; k < kSize; ++k) {
      uint64_t lmId = currentFrame->landmarkId(im, k);
      if (lmId) {
        Eigen::Vector2d pt, proj;
        if (currentFrame->getKeypoint(im, k, pt)) {
          //Eigen::Vector3d e_Ci;
          //if (currentFrame->getBackProjection(im, k, e_Ci)) {
          Estimator::LandmarkEstimate lm;
          if (estimator.getLandmarkEstimate(LandmarkId(lmId), lm)) {
            bool remove = false;
            const Eigen::Vector4d hp_W = lm.point;
            Eigen::Vector4d hp_Ci = T_CiW * hp_W;
            const auto camera = currentFrame->geometryAs<CAMERA_GEOMETRY>(im);
            if (cameras::ProjectionStatus::Successful == camera->projectHomogeneous(hp_Ci, &proj)) {
              if ((proj - pt).norm() > 4.0) {
                remove = true;
              }
            } else {
              remove = true;
            }
            if (!remove) {
              ctr++;
            } else {
              estimator.removeObservation(StateId(mfId), im, k);
            }
          }
        }
      }
    }
  }
  return ctr;
}

// Perform 3D/2D RANSAC.
bool Frontend::runRansac3d2d(
    Estimator &estimator, const okvis::cameras::NCameraSystem& nCameraSystem,
    std::shared_ptr<okvis::MultiFrame> currentFrame, bool initializePose, bool removeOutliers) {
  if (estimator.numFrames() < 2) {
    // nothing to match against, we are just starting up.
    return false;
  }

  /////////////////////
  //   KNEIP RANSAC
  /////////////////////
  int numInliers = 0;

  // absolute pose adapter for Kneip toolchain
  opengv::absolute_pose::FrameNoncentralAbsoluteAdapter adapter(
    estimator, nCameraSystem, currentFrame);

  size_t numCorrespondences = adapter.getNumberCorrespondences();
  if (numCorrespondences < 10) return false;

  // create a RelativePoseSac problem and RANSAC
  typedef opengv::sac_problems::absolute_pose::FrameAbsolutePoseSacProblem<
        opengv::absolute_pose::FrameNoncentralAbsoluteAdapter> AbsoluteModel;
  opengv::sac::Ransac<AbsoluteModel> ransac;
  // Match temporalRansac's deterministic sampling for single-camera comparisons.
  const bool fixedSeed = temporalParameters_.use_monocular_multiview
      && temporalParameters_.use_temporal_tracking && nCameraSystem.numUsedCameras() == 1;
  std::shared_ptr<AbsoluteModel> absposeproblem_ptr;
#ifdef OKVIS_USE_HFNET
  // Keep GP3P, hypotheses, sampling order and stopping criteria in OpenGV.
  struct GpuScorer final : AbsoluteModel {
    using AbsoluteModel::AbsoluteModel;
    void getSelectedDistancesToModel(const model_t& model, const std::vector<int>& indices,
                                     std::vector<double>& scores) const override {
      if (indices.size() >= 64) {
        auto& a = adapterDerived_;
        std::vector<vio_cuda::Observation> input(indices.size());
        for (size_t i = 0; i < indices.size(); ++i) {
          const int k = indices[i];
          std::copy_n(a.getPoint(k).data(), 3, input[i].xyz);
          std::copy_n(a.getBearingVector(k).data(), 3, input[i].bearing);
          input[i].variance = a.getSigmaAngle(k);
        }
        const Eigen::Matrix3d R = a.getCamRotation(indices.front()).transpose();
        Eigen::Matrix<double, 3, 4> T;
        T.leftCols<3>() = R * model.leftCols<3>().transpose();
        T.col(3) = -T.leftCols<3>() * model.col(3) - R * a.getCamOffset(indices.front());
        vio_cuda::Pose pose;
        for (int j = 0; j < 3; ++j)
          for (int k = 0; k < 4; ++k) pose.row[j][k] = T(j,k);
        if (auto* values = vio_cuda::score(input.data(), int(input.size()), pose)) {
          LOG_FIRST_N(INFO, 1) << "CUDA GP3P scoring active";
          scores.insert(scores.end(), values, values + input.size());
          return;
        }
      }
      AbsoluteModel::getSelectedDistancesToModel(model, indices, scores);
    }
  };
  if (nCameraSystem.numCameras() == 1 && vio_cuda::enabled("OKVIS_CUDA_RANSAC"))
    absposeproblem_ptr = std::make_shared<GpuScorer>(adapter, AbsoluteModel::Algorithm::GP3P, !fixedSeed);
  else
#endif
    absposeproblem_ptr = std::make_shared<AbsoluteModel>(adapter, AbsoluteModel::Algorithm::GP3P, !fixedSeed);
  ransac.sac_model_ = absposeproblem_ptr;
  ransac.threshold_ = 16;
  ransac.max_iterations_ = 80;
  // initial guess not needed...
  // run the ransac
  ransac.computeModel(0);

  // deal with outliers and assign transformation
  numInliers = int(ransac.inliers_.size());
  const double inlierRatio = double(ransac.inliers_.size()) / double(numCorrespondences);
  if ((numInliers >= 10 && inlierRatio > 0.7)
      || (numInliers >= 15 && inlierRatio > 0.5)
      || (numInliers >= 30 && inlierRatio > 0.45)
      || (numInliers >= 50 && inlierRatio > 0.25)) {
    // kick out outliers:
    if(removeOutliers) {
      std::vector<bool> inliers(numCorrespondences, false);
      for (size_t k = 0; k < ransac.inliers_.size(); ++k) {
        inliers.at(size_t(ransac.inliers_.at(k))) = true;
      }

      for (size_t k = 0; k < numCorrespondences; ++k) {
        if (!inliers[k]) {
          // get the landmark id:
          size_t camIdx = size_t(adapter.camIndex(k));
          size_t keypointIdx = size_t(adapter.keypointIndex(k));

          // remove observation
          estimator.removeObservation(StateId(currentFrame->id()), camIdx, keypointIdx);
        }
      }
    }

    // assign transformation
    Eigen::Matrix4d T_WS_mat = Eigen::Matrix4d::Identity();
    T_WS_mat.topLeftCorner<3, 4>() = ransac.model_coefficients_;
    kinematics::Transformation T_WS = kinematics::Transformation(T_WS_mat);
    if(initializePose) {
      estimator.setPose(StateId(currentFrame->id()), T_WS);
    }
    return true;
  } else {
    LOG(INFO) << "RANSAC FAIL: " << numInliers << " inliers, ratio = " << inlierRatio;
  }
  return false;
}

// Perform 2D/2D RANSAC.
int Frontend::runRansac2d2d(Estimator &estimator, const okvis::ViParameters& params,
                            uint64_t currentFrameId, uint64_t olderFrameId,
                            bool initializePose, bool removeOutliers, bool& rotationOnly) {
  // match 2d2d
  rotationOnly = false;
  const size_t numCameras = params.nCameraSystem.numCameras();

  int totalInlierNumber = 0;
  bool rotation_only_success = false;
  bool rel_pose_success = false;

  // run relative RANSAC
  for (size_t im = 0; im < numCameras; ++im) {
    // relative pose adapter for Kneip toolchain
    opengv::relative_pose::FrameRelativeAdapter adapter(estimator, params.nCameraSystem,
                                                        olderFrameId, im, currentFrameId, im);

    size_t numCorrespondences = adapter.getNumberCorrespondences();

    if (numCorrespondences < 10)
      continue;  // won't generate meaningful results. let's hope the few corresp. are inliers!!

    // try both the rotation-only RANSAC and the relative one:

    // create a RelativePoseSac problem and RANSAC
    typedef opengv::sac_problems::relative_pose::FrameRotationOnlySacProblem
        FrameRotationOnlySacProblem;
    opengv::sac::Ransac<FrameRotationOnlySacProblem> rotation_only_ransac;
    std::shared_ptr<FrameRotationOnlySacProblem> rotation_only_problem_ptr(
          new FrameRotationOnlySacProblem(adapter));
    rotation_only_ransac.sac_model_ = rotation_only_problem_ptr;
    rotation_only_ransac.threshold_ = 9;
    rotation_only_ransac.max_iterations_ = 50;

    // run the ransac
    rotation_only_ransac.computeModel(0);

    // get quality
    int rotation_only_inliers = int(rotation_only_ransac.inliers_.size());
    float rotation_only_ratio = float(rotation_only_inliers) / float(numCorrespondences);

    // now the rel_pose one:
    typedef opengv::sac_problems::relative_pose::FrameRelativePoseSacProblem
        FrameRelativePoseSacProblem;
    opengv::sac::Ransac<FrameRelativePoseSacProblem> rel_pose_ransac;
    std::shared_ptr<FrameRelativePoseSacProblem> rel_pose_problem_ptr(
          new FrameRelativePoseSacProblem(adapter, FrameRelativePoseSacProblem::STEWENIUS));
    rel_pose_ransac.sac_model_ = rel_pose_problem_ptr;
    rel_pose_ransac.threshold_ = 9;  //(1.0 - cos(0.5/600));
    rel_pose_ransac.max_iterations_ = 50;

    // run the ransac
    rel_pose_ransac.computeModel(0);

    // assess success
    int rel_pose_inliers = int(rel_pose_ransac.inliers_.size());
    float rel_pose_ratio = float(rel_pose_inliers) / float(numCorrespondences);

    // decide on success and fill inliers
    std::vector<bool> inliers(numCorrespondences, false);
    if (rotation_only_ratio > rel_pose_ratio || rotation_only_ratio > 0.8f) {
      if (rotation_only_inliers > 10) {
        rotation_only_success = true;
      }
      rotationOnly = true;
      totalInlierNumber += rotation_only_inliers;
      for (size_t k = 0; k < rotation_only_ransac.inliers_.size(); ++k) {
        inliers.at(size_t(rotation_only_ransac.inliers_.at(k))) = true;
      }
    } else {
      if (rel_pose_inliers > 10 && rel_pose_ratio > 0.8f) {
        rel_pose_success = true;
      }
      totalInlierNumber += rel_pose_inliers;
      for (size_t k = 0; k < rel_pose_ransac.inliers_.size(); ++k) {
        inliers.at(size_t(rel_pose_ransac.inliers_.at(k))) = true;
      }
    }

    // failure?
    if (!rotation_only_success && !rel_pose_success) {
      continue;
    }

    // otherwise: kick out outliers!
    std::shared_ptr<okvis::MultiFrame> multiFrame = estimator.multiFrame(StateId(currentFrameId));
    for (size_t k = 0; k < numCorrespondences; ++k) {
      size_t idxB = adapter.getMatchKeypointIdxB(k);
      if (removeOutliers && !inliers[k]) {
        uint64_t lmIdB = multiFrame->landmarkId(im, idxB);
        if(lmIdB !=0) {
          estimator.removeObservation(StateId(currentFrameId), im, idxB);
        }
      }
    }

    // initialize pose if necessary
    if (initializePose && !isInitialized_) {
      if (rel_pose_success) {
        //LOG(INFO) << "Initializing pose from 2D-2D RANSAC"; #Sebastian
      } else {
        //LOG(INFO) << "Initializing pose from 2D-2D RANSAC: orientation only";
      }
    }
  }

  if (rel_pose_success || rotation_only_success) {
    return totalInlierNumber;
  }

  rotationOnly = true;  // hack...
  return -1;

}

// (re)instantiates feature detectors and descriptor extractors. Used after settings changed or at
// startup.
void Frontend::initialiseBriskFeatureDetectors() {
  for (auto it = featureDetectorMutexes_.begin(); it != featureDetectorMutexes_.end(); ++it) {
    (*it)->lock();
  }
  //mClahe = cv::createCLAHE(3.0, cv::Size(8, 8));
  featureDetectors_.clear();
  descriptorExtractors_.clear();
  for (size_t i = 0; i < numCameras_; ++i) {
    featureDetectors_.push_back(std::shared_ptr<cv::FeatureDetector>(
        new brisk::ScaleSpaceFeatureDetector<brisk::HarrisScoreCalculator>(
            briskDetectionThreshold_, briskDetectionOctaves_,
            briskDetectionAbsoluteThreshold_, briskDetectionMaximumKeypoints_)));
    descriptorExtractors_.push_back(std::shared_ptr<cv::DescriptorExtractor>(
        new brisk::BriskDescriptorExtractor(
            briskDescriptionRotationInvariance_, briskDescriptionScaleInvariance_)));
  }
  for (auto it = featureDetectorMutexes_.begin(); it != featureDetectorMutexes_.end(); ++it) {
    (*it)->unlock();
  }
}

}  // namespace okvis
