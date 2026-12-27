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
 * @file ThreadedSlam.cpp
 * @brief Source file for the ThreadedSlam3 class.
 * @author Stefan Leutenegger
 * @author Andreas Forster
 */

#include <algorithm>
#include <chrono>
#include <iterator>
#include <map>

#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>

#include <opencv2/imgproc/imgproc.hpp>

#include <glog/logging.h>

#include <okvis/ThreadedSlam.hpp>
#include <okvis/assert_macros.hpp>
#include <okvis/ceres/ImuError.hpp>
#include <okvis/LidarMotionUndistortion.hpp>

#include <pcl/io/ply_io.h>
#include <pcl/point_types.h>

/// \brief okvis Main namespace of this package.
namespace okvis
{

static const int cameraInputQueueSize = 12;

// History before the first image and propagation anchor, in seconds.
static constexpr double imuHistoryMargin = 0.02;

// Constructor.
ThreadedSlam::ThreadedSlam(ViParameters &parameters, std::string dBowDir, se::SubMapConfig subMapConfig) :
  visualizer_(parameters),
  hasStarted_(false),
  estimator_(parameters.enable_cuda),
  frontend_(parameters.nCameraSystem.numCameras(), dBowDir),
  parameters_(parameters),
  frameTimingsEnabled_(parameters.enable_cuda.value_or(timing::FrameTimings::loggingEnabled())),
  submapConfig_(subMapConfig),
  useAlignmentFactors_(submapConfig_.useMap2LiveFactors)
{
  if (parameters_.estimator.realtime_lidar_buffer_scans < 1
      || parameters_.estimator.realtime_lidar_buffer_scans > 64
      || parameters_.estimator.realtime_lidar_buffer_bytes < 1024
      || parameters_.estimator.realtime_lidar_buffer_bytes > 256 * 1024 * 1024)
    throw std::invalid_argument("Invalid realtime LiDAR input history budget");
  lidarMeasurementsReceived_.configureMemory(
      size_t(parameters_.estimator.realtime_lidar_buffer_scans),
      size_t(parameters_.estimator.realtime_lidar_buffer_bytes));
  LOG(INFO) << "Live LiDAR history v2: packed scans; pending scan limit="
            << parameters_.estimator.realtime_lidar_buffer_scans
            << ", payload byte limit=" << parameters_.estimator.realtime_lidar_buffer_bytes
            << "; consumer coalesces obsolete scans; tracking feedback precedes full publication handoff";
  setBlocking(false);
  init();
  
  ///// HACK: multi-session and multi-agent //////
  //frontend_.loadComponent(
  //  "/Users/leuteneg/Documents/datasets/euroc/V2_03_difficult/mav0/okvis2-slam-final_map.g2o",
  //  parameters_.imu, parameters_.nCameraSystem);
  ////////////////////////////////////////////////
}

// Initialises settings and calls startThreads().
void ThreadedSlam::init()
{
  assert(parameters_.nCameraSystem.numCameras() > 0);
  const size_t numCameras = parameters_.nCameraSystem.numCameras();
  shutdown_ = false;
  trackingFrontend_.reset(new TrackingFrontend(parameters_));

  // setup frontend
  frontend_.setBriskDetectionOctaves(size_t(parameters_.frontend.octaves));
  frontend_.setBriskDetectionThreshold(parameters_.frontend.detection_threshold);
  frontend_.setBriskDetectionAbsoluteThreshold(parameters_.frontend.absolute_threshold);
  frontend_.setBriskMatchingThreshold(parameters_.frontend.matching_threshold);
  frontend_.setBriskDetectionMaximumKeypoints(size_t(parameters_.frontend.max_num_keypoints));
  frontend_.setKeyframeInsertionOverlapThreshold(float(parameters_.frontend.keyframe_overlap));
  frontend_.configureTemporalTracking(parameters_.frontend, parameters_.enable_cuda);
  if (parameters_.enable_cuda.has_value()) {
    LOG(INFO) << "Configuration enable_cuda=" << (*parameters_.enable_cuda ? "true" : "false")
              << " (HFNet CUDA postprocessing, realtime Ceres CUDA, LiDAR CUDA preprocessing and frame timing)";
  }

  if (parameters_.estimator.memory_bounded) {
    estimator_.configureInMemoryHistory();
    LOG(INFO) << "SLAM history: RAM only; cold images are released, loop-closure features "
                 "and graph observations remain in memory; disk archive disabled.";
  }

  // setup estimator
  estimator_.addImu(parameters_.imu);
  estimator_.configureMonocularVi(
      numCameras == 1 && parameters_.frontend.use_monocular_multiview &&
          !parameters_.estimator.enforce_realtime,
      parameters_.estimator.monocular_vi_refinement);
  for (size_t im = 0; im < numCameras; ++im) {
    // parameters_.camera_extrinsics is never set (default 0's)...
    // do they ever change?
    estimator_.addCamera(parameters_.camera);
  }
  if(parameters_.gps){
    estimator_.addGps(*parameters_.gps);
  }
  estimator_.setDetectorUniformityRadius(parameters_.frontend.detection_threshold);

  if (parameters_.imu.use && parameters_.estimator.use_drt_init) {
    viInitializer_ = std::make_unique<ViInitializer>(parameters_);
  }

  // time limit if requested
  if(parameters_.estimator.enforce_realtime) {
    estimator_.setOptimisationTimeLimit(
          parameters_.estimator.realtime_time_limit,
          parameters_.estimator.realtime_min_iterations);
  }

  // Set calibration parameters for live-to-map factor
  // TODO: generalize to n > 1 mapping camera
  if (parameters_.lidar) submapConfig_.validateLidarMapping();
  if(parameters_.output.enable_submapping) {
    if(parameters_.lidar){
      T_SD_ = parameters_.lidar.value().T_SL;
    }
    else{
      std::shared_ptr<const cameras::CameraBase> camera;
      kinematics::Transformation T_SD;
      bool mapping_camera_found = false;
      for(size_t i = 0; i < parameters_.nCameraSystem.numCameras(); i++){
        if(parameters_.nCameraSystem.cameraType(i).isUsedMapping) {
          mapping_camera_found = true;
          if (!parameters_.nCameraSystem.cameraType(i).depthType.needRectify) {
            camera = parameters_.nCameraSystem.cameraGeometry(i);
            T_SD = *parameters_.nCameraSystem.T_SC(i);
          } else {
            camera = parameters_.nCameraSystem.rectifyCameraGeometry(i);
            T_SD = *parameters_.nCameraSystem.rectifyT_SC(i);
            T_rect_ = parameters_.nCameraSystem.T_SC(i)->inverse() * T_SD;
          }
          break;
        }
      }
      if(!mapping_camera_found){
        LOG(WARNING) << "Neither LiDAR nor camera for mapping specified! Running in VI mode without depth." \
        "If you want to run without depth specify enabling_submapping: false in the okvis_config. If you want to use" \
        "the LiDAR, please specify a lidar section in the okvis_config. If you wanted to use depth from cameras " \
        ", please specify mapping: true for the camera from which depth will be integrated.";
        useAlignmentFactors_ = false;
      } else {
        se::PinholeCamera::Config depthCameraConfig;
        Eigen::VectorXd intrinsics;
        camera->getIntrinsics(intrinsics);
        depthCameraConfig.fx = intrinsics(0);
        depthCameraConfig.fy = intrinsics(1);
        depthCameraConfig.cx = intrinsics(2);
        depthCameraConfig.cy = intrinsics(3);
        depthCameraConfig.T_BS = T_SD.T().cast<float>();
        depthCameraConfig.width = camera->imageWidth();
        depthCameraConfig.height = camera->imageHeight();
        depthCameraConfig.near_plane = submapConfig_.near_plane;
        depthCameraConfig.far_plane = submapConfig_.far_plane;
        depthCamera_.reset(new se::PinholeCamera(depthCameraConfig, submapConfig_.depthImageResDownsampling));
        T_SD_ = T_SD;
      }
    }
  } else if(useAlignmentFactors_){
    useAlignmentFactors_ = false;
    LOG(WARNING) << "Alignment factors have been set in the se2_config but the enable_submapping in the okvis_config is set to false." \
    " Due to this inconsistency you will be running VI mode no submap constraints.";
  }

  if(useAlignmentFactors_ && parameters_.output.enable_submapping){
    LOG(INFO) << "[Info SLAM] SLAM will be using Submap Alignment Constraints.";
  }

  startThreads();
}

// Start all threads.
void ThreadedSlam::startThreads()
{

  // visualisation
  if(parameters_.output.display_matches) {
    visualisationThread_ = std::thread(&ThreadedSlam::visualisationLoop, this, false);
    trackingVisualisationThread_ = std::thread(&ThreadedSlam::visualisationLoop, this, true);
  }

  //setMainThreadPriority(SCHED_RR, 99);

  // publishing
  publishingThread_ = std::thread(&ThreadedSlam::publishingLoop, this);

}

// Destructor. This calls Shutdown() for all threadsafe queues and joins all threads.
ThreadedSlam::~ThreadedSlam()
{

  // shutdown and join threads
  stopThreading();
}

// Add a new image.
bool ThreadedSlam::addImages(const okvis::Time & stamp,
                             const std::map<size_t, cv::Mat> & images,
                             const std::map<size_t, cv::Mat> & depthImages)
{
  if (shutdown_) return false;
  // remove image delay:
  // timestamp_camera_correct = timestamp_camera - image_delay
  const Time stampCorrected = stamp - Duration(parameters_.camera.image_delay);

  // assemble frame
  const size_t numCameras = parameters_.nCameraSystem.numCameras();
  std::vector<okvis::CameraMeasurement> frames(numCameras);
  frames.at(0).timeStamp = stampCorrected; // slight hack -- always have the timestamp here.

  bool useFrame = false;
  for(const auto & image : images) {
    if(parameters_.nCameraSystem.isCameraConfigured(image.first) && 
       parameters_.nCameraSystem.cameraType(image.first).isUsed) {
      if(image.second.channels()==1) {
        frames.at(image.first).measurement.image = image.second;
      } else {
        cv::cvtColor(image.second, frames.at(image.first).measurement.image, cv::COLOR_BGR2GRAY);
      }
      frames.at(image.first).timeStamp = stampCorrected;
      frames.at(image.first).sensorId = image.first;
      frames.at(image.first).measurement.deliversKeypoints = false;
      useFrame = true;
    }
  }

  for(const auto & depthImage : depthImages) {
    if(parameters_.nCameraSystem.cameraType(depthImage.first).isUsed) {
      frames.at(depthImage.first).measurement.depthImage = depthImage.second;
      frames.at(depthImage.first).timeStamp = stampCorrected;
      frames.at(depthImage.first).sensorId = depthImage.first;
      frames.at(depthImage.first).measurement.deliversKeypoints = false;
    }
  }

  if(!useFrame) {
    return true; // the frame is not used, so quitely ignore.
  }

  if (blocking_)
  {
    return cameraMeasurementsReceived_.PushBlockingIfFull(frames,1);
  }
  else
  {
    if(cameraMeasurementsReceived_.PushNonBlockingDroppingIfFull(frames, cameraInputQueueSize)) {
      rawImageDrops_.fetch_add(1);
      DLOG(WARNING) << "frame drop ";
      return false;
    }
    return true;
  }
}

// Add an IMU measurement.
bool ThreadedSlam::addImuMeasurement(const okvis::Time& stamp,
                                     const Eigen::Vector3d& alpha,
                                     const Eigen::Vector3d& omega)
{
  if (shutdown_) return false;
  static bool warnOnce = true;
  if (!parameters_.imu.use) {
    if (warnOnce) {
      LOG(WARNING) << "imu measurement added, but IMU disabled";
      warnOnce = false;
    }
    return false;
  }
  okvis::ImuMeasurement imu_measurement;
  imu_measurement.measurement.accelerometers.x() = parameters_.imu.s_a.x() * alpha.x();
  imu_measurement.measurement.accelerometers.y() = parameters_.imu.s_a.y() * alpha.y();
  imu_measurement.measurement.accelerometers.z() = parameters_.imu.s_a.z() * alpha.z();
  imu_measurement.measurement.gyroscopes = omega;
  imu_measurement.timeStamp = stamp;

  const int imuQueueSize = 5000;

  if (independentTracking()) {
    // Never silently remove an IMU sample from an already admitted backend interval.
    // Exhausting this emergency bound is a hard overload error, not usable odometry.
    std::lock_guard<std::mutex> lock(trackingImuMutex_);
    if ((!trackingImuMeasurements_.empty()
         && stamp <= trackingImuMeasurements_.back().timeStamp)) {
      LOG(ERROR) << "Rejected non-monotonic IMU timestamp " << stamp;
      return false;
    }
    if (trackingImuMeasurements_.size() >= size_t(imuQueueSize)
        || !imuMeasurementsReceived_.PushNonBlockingIfNotFull(
             imu_measurement, size_t(imuQueueSize))) {
      throw Exception("Independent tracking IMU backlog exceeded 5000 samples; "
                      "stop or reduce playback rate. No IMU samples were silently replaced.");
    }
    trackingImuMeasurements_.push_back(imu_measurement);
    backendCondition_.notify_all();
    return true;
  }

  if (blocking_)
  {
    return imuMeasurementsReceived_.PushBlockingIfFull(imu_measurement, size_t(imuQueueSize));
  }
  else
  {
    if(imuMeasurementsReceived_.PushNonBlockingDroppingIfFull(
         imu_measurement, size_t(imuQueueSize))) {
      LOG(WARNING) << "imu measurement drop ";
      return false;
    }
    return true;
  }

}

// Add a LiDAR measurement.
bool ThreadedSlam::addLidarMeasurement(const okvis::Time &stamp,
                                       const Eigen::Vector3d &rayMeasurement)
{
  if(!useAlignmentFactors_){
    return false;
  }

  okvis::LidarMeasurement lidarMeasurement;
  lidarMeasurement.measurement.rayMeasurement = rayMeasurement;
  lidarMeasurement.measurement.intensity = 0;
  lidarMeasurement.timeStamp = stamp;

  const size_t stride = submapConfig_.sensorMeasurementDownsampling;
  if (!stride) throw std::invalid_argument("LiDAR downsampling stride must be positive");
  sensorMeasurementDownsamplingCounter_ = (sensorMeasurementDownsamplingCounter_ + 1) % stride;
  if(!sensorMeasurementDownsamplingCounter_){
    // Legacy dataset input is pointwise and has no scan boundary. The ROS path
    // uses addLidarMeasurements() for complete-scan replacement instead.
    return lidarMeasurementsReceived_.PushBlockingIfFull(lidarMeasurement, 0);
  }
  return true;
}

bool ThreadedSlam::addDepthMeasurement(const okvis::Time &stamp,
                                       const cv::Mat &depthImage,
                                       const std::optional<cv::Mat> &sigmaImage) {
  CameraMeasurement depthMeasurement;
  
  // This assumes the image_delay is also applied to the depth camera.
  // That is valid for most of RGB-D cameras and network depths.
  // But, caution is needed if a depth camera has a different timestamp delay than gray (or RGB) camera.
  depthMeasurement.timeStamp = stamp - Duration(parameters_.camera.image_delay);
  depthMeasurement.measurement.depthImage = submapConfig_.depthScalingFactor*depthImage;
  if (sigmaImage) {
    depthMeasurement.measurement.sigmaImage = sigmaImage.value();
  }

  // We want to buffer 4 depth images to give OKVIS to have time to compute the states
  const size_t depthQueueSize = 4;
  sensorMeasurementDownsamplingCounter_ ++;
  bool drop = false;
  if(sensorMeasurementDownsamplingCounter_ % submapConfig_.sensorMeasurementDownsampling == 0){
    sensorMeasurementDownsamplingCounter_ = 0;
    if (blocking_) {
      return depthMeasurementsReceived_.PushBlockingIfFull(depthMeasurement, depthQueueSize);
    }
    else {
      drop = depthMeasurementsReceived_.PushNonBlockingDroppingIfFull(depthMeasurement, depthQueueSize);
      if (drop) 
        LOG(WARNING) << "Depth measurement drop ";
    }
    return drop;
  }
  return true;
}

bool ThreadedSlam::addLidarMeasurements(const LidarMeasurementBatch& measurements) {
  if (!useAlignmentFactors_) return false;
  const size_t stride = submapConfig_.sensorMeasurementDownsampling;
  if (!stride) throw std::invalid_argument("LiDAR downsampling stride must be positive");
  LidarMeasurementBatch sampled;
  const LidarMeasurementBatch* input = &measurements;
  if (stride != 1) {
    sampled.reserve(measurements.size() / stride + 1);
    for (const auto& measurement : measurements) {
      sensorMeasurementDownsamplingCounter_ = (sensorMeasurementDownsamplingCounter_ + 1) % stride;
      if (!sensorMeasurementDownsamplingCounter_) sampled.push_back(measurement);
    }
    input = &sampled;
  } else {
    sensorMeasurementDownsamplingCounter_ = 0;
  }
  const auto result = lidarMeasurementsReceived_.PushBatch(*input);
  if (result.dropped) {
    const auto stats = lidarMeasurementsReceived_.statistics();
    const uint64_t consumerNs = lidarConsumerTimeNs_.load(std::memory_order_relaxed);
    LOG_EVERY_N(WARNING, 40) << "Realtime LiDAR input replaced " << result.droppedScans
                           << " far-future waiting scan (" << result.dropped << " rays); active/older scans retained"
                           << "; queued rays=" << stats.queued
                           << ", pending scans=" << stats.pendingScans
                           << ", resident bytes=" << stats.residentBytes
                           << ", total replaced scans=" << stats.droppedScans
                           << ", consumer time ns=" << consumerNs
                           << ", oldest queued ns=" << (stats.hasFront ? stats.oldest.toNSec() : 0)
                           << ", newest input ns=" << stats.newest.toNSec()
                           << ", input lead s=" << (consumerNs
                               ? (double(stats.newest.toNSec()) - double(consumerNs)) * 1.e-9 : -1.0);
  }
  if (result.rejected) {
    LOG_EVERY_N(WARNING, 40) << "Realtime LiDAR scan exceeds remaining payload budget; active scan retained";
  }
  return !result.stopped && !result.rejected;
}

// Add a GPS measurement.
bool ThreadedSlam::addGpsMeasurement(const okvis::Time& stamp,
                                     const Eigen::Vector3d& pos,
                                     const Eigen::Vector3d& err)
{
  okvis::GpsMeasurement  gps_measurement;
  okvis::GpsSensorReadings gpsReading(pos, err(0), err(1), err(2));
  gps_measurement.timeStamp = stamp;
  gps_measurement.measurement = gpsReading;
  const int gpsQueueSize = 5000;

  if (blocking_)
  {
    return gpsMeasurementsReceived_.PushBlockingIfFull(gps_measurement, size_t(gpsQueueSize));
  }
  else
  {
    if(gpsMeasurementsReceived_.PushNonBlockingDroppingIfFull(gps_measurement, size_t(gpsQueueSize))) {
      LOG(WARNING) << "gps measurement drop ";
      return false;
    }

    return true;
  }

}

// Add a GPS measurement (geodetic input).
bool ThreadedSlam::addGeodeticGpsMeasurement(const okvis::Time& stamp,
                                             double lat, double lon, double height,
                                             double hAcc, double vAcc)
{

  okvis::GpsMeasurement  gps_measurement;
  okvis::GpsSensorReadings gpsReading(lat, lon, height, hAcc, vAcc);
  gps_measurement.timeStamp = stamp;
  gps_measurement.measurement = gpsReading;
  const int gpsQueueSize = 5000;

  if (blocking_)
  {
    return gpsMeasurementsReceived_.PushBlockingIfFull(gps_measurement, size_t(gpsQueueSize));
  }
  else
  {
    if(gpsMeasurementsReceived_.PushNonBlockingDroppingIfFull(gps_measurement, size_t(gpsQueueSize))) {
      LOG(WARNING) << "gps measurement drop ";
      return false;
    }

    return true;
  }

}

// Add Submap alignment constraints to estimator
bool ThreadedSlam::addSubmapAlignmentConstraints(const SupereightMapType* submap_A_ptr,
                                                 const SupereightMapType* submap_B_ptr,
                                                 const uint64_t& frame_A_id, const uint64_t& frame_B_id,
                                                 std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>& pointCloud,
                                                 std::vector<float> sensorError,
                                                 PlaneMapPtr planeMapA, PlaneMapPtr planeMapB) {

  const AlignmentTerm term(submap_A_ptr, submap_B_ptr, frame_A_id, frame_B_id,
                           pointCloud, sensorError, planeMapA, planeMapB);
  if (parameters_.estimator.memory_bounded) {
    if (shutdown_) return false;
    if (!submapAlignmentFactorsReceived_.PushNonBlockingIfNotFull(term, 4)) {
      if (submapAlignmentFactorsReceived_.shutdown_) return false;
      LOG(ERROR) << "Submap alignment queue exceeded 4 batches. Stop processing and slow dataset replay; "
                    "historical alignment factors have not been discarded.";
      throw std::runtime_error("Bounded submap alignment queue overflow");
    }
  } else {
    submapAlignmentFactorsReceived_.PushNonBlocking(term);
  }
  return true;
}

// Set the blocking variable that indicates whether the addMeasurement() functions
// should return immediately (blocking=false), or only when the processing is complete.
void ThreadedSlam::setBlocking(bool blocking)
{
  if (backendStarted_ && blocking != blocking_.load()) {
    throw Exception("Cannot change processing mode after the independent backend has started");
  }
  blocking_ = blocking;
  // disable time limit for optimization
  if(blocking_)
  {
    /// \todo Lock estimator
    //estimator_.setOptimizationTimeLimit(-1.0,parameters_.optimization.max_iterations);
  }
}

bool ThreadedSlam::getNextFrame(MultiFramePtr &multiFrame) {
  if (backendStarted_) {
    std::lock_guard<std::mutex> lock(backendQueueMutex_);
    if (!activeBackendFrame_.frame && !backendFrames_.empty()) {
      activeBackendFrame_ = std::move(backendFrames_.front());
      backendFrames_.pop_front();
    }
    multiFrame = activeBackendFrame_.frame;
    return bool(multiFrame);
  }
  std::vector<okvis::CameraMeasurement> frames;
  if(!cameraMeasurementsReceived_.getCopyOfFront(&frames)) {
    return false;
  }
  const size_t numCameras = frames.size();
  multiFrame.reset(new okvis::MultiFrame(parameters_.nCameraSystem, frames.at(0).timeStamp, 0));
  bool success = false;
  for(size_t im = 0; im < numCameras; ++im)
  {
    cv::Mat filtered = frames.at(im).measurement.image;
    if(!filtered.empty()) {
      success = true; // require at least one image, depth-only is not considered a success.
    }
    multiFrame->setImage(im, filtered);
    multiFrame->setDepthImage(im, frames.at(im).measurement.depthImage);
  }
  return success;
}

bool ThreadedSlam::processPendingSubmapAlignments() {
  std::lock_guard<std::recursive_mutex> owner(backendOwnerMutex_);
  // The processing owner (independent backend or legacy application thread)
  // owns estimator mutations. Mapping callbacks only enqueue work.
  if (submapAlignmentFactorsReceived_.Empty()) return false;
  if (optimisationThread_.joinable()) optimisationThread_.join();
  // Map to Map Alignment Factors are added here...
  AlignmentTerm alignmentTerm;
  bool processed = false;
  while (submapAlignmentFactorsReceived_.PopNonBlocking(&alignmentTerm)) {
    processed = true;
    hasAlignmentUpdates_ = true;

    // Set reference submap for live constraints
    // Prioritize the older submap
    if(parameters_.lidar) {
      // add submap alignment constraints between map keyframes A and B
      if (alignmentTerm.submap_A_ptr || alignmentTerm.planeMapA) {
        estimator_.addSubmapAlignmentConstraints(alignmentTerm.submap_A_ptr, alignmentTerm.frame_A_id,
                                                 alignmentTerm.frame_B_id, alignmentTerm.pointCloud_B,
                                                 alignmentTerm.sensorError, true, "Tukey", alignmentTerm.planeMapA,
                                                 submapConfig_.usePointToPlaneFactors);
      }

      previousSubmap_ = alignmentTerm.submap_B_ptr;
      previousPlaneMap_ = alignmentTerm.planeMapB;
      previousSubmapId_ = alignmentTerm.frame_B_id;
    }
    else {
      // add submap alignment constraints between map keyframes A and B
      if (alignmentTerm.submap_A_ptr) {
        estimator_.addSubmapAlignmentConstraints(alignmentTerm.submap_A_ptr, alignmentTerm.frame_A_id,
                                                alignmentTerm.frame_B_id, alignmentTerm.pointCloud_B,
                                                alignmentTerm.sensorError, false, "Tukey");
        // saveAlignedPoints(alignmentTerm.frame_B_id, alignmentTerm.pointCloud_B,
        //                 "map2map_"+std::to_string(alignmentTerm.frame_A_id));
      }
      if (alignmentTerm.frame_A_id != 0) {
        previousSubmap_ = alignmentTerm.submap_A_ptr;
        previousPlaneMap_ = alignmentTerm.planeMapA;
        previousSubmapId_ = alignmentTerm.frame_A_id;
      }
      else {
        previousSubmap_ = alignmentTerm.submap_B_ptr;
        previousPlaneMap_ = alignmentTerm.planeMapB;
        previousSubmapId_ = alignmentTerm.frame_B_id;
      }
    }
    LOG(INFO) << "[ThreadedSlam] Registered new reference submap with ID " << previousSubmapId_;
  }

  return processed;
}

void ThreadedSlam::flushPendingUpdates() {
  if (backendStarted_) {
    // At EOF a trailing image may lack IMU coverage. It was never
    // admitted, so report its removal separately from draining accepted work.
    size_t unadmitted = pendingTrackingFrame_ ? 1 : 0;
    pendingTrackingFrame_.reset();
    pendingHfNetFeatures_.clear();
    std::vector<CameraMeasurement> trailing;
    while (cameraMeasurementsReceived_.PopNonBlocking(&trailing)) ++unadmitted;
    if (unadmitted) {
      rawImageDrops_.fetch_add(unadmitted);
      LOG(WARNING) << "Final drain: " << unadmitted
                   << " unadmitted image(s) lack complete processing/IMU coverage";
    }
    std::unique_lock<std::mutex> lock(backendQueueMutex_);
    backendDraining_ = true; // Caller has stopped sensor input, as required by this API.
    backendCondition_.notify_all();
    backendCondition_.wait(lock, [&]() {
      return backendException_ || (!backendBusy_ && backendFrames_.empty()
                                   && !activeBackendFrame_.frame);
    });
    if (backendException_) std::rethrow_exception(backendException_);
    // The last complete image might have arrived during an active solve. Retry
    // this single unadmitted endpoint at EOF, after draining accepted work. This
    // preserves a final trajectory endpoint without buffering old online jobs.
    if (finalTrackingFrame_.frame && !backendStop_) {
      auto endpoint = std::move(finalTrackingFrame_);
      lock.unlock();
      endpoint.frame = copyTrackingFrame(endpoint.frame);
      lock.lock();
      if (backendException_) std::rethrow_exception(backendException_);
      if (frameTimingsEnabled_) endpoint.queuedAt = timing::FrameTimings::Clock::now();
      endpoint.finalDrain = true;
      backendFrames_.push_back(std::move(endpoint));
      backendAcceptedFrames_.fetch_add(1);
      backendCondition_.notify_all();
      backendCondition_.wait(lock, [&]() {
        return backendException_ || (!backendBusy_ && backendFrames_.empty()
                                     && !activeBackendFrame_.frame);
      });
      if (backendException_) std::rethrow_exception(backendException_);
    }
  }
  std::lock_guard<std::recursive_mutex> owner(backendOwnerMutex_);
  if (optimisationThread_.joinable()) optimisationThread_.join();
  while (publicationPending_.load() != 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  processPendingSubmapAlignments();
}

bool ThreadedSlam::processFrame() {
  if (independentTracking()) return processTrackingFrame();
  return processBackendFrame();
}

void ThreadedSlam::BackendTiming::log(const MultiFrame& frame, const char* status) const {
  stages.logBackend(frame.timestamp().toNSec(), frame.id(), status, finalDrain,
                    frameStart, backendStart, queuedAt);
}

bool ThreadedSlam::processBackendFrame() {
  std::lock_guard<std::recursive_mutex> owner(backendOwnerMutex_);
  // Process completed submaps even while cameras are idle or have stopped.
  processPendingSubmapAlignments();
  MultiFramePtr multiFrame;
  ImuMeasurement imuMeasurement;
  GpsMeasurement gpsMeasurement;
  CameraMeasurement depthMeasurement;
  const size_t numCameras = parameters_.nCameraSystem.numCameras();

  kinematics::Transformation T_WS;
  SpeedAndBias speedAndBias;

  const bool independent = backendStarted_;
  bool ranDetection = independent; // The tracking thread supplied owned features.
  BackendTiming frameTiming(frameTimingsEnabled_);
  timing::FrameTimings frontendTimings(frameTiming.stages.enabled() && !independent);
  auto& inputTimings = independent ? frameTiming.stages : frontendTimings;
  const auto attemptStart = frameTiming.stages.now();
  if (firstFrame_ && parameters_.imu.use
      && !imuMeasurementsReceived_.getCopyOfFront(&imuMeasurement)) {
    return false;
  }
  if (!getNextFrame(multiFrame)) {
    if (!firstFrame_) {
      if (optimisationThread_.joinable()) optimisationThread_.join();
      if (frontend_.processPendingLoopClosures(estimator_, parameters_)) {
        hasAlignmentUpdates_ = true;
        return true;
      }
    }
    return false;
  }
  frameTiming.frameStart = attemptStart;
  if (independent) {
    frameTiming.backendStart = frameTiming.stages.now();
    frameTiming.queuedAt = activeBackendFrame_.queuedAt;
    frameTiming.frameStart = activeBackendFrame_.frameStart;
    frameTiming.finalDrain = activeBackendFrame_.finalDrain;
  } else if (frontendTimings.enabled()) {
    frontendTimings.record("assemble_frame",
        timing::FrameTimings::milliseconds(frontendTimings.now() - attemptStart));
  }
  const auto logFrontend = [&](const char* status, bool frontendOnly) {
    frontendTimings.logCoupledFrontend(multiFrame->timestamp().toNSec(), status,
                                       attemptStart, frontendOnly);
  };
  const auto inputStartedAt = inputTimings.now();
  const Time imageTime = multiFrame->timestamp();
  if (parameters_.imu.use) {
    if (firstFrame_) {
      if (imageTime - Duration(imuHistoryMargin) <= imuMeasurement.timeStamp) {
        // that's bad, we have frames without IMU measurements. Discard too old frames
        LOG(WARNING) << "startup: dropping frame because IMU measurements are newer, t="
                     << imuMeasurement.timeStamp;
        consumeBackendFrame();
        inputTimings.record("prepare_input",
            timing::FrameTimings::milliseconds(inputTimings.now() - inputStartedAt));
        if (independent) frameTiming.log(*multiFrame, "startup_imu_too_new");
        else logFrontend("startup_imu_too_new", true);
        return false;
      }

      // Keep startup queued until both ends of its IMU interval are available.
      if (!imuMeasurementsReceived_.getCopyOfBack(&imuMeasurement)
          || imuMeasurement.timeStamp < imageTime) {
        return false; // wait for more IMU measurements
      }
    }

    // Keep the sample at or immediately after the image for end-time interpolation.
    while (imuMeasurementDeque_.empty() || imuMeasurementDeque_.back().timeStamp < imageTime) {
      if (shutdown_ || !imuMeasurementsReceived_.PopNonBlocking(&imuMeasurement)) return false;
      imuMeasurementDeque_.push_back(imuMeasurement);
    }
  }

  if (firstFrame_) {
    lidarConsumerTimeNs_.store(multiFrame->timestamp().toNSec(), std::memory_order_relaxed);
    lidarMeasurementsReceived_.PopBefore(multiFrame->timestamp(), nullptr);

    // Drop GPS Measurements that are older than the first frame (= first state)
    while(!gpsMeasurementsReceived_.Empty() && gpsMeasurementsReceived_.queue_.front().timeStamp < multiFrame ->timestamp()){
        gpsMeasurementsReceived_.PopBlocking(&gpsMeasurement);
    } // nothing else to do here for GPS


    // Drop the initial depth measurements. Otherwise, the queue would be full.
    // This leads to blocking the whole thread. 
    while(!depthMeasurementsReceived_.Empty()
      && depthMeasurementsReceived_.queue_.front().timeStamp < multiFrame->timestamp()){
      depthMeasurementsReceived_.PopBlocking(&depthMeasurement);
    }

    firstFrame_ = false;
  }
  inputTimings.record("prepare_input",
      timing::FrameTimings::milliseconds(inputTimings.now() - inputStartedAt));
  auto predictionTiming = inputTimings.measure("pose_prediction");
  if (!lastOptimisedState_.id.isInitialised()) {
    // initial state
    if (parameters_.imu.use) {
      bool success = ceres::ImuError::initPose(imuMeasurementDeque_, T_WS);
      OKVIS_ASSERT_TRUE_DBG(Exception,
                            success,
                            "pose could not be initialized from imu measurements.")
      (void) (success); // avoid warning on unused variable
    } else {
      // otherwise we assume the camera is vertical & upright
      kinematics::Transformation T_WC;
      T_WC.set(T_WC.r(), T_WC.q() * Eigen::Quaterniond(-sqrt(2), sqrt(2), 0, 0));
      T_WS = T_WC * parameters_.nCameraSystem.T_SC(0)->inverse();
    }
    predictionTiming.stop();

    // detection -- needed to check if we can start up
    if (!ranDetection) {
      auto stage = frontendTimings.measure("detect_describe");
      TimerSwitchable detectTimer("1 DetectAndDescribe");
      if(parameters_.frontend.parallelise_detection) {
        std::vector<std::shared_ptr<std::thread>> detectionThreads;
        for(size_t im = 1; im < numCameras; ++im) {
          kinematics::Transformation T_WC = T_WS * (*parameters_.nCameraSystem.T_SC(im));
          if(!multiFrame->image(im).empty()) {
            detectionThreads.emplace_back(
                new std::thread(&Frontend::detectAndDescribe, &frontend_,
                                im,  multiFrame, T_WC, nullptr));
          }
        }
        kinematics::Transformation T_WC0 = T_WS * (*parameters_.nCameraSystem.T_SC(0));
        if(!multiFrame->image(0).empty()) {
          frontend_.detectAndDescribe(0, multiFrame, T_WC0, nullptr);
        }
        for(size_t i = 0; i < detectionThreads.size(); ++i) {
          detectionThreads[i]->join();
        }
      } else {
        for(size_t im = 0; im < numCameras; ++im) {
          kinematics::Transformation T_WC = T_WS * (*parameters_.nCameraSystem.T_SC(im));
          if(!multiFrame->image(im).empty()) {
            frontend_.detectAndDescribe(im,  multiFrame, T_WC, nullptr);
          }
        }
      }
      detectTimer.stop();
    }
    if(!frontend_.isInitialized() && multiFrame->numKeypoints() < 15) {
      LOG(WARNING) << "Not enough keypoints (" << multiFrame->numKeypoints()
                   << ") -- cannot initialise yet.";
      consumeBackendFrame();
      if (independent) frameTiming.log(*multiFrame, "insufficient_keypoints");
      else logFrontend("insufficient_keypoints", true);
      return false;
    }
    ranDetection = true;

  } else {
    // propagate to have a sensible pose estimate (as needed for detection)
    if (parameters_.imu.use) {
      // NOTE: we are not allowed to access the Estimator object here, as optimisation might run.
      T_WS = lastOptimisedState_.T_WS;
      kinematics::Transformation T_WS_prev = T_WS;
      speedAndBias.head<3>() = lastOptimisedState_.v_W;
      speedAndBias.segment<3>(3) = lastOptimisedState_.b_g;
      speedAndBias.tail<3>() = lastOptimisedState_.b_a;
      ceres::ImuError::propagation(imuMeasurementDeque_,
                                           parameters_.imu,
                                           T_WS,
                                           speedAndBias,
                                           lastOptimisedState_.timestamp,
                                           multiFrame->timestamp());
    } else {
      T_WS = lastOptimisedState_.T_WS;
      if (preLastOptimisedState_.id.isInitialised()) {
        const double r = (multiFrame->timestamp() - lastOptimisedState_.timestamp).toSec()
        / (lastOptimisedState_.timestamp - preLastOptimisedState_.timestamp).toSec();
        kinematics::Transformation T_WS_m1 = preLastOptimisedState_.T_WS;
        Eigen::Vector3d dr = r * (T_WS.r() - T_WS_m1.r());
        Eigen::AngleAxisd daa(T_WS.q() * T_WS_m1.q().inverse());
        daa.angle() *= r;
        T_WS.set(T_WS.r() + dr, T_WS.q() * Eigen::Quaterniond(daa));
      }
    }
    predictionTiming.stop();
    auto sensorTiming = inputTimings.measure("collect_gps_lidar_depth");
    // now also get all relevant GPS measurements received thus far
    while(!shutdown_ && !gpsMeasurementsReceived_.Empty() && gpsMeasurementsReceived_.queue_.front().timeStamp < multiFrame->timestamp())
    {
        if(gpsMeasurementsReceived_.PopBlocking(&gpsMeasurement))
        {
          gpsMeasurementDeque_.push_back(gpsMeasurement);
        }
    }

    // now also get all relevant LiDAR measurements received thus far
    lidarConsumerTimeNs_.store(multiFrame->timestamp().toNSec(), std::memory_order_relaxed);
    lidarMeasurementsReceived_.PopBefore(multiFrame->timestamp(), &lidarMeasurementDeque_);
    if (parameters_.lidar && useAlignmentFactors_) {
      const auto input = lidarMeasurementsReceived_.statistics();
      LOG_EVERY_N(INFO, 100) << "Realtime LiDAR aligned input: queued=" << input.queued
                           << ", pending scans=" << input.pendingScans
                           << ", resident bytes=" << input.residentBytes
                           << ", coalesced completed scans=" << input.coalescedScans
                           << ", overflow replaced scans=" << input.droppedScans
                           << ", rejected scans=" << input.rejectedScans;
    }

    // Get depth measurements: in stereo network, depth and multiFrame are perfectly synced.
    while(!shutdown_ && !depthMeasurementsReceived_.Empty() && depthMeasurementsReceived_.queue_.front().timeStamp <= multiFrame->timestamp())
    {
      if (depthMeasurementsReceived_.PopBlocking(&depthMeasurement))
      {
        depthMeasurementDeque_.push_back(depthMeasurement);
      }
    }
  }
  // success, frame processed. Need to remove from the queue, as getNextFrame only obtains a copy.
  consumeBackendFrame();

  // detection
  if(!ranDetection) {
    auto stage = frontendTimings.measure("detect_describe");
    TimerSwitchable detectTimer("1 DetectAndDescribe");
    if(parameters_.frontend.parallelise_detection) {
      std::vector<std::shared_ptr<std::thread>> detectionThreads;
      for(size_t im = 1; im < numCameras; ++im) {
        kinematics::Transformation T_WC = T_WS * (*parameters_.nCameraSystem.T_SC(im));
        if(!multiFrame->image(im).empty()) {
          detectionThreads.emplace_back(
              new std::thread(&Frontend::detectAndDescribe, &frontend_,
                              im,  multiFrame, T_WC, nullptr));
        }
      }
      kinematics::Transformation T_WC0 = T_WS * (*parameters_.nCameraSystem.T_SC(0));
      if(!multiFrame->image(0).empty()) {
        frontend_.detectAndDescribe(0, multiFrame, T_WC0, nullptr);
      }
      for(size_t i = 0; i < detectionThreads.size(); ++i) {
        detectionThreads[i]->join();
      }
    } else {
      for(size_t im = 0; im < numCameras; ++im) {
        kinematics::Transformation T_WC = T_WS * (*parameters_.nCameraSystem.T_SC(im));
        if(!multiFrame->image(im).empty()) {
          frontend_.detectAndDescribe(im,  multiFrame, T_WC, nullptr);
        }
      }
    }
    if(!frontend_.isInitialized() && multiFrame->numKeypoints() < 15) {
      LOG(WARNING) << "Not enough keypoints (" << multiFrame->numKeypoints()
                   << ") -- cannot initialise yet.";
      stage.stop();
      logFrontend("insufficient_keypoints", true);
      return true;
    }
    detectTimer.stop();
  }
  logFrontend("complete", false);
  if (!independent) frameTiming.backendStart = frameTiming.stages.now();
  auto& stages = frameTiming.stages;

  // IMPORTANT: the matcher needs the optimiser to be finished:
  if(optimisationThread_.joinable()) {
    auto stage = stages.measure("wait_previous_optimisation");
    // in the very beginning, we can't join because it was not started
    optimisationThread_.join();
  }

  // now store last optimised state for later use
  auto refreshTiming = stages.measure("refresh_state_and_trim_imu");
  if (estimator_.numFrames() > 0) {
    const StateId currentId = estimator_.currentStateId();
    lastOptimisedState_.T_WS = estimator_.pose(currentId);
    SpeedAndBias speedAndBias = estimator_.speedAndBias(currentId);
    lastOptimisedState_.v_W = speedAndBias.head<3>();
    lastOptimisedState_.b_g = speedAndBias.segment<3>(3);
    lastOptimisedState_.b_a = speedAndBias.tail<3>();
    lastOptimisedState_.id = currentId;
    lastOptimisedState_.timestamp = estimator_.timestamp(currentId);
    if (estimator_.numFrames() > 1) {
      const StateId previousId(currentId.value() - 1);
      preLastOptimisedState_.T_WS = estimator_.pose(previousId);
      preLastOptimisedState_.id = previousId;
      preLastOptimisedState_.timestamp = estimator_.timestamp(previousId);
    }
  }

  // break here since all local threads joined
  if(shutdown_) {
    return false;
  }

  // remove imuMeasurements from deque
  if (parameters_.imu.use && lastOptimisedState_.id.isInitialised()) {
    const Time keepFrom = lastOptimisedState_.timestamp - Duration(imuHistoryMargin);
    while (imuMeasurementDeque_.size() > 1 && imuMeasurementDeque_[1].timeStamp <= keepFrom) {
      imuMeasurementDeque_.pop_front();
    }
  }
  refreshTiming.stop();

  // DRT-l + short-window VI-BA startup stage (before first addStates into OKVIS graphs).
  if (viInitializer_ && estimator_.numFrames() == 0) {
    auto initStage = stages.measure("vi_initializer");
    ViInitializer::Output initOut;
    const bool ready = viInitializer_->addFrame(multiFrame, imuMeasurementDeque_, &initOut);
    initStage.stop();

    const Time safeTrim = viInitializer_->safeImuTrimTime();
    if (safeTrim.toNSec() > 0) {
      initImuTrimTimeNs_.store(safeTrim.toNSec(), std::memory_order_relaxed);
      while (imuMeasurementDeque_.size() > 2 && imuMeasurementDeque_[1].timeStamp < safeTrim) {
        imuMeasurementDeque_.pop_front();
      }
      lidarConsumerTimeNs_.store(safeTrim.toNSec(), std::memory_order_relaxed);
      lidarMeasurementsReceived_.PopBefore(safeTrim, nullptr);
      while (!gpsMeasurementsReceived_.Empty() &&
             gpsMeasurementsReceived_.queue_.front().timeStamp < safeTrim) {
        gpsMeasurementsReceived_.PopNonBlocking(&gpsMeasurement);
      }
      while (!depthMeasurementsReceived_.Empty() &&
             depthMeasurementsReceived_.queue_.front().timeStamp < safeTrim) {
        depthMeasurementsReceived_.PopNonBlocking(&depthMeasurement);
      }
    }

    if (!ready) {
      frameTiming.log(*multiFrame, "drt_init_collecting");
      return true;
    }

    // Align secondary sensor queues to the first frame of the accepted initialization window.
    const Time windowStartTime = initOut.frames.front()->timestamp();
    const Time windowEndTime = initOut.frames.back()->timestamp();
    lidarConsumerTimeNs_.store(windowStartTime.toNSec(), std::memory_order_relaxed);
    lidarMeasurementsReceived_.PopBefore(windowStartTime, nullptr);
    while (!gpsMeasurementsReceived_.Empty() &&
           gpsMeasurementsReceived_.queue_.front().timeStamp < windowStartTime) {
      gpsMeasurementsReceived_.PopNonBlocking(&gpsMeasurement);
    }
    while (!depthMeasurementsReceived_.Empty() &&
           depthMeasurementsReceived_.queue_.front().timeStamp < windowStartTime) {
      depthMeasurementsReceived_.PopNonBlocking(&depthMeasurement);
    }

    const bool committed = estimator_.initialiseFromWindow(
        initOut.frames, initOut.isKeyframe, initOut.T_WS, initOut.speedAndBiases,
        imuMeasurementDeque_, initOut.priorConfig, initOut.landmarks);
    if (!committed) {
      LOG(WARNING) << "[ThreadedSlam] Failed to commit DRT-l initialized window; resetting.";
      viInitializer_->reset();
      estimator_.clear();
      frameTiming.log(*multiFrame, "drt_init_commit_failed");
      return true;
    }

    frontend_.setInitialized(true);
    const StateId latestId = estimator_.currentStateId();
    lastOptimisedState_.T_WS = estimator_.pose(latestId);
    const SpeedAndBias latestSb = estimator_.speedAndBias(latestId);
    lastOptimisedState_.v_W = latestSb.head<3>();
    lastOptimisedState_.b_g = latestSb.segment<3>(3);
    lastOptimisedState_.b_a = latestSb.tail<3>();
    lastOptimisedState_.id = latestId;
    lastOptimisedState_.timestamp = estimator_.timestamp(latestId);
    if (estimator_.numFrames() > 1) {
      const StateId prevId(latestId.value() - 1);
      preLastOptimisedState_.T_WS = estimator_.pose(prevId);
      preLastOptimisedState_.id = prevId;
      preLastOptimisedState_.timestamp = estimator_.timestamp(prevId);
    }

    // Prepare gyro sample at latest initialized frame and run publish/marginalise handoff.
    Eigen::Vector3d gyr(0.0, 0.0, 0.0);
    const auto rightImu = std::lower_bound(
        imuMeasurementDeque_.cbegin(), imuMeasurementDeque_.cend(), windowEndTime,
        [](const ImuMeasurement& sample, const Time& t) { return sample.timeStamp < t; });
    if (rightImu != imuMeasurementDeque_.cend()) {
      gyr = rightImu->measurement.gyroscopes;
      if (rightImu->timeStamp > windowEndTime && rightImu != imuMeasurementDeque_.cbegin()) {
        const auto& leftImu = *std::prev(rightImu);
        const double weight = (windowEndTime - leftImu.timeStamp).toSec() /
                              (rightImu->timeStamp - leftImu.timeStamp).toSec();
        gyr = ((1.0 - weight) * leftImu.measurement.gyroscopes + weight * gyr).eval();
      }
    }

    ImuMeasurementDeque frameImuMeasurements = imuMeasurementDeque_;
    MultiFramePtr latestFrame = initOut.frames.back();
    if (!independent) {
      optimisationThread_ = std::thread(&ThreadedSlam::optimisePublishMarginalise,
                                        this, latestFrame, gyr, std::move(frameImuMeasurements),
                                        std::move(frameTiming));
    } else {
      optimisePublishMarginalise(latestFrame, gyr, std::move(frameImuMeasurements),
                                 std::move(frameTiming));
    }
    return true;
  }

  // start the matching
  Time matchingStart = Time::now();
  TimerSwitchable matchTimer("2 Match");
  bool asKeyframe = false;

  auto addStateTiming = stages.measure("add_state");
  const bool stateAdded = estimator_.addStates(multiFrame, imuMeasurementDeque_, asKeyframe);
  addStateTiming.stop();
  if (!stateAdded) {
    LOG(ERROR)<< "Failed to add state! will drop multiframe.";
    matchTimer.stop();
    frameTiming.log(*multiFrame, "add_state_failed");
    return true;
  }
  else{

    // Also add Lidar Measurements as Live Factors; doing it here before the dataAssociationAndInitialization
    // ensures that we can add the factors before the first optimization

    if(useAlignmentFactors_)
    {
      auto alignmentTiming = stages.measure("live_alignment");
      TimerSwitchable tProcessLiveDepthLidar("8 Processing data for map-to-frame factors");

      // Motion Compensation of LiDAR Point Cloud
      kinematics::Transformation T_WS_live = estimator_.pose(StateId(multiFrame->id()));
      if(parameters_.lidar) {
        if (submapConfig_.usePointToPlaneFactors ? bool(previousPlaneMap_) : previousSubmap_ != nullptr) {

          LidarMotionUndistortion motionUndistortion(lastOptimisedState_, T_WS_live, T_SD_,
                                                    lidarMeasurementDeque_, imuMeasurementDeque_);

          auto deskewTiming = stages.measure("lidar_deskew");
          TimerSwitchable tLiveUndistortion("8.1 Live undistortion");
          const bool deskewed = motionUndistortion.deskew();
          tLiveUndistortion.stop();
          deskewTiming.stop();

          auto filterTiming = stages.measure("lidar_filter");
          TimerSwitchable tFilterObserved("8.2 Filter observed points");
          size_t observed_points = 0;
          bool overlapEvaluated = false;
          if (deskewed && submapConfig_.usePointToPlaneFactors) {
            // Spread the bounded search pool across occupied spatial voxels,
            // expanding it when the initial pool yields too few valid planes.
            {
              auto stage = stages.measure("lidar_voxel_candidates");
              motionUndistortion.voxelDownsample(submapConfig_.voxelGridResolution);
            }
            auto& candidates = motionUndistortion.deskewedDownsampledPointCloud();
            overlapEvaluated = !candidates.empty();
            const size_t maximum = submapConfig_.lidarMaxPlaneCandidates
                ? std::min(candidates.size(), submapConfig_.lidarMaxPlaneCandidates)
                : candidates.size();
            const size_t initial = submapConfig_.lidarMaxPlaneCandidates
                ? std::min<size_t>(maximum, 4096) : maximum;
            LidarMotionUndistortion::PlaneFilterStatistics stats;
            observed_points = motionUndistortion.filterPlaneCandidates(previousPlaneMap_,
                estimator_.pose(StateId(previousSubmapId_)), submapConfig_.sensorError,
                initial, maximum, submapConfig_.numSubmapFactors,
                submapConfig_.voxelGridResolution, &stats, &stages);
            LOG_EVERY_N(INFO, 100) << "Live LiDAR plane candidates: initial " << stats.initial
                                  << ", maximum " << stats.maximum << ", queried " << stats.queried
                                  << ", expanded " << stats.expanded << ", valid " << observed_points;
          } else if (deskewed) {
            overlapEvaluated = !motionUndistortion.deskewedDownsampledPointCloud().empty();
            observed_points = motionUndistortion.filterObserved(previousSubmap_, estimator_.pose(StateId(previousSubmapId_)));
          }
          if (!deskewed) {
            LOG_EVERY_N(WARNING, 40) << "Skipped live LiDAR factors: incomplete motion propagation"
                << "; rays=" << lidarMeasurementDeque_.size()
                << ", scan begin ns=" << (lidarMeasurementDeque_.empty()
                    ? 0 : lidarMeasurementDeque_.front().timeStamp.toNSec())
                << ", scan end ns=" << (lidarMeasurementDeque_.empty()
                    ? 0 : lidarMeasurementDeque_.back().timeStamp.toNSec())
                << ", anchor ns=" << lastOptimisedState_.timestamp.toNSec()
                << ", image ns=" << multiFrame->timestamp().toNSec()
                << ", IMU count=" << imuMeasurementDeque_.size()
                << ", IMU begin ns=" << (imuMeasurementDeque_.empty()
                    ? 0 : imuMeasurementDeque_.front().timeStamp.toNSec())
                << ", IMU end ns=" << (imuMeasurementDeque_.empty()
                    ? 0 : imuMeasurementDeque_.back().timeStamp.toNSec());
          }
          // For point-to-plane, count valid spatial candidates before the final
          // factor limit, rather than raw duplicates or the truncated factor set.
          if (overlapEvaluated && observed_points < submapConfig_.numSubmapFactors){
              noOverlapCounter_++;
          }
          else if (overlapEvaluated){
              noOverlapCounter_ = 0;
          }
          tFilterObserved.stop();
          filterTiming.stop();

          auto downsampleTiming = stages.measure("lidar_downsample");
          TimerSwitchable tDownsampling("8.3 Downsampling");
          if (submapConfig_.usePointToPlaneFactors)
            motionUndistortion.randomDownsample(submapConfig_.numSubmapFactors);
          else
            motionUndistortion.downsample(submapConfig_.numSubmapFactors, submapConfig_.voxelGridResolution);
          tDownsampling.stop();
          downsampleTiming.stop();
          
          if(alignmentPublishCallback_){
            alignmentPublishCallback_(multiFrame->timestamp(), T_WS_live, motionUndistortion.deskewedDownsampledPointCloud(), false);
          } 
          // Also add LiDAR Factors (live factors only)
          std::vector<float> sensorErrors(motionUndistortion.deskewedDownsampledPointCloud().size(), submapConfig_.sensorError);
          if (!sensorErrors.empty()) {
            auto stage = stages.measure("add_lidar_factors");
            estimator_.addSubmapAlignmentConstraints(
                previousSubmap_, previousSubmapId_, multiFrame->id(),
                motionUndistortion.deskewedDownsampledPointCloud(), sensorErrors, true, "Tukey",
                previousPlaneMap_, submapConfig_.usePointToPlaneFactors);
          }
        }
      }
      else {
        auto depthTiming = stages.measure("prepare_live_depth");
        std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>> livePoints;
        std::vector<float> liveSigmas;
        computeLiveDepthMeasurements(T_WS_live, multiFrame->timestamp(), livePoints, liveSigmas);
        depthTiming.stop();

        if (livePoints.size() > 0.05*submapConfig_.numSubmapFactors) {
          if(alignmentPublishCallback_){
            alignmentPublishCallback_(multiFrame->timestamp(), T_WS_live, livePoints, false);
          }

          {
            auto stage = stages.measure("add_depth_factors");
            estimator_.addSubmapAlignmentConstraints(previousSubmap_, previousSubmapId_, multiFrame->id(),
                                                      livePoints, liveSigmas, false, "Tukey");
          }
          float sigmaMean = 0;
          for (size_t ii = 0; ii < liveSigmas.size(); ii++) {
            sigmaMean += liveSigmas[ii];
          }
          DLOG(INFO) << "Map-to-frame factor added "<< previousSubmapId_ << "-" 
            << multiFrame->id() << " with " << livePoints.size()
            << " with uncertainty " << sigmaMean / liveSigmas.size() << std::endl;
          // saveAlignedPoints(multiFrame->id(), livePoints,
          //                   "frame2map_"+std::to_string(previousSubmapId_));
        }  
      }
      tProcessLiveDepthLidar.stop();
    }
  }
  // Check if we need new kf due to lidar overlap
  // A frontend proposal requests a backend update. The backend retains the
  // original geometric keyframe decision; a timer/low-overlap request alone
  // must not force every admitted image into the persistent keyframe graph.
  bool kfPrior = false;
  if(submapConfig_.useMap2LiveFactors && parameters_.lidar){
    const bool lidarPrior = needsNewLidarKeyframe();
    // A low-overlap sequence can otherwise fill the entire monocular window
    // with nearly co-located views. Still notify the submapper of the event.
    kfPrior = lidarPrior && !submapConfig_.lidarVisualKeyframes;
    if(lidarPrior) {
      lidarKeyframes_.insert(StateId(multiFrame->id()));
    }
  }

  // call the matcher
  auto associationTiming = stages.measure("visual_association");
  const bool associated = frontend_.dataAssociationAndInitialization(
      estimator_, parameters_, multiFrame, kfPrior, &asKeyframe);
  associationTiming.stop();
  if(!associated && !frontend_.isInitialized()) {
    LOG(WARNING) << "Not enough matches, cannot initialise";
    frontend_.clear();
    estimator_.clear();
    lastOptimisedState_ = State{};
    preLastOptimisedState_ = State{};
    publishTrackingSnapshot(); // Invalidate the old map with a newer feedback version.
    frameTiming.log(*multiFrame, "insufficient_matches");
    return false;
  }
  estimator_.setKeyframe(StateId(multiFrame->id()), asKeyframe);
  matchTimer.stop();

  // Add GPS Measurements
  auto gpsTiming = stages.measure("add_gps");
  estimator_.addGpsMeasurementsOnAllGraphs(gpsMeasurementDeque_, imuMeasurementDeque_);
  gpsTiming.stop();
  auto trimTiming = stages.measure("trim_sensor_buffers");

  // remove gpsMeasurements from deque
  while(!shutdown_ && !gpsMeasurementDeque_.empty() && gpsMeasurementDeque_.front().timeStamp < multiFrame->timestamp() )
  {
    gpsMeasurementDeque_.pop_front();
  }

  // remove lidarMeasurements from deque
  while(!shutdown_ && !lidarMeasurementDeque_.empty() && lidarMeasurementDeque_.front().timeStamp < multiFrame->timestamp() )
  {
    lidarMeasurementDeque_.pop_front();
  }

  // remove depthMeasurements from deque
  while(!shutdown_ && !depthMeasurementDeque_.empty() && depthMeasurementDeque_.front().timeStamp <= multiFrame->timestamp() ) {
    depthMeasurementDeque_.pop_front();
  }
  trimTiming.stop();

  {
    auto stage = stages.measure("apply_submap_alignments");
    processPendingSubmapAlignments();
  }

  // start optimise, publish&visualise, marginalise:
  auto prepareOptimisationTiming = stages.measure("prepare_realtime_optimisation");
  Eigen::Vector3d gyr(0,0,0);
  const auto rightImu = std::lower_bound(imuMeasurementDeque_.cbegin(), imuMeasurementDeque_.cend(),
      imageTime, [](const ImuMeasurement& sample, const Time& time) {
        return sample.timeStamp < time;
      });
  if (rightImu != imuMeasurementDeque_.cend()) {
    gyr = rightImu->measurement.gyroscopes;
    if (rightImu->timeStamp > imageTime && rightImu != imuMeasurementDeque_.cbegin()) {
      const auto& leftImu = *std::prev(rightImu);
      const double weight = (imageTime - leftImu.timeStamp).toSec()
                          / (rightImu->timeStamp - leftImu.timeStamp).toSec();
      gyr = ((1.0 - weight) * leftImu.measurement.gyroscopes + weight * gyr).eval();
    }
  }
  Time now = Time::now();
  double dt = parameters_.estimator.realtime_time_limit-(now-matchingStart).toSec();
  if(dt < 0.0) {
    dt = 0.01;
  }
  if(parameters_.estimator.enforce_realtime) {
    estimator_.setOptimisationTimeLimit(dt,
          parameters_.estimator.realtime_min_iterations);
  }
  // The publication/mapping pipeline may still need this frame interval for
  // asynchronous sensor propagation. It is carried only with the in-flight
  // update and released once all consumers finish; no per-frame history is kept.
  ImuMeasurementDeque frameImuMeasurements = imuMeasurementDeque_;
  prepareOptimisationTiming.stop();
  if (!independent) {
    optimisationThread_ = std::thread(&ThreadedSlam::optimisePublishMarginalise,
                                      this, multiFrame, gyr, std::move(frameImuMeasurements),
                                      std::move(frameTiming));
  }

  // kick off posegraph optimisation, if needed, too...
  if(estimator_.needsFullGraphOptimisation()) {
    if(fullGraphOptimisationThread_.joinable()) {
      fullGraphOptimisationThread_.join();
    }
    //std::cout << "launching full graph optimisation" << std::endl;
    // hack: call full graph optimisation
    fullGraphOptimisationThread_ = std::thread([this, timestamp = multiFrame->timestamp()] {
      timing::FrameTimings workerTimings(frameTimingsEnabled_);
      auto solveTiming = workerTimings.measure("optimise_full_graph");
      estimator_.optimiseFullGraph(parameters_.estimator.full_graph_iterations,
                                   posegraphOptimisationSummary_,
                                   parameters_.estimator.full_graph_num_threads, false);
      solveTiming.stop();
      workerTimings.logFullGraph(timestamp.toNSec());
    });
  }

  // LocalMapping-style ownership: the independent backend performs its complete
  // sliding-window update on this thread. Apart from bounding active work to one,
  // this lets backendLoop report solver failures and clean up instead of allowing
  // an uncaught exception in a transient optimisation thread to terminate the app.
  if (independent)
    optimisePublishMarginalise(multiFrame, gyr, std::move(frameImuMeasurements),
                              std::move(frameTiming));

  return true;
}

void ThreadedSlam::optimisePublishMarginalise(MultiFramePtr multiFrame,
                                              const Eigen::Vector3d& gyroReading,
                                              ImuMeasurementDeque frameImuMeasurements,
                                              BackendTiming frameTiming) {
  kinematics::Transformation T_WS;
  SpeedAndBias speedAndBiases;
  const size_t numCameras = parameters_.nCameraSystem.numCameras();
  std::optional<PublicationData> pendingPublication;
  auto& stages = frameTiming.stages;

  // optimise (if initialised)
  auto solveTiming = stages.measure("optimise_realtime_graph");
  TimerSwitchable optimiseTimer("3 Optimise");
  std::vector<StateId> updatedStatesRealtime;
  estimator_.optimiseRealtimeGraph(
      parameters_.estimator.realtime_max_iterations, updatedStatesRealtime,
      parameters_.estimator.realtime_num_threads,
      false, false, frontend_.isInitialized(), &stages);
  optimiseTimer.stop();
  solveTiming.stop();

  // import pose graph optimisation
  std::vector<StateId> updatedStatesSync;
  if(estimator_.isLoopClosureAvailable()) {
    OKVIS_ASSERT_TRUE(Exception,
                      !estimator_.isLoopClosing(),
                      "loop closure available, but still loop closing -- bug")
    auto stage = stages.measure("import_full_graph");
    TimerSwitchable synchronisationTimer("5 Import full optimisation");
    estimator_.synchroniseRealtimeAndFullGraph(updatedStatesSync);
    synchronisationTimer.stop();
  }

  // prepare for publishing
  auto publicationTiming = stages.measure("prepare_publication");
  TimerSwitchable publishTimer("4 Prepare publishing");
  T_WS = estimator_.pose(StateId(multiFrame->id()));
  speedAndBiases = estimator_.speedAndBias(StateId(multiFrame->id()));
  StateId id(multiFrame->id());
  State state;
  state.id = id;
  state.T_WS = T_WS;
  state.v_W = speedAndBiases.head<3>();
  state.b_g = speedAndBiases.segment<3>(3);
  state.b_a = speedAndBiases.tail<3>();
  state.omega_S = gyroReading - speedAndBiases.segment<3>(3);
  state.timestamp = multiFrame->timestamp();
  state.previousImuMeasurements = frameImuMeasurements;
  state.isKeyframe = estimator_.isKeyframe(id);
  state.isOnlineExtrinsics = parameters_.camera.online_calibration.do_extrinsics;
  if (state.isOnlineExtrinsics && depthCamera_) {
    for (size_t camIndex = 0; camIndex < numCameras; ++camIndex) {
      if (parameters_.nCameraSystem.cameraType(camIndex).isUsedMapping) {
        if (parameters_.nCameraSystem.cameraType(camIndex).depthType.needRectify) {
          state.extrinsics[camIndex] = estimator_.extrinsics(id, camIndex) * T_rect_;
        }
        else {
          state.extrinsics[camIndex] = estimator_.extrinsics(id, camIndex);
        }
        T_SD_ = state.extrinsics[camIndex]; // update T_SD (D: corresponding camera)
      }
    }
  }

  AlignedMap<uint64_t, kinematics::Transformation> T_AiW;
  if (estimator_.T_AiS_.count(id)) {
    AlignedMap<uint64_t, kinematics::Transformation> T_AiS = estimator_.T_AiS_.at(id);
    for (const auto &T_AS : T_AiS) {
      T_AiW[T_AS.first] = T_AS.second * T_WS.inverse();
    }
  }
  state.T_AiW = T_AiW;
  estimator_.getObservedIds(state.id, state.covisibleFrameIds);

  TrackingState trackingState;
  if(lidarKeyframes_.count(id) == 0){
    trackingState.isLidarKeyframe = false;
  }
  else{
    trackingState.isLidarKeyframe = true;
  }
  trackingState.id = id;
  trackingState.isKeyframe = estimator_.isKeyframe(id);
  trackingState.recognisedPlace = estimator_.closedLoop(id);
  const double trackingQuality = estimator_.trackingQuality(id);
  if(trackingQuality < 0.01) {
    trackingState.trackingQuality = TrackingQuality::Lost;
  } else if (trackingQuality < 0.3){
    trackingState.trackingQuality = TrackingQuality::Marginal;
  } else {
    trackingState.trackingQuality = TrackingQuality::Good;
  }
  trackingState.currentKeyframeId = estimator_.mostOverlappedStateId(id, false);

  // re-propagate
  hasStarted_.store(true);

  // now publish
  if(optimisedGraphCallback_) {
    // current state & tracking info via State and Tracking State.
    // the graph:
    std::vector<StateId> updatedStateIds;
    auto& publicationData = pendingPublication.emplace();
    publicationData.state = state;
    publicationData.trackingState = trackingState;
    publicationData.updatedStates.reset(new AlignedMap<StateId, State>());
    if(updatedStatesSync.size()>0) {
      updatedStateIds = updatedStatesSync;
    } else {
      updatedStateIds = updatedStatesRealtime;
    }
    for(const auto & id : updatedStateIds) {
      kinematics::Transformation T_WS = estimator_.pose(id);
      SpeedAndBias speedAndBias = estimator_.speedAndBias(id);
      Time timestamp = estimator_.timestamp(id);
      const bool isKeyframe = estimator_.isKeyframe(id);
      const bool isCurrentState = id == state.id;
      ImuMeasurementDeque imuMeasurements = isCurrentState ? frameImuMeasurements : ImuMeasurementDeque{};
      const Eigen::Vector3d omega_S = isCurrentState ? state.omega_S : Eigen::Vector3d::Zero();
      std::set<StateId> observedIds;
      if (isCurrentState) observedIds = state.covisibleFrameIds;
      else estimator_.getObservedIds(id, observedIds);
      AlignedVector<Eigen::Vector3d> gpsPoints;
      estimator_.gpsMeasurements(id, gpsPoints);
      (*publicationData.updatedStates)[id] = State{T_WS, speedAndBias.head<3>(),
                                    speedAndBias.segment<3>(3), speedAndBias.tail<3>(),
                                    omega_S, timestamp, id, imuMeasurements, isKeyframe,
                                    AlignedMap<uint64_t, kinematics::Transformation>(),
                                    observedIds, true,
                                    false, AlignedMap<uint64_t, kinematics::Transformation>(),
                                    estimator_.T_GW(), gpsPoints};
    }
    for (const auto &id : affectedStates_) {
      kinematics::Transformation T_WS = estimator_.pose(id);
      SpeedAndBias speedAndBias = estimator_.speedAndBias(id);
      Time timestamp = estimator_.timestamp(id);
      const bool isCurrentState = id == state.id;
      ImuMeasurementDeque imuMeasurements = isCurrentState ? frameImuMeasurements : ImuMeasurementDeque{};
      const Eigen::Vector3d omega_S = isCurrentState ? state.omega_S : Eigen::Vector3d::Zero();
      std::set<StateId> observedIds;
      estimator_.getObservedIds(id, observedIds);
      AlignedVector<Eigen::Vector3d> gpsPoints;
      estimator_.gpsMeasurements(id, gpsPoints);
      (*publicationData.updatedStates)[id]
        = State{T_WS,
                speedAndBias.head<3>(),
                speedAndBias.segment<3>(3),
                speedAndBias.tail<3>(),
                omega_S,
                timestamp,
                id,
                imuMeasurements,
                estimator_.isKeyframe(id),
                AlignedMap<uint64_t, kinematics::Transformation>(),
                observedIds, false,
                false, AlignedMap<uint64_t, kinematics::Transformation>(),
                estimator_.T_GW(), gpsPoints};
    }
    affectedStates_.clear();

    // landmarks:
    publicationData.landmarksPublish = std::make_shared<MapPointVector>();
    estimator_.getLandmarkPositions(*publicationData.landmarksPublish, true);

    // if(realtimePropagation_) {
    //   // pass on into IMU processing loop for realtime propagation later.
    //   // queue size 1 because we can afford to lose them; re-prop. just needs newest stuff.
    //   const bool overrun2 = lastOptimisedQueue_.PushNonBlockingDroppingIfFull(publicationData,3);
    //   if(overrun2) {
    //     LOG(WARNING) << "publication (full update) overrun 2: dropping";
    //   }
    // }

    // Update Realtime Trajectory object
    std::set<StateId> affectedStateIds;
    trajectory_.update(publicationData.trackingState, publicationData.updatedStates, affectedStateIds);
  }
  publishTimer.stop();
  publicationTiming.stop();

  // visualise
  TimerSwitchable visualisationTimer("6 Visualising");
  if(parameters_.output.display_overhead) {
    auto stage = stages.measure("prepare_overhead_image");
    TimerSwitchable visualisation1Timer("6.1 Visualising overhead");
    // draw debug overhead image
    cv::Mat image(580, 580, CV_8UC3);
    image.setTo(cv::Scalar(10, 10, 10));
    estimator_.drawOverheadImage(image);
    overheadImages_.PushNonBlockingDroppingIfFull(image,1);
    visualisation1Timer.stop();
  }
  if(parameters_.output.display_matches && displayIntervalMs_.load() >= 0) {
    auto stage = stages.measure("prepare_match_image");
    TimerSwitchable visualisation2Timer("6.2 Prepare visualising matches");
    // draw matches
    // fill in information that requires access to estimator.
    ViVisualizer::VisualizationData::Ptr visualizationDataPtr(
          new ViVisualizer::VisualizationData());
    visualizationDataPtr->observations.resize(multiFrame->numKeypoints());
    ViSlamBackend::LandmarkEstimate landmark;
    okvis::ObservationVector::iterator it = visualizationDataPtr
        ->observations.begin();
    for (size_t camIndex = 0; camIndex < numCameras; ++camIndex) {
      visualizationDataPtr->T_SCi.push_back(
        estimator_.extrinsics(estimator_.currentStateId(), camIndex));
      for (size_t k = 0; k < multiFrame->numKeypoints(camIndex); ++k) {
        OKVIS_ASSERT_TRUE_DBG(Exception,it != visualizationDataPtr->observations.end(),
                              "Observation-vector not big enough")
        it->keypointIdx = k;
        multiFrame->getKeypoint(camIndex, k, it->keypointMeasurement);
        multiFrame->getKeypointSize(camIndex, k, it->keypointSize);
        it->cameraIdx = camIndex;
        it->frameId = multiFrame->id();
        it->landmarkId = multiFrame->landmarkId(camIndex, k);
        it->track = multiFrame->featureTrack(camIndex, k);
        cv::KeyPoint keypoint;
        multiFrame->getCvKeypoint(camIndex, k, keypoint);
        it->keypointAngle = keypoint.angle;
        if (estimator_.getLandmarkEstimate(LandmarkId(it->landmarkId), landmark) &&
            estimator_.isObserved(KeypointIdentifier(it->frameId, camIndex, k))) {
          it->landmark_W = landmark.point;
          it->classification = landmark.classification;
          it->isInitialized = landmark.isInitialised;
        } else {
          it->landmark_W = Eigen::Vector4d(0, 0, 0, 0);
          it->landmarkId = 0;
          it->track.association = FeatureAssociation::None;
          // set to infinity to tell visualizer that landmark is not added...
        }
        ++it;
      }
    }
    visualizationDataPtr->T_WS = estimator_.pose(estimator_.currentStateId());
    visualizationDataPtr->currentFrames = multiFrame;
    visualizationDataPtr->isKeyframe = trackingState.isKeyframe;
    visualizationDataPtr->recognisedPlace = trackingState.recognisedPlace;
    if(trackingState.trackingQuality == TrackingQuality::Lost) {
      visualizationDataPtr->trackingQuality =
          ViVisualizer::VisualizationData::TrackingQuality::Lost;
    } else if(trackingState.trackingQuality == TrackingQuality::Marginal) {
      visualizationDataPtr->trackingQuality =
          ViVisualizer::VisualizationData::TrackingQuality::Marginal;
    }
    visualisation2Timer.stop();
    visualisationData_.PushNonBlockingDroppingIfFull(visualizationDataPtr,1);
  }
  visualisationTimer.stop();

  // apply marginalisation strategy
  bool expand = true;
  auto marginalisationTiming = stages.measure("marginalise");
  TimerSwitchable marginaliseTimer("7 Marginalise");
  estimator_.applyStrategy(
        size_t(parameters_.estimator.num_keyframes),
        size_t(parameters_.estimator.num_loop_closure_frames),
    size_t(parameters_.estimator.num_imu_frames), affectedStates_, expand, &stages);
  marginaliseTimer.stop();
  marginalisationTiming.stop();
  if (independentTracking()) {
    auto stage = stages.measure("publish_tracking_snapshot");
    publishTrackingSnapshot();
  }
  // Lightweight immutable tracking feedback must become visible BEFORE a
  // bounded full-graph publication queue can block this backend. Keep every
  // accepted publication and its existing queue policy; only its handoff moves.
  if (pendingPublication) {
    auto stage = stages.measure("enqueue_publication");
    TimerSwitchable publicationWait("4.1 Full publication queue wait");
    publicationPending_.fetch_add(1);
    if (blocking_ || parameters_.estimator.memory_bounded) {
      if (!publicationQueue_.PushBlockingIfFull(*pendingPublication, blocking_ ? 1 : 3))
        publicationPending_.fetch_sub(1);
    } else if (publicationQueue_.PushNonBlockingDroppingIfFull(*pendingPublication, 3)) {
      publicationPending_.fetch_sub(1);
      LOG(ERROR) << "publication (full update) overrun: dropping";
    }
  }
  frameTiming.log(*multiFrame, "complete");
}

bool ThreadedSlam::needsNewLidarKeyframe()
{
  if (submapConfig_.usePointToPlaneFactors ? bool(previousPlaneMap_) : previousSubmap_ != nullptr) {
    if(noOverlapCounter_ > 1){
      DLOG(INFO) << "Manually triggering new KF for lidar tracking!!! For lastOptimisedState.id = " << lastOptimisedState_.id.value();
      noOverlapCounter_ = 0;
      return true;
    }
  }
  return false;
}


// Loop to process visualisations.
void ThreadedSlam::visualisationLoop(bool frontendTracking)
{
  auto next = std::chrono::steady_clock::now();
  auto& input = frontendTracking ? trackingVisualisationData_ : visualisationData_;
  auto& output = frontendTracking ? trackingVisualisationImages_ : visualisationImages_;
  while (!shutdown_) {
    ViVisualizer::VisualizationData::Ptr visualisationData;
    if(input.PopBlocking(&visualisationData)) {
      const int interval = displayIntervalMs_.load();
      const auto now = std::chrono::steady_clock::now();
      if (interval < 0 || now < next) continue;
      next = now + std::chrono::milliseconds(interval);
      std::vector<cv::Mat> outImages(parameters_.nCameraSystem.numCameras());
      for (size_t i = 0; i < parameters_.nCameraSystem.numCameras(); ++i) {
        if(parameters_.nCameraSystem.cameraType(i).isUsed
           && !visualisationData->currentFrames->image(i).empty()) {
          outImages[i] = visualizer_.drawMatches(visualisationData, i);
        }
      }
      output.PushNonBlockingDroppingIfFull(outImages,1);
    } else {
      return;
    }
  }
}

// Loop to process publishing.
void ThreadedSlam::publishingLoop()
{
  while (!shutdown_) {
    PublicationData publicationData;
    if(publicationQueue_.PopBlocking(&publicationData)) {
      if(optimisedGraphCallback_) {
        timing::FrameTimings timings(frameTimingsEnabled_);
        auto stage = timings.measure("callback");
        TimerSwitchable callbackTimer("4.2 Full publication callback");
        optimisedGraphCallback_(publicationData.state, publicationData.trackingState,
                                publicationData.updatedStates, publicationData.landmarksPublish);
        callbackTimer.stop();
        stage.stop();
        timings.logPublication(publicationData.state.timestamp.toNSec(),
                               publicationData.state.id.value());
      }
      publicationPending_.fetch_sub(1);
    } else {
      return;
    }
  }
}

// trigger display (needed because OSX won't allow threaded display)
void ThreadedSlam::display(std::map<std::string, cv::Mat> &images)
{

  std::vector<cv::Mat> outImages(parameters_.nCameraSystem.numCameras());
  if(visualisationImages_.PopNonBlocking(&outImages)) {
    // draw
    for (size_t i = 0; i < parameters_.nCameraSystem.numCameras(); i++) {
      std::string name;
      if(parameters_.nCameraSystem.cameraType(i).isColour) {
        name = "rgb"+std::to_string(i);
      } else {
        name = "cam"+std::to_string(i);
      }
      if(!outImages[i].empty()) {
        images[name] = outImages[i];
      }
    }
  }

  // Image-rate frontend diagnostics have their own bounded queue and topic names.
  if (trackingVisualisationImages_.PopNonBlocking(&outImages)) {
    for (size_t i = 0; i < outImages.size(); ++i) {
      const std::string name = parameters_.nCameraSystem.cameraType(i).isColour ? "rgb" : "cam";
      if (!outImages[i].empty()) images["tracks_" + name + std::to_string(i)] = outImages[i];
    }
  }

  // top view
  cv::Mat topDebugImg;
  if(overheadImages_.PopNonBlocking(&topDebugImg)) {
    if(!topDebugImg.empty()) {
      images["Top Debug View"] = topDebugImg;
    }
  }
}

void ThreadedSlam::stopThreading() {
  if (shutdown_) {
    return;
  }

  try {
    // process all received
    while (processFrame()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    flushPendingUpdates();
  } catch (const std::exception& error) {
    // Explicit processFrame/flush calls surface backend failures. Destruction must
    // still join every worker rather than throw with a joinable std::thread.
    LOG(ERROR) << "SLAM drainage failed: " << error.what();
  } catch (...) {
    LOG(ERROR) << "SLAM drainage failed with an unknown worker exception";
  }
  stopBackend(); // Ownership returns to this shutdown thread before touching the graph.
  if (optimisationThread_.joinable()) optimisationThread_.join();

  // Optional queries run on immutable snapshots. Drain/join their worker
  // before estimator teardown and apply any ready proposal on this owner.
  frontend_.finishPlaceRecognition();
  if (frontend_.processPendingLoopClosures(estimator_, parameters_))
    hasAlignmentUpdates_ = true;

  // stop CNN stuff
  frontend_.endCnnThreads();

  if(optimisationThread_.joinable()) {
    optimisationThread_.join(); // this should not be necessary after having called processFrame.
  }

  // shutdown queues
  imuMeasurementsReceived_.Shutdown();
  cameraMeasurementsReceived_.Shutdown();
  gpsMeasurementsReceived_.Shutdown();
  lidarMeasurementsReceived_.Shutdown();
  depthMeasurementsReceived_.Shutdown();
  submapAlignmentFactorsReceived_.Shutdown();
  visualisationImages_.Shutdown();
  visualisationData_.Shutdown();
  trackingVisualisationImages_.Shutdown();
  trackingVisualisationData_.Shutdown();
  publicationQueue_.Shutdown();
  lastOptimisedQueue_.Shutdown();

  // Force background optimisation to finish, including final mapping factors.
  if(fullGraphOptimisationThread_.joinable() || hasAlignmentUpdates_) {
    LOG(INFO) << "wait for background optimisation to finish...";
    if (fullGraphOptimisationThread_.joinable()) fullGraphOptimisationThread_.join();
    std::vector<StateId> precedingFinalSync;
    if (hasAlignmentUpdates_ && estimator_.numFrames() > 0) {
      if (estimator_.isLoopClosureAvailable())
        estimator_.synchroniseRealtimeAndFullGraph(precedingFinalSync);
      LOG(INFO) << "Optimising final sparse graph with remaining submap constraints";
      estimator_.optimiseFullGraph(parameters_.estimator.full_graph_iterations,
          posegraphOptimisationSummary_, parameters_.estimator.full_graph_num_threads, false);
      const auto& summary = posegraphOptimisationSummary_;
      if (summary.message.rfind("Root BA ", 0) == 0) {
        LOG(INFO) << "Final submap graph: " << summary.message
                  << " termination=" << ::ceres::TerminationTypeToString(summary.termination_type)
                  << " total_s=" << summary.total_time_in_seconds;
      } else {
        LOG(INFO) << "Final submap graph: " << summary.BriefReport()
                  << " total_s=" << summary.total_time_in_seconds;
      }
      hasAlignmentUpdates_ = false;
    }
    // import pose graph optimisation
    if (estimator_.isLoopClosureAvailable()) {
      OKVIS_ASSERT_TRUE(Exception,
                        !estimator_.isLoopClosing(),
                        "loop closure available, but still loop closing -- bug")
      LOG(INFO) << "import final background optimisation and publish...";
      TimerSwitchable synchronisationTimer("5 Import full optimisation");
      std::vector<StateId> updatedStates;
      estimator_.synchroniseRealtimeAndFullGraph(updatedStates);
      updatedStates.insert(updatedStates.end(), precedingFinalSync.begin(), precedingFinalSync.end());
      std::sort(updatedStates.begin(), updatedStates.end());
      updatedStates.erase(std::unique(updatedStates.begin(), updatedStates.end()), updatedStates.end());
      synchronisationTimer.stop();

      // prepare publishing
      StateId currentId = estimator_.currentStateId();
      kinematics::Transformation T_WS = estimator_.pose(currentId);
      SpeedAndBias speedAndBiases = estimator_.speedAndBias(currentId);
      State state;
      state.id = currentId;
      state.T_WS = T_WS;
      state.v_W = speedAndBiases.head<3>();
      state.b_g = speedAndBiases.segment<3>(3);
      state.b_a = speedAndBiases.tail<3>();
      state.omega_S.setZero(); // FIXME: use actual value
      state.timestamp = estimator_.timestamp(currentId);
      state.isKeyframe = estimator_.isKeyframe(currentId);
      TrackingState trackingState;
      trackingState.id = currentId;
      trackingState.isKeyframe = estimator_.isKeyframe(currentId);
      trackingState.recognisedPlace = estimator_.closedLoop(currentId);
      const double trackingQuality = estimator_.trackingQuality(currentId);
      if (trackingQuality < 0.01) {
        trackingState.trackingQuality = TrackingQuality::Lost;
      } else if (trackingQuality < 0.3) {
        trackingState.trackingQuality = TrackingQuality::Marginal;
      } else {
        trackingState.trackingQuality = TrackingQuality::Good;
      }
      trackingState.currentKeyframeId = estimator_.mostOverlappedStateId(currentId, false);
      hasStarted_.store(true);

      // now publish
      if (optimisedGraphCallback_) {
        // current state & tracking info via State and Tracking State.
        PublicationData publicationData;
        publicationData.state = state;
        publicationData.trackingState = trackingState;
        publicationData.updatedStates.reset(new AlignedMap<StateId, State>());
        for (const auto &id : updatedStates) {
          kinematics::Transformation T_WS = estimator_.pose(id);
          SpeedAndBias speedAndBias = estimator_.speedAndBias(id);
          Time timestamp = estimator_.timestamp(id);
          ImuMeasurementDeque imuMeasurements;
          const Eigen::Vector3d omega_S = Eigen::Vector3d::Zero();
          std::set<StateId> observedIds;
          estimator_.getObservedIds(id, observedIds);
          (*publicationData.updatedStates)[id] =
            State{T_WS, speedAndBias.head<3>(), speedAndBias.segment<3>(3), speedAndBias.tail<3>(),
                  omega_S, timestamp, id, imuMeasurements, estimator_.isKeyframe(id),
                  AlignedMap<uint64_t, kinematics::Transformation>(), observedIds, true,
                  false, AlignedMap<uint64_t, kinematics::Transformation>(),
                  kinematics::Transformation::Identity(), AlignedVector<Eigen::Vector3d>()};
          affectedStates_.erase(id); // do not separately publish as affected state...
        }
        for (const auto &id : affectedStates_) {
          kinematics::Transformation T_WS = estimator_.pose(id);
          SpeedAndBias speedAndBias = estimator_.speedAndBias(id);
          Time timestamp = estimator_.timestamp(id);
          ImuMeasurementDeque imuMeasurements;
          const Eigen::Vector3d omega_S = Eigen::Vector3d::Zero();
          std::set<StateId> observedIds;
          estimator_.getObservedIds(id, observedIds);
          (*publicationData.updatedStates)[id]
            = State{T_WS,
                    speedAndBias.head<3>(),
                    speedAndBias.segment<3>(3),
                    speedAndBias.tail<3>(),
                    omega_S,
                    timestamp,
                    id,
                    imuMeasurements,
                    estimator_.isKeyframe(id),
                    AlignedMap<uint64_t, kinematics::Transformation>(),
                    observedIds, false,
                    false, AlignedMap<uint64_t, kinematics::Transformation>(),
                    kinematics::Transformation::Identity(), AlignedVector<Eigen::Vector3d>()};
        }
        affectedStates_.clear();

        // landmarks:
        publicationData.landmarksPublish = std::make_shared<MapPointVector>();
        estimator_.getLandmarkPositions(*publicationData.landmarksPublish);

        // and publish
        optimisedGraphCallback_(publicationData.state,
                                publicationData.trackingState,
                                publicationData.updatedStates,
                                publicationData.landmarksPublish);
      }
    }
  }

  // end remaining threads
  shutdown_ = true;
  if(visualisationThread_.joinable()) {
    visualisationThread_.join();
  }
  if (trackingVisualisationThread_.joinable()) trackingVisualisationThread_.join();
  if(publishingThread_.joinable()) {
    publishingThread_.join();
  }
}

void ThreadedSlam::writeFinalTrajectoryCsv()
{
  // thread safety -- join running stuff
  stopThreading();

  // trajectory writing
  if(!finalTrajectoryCsvFileName_.empty()) {
    estimator_.writeFinalCsvTrajectory(finalTrajectoryCsvFileName_, rpg_);
  }
}

void ThreadedSlam::writeGlobalTrajectoryCsv(const std::string& csvFileName)
{
  std::lock_guard<std::recursive_mutex> owner(backendOwnerMutex_);
  if (optimisationThread_.joinable()) optimisationThread_.join();
  if (fullGraphOptimisationThread_.joinable()) fullGraphOptimisationThread_.join();
  estimator_.writeGlobalCsvTrajectory(csvFileName);
}

void ThreadedSlam::doFinalBa()
{
  processPendingSubmapAlignments();

  // thread safety -- join running stuff
  stopThreading();

  if (parameters_.estimator.memory_bounded) {
    LOG(INFO) << "Skipping final full-history bundle adjustment in bounded-memory mode; "
                 "the corrected sparse graph and full trajectory remain available.";
    return;
  }

  // now call it
  const int numThreads = parameters_.estimator.realtime_num_threads
      +parameters_.estimator.full_graph_num_threads;
  const bool do_extrinsics_final_ba =
      parameters_.camera.online_calibration.do_extrinsics_final_ba;
  const double sigma_r = do_extrinsics_final_ba ?
                         parameters_.camera.online_calibration.sigma_r_final_ba :
                         0.0;
  const double sigma_alpha = do_extrinsics_final_ba ?
                             parameters_.camera.online_calibration.sigma_alpha_final_ba :
                             0.0;
  std::set<StateId> updatedStatesBa;
  estimator_.doFinalBa(100, posegraphOptimisationSummary_, updatedStatesBa,
      sigma_r, sigma_alpha, numThreads, true);

  // prepare publishing
  StateId currentId = estimator_.currentStateId();
  kinematics::Transformation T_WS = estimator_.pose(currentId);
  SpeedAndBias speedAndBiases = estimator_.speedAndBias(currentId);
  State state;
  state.id = currentId;
  state.T_WS = T_WS;
  state.v_W = speedAndBiases.head<3>();
  state.b_g = speedAndBiases.segment<3>(3);
  state.b_a = speedAndBiases.tail<3>();
  state.omega_S.setZero(); // FIXME: use actual value
  state.timestamp = estimator_.timestamp(currentId);
  state.isKeyframe = estimator_.isKeyframe(currentId);
  TrackingState trackingState;
  trackingState.id = currentId;
  trackingState.isKeyframe = estimator_.isKeyframe(currentId);
  trackingState.recognisedPlace = estimator_.closedLoop(currentId);
  const double trackingQuality = estimator_.trackingQuality(currentId);
  if(trackingQuality < 0.01) {
    trackingState.trackingQuality = TrackingQuality::Lost;
  } else if (trackingQuality < 0.3){
    trackingState.trackingQuality = TrackingQuality::Marginal;
  } else {
    trackingState.trackingQuality = TrackingQuality::Good;
  }
  trackingState.currentKeyframeId = estimator_.mostOverlappedStateId(currentId, false);
  hasStarted_.store(true);

  // now publish
  if(optimisedGraphCallback_) {
    // current state & tracking info via State and Tracking State.
    std::vector<StateId> updatedStateIds;
    PublicationData publicationData;
    publicationData.state = state;
    publicationData.trackingState = trackingState;
    publicationData.updatedStates.reset(new AlignedMap<StateId, State>());
    for(const auto & id : updatedStatesBa) {
      kinematics::Transformation T_WS = estimator_.pose(id);
      SpeedAndBias speedAndBias = estimator_.speedAndBias(id);
      Time timestamp = estimator_.timestamp(id);
      ImuMeasurementDeque imuMeasurements;
      const Eigen::Vector3d omega_S = Eigen::Vector3d::Zero();
      std::set<StateId> observedIds;
      estimator_.getObservedIds(id, observedIds);
      (*publicationData.updatedStates)[id] =
          State{T_WS, speedAndBias.head<3>(),speedAndBias.segment<3>(3),
          speedAndBias.tail<3>(),omega_S, timestamp, id, imuMeasurements,
          estimator_.isKeyframe(id),
          AlignedMap<uint64_t, kinematics::Transformation>(), observedIds, true,
          false, AlignedMap<uint64_t, kinematics::Transformation>(),
          kinematics::Transformation::Identity(), AlignedVector<Eigen::Vector3d>()};
    }
    for (const auto &id : affectedStates_) {
      kinematics::Transformation T_WS = estimator_.pose(id);
      SpeedAndBias speedAndBias = estimator_.speedAndBias(id);
      Time timestamp = estimator_.timestamp(id);
      ImuMeasurementDeque imuMeasurements;
      const Eigen::Vector3d omega_S = Eigen::Vector3d::Zero();
      std::set<StateId> observedIds;
      estimator_.getObservedIds(id, observedIds);
      (*publicationData.updatedStates)[id]
        = State{T_WS,
                speedAndBias.head<3>(),
                speedAndBias.segment<3>(3),
                speedAndBias.tail<3>(),
                omega_S,
                timestamp,
                id,
                imuMeasurements,
                estimator_.isKeyframe(id),
                AlignedMap<uint64_t, kinematics::Transformation>(),
                observedIds, false,
                false, AlignedMap<uint64_t, kinematics::Transformation>(),
                kinematics::Transformation::Identity(), AlignedVector<Eigen::Vector3d>()};
    }
    affectedStates_.clear();

    // landmarks:
    publicationData.landmarksPublish = std::make_shared<MapPointVector>();
    estimator_.getLandmarkPositions(*publicationData.landmarksPublish);

    // and publish
    optimisedGraphCallback_(publicationData.state, publicationData.trackingState,
                            publicationData.updatedStates, publicationData.landmarksPublish);
  }
}

bool ThreadedSlam::saveMap() {
  // thread safety -- join running stuff
  stopThreading();

  // now call it
  if(!finalTrajectoryCsvFileName_.empty()) {
    return estimator_.saveMap(mapCsvFileName_);
  }
  return false;
}

void ThreadedSlam::dumpGpsResiduals(const std::string &gpsResCsvFileName)
{
  // thread safety -- join running stuff
  stopThreading();

  // call residual writer on graph
  estimator_.dumpGpsResiduals(gpsResCsvFileName);


}

void ThreadedSlam::computeLiveDepthMeasurements(
  const kinematics::Transformation& T_WS_live,
  const okvis::Time& curTime,
  std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>& livePoints,
  std::vector<float>& liveSigmas) {

  livePoints.clear();
  liveSigmas.clear();

  if (previousSubmap_ && !depthMeasurementDeque_.empty()) {
    // {M}: previous submap pose
    // {D}: depth camera pose in multiFrame
    const kinematics::Transformation T_WD = T_WS_live * T_SD_;
    const kinematics::Transformation T_WM = estimator_.pose(StateId(previousSubmapId_));
    const kinematics::Transformation T_MD = T_WM.inverse() * T_WD;

    for (size_t i = 0; i < depthMeasurementDeque_.size(); i ++) {
      CameraMeasurement liveDepth = depthMeasurementDeque_[i];

      // Precompute point in depth camera frame
      cv::Mat lowDepth, lowSigma;
      cv::resize(liveDepth.measurement.depthImage, lowDepth, cv::Size(),
        1.0 / submapConfig_.depthImageResDownsampling, 
        1.0 / submapConfig_.depthImageResDownsampling, cv::INTER_NEAREST);

      if (submapConfig_.useUncertainty && !liveDepth.measurement.sigmaImage.empty()) {
        cv::resize(liveDepth.measurement.sigmaImage, lowSigma, cv::Size(), 
          1.0 / submapConfig_.depthImageResDownsampling,
          1.0 / submapConfig_.depthImageResDownsampling, cv::INTER_NEAREST);
      }

      int depthWidth = lowDepth.cols;
      int depthHeight = lowDepth.rows;

      // T_delta = T_{D}{D_meas} where the latter is depth frame when measurement actually happens.
      kinematics::Transformation T_delta(Eigen::Matrix4d::Identity());
      if (depthMeasurementDeque_[i].timeStamp != curTime) {
        // Pose interpolation 
        okvis::State stateMeas;
        if (!trajectory_.getState(depthMeasurementDeque_[i].timeStamp, stateMeas)) {
          okvis::State latestTrajState;
          const std::set<StateId> allIds = trajectory_.stateIds();
          if (!allIds.empty()) {
            StateId latestTrajId = *allIds.rbegin(); // get the most recently added id
            trajectory_.getState(latestTrajId, latestTrajState);
            double deltaTime = (curTime-latestTrajState.timestamp).toSec();
            double deltaTime0 = (depthMeasurementDeque_[i].timeStamp-latestTrajState.timestamp).toSec();
            float interpWeight = deltaTime0/deltaTime;
            if (interpWeight > 0 && interpWeight < 1) {
              Eigen::Vector3d interpPos = (1-interpWeight)*latestTrajState.T_WS.r() + interpWeight*T_WS_live.r();
              Eigen::Quaterniond interpQuat = latestTrajState.T_WS.q().slerp(interpWeight, T_WS_live.q());
              okvis::kinematics::Transformation T_interp(interpPos, interpQuat);
              stateMeas.T_WS = T_interp;
            }
          }
        }
        T_delta = T_WD.inverse() * (stateMeas.T_WS * T_SD_);
      }

      std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>> observedPoints;
      std::vector<float> observedSigmas;

      // Uniformly sample depths and sigmas
      for (int x = 0; x < depthWidth; x+=10) {
        for (int y = 0; y < depthHeight; y+=10) {
          Eigen::Vector2f imagePoint_xy(static_cast<float>(x), static_cast<float>(y));
          Eigen::Vector3f cameraPoint;
          depthCamera_->model.backProject(imagePoint_xy, &cameraPoint);

          float pointZ = lowDepth.at<float>(y,x);
          float sigmaZ = submapConfig_.sensorError;
          if (submapConfig_.useUncertainty && !lowSigma.empty()) {
            sigmaZ = lowSigma.at<float>(y,x);
          }

          if (pointZ < submapConfig_.near_plane || pointZ > submapConfig_.far_plane || sigmaZ > 3.0) continue;
          
          cameraPoint = cameraPoint * pointZ;

          Eigen::Vector3f p_M = (T_MD*T_delta).T3x4().cast<float>() * cameraPoint.homogeneous();
          std::optional<float> occ = okvis::interpFieldMeanOccup<se::Safe::On>(*previousSubmap_, p_M);
          std::optional<Eigen::Vector3f> gradf = okvis::gradFieldMeanOccup<se::Safe::On>(*previousSubmap_, p_M);
          const float occ_margin = 2.0f;
          if (occ && gradf) {
            if (occ.value() > -occ_margin && occ.value() < occ_margin && gradf.value().norm() >= 1e-03) {
              Eigen::Vector3f p_S = (T_SD_*T_delta).T3x4().cast<float>() * cameraPoint.homogeneous();
              observedPoints.push_back(p_S);
              observedSigmas.push_back(sigmaZ);
            }
          } 
        }
      }
      // Downample points based on uncertainty
      if (observedPoints.size() > submapConfig_.numSubmapFactors) {
        okvis::downsamplePointsUncertainty(observedPoints, observedSigmas, 
                                    livePoints, liveSigmas,
                                    submapConfig_.numSubmapFactors);
      } 
      else {
        livePoints = observedPoints;
        liveSigmas = observedSigmas;
      }     
    }
  }
}

void ThreadedSlam::saveAlignedPoints(size_t id,
                                     std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>> points,
                                     std::string type) {
  kinematics::Transformation T_WS = estimator_.pose(StateId(id));
  size_t Npoints = points.size();
  pcl::PointCloud<pcl::PointXYZ> cloud;
  cloud.width = Npoints;
  cloud.height = 1;
  cloud.is_dense = false;
  cloud.resize (cloud.width * cloud.height);
  size_t tmpCnt = 0;
  for (auto& point: cloud) {
    Eigen::Vector3d point_S = points[tmpCnt].cast<double>();
    Eigen::Vector3d point_W = (T_WS.T() * point_S.homogeneous()).head<3>();
    point.x = point_W(0);
    point.y = point_W(1);
    point.z = point_W(2);
    tmpCnt ++;
  }
  
  std::string mesh_numbering;
  if (id < 10) {
    mesh_numbering = "00000" + std::to_string(id);
  }
  else if (id < 100) {
    mesh_numbering = "0000" + std::to_string(id);
  }
  else if (id < 1000) {
    mesh_numbering = "000" + std::to_string(id);
  }
  else if (id < 10000) {
    mesh_numbering = "00" + std::to_string(id);
  }
  else if (id < 100000) {
    mesh_numbering = "0" + std::to_string(id);
  }
  else if (id < 1000000) {
    mesh_numbering = std::to_string(id);
  }
  
  std::string saveName = finalTrajectoryCsvFileName_.substr(0, finalTrajectoryCsvFileName_.find("okvis2"))
    + type + '_' + mesh_numbering + ".ply";
  pcl::io::savePLYFileASCII (saveName, cloud);
}

void ThreadedSlam::writeDebugStatisticsCsv(const std::string& csvFilePrefix)
{
  std::lock_guard<std::recursive_mutex> owner(backendOwnerMutex_);
  if (optimisationThread_.joinable()) optimisationThread_.join();
  if (fullGraphOptimisationThread_.joinable()) fullGraphOptimisationThread_.join();
  estimator_.writeLidarDebugStatisticsCsv(csvFilePrefix);
 
}

}  // namespace okvis
