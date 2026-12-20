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
 * @file Parameters.hpp
 * @brief This file contains struct definitions that encapsulate parameters and settings.
 * @author Stefan Leutenegger
 * @author Andreas Forster
 */

#ifndef INCLUDE_OKVIS_PARAMETERS_HPP_
#define INCLUDE_OKVIS_PARAMETERS_HPP_

#include <set>
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Woverloaded-virtual"
#include <opencv2/core.hpp>
#pragma GCC diagnostic pop
#include <Eigen/Dense>
#include <okvis/Time.hpp>
#include <okvis/cameras/NCameraSystem.hpp>
#include <okvis/kinematics/Transformation.hpp>
#include <optional>

/// \brief okvis Main namespace of this package.
namespace okvis {

/// @brief Struct that contains all the camera calibration information.
struct CameraCalibration {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  okvis::kinematics::Transformation T_SC;   ///< Transformation from camera to sensor (IMU) frame.
  Eigen::Vector2i imageDimension;           ///< Image dimension. [pixels]
  Eigen::VectorXd distortionCoefficients;   ///< Distortion Coefficients.
  Eigen::Vector2d focalLength;              ///< Focal length.
  Eigen::Vector2d principalPoint;           ///< Principal point.
  std::string cameraModel;                  ///< camera model. ('pinhole' 'eucm')
  Eigen::Vector2d eucmParameters;           ///< alpha, beta eucm parameters

  /// \brief Distortion type. ('radialtangential' 'radialtangential8' 'equdistant')
  std::string distortionType;

  cameras::NCameraSystem::CameraType cameraType; ///< Some additional info about the camera.
};

/*!
 * \brief Camera parameters.
 *
 * A simple struct to specify properties of a Camera.
 *
 */
struct CameraParameters{
  double timestamp_tolerance; ///< Stereo frame out-of-sync tolerance. [s]
  std::set<size_t> sync_cameras; ///< The cameras that will be synchronised.
  std::vector<size_t> stereo_indices; ///< camera indices for the left and right camera for the stereo network

  /// \brief Image timestamp error. [s] timestamp_camera_correct = timestamp_camera - image_delay.
  double image_delay;

  /**
   * @brief Some parameters to set the online calibrator.
   */
  struct OnlineCalibrationParameters {
    bool do_extrinsics; ///< Do we online-calibrate extrinsics?
    bool do_extrinsics_final_ba; ///< Do we calibrate extrinsics in final BA?
    double sigma_r; ///< T_SCi position prior stdev [m]
    double sigma_alpha; ///< T_SCi orientation prior stdev [rad]
    double sigma_r_final_ba; ///< T_SCi position prior stdev in final BA [m]
    double sigma_alpha_final_ba; ///< T_SCi orientation prior stdev in final BA [rad]
  };

  OnlineCalibrationParameters online_calibration; ///< Online calibration parameters.
};

/*!
 * \brief IMU parameters.
 *
 * A simple struct to specify properties of an IMU.
 *
 */
struct ImuParameters{
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  bool use; ///< Use the IMU at all?
  okvis::kinematics::Transformation T_BS; ///< Transform from Body frame to IMU (sensor frame S).
  double a_max;  ///< Accelerometer saturation. [m/s^2]
  double g_max;  ///< Gyroscope saturation. [rad/s]
  double sigma_g_c;  ///< Gyroscope noise density.
  double sigma_bg;  ///< Initial gyroscope bias.
  double sigma_a_c;  ///< Accelerometer noise density.
  double sigma_ba;  ///< Initial accelerometer bias
  double sigma_gw_c; ///< Gyroscope drift noise density.
  double sigma_aw_c; ///< Accelerometer drift noise density.
  Eigen::Vector3d g0;  ///< Mean of the prior gyro bias.
  Eigen::Vector3d a0;  ///< Mean of the prior accelerometer bias.
  double g;  ///< Earth acceleration.
  Eigen::Vector3d s_a; ///< Scale factor for accelerometer measurements

  /**
   * @brief Sliding-window Block-NIS adaptive IMU noise scaling parameters.
   *
   * Keeps calibrated (sigma_g_c, sigma_a_c) as lower bounds and never scales bias random walks
   * (sigma_gw_c, sigma_aw_c). Disabled by default for backwards compatibility.
   */
  struct AdaptiveNoiseParameters {
    bool enabled = false; ///< Enable online adaptive IMU noise scaling.
    int window_size = 8; ///< Number of recent active IMU links averaged per update.
    int warmup_frames = 10; ///< Post-initialization optimizations before adaptation activates.
    double min_tracking_quality = 0.35; ///< Minimum visual tracking quality to allow inflation.
    int min_visual_observations = 15; ///< Minimum visual observations on newest frame to inflate.
    double max_gyro_scale = 5.0; ///< Upper bound on sigma_g_c multiplier (>= 1.0).
    double max_acc_scale = 5.0; ///< Upper bound on sigma_a_c multiplier (>= 1.0).
    double ema_alpha_up = 0.35; ///< Fast-attack EMA coefficient when target scale increases.
    double ema_alpha_down = 0.05; ///< Slow-decay EMA coefficient when target scale decreases.
    double max_edge_nis = 50.0; ///< Winsorization upper cap on single-edge normalized NIS.
    double nis_deadband = 0.25; ///< Nominal deadband above 1.0 to avoid jitter on calibrated noise.
    bool update_newest_factor = false; ///< Also refresh newest un-marginalized IMU edge in realtime graph.
  };

  AdaptiveNoiseParameters adaptive_noise; ///< Optional online adaptive IMU noise settings.
};

/**
 * @brief Parameters for detection etc.
 */
struct FrontendParameters {
  double detection_threshold; ///< Detection threshold. By default the uniformity radius in pixels.
  double absolute_threshold; ///< Absolute Harris corner threshold (noise floor).
  double matching_threshold; ///< BRISK descriptor matching threshold.
  int octaves; ///< Number of octaves for detection. 0 means single-scale at highest resolution.
  int max_num_keypoints; ///< Restrict to a maximum of this many keypoints per img (strongest ones).
  double keyframe_overlap; ///< Minimum field-of-view overlap.
  bool use_cnn; ///< Use the CNN (if available) to filter out dynamic content / sky.
  bool parallelise_detection; ///< Run parallel detect & describe.
  int num_matching_threads; ///< Parallelise matching with this number of threads.
  bool use_temporal_tracking = true; ///< LK tracks, reserved young tracks and BRISK map recovery.
  int track_min_length = 3; ///< Consecutive image observations before temporal landmark creation.
  double track_min_distance = 20.0; ///< Circular exclusion radius for tracked features. [pixels]
  double track_max_fb_error = 0.5; ///< Maximum forward/backward LK round-trip error (VINS: 0.5). [pixels]
  double track_max_gap = 0.5; ///< Reset image tracks after a larger image interval. [s]
  bool track_use_prediction = true; ///< VINS-style IMU-predicted 1-level LK initial flow with 3-level fallback.
  bool use_stereo_tracking = true; ///< VINS-style cam0->cam1 LK; cam1 inherits cam0 track IDs.
  bool use_monocular_multiview = false; ///< Initialise single-camera tracks from the active window.
  bool use_monocular_motion_filter = false; ///< Test temporal innovations against historical geometry.
  std::string moge_model; ///< MoGe-2 ViT-S .engine or .onnx path. Empty disables learned depth.
  int moge_tokens = 300; ///< ViT token budget per inference.
  int moge_stride = 1; ///< Infer every Nth admitted frame, never reuse a stale image.
  bool moge_depth_factors = false; ///< Add one-shot inverse-Z priors to learned seeds.
  bool moge_ordinal = false; ///< Add sparse, temporally consistent inverse-depth order constraints.
  bool display_temporal_matches = false; ///< Show OpenCV temporal LK match window in a background thread.
  bool independent_tracking = true; ///< Separate online tracking from the sliding-window backend.
  int tracking_max_landmarks = 2000; ///< Maximum landmarks in an immutable tracking map snapshot.
  double tracking_map_radius = 50.0; ///< Tracking map radius around the feedback pose. [m]
  double tracking_max_keyframe_interval = 0.25; ///< Maximum interval between backend candidates. [sensor s]
  double tracking_keyframe_translation = 0.5; ///< Translation requesting a backend candidate. [m]
  double tracking_keyframe_rotation = 0.15; ///< Rotation requesting a backend candidate. [rad]
  std::string superpoint_engine; ///< SuperPoint dense scores and local 256-D descriptors.
  std::string lightglue_engine; ///< Static, padded LightGlue matcher for successive monocular frames.
  double lightglue_threshold = 0.1; ///< Minimum mutual assignment confidence.
  bool lightglue_lk_refinement = false; ///< Refine accepted matches before backprojection.
  int lightglue_lk_window = 15; ///< Odd window width for single-level refinement.
  double lightglue_lk_max_correction = 2.; ///< Maximum displacement from the detection [px].
  double superpoint_pixel_sigma = 1.; ///< Reprojection noise for raw detections [px].
  double lightglue_lk_pixel_sigma = 1.; ///< Reprojection noise after successful refinement [px].
  bool useSuperPoint() const { return !superpoint_engine.empty(); }
  bool useDeepFeatures() const { return use_hfnet || useSuperPoint(); }
  bool use_hfnet = false; ///< Use HFNet TensorRT deep keypoints, 256-D descriptors, and 4096-D loop closure.
  std::string hfnet_local_engine = ""; ///< Path to TensorRT .engine built from hfnet_full_local.onnx.
  std::string hfnet_global_engine = ""; ///< Path to TensorRT .engine built from hfnet-onnx-float/hfnet.onnx.
  int hfnet_input_width = 640; ///< HFNet local inference width.
  int hfnet_input_height = 480; ///< HFNet local inference height.
  double hfnet_keypoint_threshold = 0.005; ///< Minimum HFNet keypoint score threshold.
  int hfnet_nms_radius = 4; ///< HFNet score-map NMS radius. [network pixels]
  double hfnet_matching_threshold = 0.7; ///< Maximum L2 distance for 256-D L2-normalized HFNet descriptors.
  double hfnet_loop_threshold = 0.75; ///< Minimum cosine similarity for 4096-D NetVLAD loop candidates.
};

/**
 * @brief Parameters regarding the estimator.
 */
struct EstimatorParameters {
  bool memory_bounded = true; ///< Release cold images and bound transient sensor working sets; no history disk archive.
  int realtime_lidar_buffer_scans = 16; ///< Pending complete scans; active scan is separately pinned.
  int realtime_lidar_buffer_bytes = 64 * 1024 * 1024; ///< Total packed live-scan payload budget.
  int num_keyframes; ///< Number of keyframes in optimisation window.
  int num_loop_closure_frames; ///< Number of loop closure frames in optimisation window.
  int num_imu_frames; ///< Number of frames linked by most recent nonlinear IMU error terms.
  bool do_loop_closures; ///< Whether to do VI-SLAM or VIO.
  bool do_final_ba; ///< Whether to run a final full BA.
  bool enforce_realtime; ///< Whether to limit the time budget for optimisation.
  int realtime_min_iterations; ///< Minimum number of iterations always performed.
  int realtime_max_iterations; ///< Never do more than these, even if not converged.
  double realtime_time_limit; ///< Time budget for realtime optimisation. [s]
  int realtime_num_threads; ///< Number of threads for the realtime optimisation.
  int full_graph_iterations; ///< Don't do more than these for the full (background) optimisation.
  int full_graph_num_threads; ///< Number of threads for the full (background) optimisation.
  double p_dbow; ///< Match threshold for dBoW -- unfortunately this varies with setups.
  double drift_percentage_heuristic; ///< % allowed drift in loop closures rel. to dist. travelled.
  // DRT-l + short-window VI-BA initialization settings (optional in YAML; defaults active when IMU is used).
  bool monocular_vi_refinement = false; ///< Local observability gates and staged VI refinement.
  bool use_drt_init = true; ///< Use DRT-l + short-window VI-BA initializer before first graph state.
  bool drt_strict_parity = false; ///< Official DRT-l parity mode (cam0 only, b_a=0, no stereo rescue).
  bool drt_allow_static_stereo_handoff = true; ///< Fast stereo handoff after verified stationary calibration.
  int drt_window_min_frames = 8; ///< Minimum keyframes in dynamic initialization window.
  int drt_window_max_frames = 12; ///< Maximum keyframes in dynamic initialization window.
  double drt_min_keyframe_dt = 0.12; ///< Minimum time spacing between candidate init keyframes [s].
  double drt_min_window_duration = 1.0; ///< Minimum total time span of dynamic init window [s].
  double drt_static_min_duration = 0.8; ///< Minimum stationary duration for static gyro/gravity calibration [s].
  bool drt_enable_zupt = true; ///< Enable dual visual+IMU zero-velocity update constraints during init.
  double drt_zupt_vel_sigma = 0.02; ///< ZUPT zero-velocity std [m/s].
  double drt_zupt_pos_sigma = 0.005; ///< ZUPT zero-relative-translation std [m].
  double drt_zupt_rot_sigma = 0.002; ///< ZUPT zero-relative-rotation std [rad].
};

/**
 * @brief Some options for how and what to output.
 */
struct OutputParameters {
    bool display_topview; ///< Displays top view (Non-causal part might be slow).
    bool display_matches; ///< Displays debug video and matches. May be slow.
    bool display_overhead; ///< Debug overhead image. Is slow.
    bool display_temporal_matches = false; ///< Displays OpenCV temporal LK match window (background thread).
    bool enable_submapping; //< Whether or not is submapping enabled
};
/**
  * @brief Struct to specify parameters of GPS sensor
  */
struct GpsParameters {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    std::string type; ///< Format of GPS data: "cartesian" | "geodetic" | "geodetic-leica":
    Eigen::Vector3d r_SA; ///< Translation IMU sensor to GPS antenna; known from calibration
    double yawErrorThreshold; /// < Threshold on maximum estimated yaw error [degree] for initialization
    bool robustGpsInit; /// < Flag if robust initialization is needed (low-grade GPS sensor)

    /// Default Constructor (no GPS)
    GpsParameters() : type("none"), r_SA(Eigen::Vector3d(0., 0., 0.)),
                      yawErrorThreshold(0.), robustGpsInit(false)
                      {}
};


/// @brief  Struct to specify the parameters of a LiDAR sensor
struct LidarParameters {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    okvis::kinematics::Transformation T_SL;   ///< Transformation from LiDAR to sensor (IMU) frame.
    float elevation_resolution_angle; ///< Resolution angle for the elevation of the LiDAR sensor
    float azimuth_resolution_angle; ///< Resolution angle for the azimuth of the LiDAR sensor
    double maximum_range = 50.0; ///< Maximum accepted LiDAR point range [m].
};


/// @brief Struct to combine all parameters and settings.
struct ViParameters {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  okvis::cameras::NCameraSystem nCameraSystem;  ///< Camera extrinsics and intrinsics.
  CameraParameters camera; ///< Camera parameters.
  ImuParameters imu; ///< Imu parameters.
  std::optional<GpsParameters> gps; ///< Gps parameters.
  std::optional<LidarParameters> lidar; ///< LiDAR parameters
  FrontendParameters frontend; ///< Frontend parameters.
  EstimatorParameters estimator; ///< Estimator parameters.
  OutputParameters output; ///< Output parameters.
  CameraCalibration rgb;  ///< RGB parameters.
  std::optional<bool> enable_cuda; ///< Select HFNet and LiDAR CUDA paths, realtime CUDA solving and frame timings together.
};

} // namespace okvis

#endif // INCLUDE_OKVIS_PARAMETERS_HPP_
