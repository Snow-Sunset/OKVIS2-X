// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include <Eigen/Core>

#include <okvis/FrameTypedefs.hpp>
#include <okvis/Measurements.hpp>
#include <okvis/MultiFrame.hpp>
#include <okvis/Parameters.hpp>
#include <okvis/Time.hpp>
#include <okvis/ViGraph.hpp>
#include <okvis/init/DrtInitializer.hpp>
#include <okvis/init/ShortWindowViRefiner.hpp>

namespace okvis {

/// \brief Unified visual-inertial startup coordinator supporting:
///   1) Stationary-to-moving startup (Welford static gyro/gravity calibration + fast stereo
///      handoff or static-anchored DRT-l + VI-BA),
///   2) Dynamic on-the-fly startup (DRT-l + short-window VI-BA with Schur observability gating),
///   3) Constant-velocity straight-line startup (stereo scale rescue + L2 b_a fallback to a0),
///   4) Safe IMU history trim watermark to prevent queue overflow during long stationary waits.
class ViInitializer {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  enum class State {
    Collecting,
    StationaryCalibrating,
    MotionCollecting,
    Initialised
  };

  struct Output {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    bool ready = false;
    bool usedStaticStereoHandoff = false;
    bool usedStereoScaleRescue = false;
    init::BiasObservabilityLevel observability = init::BiasObservabilityLevel::Rejected;
    size_t zuptFrameCount = 0;
    size_t zuptIntervalCount = 0;

    std::vector<MultiFramePtr> frames;
    std::vector<bool> isKeyframe;
    std::vector<kinematics::Transformation> T_WS;
    std::vector<SpeedAndBias> speedAndBiases;
    ViGraph::InitialPriorConfig priorConfig;
    std::vector<init::TriangulatedLandmark> landmarks;
  };

  explicit ViInitializer(const ViParameters& params);

  void reset();

  /// \brief Feed a newly arrived backend candidate MultiFrame and the available IMU deque.
  /// \return true if initialization succeeded and \p output is populated.
  bool addFrame(const MultiFramePtr& frame,
                const ImuMeasurementDeque& imuMeasurements,
                Output* output);

  State state() const { return state_; }
  bool isInitialised() const { return state_ == State::Initialised; }

  /// \brief Earliest timestamp that must still be retained in IMU queues (with interpolation margin).
  ///        Zero if no trim bound is available yet.
  Time safeImuTrimTime() const { return safeImuTrimTime_; }

  /// \brief Stationary gyro bias estimate accumulated so far (valid if staticSampleCount() > 0).
  const Eigen::Vector3d& staticBgMean() const { return statGyroMean_; }
  size_t staticSampleCount() const { return statImuCount_; }
  double staticDurationSec() const { return statDurationSec_; }

 private:
  struct StationaryCheck {
    bool isStationary = false;
    double flowMedianPx = 0.0;
    double flowP80Px = 0.0;
    size_t matchedTracks = 0;
  };

  StationaryCheck evaluateStationary(const MultiFrame& refFrame,
                                     const MultiFrame& currFrame,
                                     const ImuMeasurementDeque& imuMeasurements) const;

  void updateStaticCalibration(const ImuMeasurementDeque& imuMeasurements,
                               const Time& upToTime);

  bool tryStaticStereoHandoff(const ImuMeasurementDeque& imuMeasurements, Output* output);

  bool tryDynamicWindowInit(const ImuMeasurementDeque& imuMeasurements, Output* output);

  std::vector<init::FeatureTrackData> buildFilteredTracks(
      const std::vector<MultiFramePtr>& frames) const;

  void updateSafeTrimTime();

  ViParameters params_;
  State state_ = State::Collecting;
  bool hasStereo_ = false;
  double bearingSigmaRad_ = 1.5e-3;

  // Stationary tracking & Welford online statistics.
  MultiFramePtr lastObservedFrame_;
  MultiFramePtr staticStartFrame_;
  MultiFramePtr staticAnchorFrame_;
  Time staticStartTime_;
  Time lastStatImuTime_;
  double statDurationSec_ = 0.0;
  size_t statImuCount_ = 0;
  Eigen::Vector3d statGyroMean_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d statGyroM2_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d statAccMean_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d statAccM2_ = Eigen::Vector3d::Zero();
  bool hasStaticCalibration_ = false;

  // Dynamic candidate keyframe window.
  std::deque<MultiFramePtr> window_;
  bool windowStartsAtStaticAnchor_ = false;

  // Earliest IMU timestamp still needed by active candidate/static anchor.
  Time safeImuTrimTime_;
};

}  // namespace okvis
