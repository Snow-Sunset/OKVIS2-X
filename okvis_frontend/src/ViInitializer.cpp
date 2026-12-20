// SPDX-License-Identifier: BSD-3-Clause
#include <okvis/ViInitializer.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <unordered_map>
#include <unordered_set>

#include <glog/logging.h>

#include <okvis/TemporalMatching.hpp>
#include <okvis/triangulation/stereo_triangulation.hpp>

namespace okvis {

namespace {

constexpr double kImuTrimMarginSec = 0.08;
constexpr double kStaticFlowMedianMaxPx = 0.55;
constexpr double kStaticFlowP80MaxPx = 1.0;
constexpr size_t kStaticMinMatchedTracks = 20;
constexpr double kStaticMaxGyroDevRadS = 0.035;
constexpr double kStaticMaxAccNormDev = 0.6;
constexpr double kDynamicFastFlowPx = 15.0;

std::vector<bool> selectKeyframesInWindow(size_t N, size_t maxKeyframes) {
  std::vector<bool> isKf(N, false);
  if (N == 0) return isKf;
  isKf[0] = true;
  if (N > 1) isKf[N - 1] = true;
  if (maxKeyframes <= 2 || N <= 2) return isKf;

  const size_t interiorSlots = std::min(maxKeyframes - 2, N - 2);
  for (size_t s = 1; s <= interiorSlots; ++s) {
    const size_t idx = (s * (N - 1)) / (interiorSlots + 1);
    isKf[idx] = true;
  }
  return isKf;
}

double computeCameraFlowPx(const MultiFrame& prev, const MultiFrame& curr, size_t camIdx,
                           size_t* matchedOut = nullptr, double* p80Out = nullptr) {
  if (camIdx >= prev.numFrames() || camIdx >= curr.numFrames()) {
    if (matchedOut) *matchedOut = 0;
    if (p80Out) *p80Out = 1.0e6;
    return 1.0e6;
  }
  std::unordered_map<uint64_t, Eigen::Vector2d> prevPts;
  prevPts.reserve(prev.numKeypoints(camIdx));
  for (size_t k = 0; k < prev.numKeypoints(camIdx); ++k) {
    const auto tr = prev.featureTrack(camIdx, k);
    if (!tr.id) continue;
    Eigen::Vector2d pt;
    if (prev.getKeypoint(camIdx, k, pt)) prevPts[tr.id] = pt;
  }
  std::vector<double> disp;
  disp.reserve(curr.numKeypoints(camIdx));
  for (size_t k = 0; k < curr.numKeypoints(camIdx); ++k) {
    const auto tr = curr.featureTrack(camIdx, k);
    if (!tr.id) continue;
    const auto it = prevPts.find(tr.id);
    if (it == prevPts.end()) continue;
    Eigen::Vector2d pt;
    if (curr.getKeypoint(camIdx, k, pt)) {
      disp.push_back((pt - it->second).norm());
    }
  }
  if (matchedOut) *matchedOut = disp.size();
  if (disp.empty()) {
    if (p80Out) *p80Out = 1.0e6;
    return 1.0e6;
  }
  std::sort(disp.begin(), disp.end());
  if (p80Out) *p80Out = disp[std::min(disp.size() - 1, (disp.size() * 4) / 5)];
  return disp[disp.size() / 2];
}

double computeMedianFlowPx(const MultiFrame& prev, const MultiFrame& curr,
                           size_t* matchedOut = nullptr, double* p80Out = nullptr) {
  return computeCameraFlowPx(prev, curr, 0, matchedOut, p80Out);
}

}  // namespace

ViInitializer::ViInitializer(const ViParameters& params) : params_(params) {
  hasStereo_ = params_.nCameraSystem.numCameras() >= 2 &&
               params_.nCameraSystem.T_SC(0) != nullptr &&
               params_.nCameraSystem.T_SC(1) != nullptr;
  if (params_.nCameraSystem.numCameras() > 0 && params_.nCameraSystem.cameraGeometry(0)) {
    // Estimate average focal length in pixels for calibrated bearing sigma (~1.5 px).
    const auto geom = params_.nCameraSystem.cameraGeometry(0);
    Eigen::Vector3d rayCenter, rayRight;
    const double cx = 0.5 * double(geom->imageWidth());
    const double cy = 0.5 * double(geom->imageHeight());
    if (geom->backProject(Eigen::Vector2d(cx, cy), &rayCenter) &&
        geom->backProject(Eigen::Vector2d(cx + 1.0, cy), &rayRight)) {
      const double radPerPx = std::acos(
          std::clamp(rayCenter.normalized().dot(rayRight.normalized()), -1.0, 1.0));
      if (std::isfinite(radPerPx) && radPerPx > 1.0e-5 && radPerPx < 5.0e-2) {
        bearingSigmaRad_ = 1.5 * radPerPx;
      }
    }
  }
}

void ViInitializer::reset() {
  state_ = State::Collecting;
  lastObservedFrame_.reset();
  staticStartFrame_.reset();
  staticAnchorFrame_.reset();
  staticStartTime_ = Time(0);
  lastStatImuTime_ = Time(0);
  statDurationSec_ = 0.0;
  statImuCount_ = 0;
  statGyroMean_.setZero();
  statGyroM2_.setZero();
  statAccMean_.setZero();
  statAccM2_.setZero();
  hasStaticCalibration_ = false;
  window_.clear();
  windowStartsAtStaticAnchor_ = false;
  safeImuTrimTime_ = Time(0);
}

ViInitializer::StationaryCheck ViInitializer::evaluateStationary(
    const MultiFrame& refFrame,
    const MultiFrame& currFrame,
    const ImuMeasurementDeque& imuMeasurements) const {
  StationaryCheck chk;
  const Time t0 = refFrame.timestamp();
  const Time t1 = currFrame.timestamp();
  const double dt = (t1 - t0).toSec();
  if (dt <= 0.0) return chk;

  // 1) Visual check: require sufficient tracks and small median + 80th-percentile pixel motion
  //    on cam0, plus cam1 confirmation when stereo tracks are available.
  chk.flowMedianPx = computeCameraFlowPx(refFrame, currFrame, 0, &chk.matchedTracks, &chk.flowP80Px);
  if (chk.matchedTracks < kStaticMinMatchedTracks ||
      chk.flowMedianPx > kStaticFlowMedianMaxPx ||
      chk.flowP80Px > kStaticFlowP80MaxPx) {
    return chk;
  }
  if (hasStereo_ && refFrame.numFrames() > 1 && currFrame.numFrames() > 1) {
    size_t matchedCam1 = 0;
    double p80Cam1 = 0.0;
    const double medCam1 = computeCameraFlowPx(refFrame, currFrame, 1, &matchedCam1, &p80Cam1);
    if (matchedCam1 >= kStaticMinMatchedTracks &&
        (medCam1 > kStaticFlowMedianMaxPx || p80Cam1 > kStaticFlowP80MaxPx)) {
      return chk;
    }
  }

  // 2) IMU gyro & accelerometer variance / gravity norm check over [t0, t1].
  Eigen::Vector3d gMean = Eigen::Vector3d::Zero();
  Eigen::Vector3d aMean = Eigen::Vector3d::Zero();
  size_t count = 0;
  for (const auto& m : imuMeasurements) {
    if (m.timeStamp < t0) continue;
    if (m.timeStamp > t1) break;
    gMean += m.measurement.gyroscopes;
    aMean += m.measurement.accelerometers;
    ++count;
  }
  if (count < 4) return chk;
  gMean /= double(count);
  aMean /= double(count);

  const double imuRateHz = std::max(50.0, double(count) / std::max(dt, 1.0e-3));
  const double gyroStdLimit =
      std::clamp(5.0 * params_.imu.sigma_g_c * std::sqrt(imuRateHz), 0.015, 0.05);
  const double accStdLimit =
      std::clamp(5.0 * params_.imu.sigma_a_c * std::sqrt(imuRateHz), 0.15, 0.45);

  Eigen::Vector3d gVar = Eigen::Vector3d::Zero();
  Eigen::Vector3d aVar = Eigen::Vector3d::Zero();
  double maxGyroDev = 0.0;
  for (const auto& m : imuMeasurements) {
    if (m.timeStamp < t0) continue;
    if (m.timeStamp > t1) break;
    const Eigen::Vector3d dg = m.measurement.gyroscopes - gMean;
    const Eigen::Vector3d da = m.measurement.accelerometers - aMean;
    gVar += dg.cwiseProduct(dg);
    aVar += da.cwiseProduct(da);
    maxGyroDev = std::max(maxGyroDev, dg.norm());
  }
  gVar /= double(count);
  aVar /= double(count);

  const bool gyroOk = (gVar.cwiseSqrt().maxCoeff() < gyroStdLimit) &&
                      (maxGyroDev < kStaticMaxGyroDevRadS);
  const bool accOk = (aVar.cwiseSqrt().maxCoeff() < accStdLimit) &&
                     (std::abs((aMean - params_.imu.a0).norm() - params_.imu.g) <
                      kStaticMaxAccNormDev);
  chk.isStationary = gyroOk && accOk;
  return chk;
}

void ViInitializer::updateStaticCalibration(const ImuMeasurementDeque& imuMeasurements,
                                            const Time& upToTime) {
  for (const auto& m : imuMeasurements) {
    if (lastStatImuTime_.toNSec() != 0 && m.timeStamp <= lastStatImuTime_) continue;
    if (m.timeStamp < staticStartTime_) continue;
    if (m.timeStamp > upToTime) break;

    ++statImuCount_;
    const double invN = 1.0 / double(statImuCount_);
    const Eigen::Vector3d dg = m.measurement.gyroscopes - statGyroMean_;
    statGyroMean_ += dg * invN;
    statGyroM2_ += dg.cwiseProduct(m.measurement.gyroscopes - statGyroMean_);

    const Eigen::Vector3d da = m.measurement.accelerometers - statAccMean_;
    statAccMean_ += da * invN;
    statAccM2_ += da.cwiseProduct(m.measurement.accelerometers - statAccMean_);
    lastStatImuTime_ = m.timeStamp;
  }
  if (staticStartTime_.toNSec() != 0 && upToTime >= staticStartTime_) {
    statDurationSec_ = (upToTime - staticStartTime_).toSec();
    hasStaticCalibration_ =
        (statImuCount_ >= 40) && (statDurationSec_ >= params_.estimator.drt_static_min_duration);
  }
}

void ViInitializer::updateSafeTrimTime() {
  Time earliest(0);
  auto consider = [&](const MultiFramePtr& f) {
    if (!f) return;
    if (earliest.toNSec() == 0 || f->timestamp() < earliest) earliest = f->timestamp();
  };
  consider(staticStartFrame_);
  consider(staticAnchorFrame_);
  if (!window_.empty()) consider(window_.front());
  if (earliest.toNSec() == 0) consider(lastObservedFrame_);

  if (earliest.toNSec() > 0) {
    const Duration margin(kImuTrimMarginSec);
    safeImuTrimTime_ = (earliest > Time(0) + margin) ? (earliest - margin) : Time(0);
  }
}

bool ViInitializer::tryStaticStereoHandoff(const ImuMeasurementDeque& imuMeasurements,
                                           Output* output) {
  if (!hasStereo_ || !hasStaticCalibration_ || !staticStartFrame_ || !staticAnchorFrame_) {
    return false;
  }
  if (staticStartFrame_->timestamp() >= staticAnchorFrame_->timestamp()) return false;

  // Gravity-aligned static pose at zero translation and zero yaw.
  const Eigen::Vector3d g_S0 = statAccMean_ - params_.imu.a0;
  if (g_S0.norm() < 0.5 * params_.imu.g) return false;
  const Eigen::Matrix3d R_WS = init::DrtInitializer::gravityAlignmentRotation(g_S0);
  const kinematics::Transformation T_WS(Eigen::Vector3d::Zero(), Eigen::Quaterniond(R_WS));

  const kinematics::Transformation T_SC0 = *params_.nCameraSystem.T_SC(0);
  const kinematics::Transformation T_SC1 = *params_.nCameraSystem.T_SC(1);
  const kinematics::Transformation T_C0C1 = T_SC0.inverse() * T_SC1;
  const kinematics::Transformation T_WC0 = T_WS * T_SC0;

  // Build stereo landmarks observed across the two stationary anchor frames via shared track IDs.
  std::vector<MultiFramePtr> frames = {staticStartFrame_, staticAnchorFrame_};
  const auto tracks = buildFilteredTracks(frames);

  std::vector<init::TriangulatedLandmark> landmarks;
  landmarks.reserve(tracks.size());
  for (const auto& track : tracks) {
    if (track.cam0Obs.empty() || track.cam1Obs.empty()) continue;

    // Find stereo pair on the latest anchor frame (or start frame) to triangulate metric point.
    std::map<size_t, init::FeatureObservation> c0ByFrame, c1ByFrame;
    for (const auto& o : track.cam0Obs) c0ByFrame[o.frameIdx] = o;
    for (const auto& o : track.cam1Obs) c1ByFrame[o.frameIdx] = o;

    Eigen::Vector4d hp_C0 = Eigen::Vector4d::Zero();
    bool triangulated = false;
    for (int fIdx = 1; fIdx >= 0; --fIdx) {
      const auto it0 = c0ByFrame.find(size_t(fIdx));
      const auto it1 = c1ByFrame.find(size_t(fIdx));
      if (it0 == c0ByFrame.end() || it1 == c1ByFrame.end()) continue;
      bool isValid = false;
      bool isParallel = false;
      const Eigen::Vector3d e1 = it0->second.bearing.normalized();
      const Eigen::Vector3d e2 = (T_C0C1.C() * it1->second.bearing.normalized()).normalized();
      hp_C0 = triangulation::triangulateFast(
          Eigen::Vector3d::Zero(), e1, T_C0C1.r(), e2, 2.0 * bearingSigmaRad_, isValid, isParallel);
      if (isValid && !isParallel && std::abs(hp_C0[3]) > 1.0e-9) {
        const Eigen::Vector3d pC0 = hp_C0.head<3>() / hp_C0[3];
        if (pC0.z() > 0.3 && pC0.z() < 80.0) {
          triangulated = true;
          break;
        }
      }
    }
    if (!triangulated) continue;

    const Eigen::Vector3d pt_C0 = hp_C0.head<3>() / hp_C0[3];
    const Eigen::Vector3d pt_W = T_WC0.C() * pt_C0 + T_WC0.r();
    init::TriangulatedLandmark lm;
    lm.trackId = track.trackId;
    lm.point_W = pt_W;
    lm.cam0Inliers = track.cam0Obs;
    lm.cam1Inliers = track.cam1Obs;
    if (lm.cam0Inliers.size() + lm.cam1Inliers.size() >= 2) {
      landmarks.push_back(std::move(lm));
    }
  }

  if (landmarks.size() < 20) return false;

  // Verify IMU coverage spans [staticStartFrame_, staticAnchorFrame_].
  if (imuMeasurements.size() < 2 ||
      imuMeasurements.front().timeStamp > staticStartFrame_->timestamp() ||
      imuMeasurements.back().timeStamp < staticAnchorFrame_->timestamp()) {
    return false;
  }

  const auto computeStaticBgSigma = [&]() -> double {
    const double T = std::max(statDurationSec_, 0.1);
    const double whiteVar = (params_.imu.sigma_g_c * params_.imu.sigma_g_c) / T;
    const double rwVar = (params_.imu.sigma_gw_c * params_.imu.sigma_gw_c) * T;
    const double floorVar = 5.0e-4 * 5.0e-4;
    return std::min(params_.imu.sigma_bg, std::sqrt(whiteVar + rwVar + floorVar));
  };
  const double staticBgSigma = computeStaticBgSigma();

  // Jointly refine the stationary stereo pair with Visual + IMU + ZUPT constraints when enabled.
  std::vector<kinematics::Transformation> finalPoses(2, T_WS);
  std::vector<Eigen::Vector3d> finalVels(2, Eigen::Vector3d::Zero());
  Eigen::Vector3d finalBg = statGyroMean_;
  Eigen::Vector3d finalBa = params_.imu.a0;
  init::BiasObservabilityLevel obsLevel = init::BiasObservabilityLevel::PoseAndGyroOnly;
  size_t zuptFrameCount = 0;
  size_t zuptIntervalCount = 0;

  if (params_.estimator.drt_enable_zupt) {
    ceres::ImuPreintegrator pre;
    if (pre.integrate(imuMeasurements, params_.imu, staticStartFrame_->timestamp(),
                      staticAnchorFrame_->timestamp(), statGyroMean_, params_.imu.a0) <= 0) {
      return false;
    }

    init::ShortWindowRefineConfig refCfg;
    refCfg.bearingSigmaRad = bearingSigmaRad_;
    refCfg.inlierReprojThresholdRad = 3.5 * bearingSigmaRad_;
    refCfg.maxMedianReprojRad = 2.0 * bearingSigmaRad_;
    refCfg.enableZupt = true;
    refCfg.zuptVelSigma = params_.estimator.drt_zupt_vel_sigma;
    refCfg.zuptPosSigma = params_.estimator.drt_zupt_pos_sigma;
    refCfg.zuptRotSigma = params_.estimator.drt_zupt_rot_sigma;

    init::ShortWindowRefineInput refIn;
    refIn.timestamps = {staticStartFrame_->timestamp(), staticAnchorFrame_->timestamp()};
    refIn.initialT_WS = finalPoses;
    refIn.initialV_W = finalVels;
    refIn.initialBg = statGyroMean_;
    refIn.initialBa = params_.imu.a0;
    refIn.preintegrations = {pre};
    refIn.tracks = tracks;
    refIn.T_SC0 = T_SC0;
    refIn.hasStereo = true;
    refIn.T_SC1 = T_SC1;
    refIn.gravityMagnitude = params_.imu.g;
    refIn.useBgPrior = true;
    refIn.bgPriorMean = statGyroMean_;
    refIn.bgPriorSigma = staticBgSigma;
    refIn.useBaPrior = true;
    refIn.baPriorMean = params_.imu.a0;
    refIn.baPriorSigma = params_.imu.sigma_ba;
    refIn.isStaticAnchor = true;
    refIn.zuptFrames = {true, true};
    refIn.zuptIntervals = {true};

    init::ShortWindowViRefiner refiner(refCfg);
    const auto refRes = refiner.refine(refIn);
    if (!refRes.success) {
      DLOG(INFO) << "[ViInitializer] Static stereo ZUPT refinement rejected: "
                 << refRes.failureDetail;
      return false;
    }
    finalPoses = refRes.T_WS;
    finalVels = refRes.v_W;
    finalBg = refRes.b_g;
    finalBa = refRes.b_a;
    obsLevel = refRes.observability;
    landmarks = refRes.landmarks;
    zuptFrameCount = refRes.zuptFrameCount;
    zuptIntervalCount = refRes.zuptIntervalCount;
  }

  output->ready = true;
  output->usedStaticStereoHandoff = true;
  output->usedStereoScaleRescue = false;
  output->observability = obsLevel;
  output->zuptFrameCount = zuptFrameCount;
  output->zuptIntervalCount = zuptIntervalCount;
  output->frames = std::move(frames);
  output->isKeyframe = {true, true};
  output->T_WS = std::move(finalPoses);
  output->speedAndBiases.resize(2);
  for (size_t i = 0; i < 2; ++i) {
    output->speedAndBiases[i].head<3>() = finalVels[i];
    output->speedAndBiases[i].segment<3>(3) = finalBg;
    output->speedAndBiases[i].tail<3>() = finalBa;
  }
  output->landmarks = std::move(landmarks);

  // Confirmed static handoff: legitimate tight zero-velocity prior + calibrated static bg prior.
  output->priorConfig.velocityPriorMean.setZero();
  output->priorConfig.speedVariance = 0.01;  // sigma_v = 0.1 m/s (verified stationary)
  output->priorConfig.bgPriorMean = statGyroMean_;
  output->priorConfig.bgPriorSigma = staticBgSigma;
  output->priorConfig.baPriorMean = params_.imu.a0;
  output->priorConfig.baPriorSigma = params_.imu.sigma_ba;

  LOG(INFO) << "[ViInitializer] Fast static stereo handoff (ZUPT frames=" << zuptFrameCount
            << ", intervals=" << zuptIntervalCount << ") succeeded after "
            << statDurationSec_ << " s stationary (" << statImuCount_ << " IMU samples), "
            << output->landmarks.size() << " stereo landmarks, b_g=" << finalBg.transpose()
            << ", |v0|=" << finalVels[0].norm();
  state_ = State::Initialised;
  return true;
}

std::vector<init::FeatureTrackData> ViInitializer::buildFilteredTracks(
    const std::vector<MultiFramePtr>& frames) const {
  const size_t N = frames.size();
  // Two-view geometric outlier filtering between adjacent frames on cam0.
  std::vector<std::unordered_set<uint64_t>> pairInlierIds(N > 0 ? N - 1 : 0);
  for (size_t i = 0; i + 1 < N; ++i) {
    const auto pairs = temporalTrackPairs(*frames[i], *frames[i + 1], 0, 2);
    if (pairs.size() >= 8) {
      bool rotOnly = false;
      const auto inliers =
          temporalRansac(*frames[i], *frames[i + 1], 0, pairs, 3.0 * bearingSigmaRad_, &rotOnly);
      for (size_t k = 0; k < pairs.size(); ++k) {
        if (inliers[k]) {
          const uint64_t tid = frames[i + 1]->featureTrack(0, pairs[k].current).id;
          if (tid) pairInlierIds[i].insert(tid);
        }
      }
    } else {
      // Too few pairs for RANSAC; pass through all raw shared tracks.
      for (const auto& p : pairs) {
        const uint64_t tid = frames[i + 1]->featureTrack(0, p.current).id;
        if (tid) pairInlierIds[i].insert(tid);
      }
    }
  }

  std::map<uint64_t, init::FeatureTrackData> trackMap;
  for (size_t i = 0; i < N; ++i) {
    const auto& f = frames[i];
    for (size_t k = 0; k < f->numKeypoints(0); ++k) {
      const auto tr = f->featureTrack(0, k);
      if (!tr.id) continue;
      // Keep observation if it passed at least one adjacent RANSAC gate (when N > 1).
      bool accepted = (N <= 1);
      if (i > 0 && pairInlierIds[i - 1].count(tr.id)) accepted = true;
      if (i + 1 < N && pairInlierIds[i].count(tr.id)) accepted = true;
      if (!accepted) continue;

      Eigen::Vector3d ray;
      Eigen::Vector2d px;
      double sz = 1.0;
      if (!f->getBackProjection(0, k, ray) || !ray.allFinite() || ray.norm() < 1.0e-12) continue;
      f->getKeypoint(0, k, px);
      f->getKeypointSize(0, k, sz);

      auto& entry = trackMap[tr.id];
      entry.trackId = tr.id;
      entry.cam0Obs.push_back({i, k, ray.normalized(), px, sz});
    }

    if (hasStereo_ && f->numFrames() > 1) {
      for (size_t k = 0; k < f->numKeypoints(1); ++k) {
        const auto tr = f->featureTrack(1, k);
        if (!tr.id) continue;
        const auto it = trackMap.find(tr.id);
        if (it == trackMap.end()) continue;  // Only attach cam1 obs to accepted cam0 tracks.

        Eigen::Vector3d ray;
        Eigen::Vector2d px;
        double sz = 1.0;
        if (!f->getBackProjection(1, k, ray) || !ray.allFinite() || ray.norm() < 1.0e-12) continue;
        f->getKeypoint(1, k, px);
        f->getKeypointSize(1, k, sz);
        it->second.cam1Obs.push_back({i, k, ray.normalized(), px, sz});
      }
    }
  }

  std::vector<init::FeatureTrackData> result;
  result.reserve(trackMap.size());
  for (auto& kv : trackMap) {
    if (kv.second.cam0Obs.size() >= 2) {
      result.push_back(std::move(kv.second));
    }
  }
  return result;
}

bool ViInitializer::tryDynamicWindowInit(const ImuMeasurementDeque& imuMeasurements,
                                         Output* output) {
  const size_t N = window_.size();
  const size_t minFrames = size_t(std::max(4, params_.estimator.drt_window_min_frames));
  if (N < minFrames) return false;
  const double spanSec = (window_.back()->timestamp() - window_.front()->timestamp()).toSec();
  if (spanSec < params_.estimator.drt_min_window_duration) return false;

  std::vector<MultiFramePtr> frames(window_.begin(), window_.end());
  const auto tracks = buildFilteredTracks(frames);

  // Evaluate dual visual+IMU stationarity on every adjacent window interval for ZUPT constraints.
  std::vector<bool> zuptFrames(N, false);
  std::vector<bool> zuptIntervals(N - 1, false);
  const bool useZupt =
      params_.estimator.drt_enable_zupt && !params_.estimator.drt_strict_parity;
  if (useZupt) {
    if (windowStartsAtStaticAnchor_) zuptFrames[0] = true;
    for (size_t i = 0; i + 1 < N; ++i) {
      const auto zChk = evaluateStationary(*frames[i], *frames[i + 1], imuMeasurements);
      if (zChk.isStationary) {
        zuptIntervals[i] = true;
        zuptFrames[i] = true;
        zuptFrames[i + 1] = true;
      }
    }
  }

  init::DrtInitConfig drtCfg;
  drtCfg.mode = params_.estimator.drt_strict_parity ? init::DrtInitMode::StrictParity
                                                    : init::DrtInitMode::Production;
  drtCfg.minFrames = minFrames;
  drtCfg.allowStereoScaleRescue = hasStereo_ && !params_.estimator.drt_strict_parity;
  drtCfg.enableZupt = useZupt;
  drtCfg.zuptVelSigma = params_.estimator.drt_zupt_vel_sigma;

  init::DrtInitInput drtIn;
  drtIn.T_SC0 = *params_.nCameraSystem.T_SC(0);
  drtIn.hasStereo = hasStereo_;
  if (hasStereo_) drtIn.T_SC1 = *params_.nCameraSystem.T_SC(1);
  drtIn.gravityMagnitude = params_.imu.g;
  drtIn.tracks = tracks;
  if (useZupt) drtIn.staticFrames = zuptFrames;

  const Eigen::Vector3d initBg =
      hasStaticCalibration_ ? statGyroMean_ : params_.imu.g0;
  const Eigen::Vector3d initBa =
      params_.estimator.drt_strict_parity ? Eigen::Vector3d::Zero() : params_.imu.a0;
  const double Tstat = std::max(statDurationSec_, 0.1);
  const double staticBgSigma = std::min(
      params_.imu.sigma_bg,
      std::sqrt((params_.imu.sigma_g_c * params_.imu.sigma_g_c) / Tstat +
                (params_.imu.sigma_gw_c * params_.imu.sigma_gw_c) * Tstat +
                5.0e-4 * 5.0e-4));

  drtIn.initialBg = initBg;
  drtIn.initialBa = initBa;
  drtIn.hasStaticBgPrior = hasStaticCalibration_ && !params_.estimator.drt_strict_parity;
  drtIn.staticBgSigma = staticBgSigma;

  drtIn.timestamps.reserve(N);
  for (const auto& f : frames) drtIn.timestamps.push_back(f->timestamp());
  drtIn.preintegrations.resize(N - 1);
  for (size_t i = 0; i + 1 < N; ++i) {
    if (drtIn.preintegrations[i].integrate(imuMeasurements, params_.imu,
                                           drtIn.timestamps[i], drtIn.timestamps[i + 1],
                                           initBg, initBa) <= 0) {
      return false;
    }
  }

  init::DrtInitializer drt(drtCfg);
  const auto drtRes = drt.solve(drtIn);
  if (!drtRes.success) {
    DLOG(INFO) << "[ViInitializer] DRT-l attempt deferred: "
               << init::toString(drtRes.failureReason);
    return false;
  }

  // Short-window tightly-coupled VI refinement + ZUPT + Schur observability gating.
  init::ShortWindowRefineConfig refCfg;
  if (!params_.estimator.enforce_realtime && params_.frontend.use_monocular_multiview &&
      params_.nCameraSystem.numCameras() == 1) {
    refCfg.maxSolverTimeSec = std::numeric_limits<double>::max();
  }
  refCfg.bearingSigmaRad = bearingSigmaRad_;
  refCfg.inlierReprojThresholdRad = 3.5 * bearingSigmaRad_;
  refCfg.maxMedianReprojRad = 2.0 * bearingSigmaRad_;
  refCfg.enableZupt = useZupt;
  refCfg.zuptVelSigma = params_.estimator.drt_zupt_vel_sigma;
  refCfg.zuptPosSigma = params_.estimator.drt_zupt_pos_sigma;
  refCfg.zuptRotSigma = params_.estimator.drt_zupt_rot_sigma;

  init::ShortWindowRefineInput refIn;
  refIn.timestamps = drtRes.timestamps;
  refIn.initialT_WS = drtRes.T_WS;
  refIn.initialV_W = drtRes.v_W;
  refIn.initialBg = drtRes.b_g;
  refIn.initialBa = drtRes.b_a;
  refIn.preintegrations = drtRes.preintegrations;
  refIn.tracks = tracks;
  refIn.T_SC0 = drtIn.T_SC0;
  refIn.hasStereo = hasStereo_ && !params_.estimator.drt_strict_parity;
  if (hasStereo_) refIn.T_SC1 = drtIn.T_SC1;
  refIn.gravityMagnitude = params_.imu.g;

  // Physical priors only (never feed DRT-l output back as a prior).
  // Without stationary calibration, relax bgPriorSigma so a tight g0=0 prior does not
  // bias the short-window gyro bias estimate when sigma_g_c is large.
  refIn.useBgPrior = true;
  refIn.bgPriorMean = hasStaticCalibration_ ? statGyroMean_ : params_.imu.g0;
  refIn.bgPriorSigma =
      hasStaticCalibration_ ? staticBgSigma : std::max(params_.imu.sigma_bg, 0.05);
  refIn.useBaPrior = true;
  refIn.baPriorMean = params_.imu.a0;
  refIn.baPriorSigma = params_.imu.sigma_ba;
  refIn.isStaticAnchor = windowStartsAtStaticAnchor_;
  refIn.staticVelSigma = 0.1;
  if (useZupt) {
    refIn.zuptFrames = zuptFrames;
    refIn.zuptIntervals = zuptIntervals;
  }

  init::ShortWindowViRefiner refiner(refCfg);
  const auto refRes = refiner.refine(refIn);
  if (!refRes.success) {
    DLOG(INFO) << "[ViInitializer] Short-window VI refinement rejected: " << refRes.failureDetail;
    return false;
  }

  output->ready = true;
  output->usedStaticStereoHandoff = false;
  output->usedStereoScaleRescue = drtRes.usedStereoScaleRescue;
  output->observability = refRes.observability;
  output->zuptFrameCount = refRes.zuptFrameCount;
  output->zuptIntervalCount = refRes.zuptIntervalCount;
  output->frames = std::move(frames);
  output->isKeyframe = selectKeyframesInWindow(N, size_t(std::max(2, params_.estimator.num_keyframes)));
  output->T_WS = refRes.T_WS;
  output->speedAndBiases.resize(N);
  for (size_t i = 0; i < N; ++i) {
    output->speedAndBiases[i].head<3>() = refRes.v_W[i];
    output->speedAndBiases[i].segment<3>(3) = refRes.b_g;
    output->speedAndBiases[i].tail<3>() = refRes.b_a;
  }
  output->landmarks = refRes.landmarks;

  // Construct physically honest first-frame prior for ViGraph::addStatesInitialiseWithSolution.
  output->priorConfig.velocityPriorMean.setZero();
  output->priorConfig.speedVariance = (windowStartsAtStaticAnchor_ || zuptFrames[0]) ? 0.01 : 1.0e4;
  output->priorConfig.bgPriorMean = refIn.bgPriorMean;
  output->priorConfig.bgPriorSigma = refIn.bgPriorSigma;
  output->priorConfig.baPriorMean = params_.imu.a0;
  output->priorConfig.baPriorSigma =
      (refRes.observability == init::BiasObservabilityLevel::FullTrust)
          ? std::max(params_.imu.sigma_ba, 0.15)  // Do not pull well-observed b_a back to stale a0.
          : params_.imu.sigma_ba;

  LOG(INFO) << "[ViInitializer] Dynamic VI init succeeded: N=" << N
            << ", span=" << spanSec << " s, obs=" << init::toString(refRes.observability)
            << ", stereoRescue=" << drtRes.usedStereoScaleRescue
            << ", zupt(frames=" << refRes.zuptFrameCount
            << ", intervals=" << refRes.zuptIntervalCount << ")"
            << ", landmarks=" << output->landmarks.size()
            << ", b_g=" << refRes.b_g.transpose()
            << ", b_a=" << refRes.b_a.transpose()
            << " (sigma_bg=" << refRes.gyroBiasWorstSigma
            << ", sigma_ba=" << refRes.accBiasWorstSigma << ")";
  state_ = State::Initialised;
  return true;
}

bool ViInitializer::addFrame(const MultiFramePtr& frame,
                             const ImuMeasurementDeque& imuMeasurements,
                             Output* output) {
  if (!frame || !output || state_ == State::Initialised) return false;
  *output = Output{};

  // Ensure back-projections are computed for cam0 (and cam1 if stereo).
  for (size_t im = 0; im < frame->numFrames() && im < 2; ++im) {
    if (frame->numKeypoints(im) > 0) {
      Eigen::Vector3d testRay;
      if (!frame->getBackProjection(im, 0, testRay)) {
        frame->computeBackProjections(im);
      }
    }
  }

  if (!lastObservedFrame_) {
    lastObservedFrame_ = frame;
    window_.push_back(frame);
    updateSafeTrimTime();
    return false;
  }

  // Evaluate multi-modal stationarity against staticStartFrame_ (if calibrating) or lastObservedFrame_.
  const MultiFrame& refForStatic =
      (state_ == State::StationaryCalibrating && staticStartFrame_) ? *staticStartFrame_
                                                                    : *lastObservedFrame_;
  const auto statCheck = evaluateStationary(refForStatic, *frame, imuMeasurements);

  if (statCheck.isStationary && state_ != State::MotionCollecting) {
    if (state_ != State::StationaryCalibrating) {
      state_ = State::StationaryCalibrating;
      staticStartFrame_ = lastObservedFrame_;
      staticStartTime_ = lastObservedFrame_->timestamp();
      staticAnchorFrame_ = frame;
      lastStatImuTime_ = Time(0);
      statDurationSec_ = 0.0;
      statImuCount_ = 0;
      statGyroMean_.setZero();
      statGyroM2_.setZero();
      statAccMean_.setZero();
      statAccM2_.setZero();
      hasStaticCalibration_ = false;
      window_.clear();
      windowStartsAtStaticAnchor_ = false;
    } else {
      staticAnchorFrame_ = frame;
      // During prolonged stationary waits, slide staticStartFrame_ forward so old IMU samples
      // can always be trimmed safely while retaining a compact ~0.3-0.5 s ZUPT/stereo interval.
      if ((frame->timestamp() - staticStartFrame_->timestamp()).toSec() > 0.5) {
        staticStartFrame_ = lastObservedFrame_;
      }
    }
    updateStaticCalibration(imuMeasurements, frame->timestamp());
    lastObservedFrame_ = frame;
    updateSafeTrimTime();

    if (params_.estimator.drt_allow_static_stereo_handoff &&
        !params_.estimator.drt_strict_parity && hasStereo_ && hasStaticCalibration_) {
      if (tryStaticStereoHandoff(imuMeasurements, output)) {
        return true;
      }
    }
    return false;
  }

  // Motion detected: transition from StationaryCalibrating or Collecting into MotionCollecting.
  if (state_ == State::StationaryCalibrating) {
    state_ = State::MotionCollecting;
    window_.clear();
    if (staticStartFrame_ && staticAnchorFrame_ &&
        (staticAnchorFrame_->timestamp() - staticStartFrame_->timestamp()).toSec() >= 0.15) {
      window_.push_back(staticStartFrame_);
      window_.push_back(staticAnchorFrame_);
      windowStartsAtStaticAnchor_ = hasStaticCalibration_;
    } else if (staticAnchorFrame_) {
      window_.push_back(staticAnchorFrame_);
      windowStartsAtStaticAnchor_ = hasStaticCalibration_;
    }
    staticStartFrame_.reset();
    staticAnchorFrame_.reset();
  } else if (state_ == State::Collecting) {
    state_ = State::MotionCollecting;
  }

  // Decide whether to admit this frame into the candidate keyframe window.
  // Guarantee that maxFrames keyframes can always cover drt_min_window_duration even under fast motion.
  const size_t maxFrames = size_t(std::max(params_.estimator.drt_window_min_frames,
                                           params_.estimator.drt_window_max_frames));
  const double spanFloorDt =
      params_.estimator.drt_min_window_duration / std::max(1.0, double(maxFrames - 1));
  const double effectiveMinDt = std::max(params_.estimator.drt_min_keyframe_dt, spanFloorDt);

  bool admit = window_.empty();
  if (!admit) {
    const double dtFromLast = (frame->timestamp() - window_.back()->timestamp()).toSec();
    const double flowFromLast = computeMedianFlowPx(*window_.back(), *frame);
    const bool fastFlowAllowed =
        (window_.size() < size_t(params_.estimator.drt_window_min_frames)) &&
        (dtFromLast >= 0.75 * effectiveMinDt) && (flowFromLast >= kDynamicFastFlowPx);
    if (dtFromLast >= effectiveMinDt || fastFlowAllowed) {
      admit = true;
    }
  }

  if (admit) {
    window_.push_back(frame);
    while (window_.size() > maxFrames) {
      window_.pop_front();
      windowStartsAtStaticAnchor_ = false;
    }
  }

  lastObservedFrame_ = frame;
  updateSafeTrimTime();

  if (admit && tryDynamicWindowInit(imuMeasurements, output)) {
    return true;
  }
  return false;
}

}  // namespace okvis
