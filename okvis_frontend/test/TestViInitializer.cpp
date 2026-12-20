// SPDX-License-Identifier: BSD-3-Clause
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <okvis/MultiFrame.hpp>
#include <okvis/Parameters.hpp>
#include <okvis/ViInitializer.hpp>
#include <okvis/ViSlamBackend.hpp>
#include <okvis/cameras/NoDistortion.hpp>
#include <okvis/cameras/PinholeCamera.hpp>
#include <okvis/ceres/ImuPreintegrator.hpp>

namespace {

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("TEST FAILED: " + msg);
}

using TestCamera = okvis::cameras::PinholeCamera<okvis::cameras::NoDistortion>;

okvis::ViParameters makeViParams(bool stereo, const Eigen::Vector3d& a0 = Eigen::Vector3d::Zero()) {
  okvis::ViParameters p{};
  Eigen::Matrix3d R_SC;
  R_SC << 0, 0, 1,
         -1, 0, 0,
          0, -1, 0;
  auto cam0 = std::make_shared<TestCamera>(1280, 720, 1000.0, 1000.0, 640.0, 360.0,
                                           okvis::cameras::NoDistortion());
  okvis::cameras::NCameraSystem::CameraType camType;
  camType.isColour = false;
  p.nCameraSystem.addCamera(
      std::make_shared<okvis::kinematics::Transformation>(
          Eigen::Vector3d(0.1, 0.25, 0.0), Eigen::Quaterniond(R_SC)),
      cam0, okvis::cameras::NCameraSystem::NoDistortion, false, camType);
  if (stereo) {
    auto cam1 = std::make_shared<TestCamera>(1280, 720, 1000.0, 1000.0, 640.0, 360.0,
                                             okvis::cameras::NoDistortion());
    p.nCameraSystem.addCamera(
        std::make_shared<okvis::kinematics::Transformation>(
            Eigen::Vector3d(0.1, -0.25, 0.0), Eigen::Quaterniond(R_SC)),
        cam1, okvis::cameras::NCameraSystem::NoDistortion, false, camType);
  }

  p.imu.use = true;
  p.imu.a_max = 176.0;
  p.imu.g_max = 7.8;
  p.imu.sigma_g_c = 2.0e-3;
  p.imu.sigma_a_c = 1.0e-2;
  p.imu.sigma_bg = 0.05;
  p.imu.sigma_ba = 0.3;
  p.imu.sigma_gw_c = 1.0e-4;
  p.imu.sigma_aw_c = 1.0e-3;
  p.imu.g = 9.81007;
  p.imu.g0.setZero();
  p.imu.a0 = a0;
  p.imu.s_a = Eigen::Vector3d::Ones();
  p.imu.T_BS.setIdentity();

  p.estimator.num_keyframes = 5;
  p.estimator.num_imu_frames = 3;
  p.estimator.num_loop_closure_frames = 3;
  p.estimator.use_drt_init = true;
  p.estimator.drt_strict_parity = false;
  p.estimator.drt_allow_static_stereo_handoff = stereo;
  p.estimator.drt_window_min_frames = 8;
  p.estimator.drt_window_max_frames = 12;
  p.estimator.drt_min_keyframe_dt = 0.15;
  p.estimator.drt_min_window_duration = 1.0;
  p.estimator.drt_static_min_duration = 0.8;
  return p;
}

struct TrajectorySample {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  Eigen::Matrix3d R_WS;
  Eigen::Vector3d p_WS;
  Eigen::Vector3d v_W;
  Eigen::Vector3d omega_S;
  Eigen::Vector3d acc_S_true;
};

TrajectorySample evalMotion(double tMove, double g) {
  TrajectorySample s;
  if (tMove <= 0.0) {
    s.R_WS = (Eigen::AngleAxisd(0.08, Eigen::Vector3d::UnitY()) *
              Eigen::AngleAxisd(-0.06, Eigen::Vector3d::UnitX()))
                 .toRotationMatrix();
    s.p_WS.setZero();
    s.v_W.setZero();
    s.omega_S.setZero();
    s.acc_S_true = s.R_WS.transpose() * Eigen::Vector3d(0.0, 0.0, g);
    return s;
  }
  const double wx = 1.4, wy = 1.1, wz = 0.9;
  // C^1 smooth start from rest if desired, or smooth periodic motion.
  s.p_WS = Eigen::Vector3d(1.6 * (1.0 - std::cos(wx * tMove)),
                           1.2 * (1.0 - std::cos(wy * tMove)),
                           0.7 * (1.0 - std::cos(wz * tMove)));
  s.v_W = Eigen::Vector3d(1.6 * wx * std::sin(wx * tMove),
                          1.2 * wy * std::sin(wy * tMove),
                          0.7 * wz * std::sin(wz * tMove));
  const Eigen::Vector3d a_W(1.6 * wx * wx * std::cos(wx * tMove),
                            1.2 * wy * wy * std::cos(wy * tMove),
                            0.7 * wz * wz * std::cos(wz * tMove));

  auto evalR = [](double tau) {
    const double roll = -0.06 + 0.28 * (1.0 - std::cos(1.3 * tau));
    const double pitch = 0.08 + 0.25 * (1.0 - std::cos(1.1 * tau));
    const double yaw = 0.55 * (tau - std::sin(1.2 * tau) / 1.2);
    return (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
            Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
            Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()))
        .toRotationMatrix();
  };
  s.R_WS = evalR(tMove);
  const double eps = 1.0e-6;
  const Eigen::Matrix3d dR = evalR(std::max(0.0, tMove - eps)).transpose() * evalR(tMove + eps);
  s.omega_S = okvis::ceres::ImuPreintegrator::logSO3(dR) / (tMove > eps ? 2.0 * eps : eps);
  s.acc_S_true = s.R_WS.transpose() * (a_W + Eigen::Vector3d(0.0, 0.0, g));
  return s;
}

okvis::MultiFramePtr renderSyntheticFrame(
    const okvis::ViParameters& params,
    const okvis::Time& stamp,
    const okvis::kinematics::Transformation& T_WS,
    const std::vector<Eigen::Vector3d>& worldLandmarks,
    std::mt19937& rng,
    double pixelNoiseStd) {
  auto mf = std::make_shared<okvis::MultiFrame>(params.nCameraSystem, stamp, 0);
  std::normal_distribution<double> pxNoise(0.0, pixelNoiseStd);

  for (size_t im = 0; im < params.nCameraSystem.numCameras(); ++im) {
    const auto geom = params.nCameraSystem.cameraGeometry(im);
    const auto T_WC = T_WS * (*params.nCameraSystem.T_SC(im));
    std::vector<cv::KeyPoint> kps;
    std::vector<uint64_t> tids;
    for (size_t id = 0; id < worldLandmarks.size(); ++id) {
      const Eigen::Vector3d p_C = T_WC.C().transpose() * (worldLandmarks[id] - T_WC.r());
      if (p_C.z() <= 0.5) continue;
      Eigen::Vector2d px;
      if (geom->project(p_C, &px) == okvis::cameras::ProjectionStatus::Successful) {
        px.x() += pxNoise(rng);
        px.y() += pxNoise(rng);
        if (px.x() >= 2.0 && px.x() < geom->imageWidth() - 2.0 &&
            px.y() >= 2.0 && px.y() < geom->imageHeight() - 2.0) {
          kps.emplace_back(float(px.x()), float(px.y()), 6.0f);
          tids.push_back(id + 1);
        }
      }
    }
    mf->resetKeypoints(im, kps);
    cv::Mat desc(int(kps.size()), 48, CV_8UC1, cv::Scalar(0));
    mf->resetDescriptors(im, desc);
    for (size_t k = 0; k < kps.size(); ++k) {
      mf->setFeatureTrack(im, k, okvis::FeatureTrack{tids[k], 5});
    }
    mf->computeBackProjections(im);
  }
  return mf;
}

void commitAndVerifyBackend(const okvis::ViParameters& params,
                            const okvis::ViInitializer::Output& initOut,
                            const okvis::ImuMeasurementDeque& imu) {
  okvis::ViSlamBackend backend;
  const bool mono = params.nCameraSystem.numCameras() == 1;
  if (mono) {
    backend.configureMonocularVi(true, true);
    check(!backend.allowMonocularDepthSeeds(0.), "Depth accepted before scale validation");
  }
  backend.addImu(params.imu);
  for (size_t i = 0; i < params.nCameraSystem.numCameras(); ++i) {
    backend.addCamera(params.camera);
  }
  check(backend.initialiseFromWindow(
            initOut.frames, initOut.isKeyframe, initOut.T_WS, initOut.speedAndBiases,
            imu, initOut.priorConfig, initOut.landmarks),
        "ViSlamBackend::initialiseFromWindow failed");

  std::vector<okvis::StateId> updated;
  backend.optimiseRealtimeGraph(6, updated, 1, false, false, /*isInitialised=*/true);
  if (mono) {
    check(!backend.allowMonocularDepthSeeds(initOut.frames.back()->timestamp().toSec()),
          "Depth admitted from a single window");
    check(backend.speedAndBias(backend.currentStateId()).allFinite(), "Nonfinite guarded bias");
    // Re-solve the same frame after removing the temporary subset manifold.
    backend.configureMonocularVi(true, false);
    backend.optimiseRealtimeGraph(2, updated, 1, false, false, true);
    check(backend.speedAndBias(backend.currentStateId()).allFinite(), "Bias guard not released");
  }
  std::set<okvis::StateId> affected;
  check(backend.applyStrategy(size_t(params.estimator.num_keyframes),
                              size_t(params.estimator.num_loop_closure_frames),
                              size_t(params.estimator.num_imu_frames), affected, true),
        "applyStrategy failed after window handoff");
}

void testLongStationaryWaitThenMonoStart() {
  std::cout << "[1/3] Testing 15s stationary wait (6000 IMU samples > 5000 cap) -> monocular start..."
            << std::endl;
  auto params = makeViParams(/*stereo=*/false);
  okvis::ViInitializer init(params);

  const Eigen::Vector3d bgTrue(0.028, -0.019, 0.033);
  const Eigen::Vector3d baTrue(0.08, -0.06, -0.09);

  std::mt19937 rng(77);
  std::uniform_real_distribution<double> dx(5.0, 14.0), dyz(-4.5, 4.5);
  std::vector<Eigen::Vector3d> lms;
  for (int i = 0; i < 120; ++i) lms.emplace_back(dx(rng), dyz(rng), dyz(rng));

  okvis::ImuMeasurementDeque boundedImu;
  const double staticHoldSec = 15.0;  // 6000 IMU samples at 400 Hz (> 5000 cap!)
  const double totalSec = 18.5;
  double nextImuT = 0.0;
  const double dtImu = 0.0025;  // 400 Hz
  const double dtCam = 0.1;     // 10 Hz

  okvis::ViInitializer::Output out;
  bool initialised = false;
  size_t maxImuQueueObserved = 0;

  for (double tCam = 0.05; tCam <= totalSec; tCam += dtCam) {
    while (nextImuT <= tCam + dtImu) {
      const auto st = evalMotion(nextImuT - staticHoldSec, params.imu.g);
      boundedImu.emplace_back(
          okvis::Time(100.0 + nextImuT),
          okvis::ImuSensorReadings(st.omega_S + bgTrue, st.acc_S_true + baTrue));
      nextImuT += dtImu;
    }

    const auto stCam = evalMotion(tCam - staticHoldSec, params.imu.g);
    const okvis::kinematics::Transformation T_WS(stCam.p_WS, Eigen::Quaterniond(stCam.R_WS));
    auto frame = renderSyntheticFrame(params, okvis::Time(100.0 + tCam), T_WS, lms, rng, 0.15);

    if (init.addFrame(frame, boundedImu, &out)) {
      initialised = true;
      break;
    }

    // Apply the exact safe trim watermark that ThreadedSlam uses to keep IMU queue < 5000.
    const okvis::Time safeTrim = init.safeImuTrimTime();
    if (safeTrim.toNSec() > 0) {
      while (boundedImu.size() > 2 && boundedImu[1].timeStamp < safeTrim) {
        boundedImu.pop_front();
      }
    }
    maxImuQueueObserved = std::max(maxImuQueueObserved, boundedImu.size());
    check(boundedImu.size() < 5000, "IMU queue exceeded 5000 samples during stationary wait!");
  }

  check(initialised && out.ready, "Monocular static-to-moving init did not succeed");
  const Eigen::Vector3d bgEst = out.speedAndBiases.front().segment<3>(3);
  const Eigen::Vector3d baEst = out.speedAndBiases.front().tail<3>();
  std::cout << "  maxImuQueue=" << maxImuQueueObserved
            << " (<5000), staticSamples=" << init.staticSampleCount()
            << ", zupt(frames=" << out.zuptFrameCount << ", intervals=" << out.zuptIntervalCount
            << "), |v0|=" << out.speedAndBiases.front().head<3>().norm()
            << " m/s, bgErr=" << (bgEst - bgTrue).norm()
            << " rad/s, baErr=" << (baEst - baTrue).norm()
            << " m/s^2, obs=" << okvis::init::toString(out.observability) << std::endl;

  check((bgEst - bgTrue).norm() < 1.0e-3, "Static-to-moving gyro bias error too large");
  check(out.zuptFrameCount >= 2 && out.zuptIntervalCount >= 1,
        "Expected ZUPT constraints on static anchor interval");
  check(out.speedAndBiases.front().head<3>().norm() < 0.08,
        "Expected ZUPT to bound static anchor initial velocity even under uncalibrated L2 b_a");
  check(out.priorConfig.speedVariance <= 0.1, "Expected static velocity prior on static anchor");
  commitAndVerifyBackend(params, out, boundedImu);
  std::cout << "  PASS" << std::endl;
}

void testStationaryFastStereoHandoff() {
  std::cout << "[2/4] Testing stationary fast stereo handoff with ZUPT + ViSlamBackend commit..."
            << std::endl;
  const Eigen::Vector3d baCalib(0.07, 0.03, -0.11);
  auto params = makeViParams(/*stereo=*/true, baCalib);
  okvis::ViInitializer init(params);

  const Eigen::Vector3d bgTrue(-0.022, 0.017, -0.031);
  std::mt19937 rng(88);
  std::uniform_real_distribution<double> dx(5.0, 14.0), dyz(-4.5, 4.5);
  std::vector<Eigen::Vector3d> lms;
  for (int i = 0; i < 120; ++i) lms.emplace_back(dx(rng), dyz(rng), dyz(rng));

  okvis::ImuMeasurementDeque imu;
  double nextImuT = 0.0;
  okvis::ViInitializer::Output out;
  bool initialised = false;

  for (double tCam = 0.05; tCam <= 3.0; tCam += 0.1) {
    while (nextImuT <= tCam + 0.005) {
      const auto st = evalMotion(-1.0, params.imu.g);  // stationary
      imu.emplace_back(okvis::Time(200.0 + nextImuT),
                       okvis::ImuSensorReadings(st.omega_S + bgTrue, st.acc_S_true + baCalib));
      nextImuT += 0.0025;
    }
    const auto stCam = evalMotion(-1.0, params.imu.g);
    const okvis::kinematics::Transformation T_WS(stCam.p_WS, Eigen::Quaterniond(stCam.R_WS));
    auto frame = renderSyntheticFrame(params, okvis::Time(200.0 + tCam), T_WS, lms, rng, 0.1);
    if (init.addFrame(frame, imu, &out)) {
      initialised = true;
      break;
    }
  }

  check(initialised && out.ready && out.usedStaticStereoHandoff,
        "Expected fast static stereo handoff");
  check(out.zuptFrameCount == 2 && out.zuptIntervalCount == 1,
        "Expected ZUPT refinement on static stereo handoff");
  const Eigen::Vector3d bgEst = out.speedAndBiases.front().segment<3>(3);
  const double v0Norm = out.speedAndBiases[0].head<3>().norm();
  const double dpNorm = (out.T_WS[1].r() - out.T_WS[0].r()).norm();
  std::cout << "  handoffLandmarks=" << out.landmarks.size()
            << ", zupt(frames=" << out.zuptFrameCount << ", intervals=" << out.zuptIntervalCount
            << "), bgErr=" << (bgEst - bgTrue).norm() << " rad/s, |v0|=" << v0Norm
            << " m/s, |dp|=" << dpNorm << " m" << std::endl;
  check((bgEst - bgTrue).norm() < 5.0e-4, "Static stereo handoff gyro bias error too large");
  check(v0Norm < 0.01 && dpNorm < 0.002, "Static stereo handoff ZUPT velocity/pose drift too large");
  check(out.priorConfig.speedVariance <= 0.05, "Expected tight zero-velocity prior on static handoff");
  commitAndVerifyBackend(params, out, imu);
  std::cout << "  PASS" << std::endl;
}

void testDynamicOnTheFlyStereoStart() {
  std::cout << "[3/4] Testing dynamic on-the-fly start (no false ZUPT) + ViSlamBackend commit..."
            << std::endl;
  auto params = makeViParams(/*stereo=*/true);
  params.estimator.drt_min_window_duration = 1.8;
  params.estimator.drt_min_keyframe_dt = 0.2;
  okvis::ViInitializer init(params);

  const Eigen::Vector3d bgTrue(0.035, -0.025, 0.045);
  const Eigen::Vector3d baTrue(0.11, -0.08, -0.12);

  std::mt19937 rng(99);
  std::uniform_real_distribution<double> dx(4.0, 18.0), dy(-10.0, 10.0), dz(-6.0, 6.0);
  std::vector<Eigen::Vector3d> lms;
  for (int i = 0; i < 300; ++i) lms.emplace_back(dx(rng), dy(rng), dz(rng));

  okvis::ImuMeasurementDeque imu;
  double nextImuT = 0.0;
  okvis::ViInitializer::Output out;
  bool initialised = false;

  // Start already in mid-motion (tMove = 0.5 + t).
  for (double tCam = 0.05; tCam <= 3.5; tCam += 0.1) {
    while (nextImuT <= tCam + 0.005) {
      const auto st = evalMotion(0.5 + nextImuT, params.imu.g);
      imu.emplace_back(okvis::Time(300.0 + nextImuT),
                       okvis::ImuSensorReadings(st.omega_S + bgTrue, st.acc_S_true + baTrue));
      nextImuT += 0.0025;
    }
    const auto stCam = evalMotion(0.5 + tCam, params.imu.g);
    const okvis::kinematics::Transformation T_WS(stCam.p_WS, Eigen::Quaterniond(stCam.R_WS));
    auto frame = renderSyntheticFrame(params, okvis::Time(300.0 + tCam), T_WS, lms, rng, 0.15);
    if (init.addFrame(frame, imu, &out)) {
      initialised = true;
      break;
    }
  }

  check(initialised && out.ready && !out.usedStaticStereoHandoff,
        "Expected dynamic on-the-fly initialization to succeed");
  const Eigen::Vector3d bgEst = out.speedAndBiases.front().segment<3>(3);
  const Eigen::Vector3d baEst = out.speedAndBiases.front().tail<3>();
  std::cout << "  obs=" << okvis::init::toString(out.observability)
            << ", bgErr=" << (bgEst - bgTrue).norm()
            << " rad/s, baErr=" << (baEst - baTrue).norm()
            << " m/s^2, speedVar=" << out.priorConfig.speedVariance << std::endl;

  check(out.observability == okvis::init::BiasObservabilityLevel::FullTrust,
        "Expected L1 FullTrust on dynamic excited stereo start");
  check(out.zuptFrameCount == 0 && out.zuptIntervalCount == 0,
        "Dynamic motion must NOT trigger false ZUPT constraints");
  check((bgEst - bgTrue).norm() < 2.0e-3, "Dynamic gyro bias error too large");
  check((baEst - baTrue).norm() < 0.05, "Dynamic acc bias error too large");
  check(out.priorConfig.speedVariance >= 1.0e3,
        "Dynamic start must NOT use a stiff zero-velocity prior");
  commitAndVerifyBackend(params, out, imu);
  std::cout << "  PASS" << std::endl;
}

void testMidWindowStopAndGoZupt() {
  std::cout << "[4/4] Testing mid-window stop-and-go (moving -> pause -> moving) automatic ZUPT..."
            << std::endl;
  auto params = makeViParams(/*stereo=*/true);
  params.estimator.drt_allow_static_stereo_handoff = false;
  params.estimator.drt_min_window_duration = 1.8;
  params.estimator.drt_min_keyframe_dt = 0.2;
  okvis::ViInitializer init(params);

  const Eigen::Vector3d bgTrue(0.025, -0.018, 0.031);
  const Eigen::Vector3d baTrue(0.09, -0.07, -0.10);

  // Smooth motion [0, 0.6s], full stop [0.6s, 1.1s] (pause inside window!), resume [1.1s, 2.5s].
  auto evalStopGo = [&](double t) -> TrajectorySample {
    const double pauseStart = 0.6;
    const double pauseEnd = 1.1;
    // C^2-smooth phase u(t): decelerates smoothly to 0 at pauseStart, holds constant on
    // [pauseStart, pauseEnd], then smoothly accelerates back to slope 1 over [pauseEnd, pauseEnd+0.5].
    auto phaseAt = [&](double tau) -> double {
      if (tau <= pauseStart) {
        return 0.5 * tau + (0.5 * pauseStart / M_PI) * std::sin(M_PI * tau / pauseStart);
      }
      if (tau <= pauseEnd) {
        return 0.5 * pauseStart;
      }
      const double dt = tau - pauseEnd;
      const double ramp = 0.5;
      if (dt <= ramp) {
        return 0.5 * pauseStart + 0.5 * dt - (0.5 * ramp / M_PI) * std::sin(M_PI * dt / ramp);
      }
      return 0.5 * pauseStart + (dt - 0.5 * ramp);
    };
    const double u = phaseAt(t);
    const double eps = 1.0e-5;
    const double uPrev = phaseAt(std::max(0.0, t - eps));
    const double uNext = phaseAt(t + eps);
    const double du = (uNext - uPrev) / (t > eps ? 2.0 * eps : eps);
    const double d2u =
        (t > eps) ? ((uNext - 2.0 * u + uPrev) / (eps * eps)) : 0.0;

    if (t >= pauseStart && t <= pauseEnd) {
      TrajectorySample st = evalMotion(0.5 + u, params.imu.g);
      st.v_W.setZero();
      st.omega_S.setZero();
      st.acc_S_true = st.R_WS.transpose() * Eigen::Vector3d(0.0, 0.0, params.imu.g);
      return st;
    }

    auto evalPos = [](double tau) {
      return Eigen::Vector3d(1.6 * (1.0 - std::cos(1.4 * tau)),
                             1.2 * (1.0 - std::cos(1.1 * tau)),
                             0.7 * (1.0 - std::cos(0.9 * tau)));
    };
    auto evalRot = [](double tau) {
      const double roll = -0.06 + 0.28 * (1.0 - std::cos(1.3 * tau));
      const double pitch = 0.08 + 0.25 * (1.0 - std::cos(1.1 * tau));
      const double yaw = 0.55 * (tau - std::sin(1.2 * tau) / 1.2);
      return (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
              Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
              Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
    };
    const double tau = 0.5 + u;
    const double tauPrev = 0.5 + uPrev;
    const double tauNext = 0.5 + uNext;
    TrajectorySample s;
    s.p_WS = evalPos(tau);
    const Eigen::Vector3d pPrev = evalPos(tauPrev);
    const Eigen::Vector3d pNext = evalPos(tauNext);
    s.v_W = (pNext - pPrev) / (t > eps ? 2.0 * eps : eps);
    const Eigen::Vector3d a_W =
        (t > eps) ? Eigen::Vector3d((pNext - 2.0 * s.p_WS + pPrev) / (eps * eps))
                  : Eigen::Vector3d::Zero();
    s.R_WS = evalRot(tau);
    const Eigen::Matrix3d dR = evalRot(tauPrev).transpose() * evalRot(tauNext);
    s.omega_S = okvis::ceres::ImuPreintegrator::logSO3(dR) / (t > eps ? 2.0 * eps : eps);
    s.acc_S_true = s.R_WS.transpose() * (a_W + Eigen::Vector3d(0.0, 0.0, params.imu.g));
    (void)du;
    (void)d2u;
    return s;
  };

  std::mt19937 rng(4242);
  std::uniform_real_distribution<double> dx(4.0, 18.0), dy(-10.0, 10.0), dz(-6.0, 6.0);
  std::vector<Eigen::Vector3d> lms;
  for (int i = 0; i < 300; ++i) lms.emplace_back(dx(rng), dy(rng), dz(rng));

  okvis::ImuMeasurementDeque imu;
  double nextImuT = 0.0;
  okvis::ViInitializer::Output out;
  bool initialised = false;

  for (double tCam = 0.05; tCam <= 3.0; tCam += 0.1) {
    while (nextImuT <= tCam + 0.005) {
      const auto st = evalStopGo(nextImuT);
      imu.emplace_back(okvis::Time(400.0 + nextImuT),
                       okvis::ImuSensorReadings(st.omega_S + bgTrue, st.acc_S_true + baTrue));
      nextImuT += 0.0025;
    }
    const auto stCam = evalStopGo(tCam);
    const okvis::kinematics::Transformation T_WS(stCam.p_WS, Eigen::Quaterniond(stCam.R_WS));
    auto frame = renderSyntheticFrame(params, okvis::Time(400.0 + tCam), T_WS, lms, rng, 0.15);
    if (init.addFrame(frame, imu, &out)) {
      initialised = true;
      break;
    }
  }

  check(initialised && out.ready, "Stop-and-go initialization did not succeed");
  check(out.zuptIntervalCount >= 1 && out.zuptFrameCount >= 2,
        "Expected automatic mid-window ZUPT detection during stop-and-go pause");
  const Eigen::Vector3d bgEst = out.speedAndBiases.front().segment<3>(3);
  const Eigen::Vector3d baEst = out.speedAndBiases.front().tail<3>();
  std::cout << "  obs=" << okvis::init::toString(out.observability)
            << ", zupt(frames=" << out.zuptFrameCount << ", intervals=" << out.zuptIntervalCount
            << "), bgErr=" << (bgEst - bgTrue).norm()
            << " rad/s, baErr=" << (baEst - baTrue).norm() << " m/s^2" << std::endl;
  check((bgEst - bgTrue).norm() < 1.5e-3, "Stop-and-go gyro bias error too large");
  commitAndVerifyBackend(params, out, imu);
  std::cout << "  PASS" << std::endl;
}

}  // namespace

int main() {
  testLongStationaryWaitThenMonoStart();
  testStationaryFastStereoHandoff();
  testDynamicOnTheFlyStereoStart();
  testMidWindowStopAndGoZupt();
  std::cout << "ALL VI INITIALIZER END-TO-END + ZUPT TESTS PASSED!" << std::endl;
  return 0;
}
