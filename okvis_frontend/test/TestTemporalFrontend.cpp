// SPDX-License-Identifier: BSD-3-Clause
#include <okvis/Frontend.hpp>
#include <okvis/TemporalFeatureTracker.hpp>
#include <okvis/TemporalMatching.hpp>
#include <okvis/cameras/PinholeCamera.hpp>
#include <okvis/cameras/RadialTangentialDistortion.hpp>
#include "../src/MonocularTriangulation.hpp"
#include "../src/MonocularDepth.hpp"
#include "../src/LightGlueMatcher.hpp"
#include "../src/LightGlueRefinement.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

namespace {
using Camera = okvis::cameras::PinholeCamera<okvis::cameras::RadialTangentialDistortion>;
void check(bool condition, const char* message) { if (!condition) throw std::runtime_error(message); }

okvis::cameras::NCameraSystem cameraSystem() {
  okvis::cameras::NCameraSystem cameras;
  auto camera = Camera::createTestObject();
  camera->initialiseCameraAwarenessMaps();
  okvis::cameras::NCameraSystem::CameraType type;
  type.isColour = false;
  cameras.addCamera(std::make_shared<const okvis::kinematics::Transformation>(
      okvis::kinematics::Transformation::Identity()), camera,
      okvis::cameras::NCameraSystem::RadialTangential, false, type);
  return cameras;
}

okvis::ViParameters parameters(const okvis::cameras::NCameraSystem& cameras) {
  okvis::ViParameters parameters{};
  parameters.nCameraSystem = cameras;
  parameters.imu.use = false;
  parameters.imu.g0.setZero(); parameters.imu.a0.setZero();
  parameters.imu.sigma_bg = .01; parameters.imu.sigma_ba = .01;
  parameters.frontend.matching_threshold = 60;
  parameters.frontend.num_matching_threads = 1;
  parameters.frontend.keyframe_overlap = .6;
  parameters.frontend.max_num_keypoints = 200;
  parameters.estimator.realtime_num_threads = 1;
  return parameters;
}

cv::Mat texture(cv::Size size) {
  cv::Mat image(size, CV_8UC1);
  cv::RNG random(789);
  random.fill(image, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(image, image, cv::Size(3, 3), .7);
  return image;
}

cv::Mat translated(const cv::Mat& image, double dx = 3.0, double dy = -2.0) {
  cv::Mat result;
  const cv::Mat transform = (cv::Mat_<double>(2, 3) << 1, 0, dx, 0, 1, dy);
  cv::warpAffine(image, result, transform, image.size());
  return result;
}

okvis::cameras::NCameraSystem stereoCameraSystem() {
  okvis::cameras::NCameraSystem cameras;
  auto left = Camera::createTestObject();
  auto right = Camera::createTestObject();
  left->initialiseCameraAwarenessMaps();
  right->initialiseCameraAwarenessMaps();
  okvis::cameras::NCameraSystem::CameraType type;
  type.isColour = false;
  cameras.addCamera(std::make_shared<const okvis::kinematics::Transformation>(
      okvis::kinematics::Transformation::Identity()), left,
      okvis::cameras::NCameraSystem::RadialTangential, false, type);
  cameras.addCamera(std::make_shared<const okvis::kinematics::Transformation>(
      Eigen::Vector3d(0.12, 0.0, 0.0), Eigen::Quaterniond::Identity()), right,
      okvis::cameras::NCameraSystem::RadialTangential, true, type);
  return cameras;
}

void lightGlueChecks() {
  // Model output is padded. The real assignment block may have a larger row stride.
  cv::Mat padded(5, 5, CV_32F, cv::Scalar(1));
  cv::Mat valid = padded(cv::Rect(0, 0, 3, 4));
  const cv::Mat scores = (cv::Mat_<float>(4, 3) <<
      .15f, .90f, .01f, .05f, .70f, .01f, .95f, .01f, .05f, .01f, .02f, .10f);
  scores.copyTo(valid);
  auto matches = okvis::mutualAssignments(valid, .10f);
  check(matches.size() == 2 && matches[0].queryIdx == 0 && matches[0].trainIdx == 1 &&
        matches[1].queryIdx == 2 && matches[1].trainIdx == 0,
        "LightGlue must reject padding, non-mutual matches and low confidence");
  check(okvis::mutualAssignments(cv::Mat(), .1f).empty(), "Unexpected empty-frame match");
  check(std::abs(okvis::descriptorMatchThreshold(60., .7, true) - .49) < 1.e-12 &&
        okvis::descriptorMatchThreshold(60., .7, false) == 60., "Wrong descriptor metric");
  std::vector<double> errors(19, 1.);
  check(okvis::temporalPredictionGate(errors, 70.) == 70., "Too few landmarks tightened the gate");
  errors.push_back(60.);
  check(okvis::temporalPredictionGate(errors, 70.) == 6., "Single outlier widened the gate");
  check(okvis::temporalPredictionGate(std::vector<double>(20, 2.5), 70.) == 10.,
        "Projection error did not adapt the gate");
  check(okvis::temporalPredictionGate(std::vector<double>(20, 8.), 70.) == 70.,
        "Poor IMU prediction disabled visual recovery");
}

void lightGlueRefinementChecks() {
  okvis::FrontendParameters params{};
  params.lightglue_lk_pixel_sigma = .8;
  const auto previous = texture({320, 240});
  const auto current = translated(previous, 3., -2.);
  const std::vector<cv::KeyPoint> old{{60.f, 80.f, 8.f}, {210.f, 170.f, 8.f}};
  const std::vector<cv::KeyPoint> raw{{212.4f, 168.5f, 8.f}, {120.f, 100.f, 8.f},
                                      {63.5f, 77.6f, 8.f}};
  const std::vector<okvis::HfNetMatch> matches{{0, 2, .1f}, {1, 0, .1f}, {-1, 1, 0.f}};
  std::vector<okvis::FeatureTrack> tracks{{5, 3}, {6, 1}, {7, 8}};
  for (auto& track : tracks) track.pixelSigma = 1.5;
  auto measured = raw;
  check(okvis::refineLightGlueMatches(previous, current, old, matches, params, measured, tracks) == 2,
        "Failed to refine two permuted LightGlue assignments");
  check(cv::norm(measured[0].pt - cv::Point2f(213, 168)) < .1 &&
        cv::norm(measured[2].pt - cv::Point2f(63, 78)) < .1 &&
        measured[1].pt == raw[1].pt && measured[0].size == 8.f &&
        tracks[0].id == 5 && tracks[2].length == 8, "Refinement changed point/track alignment");
  check(tracks[0].pixelSigma == .8 && tracks[1].pixelSigma == 1.5 &&
        std::abs(tracks[2].reprojectionInformation(8.) - 1.5625) < 1.e-12 &&
        okvis::FeatureTrack{}.reprojectionInformation(16.) == .25,
        "Reprojection noise changed detector-scale semantics");
  measured = raw;
  for (auto& track : tracks) track.pixelSigma = 1.5;
  params.lightglue_lk_max_correction = .1;
  check(okvis::refineLightGlueMatches(previous, current, old, matches, params, measured, tracks) == 0,
        "Excessive correction accepted");
  params.lightglue_lk_max_correction = 2.;
  const cv::Mat blank = cv::Mat::zeros(previous.size(), CV_8U);
  check(okvis::refineLightGlueMatches(blank, blank, old, matches, params, measured, tracks) == 0,
        "Untextured LK patch accepted");
  for (size_t i = 0; i < raw.size(); ++i)
    check(raw[i].pt == measured[i].pt && tracks[i].pixelSigma == 1.5,
          "Failed refinement must preserve the original detection and uncertainty");
}

void hfNetTrackingChecks(const okvis::cameras::NCameraSystem& cameras) {
  auto params = parameters(cameras);
  okvis::TemporalFeatureTracker tracker(params.frontend);
  // A blank image cannot support LK. Only the permuted, normalized descriptor rows match.
  const cv::Mat image = cv::Mat::zeros(480, 640, CV_8U);
  std::vector<cv::KeyPoint> points{{100.f, 90.f, 8.f}, {120.f, 90.f, 8.f}};
  cv::Mat descriptors = cv::Mat::eye(2, 256, CV_32F);
  const auto first = tracker.trackByDescriptors(image, okvis::Time(1.), points, descriptors, .7);
  cv::flip(descriptors, descriptors, 0);
  const auto next = tracker.trackByDescriptors(image, okvis::Time(1.1), points, descriptors, .7);
  check(next.size() == 2 && next[0].id == first[1].id && next[1].id == first[0].id &&
        next[0].length == 2 && next[1].length == 2, "HFNet descriptor match lost track identity");
}

void imageTrackingChecks(const okvis::cameras::NCameraSystem& cameras, const std::string& resources) {
  auto params = parameters(cameras);
  okvis::TemporalFeatureTracker tracker(params.frontend);
  const auto image = texture(cv::Size(640, 480));
  check(tracker.propose(image, okvis::Time(1.0)).empty(), "First image unexpectedly had tracks");
  std::vector<cv::Point2f> corners;
  cv::goodFeaturesToTrack(image, corners, 100, .01, 25);
  std::vector<cv::KeyPoint> keys;
  for (auto point : corners) keys.emplace_back(point, 12.f);
  const auto first = tracker.commit(image, okvis::Time(1.0), keys);
  const auto shifted = translated(image);
  auto tracked = tracker.propose(shifted, okvis::Time(1.05));
  check(tracked.size() >= keys.size() * .8, "LK lost most features under a small translation");
  for (const auto& key : tracked)
    check(cv::norm(key.pt - keys.at(key.class_id).pt - cv::Point2f(3, -2)) < .15,
          "LK accepted an inaccurate temporal correspondence");
  // Emulate an extractor dropping and reordering some tracked points.
  tracked.resize(tracked.size() / 2);
  std::reverse(tracked.begin(), tracked.end());
  const auto second = tracker.commit(shifted, okvis::Time(1.05), tracked);
  for (size_t i = 0; i < tracked.size(); ++i)
    check(second[i].id == first.at(tracked[i].class_id).id && second[i].length == 2,
          "Descriptor filtering/reordering changed track identity");
  check(tracker.propose(shifted, okvis::Time(2.0)).empty(), "Long image gap retained stale tracks");
  keys.resize(1); keys[0].class_id = -1;
  check(tracker.commit(shifted, okvis::Time(2.0), keys)[0].id != first[0].id,
        "Restarted track reused a terminated identity");

  // Exercise real camera-aware BRISK extraction, circular masking and post-extractor metadata.
  okvis::Frontend frontend(1, resources);
  frontend.configureTemporalTracking(params.frontend);
  frontend.setBriskDetectionMaximumKeypoints(200);
  frontend.setBriskDetectionThreshold(20);
  frontend.setBriskDetectionAbsoluteThreshold(30);
  const auto geometry = cameras.cameraGeometry(0);
  const auto pixels = texture(cv::Size(geometry->imageWidth(), geometry->imageHeight()));
  std::map<uint64_t, cv::Point2f> oldTracks;
  for (int index = 0; index < 2; ++index) {
    auto frame = std::make_shared<okvis::MultiFrame>(cameras, okvis::Time(3 + index * .05), index + 1);
    frame->setImage(0, index ? translated(pixels) : pixels);
    frontend.detectAndDescribe(0, frame, okvis::kinematics::Transformation::Identity(), nullptr);
    check(frame->numKeypoints(0) >= 20 && frame->numKeypoints(0) <= 200, "Invalid replenished feature count");
    size_t continuing = 0;
    for (size_t k = 0; k < frame->numKeypoints(0); ++k) {
      const auto track = frame->featureTrack(0, k);
      cv::KeyPoint key; frame->getCvKeypoint(0, k, key);
      check(track.id && track.length && frame->keypointDescriptor(0, k), "Incomplete tracked feature output");
      if (!index) oldTracks.emplace(track.id, key.pt);
      else if (track.length == 2) {
        check(oldTracks.count(track.id) && cv::norm(key.pt - oldTracks.at(track.id)
            - cv::Point2f(3, -2)) < .2, "BRISK extraction misaligned LK track metadata");
        ++continuing;
      }
      for (size_t j = 0; j < k; ++j) {
        cv::KeyPoint other; frame->getCvKeypoint(0, j, other);
        check(cv::norm(key.pt - other.pt) >= params.frontend.track_min_distance - 1.5,
              "Circular mask allowed duplicate nearby features");
      }
    }
    if (index) check(continuing >= oldTracks.size() / 2, "Replenishment replaced healthy long tracks");
  }
}

okvis::MultiFramePtr geometryFrame(const okvis::cameras::NCameraSystem& cameras,
    double timestamp, double translation, uint32_t length, bool outliers, bool reverse = false) {
  auto frame = std::make_shared<okvis::MultiFrame>(cameras, okvis::Time(timestamp));
  const auto geometry = cameras.cameraGeometry(0);
  frame->setImage(0, cv::Mat::zeros(geometry->imageHeight(), geometry->imageWidth(), CV_8UC1));
  std::vector<cv::KeyPoint> keys;
  for (int j = 0; j < 48; ++j) {
    const int i = reverse ? 47 - j : j;
    Eigen::Vector3d point((i % 8 - 3.5) * .4 - translation, (i / 8 - 2.5) * .4,
                           3.5 + (i % 5) * .13);
    Eigen::Vector2d pixel;
    check(geometry->project(point, &pixel) == okvis::cameras::ProjectionStatus::Successful,
          "Invalid geometric fixture projection");
    if (outliers && i >= 40) pixel += Eigen::Vector2d(50 + i * 2, 40 - i * 3);
    keys.emplace_back(float(pixel.x()), float(pixel.y()), 12.f);
  }
  frame->resetKeypoints(0, keys);
  frame->resetDescriptors(0, cv::Mat(48, 48, CV_8UC1, cv::Scalar(0)));
  frame->computeBackProjections(0);
  for (size_t j = 0; j < keys.size(); ++j)
    frame->setFeatureTrack(0, j, okvis::FeatureTrack{100 + (reverse ? 47 - j : j), length});
  return frame;
}

void floatMapRecoveryChecks(const okvis::cameras::NCameraSystem& cameras,
                            const std::string& resources) {
  // Identical geometric correspondences. Half of the new descriptors are
  // orthogonal to the entire map and must fail even on the correct epipolar line.
  const auto params = parameters(cameras);
  okvis::Frontend frontend(1, resources);
  frontend.configureTemporalTracking(params.frontend);
  okvis::ViSlamBackend backend;
  backend.addCamera(params.camera);
  backend.addImu(params.imu);
  auto first = geometryFrame(cameras, 1., 0., 1, false);
  auto next = geometryFrame(cameras, 1.1, .25, 1, false);
  first->resetDescriptors(0, cv::Mat::eye(48, 256, CV_32F));
  cv::Mat descriptors = cv::Mat::eye(48, 256, CV_32F);
  for (int i = 24; i < 48; ++i) {
    descriptors.at<float>(i, i) = 0.f;
    descriptors.at<float>(i, i + 48) = 1.f;
  }
  next->resetDescriptors(0, descriptors);
  check(backend.addStates(first, {}, true), "Cannot initialise float descriptor fixture");
  backend.setPose(okvis::StateId(first->id()), okvis::kinematics::Transformation::Identity());
  for (int i = 0; i < 48; ++i) {
    const Eigen::Vector4d point((i % 8 - 3.5) * .4, (i / 8 - 2.5) * .4, 3.5 + (i % 5) * .13, 1.);
    const auto id = backend.addLandmark(point, false);
    first->setLandmarkId(0, i, id.value());
    backend.addObservation<Camera>(id, okvis::StateId(first->id()), 0, i);
  }
  check(backend.addStates(next, {}, true), "Cannot add float descriptor test frame");
  backend.setPose(okvis::StateId(next->id()), okvis::kinematics::Transformation(
      Eigen::Vector3d(.25, 0., 0.), Eigen::Quaterniond::Identity()));
  bool keyframe = false;
  frontend.dataAssociationAndInitialization(backend, params, next, true, &keyframe);
  for (size_t i = 0; i < 48; ++i) {
    if (i < 24)
      check(next->landmarkId(0, i) && next->landmarkId(0, i) == first->landmarkId(0, i),
            "Valid immature float match lost");
    else
      check(!next->landmarkId(0, i), "Immature map match bypassed the squared L2 gate");
  }
}

void geometryChecks(const okvis::cameras::NCameraSystem& cameras, const std::string& resources) {
  const auto params = parameters(cameras);
  auto a = geometryFrame(cameras, 1, 0, 1, false);
  auto b = geometryFrame(cameras, 1.1, .3, 3, true, true);
  const auto pairs = okvis::temporalTrackPairs(*a, *b, 0, 3);
  check(pairs.size() == 48 && pairs[0].previous == 47 && pairs[0].current == 0,
        "Temporal pairing depended on descriptor or row order");
  bool rotationOnly;
  const auto good = okvis::temporalRansac(*a, *b, 0, pairs, 2.5 / 400, &rotationOnly);
  size_t staticInliers = 0, dynamicInliers = 0;
  for (size_t i = 0; i < pairs.size(); ++i)
    if (good[i]) (pairs[i].previous < 40 ? staticInliers : dynamicInliers)++;
  // Epipolar consensus can retain a few coincidental matches. The backend test
  // below additionally requires every injected outlier to fail triangulation/reprojection.
  if (!(staticInliers >= 36 && dynamicInliers <= 3 && !rotationOnly))
    throw std::runtime_error("Temporal RANSAC: static=" + std::to_string(staticInliers)
        + ", dynamic=" + std::to_string(dynamicInliers) + ", rotation=" + std::to_string(rotationOnly));
  const std::vector<okvis::TemporalPair> few(pairs.begin(), pairs.begin() + 5);
  const auto insufficient = okvis::temporalRansac(*a, *b, 0, few, 2.5 / 400, &rotationOnly);
  check(std::count(insufficient.begin(), insufficient.end(), true) == 0,
        "Insufficient temporal geometry bypassed validation");
  const auto stationary = geometryFrame(cameras, 1.1, 0, 3, false);
  const auto stationaryPairs = okvis::temporalTrackPairs(*a, *stationary, 0, 3);
  const auto stationaryInliers = okvis::temporalRansac(*a, *stationary, 0, stationaryPairs,
      2.5 / 400, &rotationOnly);
  check(rotationOnly && std::count(stationaryInliers.begin(), stationaryInliers.end(), true) >= 40,
        "Pure rotation/stationary geometry was treated as a valid translation");

  okvis::ViSlamBackend backend;
  backend.addCamera(params.camera); backend.addImu(params.imu);
  okvis::Frontend frontend(1, resources);
  frontend.configureTemporalTracking(params.frontend);
  std::set<uint64_t> mappedTracks;
  for (int index = 0; index < 3; ++index) {
    const double translation = index * .15;
    auto frame = geometryFrame(cameras, 2 + index * .05, translation, index + 1,
                                index == 2, index == 2);
    check(backend.addStates(frame, {}, true), "Cannot add temporal test state");
    backend.setPose(okvis::StateId(frame->id()), okvis::kinematics::Transformation(
        Eigen::Vector3d(translation, 0, 0), Eigen::Quaterniond::Identity()));
    bool keyframe = true;
    check(frontend.dataAssociationAndInitialization(backend, params, frame, false, &keyframe),
          "Healthy immature/low-parallax tracks reset monocular initialization");
    backend.setKeyframe(okvis::StateId(frame->id()), keyframe);
    if (index == 1)
      for (size_t k = 0; k < 48; ++k)
        check(!frame->landmarkId(0, k), "Reserved young tracks created premature landmarks");
    if (index == 2) {
      size_t mapped = 0;
      for (size_t k = 0; k < 48; ++k) {
        if (frame->landmarkId(0, k)) {
          ++mapped;
          mappedTracks.insert(frame->featureTrack(0, k).id);
          check(frame->featureTrack(0, k).association == okvis::FeatureAssociation::MotionStereo,
                "Triangulated observation was mislabeled as a map match");
        }
        if (frame->featureTrack(0, k).id >= 140)
          check(!frame->landmarkId(0, k), "Temporal outlier entered the optimization graph");
      }
      if (mapped < 30 || !frontend.isInitialized())
        throw std::runtime_error("Track-ID triangulation: mapped=" + std::to_string(mapped)
            + ", initialized=" + std::to_string(frontend.isInitialized()));
    }
  }

  // Backend admission skips image frames and descriptors may change. Track identity
  // must still recover live map observations from previous admitted frames.
  auto mature = geometryFrame(cameras, 2.3, .45, 7, true, false);
  mature->resetDescriptors(0, cv::Mat(48, 48, CV_8UC1, cv::Scalar(255)));
  check(backend.addStates(mature, {}, false), "Cannot admit delayed mature track frame");
  backend.setPose(okvis::StateId(mature->id()), okvis::kinematics::Transformation(
      Eigen::Vector3d(.45, 0, 0), Eigen::Quaterniond::Identity()));
  bool keyframe = false;
  check(frontend.dataAssociationAndInitialization(backend, params, mature, false, &keyframe),
        "Backend lost mature tracks after skipped image frames");
  size_t linked = 0;
  for (size_t k = 0; k < mature->numKeypoints(0); ++k) if (mature->landmarkId(0, k)) {
    // Previously unmapped tracks may triangulate for the first time on this frame.
    if (!mappedTracks.count(mature->featureTrack(0, k).id)) continue;
    ++linked;
    check(mature->featureTrack(0, k).association == okvis::FeatureAssociation::TemporalTrack,
          "Backend continuous track association was mislabeled");
  }
  check(linked >= 30, "Backend mature track association depended on BRISK descriptors");
}

void monocularSolverChecks() {
  using okvis::triangulation::triangulateMonocular;
  const auto camera = std::static_pointer_cast<Camera>(Camera::createTestObject());
  okvis::triangulation::MonocularTrack track;
  const Eigen::Vector3d target(.1, -.2, 4.);
  auto add = [&](double x, double du, bool rotationOnly) {
    const Eigen::Vector3d center(x, 0, 0);
    Eigen::Vector2d pixel;
    check(camera->project(target - center, &pixel) == okvis::cameras::ProjectionStatus::Successful,
          "Cannot project synthetic point");
    pixel.x() += du;
    Eigen::Vector3d ray;
    check(camera->backProject(pixel, &ray), "Cannot back-project synthetic pixel");
    track.views.push_back({{track.views.size() + 1, 0, 0}, camera, center,
        Eigen::Matrix3d::Identity(), ray.normalized(), pixel, 1., camera->focalLengthU(), rotationOnly});
  };
  Eigen::Vector4d point;
  std::vector<size_t> inliers;
  add(0., 0., false);
  add(.4, 0., true);
  check(!triangulateMonocular(track, point, inliers), "Rotation-only match supplied depth");
  track.views[1].rotationOnly = false;
  check(triangulateMonocular(track, point, inliers) && inliers.size() == 2
        && (point.head<3>() - target).norm() < 1.e-4, "Valid two-view fallback failed");
  const auto seed = point.head<3>().eval();
  add(.2, 1., false);
  // An epipolar outlier with the largest apparent parallax must lose to the consensus.
  add(.6, -25., false);
  check(triangulateMonocular(track, point, inliers) && inliers == std::vector<size_t>({0, 1, 2}),
        "High-parallax outlier replaced the consistent seed");
  const auto cost = [&](const Eigen::Vector3d& p) {
    double sum = 0.;
    for (const auto i : inliers) {
      const auto& view = track.views[i];
      Eigen::Vector2d pixel;
      check(camera->project(p - view.center, &pixel) == okvis::cameras::ProjectionStatus::Successful,
            "Refinement left the image");
      sum += (pixel - view.pixel).squaredNorm();
    }
    return sum;
  };
  check(cost(point.head<3>()) < cost(seed) - .1, "Multiview refinement did not reduce error");
  track.conflicting = true;
  check(!triangulateMonocular(track, point, inliers) && inliers.empty(),
        "Contradictory landmark bindings produced a point");
  track.conflicting = false;
  track.views.erase(track.views.begin() + 2);
  check(!triangulateMonocular(track, point, inliers), "Tied historical support produced a point");
  using okvis::triangulation::seedFromInverseDepth;
  using okvis::triangulation::DepthUse;
  check(seedFromInverseDepth(track, .25, point, inliers) == DepthUse::Reject, "Depth bypassed conflicting geometry");
  track.views.resize(1);
  add(.03, 0., false);
  check(!triangulateMonocular(track, point, inliers)
        && seedFromInverseDepth(track, .25, point, inliers) == DepthUse::Seed
        && (point.head<3>() - target).norm() < .001 && inliers.size() == 2,
        "Cannot initialise a low-parallax point with consistent camera-Z depth");
  check(seedFromInverseDepth(track, 1., point, inliers) == DepthUse::Reject, "Inconsistent learned depth entered the graph");
  track.views[1].rotationOnly = true;
  check(seedFromInverseDepth(track, .25, point, inliers) == DepthUse::PredictOnly
        && inliers.empty(), "Network depth bypassed a rotation-only pair");
  track.views.resize(1);
  add(0., 0., true);
  auto& rotated = track.views.back();
  rotated.R_CW = Eigen::AngleAxisd(.12, Eigen::Vector3d::UnitY()).toRotationMatrix();
  const Eigen::Vector3d rotatedTarget = rotated.R_CW * target;
  check(camera->project(rotatedTarget, &rotated.pixel) == okvis::cameras::ProjectionStatus::Successful
        && (rotated.pixel - track.views.front().pixel).norm() > 10.,
        "Rotation test did not move the pixel");
  check(!triangulateMonocular(track, point, inliers)
        && seedFromInverseDepth(track, .25, point, inliers) == DepthUse::PredictOnly
        && inliers.empty() && (point.head<3>() - target).norm() < .001,
        "Pure rotation created a landmark or failed to provide a tracking hint");

  okvis::triangulation::MotionFilter motion;
  check(!motion.prepare(), "No map matches produced a pose covariance");
  for (int i = 0; i < 30; ++i) {
    const Eigen::Vector3d p(.2 * (i % 6 - 2), .2 * (i / 6 - 2), 3. + i % 4);
    Eigen::Vector2d pixel;
    check(camera->project(p, &pixel) == okvis::cameras::ProjectionStatus::Successful,
          "Cannot project pose inlier");
    motion.addPoseInlier(*camera, p, pixel, 1.);
  }
  check(motion.prepare(), "Distributed map matches produced no pose covariance");
  track.views.resize(1);
  add(.1, 0., false);
  add(.25, 0., false);
  add(.4, 0., false);
  check(!motion.inconsistent(track), "A static track was filtered");
  track.views.front().pixel.y() += 12.;
  check(motion.inconsistent(track), "Current outlier leaked into the historical fit");
  track.views.front().sigmaPixels = 12.;
  check(!motion.inconsistent(track), "Motion filter ignored measurement uncertainty");
  track.views.front().sigmaPixels = 1.;
  track.views.resize(1);
  for (int i = 0; i < 3; ++i) add(0., 0., true);
  check(!motion.inconsistent(track), "Degenerate historical geometry vetoed a track");
}

void depthGatingChecks() {
  std::vector<Eigen::Vector2d> anchors;
  for (int i = 1; i <= 30; ++i) anchors.emplace_back(.01*i, .015*i + .02);
  for (int i = 1; i <= 10; ++i) anchors.emplace_back(.02*i, 1. + i);
  const auto fit = okvis::mde::align(anchors, {});
  check(std::abs(fit.scale - 1.5) < 1.e-8 && std::abs(fit.shift - .02) < 1.e-8,
        "Affine inverse-depth fit failed to reject outliers");
  anchors.resize(8);
  check(!okvis::mde::align(anchors, fit).scale, "Too few anchors reused stale alignment");
  anchors.assign(20, Eigen::Vector2d(.1, .2));
  check(!okvis::mde::align(anchors, fit).scale, "Single-depth anchors constrained scale and offset");
  for (int i = 0; i < 20; ++i) anchors[i] = Eigen::Vector2d(.01*i + .01, .3 - .01*i);
  check(!okvis::mde::align(anchors, {}).scale, "Negative depth scale was accepted");
  anchors.resize(4);
  check(!okvis::mde::validate(fit, anchors), "Poor holdout agreement admitted a bad scale");
  for (auto& a : anchors) a.y() = fit.apply(a.x());
  check(okvis::mde::validate(fit, anchors), "Consistent holdout rejected");
  anchors.resize(3);
  check(!okvis::mde::validate(fit, anchors), "Insufficient holdout accepted");

  const auto camera = Camera::createTestObject();
  const Eigen::Vector3d previous(.1, .3, 6.);
  const okvis::kinematics::Transformation T_CP(
      Eigen::Vector3d(.5, 0., -2.), Eigen::Quaterniond::Identity());
  Eigen::Vector2d pixel;
  const Eigen::Vector3d actual(.6, .3, 4.);
  check(camera->project(actual, &pixel) == okvis::cameras::ProjectionStatus::Successful,
        "Cannot project translated sample");
  double variance = 0.;
  const auto hint = okvis::mde::temporalHint(*camera, T_CP, previous, pixel, 1., .25, .05, variance);
  check(hint.inverse == .25 && hint.previous == .25 && variance < 1.e-12,
        "Temporal gate failed to compensate camera translation");
  check(!okvis::mde::temporalHint(*camera, T_CP, previous, pixel + Eigen::Vector2d(0, 50),
                                  1., .25, .05, variance).inverse,
        "Inconsistent projection accepted a network depth");
  check(!okvis::mde::temporalHint(*camera, T_CP, previous, pixel, 1., .5, .05, variance).inverse,
        "Unstable inverse depth passed the variance test");
}

void monocularWindowChecks(const okvis::cameras::NCameraSystem& cameras, const std::string& resources) {
  okvis::Frontend frontend(1, resources);
  auto params = parameters(cameras);
  check(!params.frontend.use_monocular_multiview, "Experimental triangulation enabled by default");
  auto run = [&](bool multiview, double baseline) {
    params.frontend.use_monocular_multiview = multiview;
    frontend.configureTemporalTracking(params.frontend);
    frontend.setInitialized(false);
    okvis::ViSlamBackend backend;
    backend.addCamera(params.camera);
    backend.addImu(params.imu);
    // The last pair alone has almost no baseline. The first frame is still
    // in the active IMU window and has not been promoted to a keyframe.
    std::vector<okvis::MultiFramePtr> frames;
    for (double x : {0., baseline - .002, baseline}) {
      auto frame = geometryFrame(cameras, 1. + .05 * frames.size(), x, frames.size() + 1,
                                 false, frames.size() == 1);
      check(backend.addStates(frame, {}, true), "Cannot create monocular window");
      backend.setPose(okvis::StateId(frame->id()), okvis::kinematics::Transformation(
          Eigen::Vector3d(x, 0, 0), Eigen::Quaterniond::Identity()));
      frames.push_back(frame);
    }
    bool keyframe = true;
    check(frontend.dataAssociationAndInitialization(backend, params, frames.back(), true, &keyframe),
          "Monocular window association failed");
    std::set<uint64_t> mapped;
    for (size_t k = 0; k < 48; ++k) {
      const auto id = frames.back()->landmarkId(0, k);
      if (!id) continue;
      okvis::MapPoint2 landmark;
      check(mapped.insert(id).second && backend.getLandmark(okvis::LandmarkId(id), landmark)
            && landmark.observations.size() == 3 && frames[0]->landmarkId(0, k) == id
            && frames[1]->landmarkId(0, 47 - k) == id, "Incorrect multiview binding");
      check(std::abs(landmark.point.z() / landmark.point.w() - (3.5 + (k % 5) * .13)) < .001,
            "Incorrect depth recovered from older baseline");
    }
    return mapped.size();
  };
  check(run(false, .30) == 0, "Legacy path unexpectedly used the older IMU frame");
  check(run(true, .30) >= 30, "Older baseline was not used to recover depth");
  check(run(true, .004) == 0, "Nearly parallel rays created finite landmarks");
}

void vinsPredictionAndStereoChecks(const std::string& resources) {
  // 1. Predicted initial flow (1-level LK) recovers large shifts; bad predictions fall back to 3-level.
  const auto monoCameras = cameraSystem();
  auto params = parameters(monoCameras);
  check(params.frontend.track_max_fb_error == 0.5 && params.frontend.track_use_prediction
        && params.frontend.use_stereo_tracking, "VINS-aligned frontend defaults were not active");
  okvis::TemporalFeatureTracker tracker(params.frontend);
  const auto image = texture(cv::Size(640, 480));
  check(tracker.propose(image, okvis::Time(1.0)).empty(), "First image had tracks");
  std::vector<cv::Point2f> corners;
  cv::goodFeaturesToTrack(image, corners, 80, .01, 25);
  std::vector<cv::KeyPoint> keys;
  for (const auto& point : corners)
    if (point.x > 60 && point.x < 500 && point.y > 40 && point.y < 360)
      keys.emplace_back(point, 12.f);
  const auto first = tracker.commit(image, okvis::Time(1.0), keys);
  std::map<uint64_t, Eigen::Vector3d> points;
  for (size_t i = 0; i < first.size(); ++i)
    points.emplace(first[i].id, Eigen::Vector3d(keys[i].pt.x, keys[i].pt.y, 1.0));
  tracker.setTrackPoints(points);
  check(tracker.numTrackPoints() == first.size(), "Track 3D prediction points were not registered");

  const cv::Mat largeShift = translated(image, 28.0, -14.0);
  const auto accuratePredictor = [](const Eigen::Vector3d& p, cv::Point2f* pixel) {
    *pixel = cv::Point2f(float(p.x() + 27.5), float(p.y() - 13.5));
    return true;
  };
  okvis::TemporalFeatureTracker unbound(params.frontend);
  unbound.propose(image, okvis::Time(1.));
  const auto ids = unbound.commit(image, okvis::Time(1.), keys);
  okvis::TemporalFeatureTracker::PredictionHints hints{okvis::Time(.9), {}};
  for (size_t i = 0; i < ids.size(); ++i)
    hints.points.emplace(ids[i].id, Eigen::Vector3d(keys[i].pt.x, keys[i].pt.y, 1.));
  size_t calls = 0;
  auto countCalls = [&](const Eigen::Vector3d& p, cv::Point2f* pixel) {
    ++calls;
    return accuratePredictor(p, pixel);
  };
  unbound.propose(largeShift, okvis::Time(1.05), countCalls, &hints);
  check(!calls, "Stale network hints seeded LK");
  hints.timestamp = okvis::Time(1.);
  const auto guided = unbound.propose(largeShift, okvis::Time(1.05), countCalls, &hints);
  check(calls == ids.size() && guided.size() >= keys.size() * .8 && !unbound.numTrackPoints(),
        "One-frame depth predictions failed or became persistent map points");
  const auto predictedTracked = tracker.propose(largeShift, okvis::Time(1.05), accuratePredictor);
  check(predictedTracked.size() >= keys.size() * .8,
        "Predicted 1-level LK failed under large inter-frame motion");
  for (const auto& key : predictedTracked)
    check(cv::norm(key.pt - keys.at(key.class_id).pt - cv::Point2f(28.f, -14.f)) < .2,
          "Predicted LK returned an inaccurate correspondence");

  // Bad prediction (<10 inliers at 1 level) must fall back to 3-level LK for small motion.
  // Point all predictions at a textureless patch so 1-level predicted LK fails cleanly.
  cv::Mat smallShift = translated(image, 3.0, -2.0);
  smallShift(cv::Rect(540, 380, 90, 90)).setTo(cv::Scalar(128));
  const auto badPredictor = [](const Eigen::Vector3d&, cv::Point2f* pixel) {
    *pixel = cv::Point2f(585.f, 425.f);
    return true;
  };
  const auto fallbackTracked = tracker.propose(smallShift, okvis::Time(1.05), badPredictor);
  if (fallbackTracked.size() < keys.size() * .8)
    throw std::runtime_error("3-level LK fallback failed after an inaccurate prediction: "
        + std::to_string(fallbackTracked.size()) + "/" + std::to_string(keys.size()));

  // 2. VINS-style stereo LK: cam1 inherits cam0 track IDs and matchStereo uses shared track IDs.
  // Exercise parallelised cam0 describe + cam0->cam1 stereo LK/describe as used in production.
  const auto stereoCameras = stereoCameraSystem();
  auto stereoParams = parameters(stereoCameras);
  stereoParams.frontend.parallelise_detection = true;
  okvis::Frontend frontend(2, resources);
  frontend.configureTemporalTracking(stereoParams.frontend);
  frontend.setBriskDetectionMaximumKeypoints(150);
  frontend.setBriskDetectionThreshold(20);
  frontend.setBriskDetectionAbsoluteThreshold(30);
  const auto geometry = stereoCameras.cameraGeometry(0);
  const cv::Mat leftImage = texture(cv::Size(geometry->imageWidth(), geometry->imageHeight()));
  const cv::Mat rightImage = translated(leftImage, -8.0, 0.0);
  auto stereoFrame = std::make_shared<okvis::MultiFrame>(stereoCameras, okvis::Time(5.0), 1);
  stereoFrame->setImage(0, leftImage);
  stereoFrame->setImage(1, rightImage);
  check(frontend.stereoTracking(*stereoFrame), "Stereo LK tracking was not enabled for overlapping pair");
  frontend.detectAndDescribe(1, stereoFrame, okvis::kinematics::Transformation::Identity(), nullptr);
  check(stereoFrame->numKeypoints(1) == 0, "cam1 ran independent detection despite stereo LK");
  frontend.detectAndDescribe(0, stereoFrame, okvis::kinematics::Transformation::Identity(), nullptr);
  check(stereoFrame->numKeypoints(0) >= 20 && stereoFrame->numKeypoints(1) >= stereoFrame->numKeypoints(0) / 2,
        "Stereo LK failed to track cam0 keypoints into cam1");
  std::map<uint64_t, cv::Point2f> leftTracks;
  for (size_t k = 0; k < stereoFrame->numKeypoints(0); ++k) {
    cv::KeyPoint key; stereoFrame->getCvKeypoint(0, k, key);
    leftTracks.emplace(stereoFrame->featureTrack(0, k).id, key.pt);
  }
  for (size_t k = 0; k < stereoFrame->numKeypoints(1); ++k) {
    const auto track = stereoFrame->featureTrack(1, k);
    cv::KeyPoint key; stereoFrame->getCvKeypoint(1, k, key);
    check(track.id && leftTracks.count(track.id) && track.length == 1,
          "cam1 did not inherit cam0 track identity and length");
    check(cv::norm(key.pt - (leftTracks.at(track.id) + cv::Point2f(-8.f, 0.f))) < .3,
          "Stereo LK produced an inaccurate right-camera correspondence");
  }

  // Verify matchStereo triangulates cam0/cam1 via shared track IDs even with zeroed descriptors.
  okvis::ViSlamBackend backend;
  backend.addCamera(stereoParams.camera);
  backend.addCamera(stereoParams.camera);
  backend.addImu(stereoParams.imu);
  auto geomStereo = std::make_shared<okvis::MultiFrame>(stereoCameras, okvis::Time(6.0), 10);
  geomStereo->setImage(0, cv::Mat::zeros(geometry->imageHeight(), geometry->imageWidth(), CV_8UC1));
  geomStereo->setImage(1, cv::Mat::zeros(geometry->imageHeight(), geometry->imageWidth(), CV_8UC1));
  std::vector<cv::KeyPoint> k0, k1;
  const auto T_C1C0 = (*stereoCameras.T_SC(1)).inverse() * (*stereoCameras.T_SC(0));
  for (int i = 0; i < 36; ++i) {
    Eigen::Vector3d p0((i % 6 - 2.5) * .35, (i / 6 - 2.5) * .35, 3.0 + (i % 4) * .2);
    Eigen::Vector3d p1 = T_C1C0 * p0;
    Eigen::Vector2d u0, u1;
    check(stereoCameras.cameraGeometry(0)->project(p0, &u0) == okvis::cameras::ProjectionStatus::Successful
          && stereoCameras.cameraGeometry(1)->project(p1, &u1) == okvis::cameras::ProjectionStatus::Successful,
          "Stereo fixture point outside camera");
    k0.emplace_back(float(u0.x()), float(u0.y()), 12.f);
    k1.emplace_back(float(u1.x()), float(u1.y()), 12.f);
  }
  geomStereo->resetKeypoints(0, k0);
  geomStereo->resetKeypoints(1, k1);
  // Deliberately mismatch descriptors between cam0 and cam1 so BRISK matching cannot succeed.
  geomStereo->resetDescriptors(0, cv::Mat(int(k0.size()), 48, CV_8UC1, cv::Scalar(0)));
  geomStereo->resetDescriptors(1, cv::Mat(int(k1.size()), 48, CV_8UC1, cv::Scalar(255)));
  geomStereo->computeBackProjections(0);
  geomStereo->computeBackProjections(1);
  for (size_t i = 0; i < k0.size(); ++i) {
    geomStereo->setFeatureTrack(0, i, okvis::FeatureTrack{500 + i, 1});
    geomStereo->setFeatureTrack(1, i, okvis::FeatureTrack{500 + i, 1});
  }
  check(backend.addStates(geomStereo, {}, true), "Cannot add stereo keyframe state");
  backend.setPose(okvis::StateId(geomStereo->id()), okvis::kinematics::Transformation::Identity());
  bool asKeyframe = true;
  check(frontend.dataAssociationAndInitialization(backend, stereoParams, geomStereo, false, &asKeyframe),
        "Stereo keyframe association failed");
  size_t stereoMapped = 0;
  for (size_t i = 0; i < k0.size(); ++i) {
    const uint64_t lm0 = geomStereo->landmarkId(0, i);
    const uint64_t lm1 = geomStereo->landmarkId(1, i);
    if (lm0 && lm0 == lm1) ++stereoMapped;
  }
  check(stereoMapped >= 30, "Stereo LK matchStereo failed to triangulate shared-track landmarks");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("Expected vocabulary resource directory");
    const auto cameras = cameraSystem();
    lightGlueChecks();
    lightGlueRefinementChecks();
    hfNetTrackingChecks(cameras);
    imageTrackingChecks(cameras, argv[1]);
    geometryChecks(cameras, argv[1]);
    floatMapRecoveryChecks(cameras, argv[1]);
    monocularSolverChecks();
    depthGatingChecks();
    monocularWindowChecks(cameras, argv[1]);
    vinsPredictionAndStereoChecks(argv[1]);
    std::cout << "LK, mask, feature lifetime, pre-insertion RANSAC, VINS prediction/stereo and temporal map initialization passed\n";
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
