// SPDX-License-Identifier: BSD-3-Clause
// Template implementation included by Frontend.cpp inside namespace okvis.
namespace {
bool consistentWithLandmark(const Estimator& estimator, LandmarkId id,
                            const Eigen::Vector4d& point) {
  MapPoint2 existing;
  if (!estimator.getLandmark(id, existing)) return false;
  for (const auto& obs : existing.observations) {
    const auto observed = estimator.multiFrame(StateId(obs.frameId));
    if (!observed) return false;
    const auto T_CW = (estimator.pose(StateId(obs.frameId))
        * estimator.extrinsics(StateId(obs.frameId), obs.cameraIndex)).inverse();
    Eigen::Vector2d pixel, projection;
    if (!observed->getKeypoint(obs.cameraIndex, obs.keypointIndex, pixel) || !pixel.allFinite()
        || observed->geometry(obs.cameraIndex)->projectHomogeneous(T_CW * point, &projection)
                != cameras::ProjectionStatus::Successful
        || !projection.allFinite() || (pixel - projection).norm() >= 4) return false;
  }
  return true;
}

bool appendMonocularView(triangulation::MonocularTrack& track, const MultiFrame& frame,
                         size_t im, size_t k, const kinematics::Transformation& T_WC,
                         double focalLength, bool rotationOnly) {
  Eigen::Vector3d ray;
  Eigen::Vector2d pixel;
  double size;
  if (!frame.getBackProjection(im, k, ray) || !ray.allFinite() || ray.norm() < 1.e-12
      || !frame.getKeypoint(im, k, pixel) || !pixel.allFinite()
      || !frame.getKeypointSize(im, k, size) || !std::isfinite(size) || size <= 0
      || !std::isfinite(focalLength) || focalLength <= 0) return false;
  track.views.push_back({{frame.id(), im, k}, frame.geometry(im), T_WC.r(),
      T_WC.C().transpose(), (T_WC.C() * ray).normalized(), pixel, size / 8.0,
      focalLength, rotationOnly});
  return true;
}

bool prepareMotionFilter(triangulation::MotionFilter& filter, const Estimator& estimator,
                         const MultiFrame& frame, size_t im) {
  const StateId state(frame.id());
  const auto T_CW = (estimator.pose(state) * estimator.extrinsics(state, im)).inverse();
  for (size_t k = 0; k < frame.numKeypoints(im); ++k) {
    const LandmarkId id(frame.landmarkId(im, k));
    Estimator::LandmarkEstimate landmark;
    Eigen::Vector2d pixel;
    double size;
    if (!id.isInitialised() || !estimator.getLandmarkEstimate(id, landmark)
        || !landmark.isInitialised || landmark.numObservations < 3
        || std::abs(landmark.point.w()) < 1.e-10 || !frame.getKeypoint(im, k, pixel)
        || !frame.getKeypointSize(im, k, size)) continue;
    const Eigen::Vector4d p = T_CW * Eigen::Vector4d(landmark.point);
    filter.addPoseInlier(*frame.geometry(im), p.hnormalized(), pixel, size / 8.);
  }
  return filter.prepare();
}
}  // namespace

template<class CAMERA_GEOMETRY>
int Frontend::matchTemporalTracks(Estimator& estimator, const ViParameters& params,
                                  uint64_t currentFrameId, bool& rotationOnly,
                                  timing::FrameTimings& timings) {
  rotationOnly = true;
  int count = 0;
  const StateId currentId(currentFrameId);
  const auto current = estimator.multiFrame(currentId);
  const bool multiview = params.frontend.use_monocular_multiview
      && current->cameraSystem().numUsedCameras() == 1;
  size_t active = 0;
  if (multiview)
    while (!current->cameraSystem().cameraType(active).isUsed) ++active;
  triangulation::MotionFilter motion;
  const bool checkMotion = multiview && isInitialized_ && params.frontend.use_monocular_motion_filter
      && prepareMotionFilter(motion, estimator, *current, active);
  std::vector<triangulation::MonocularTrack> tracks;
  auto rankingTiming = timings.measure("motion_stereo_rank_frames");
  std::set<StateId> candidates(estimator.keyFrames().begin(), estimator.keyFrames().end());
  if (multiview) candidates.insert(estimator.imuFrames().begin(), estimator.imuFrames().end());
  const StateId previousId = estimator.stateIdByAge(1);
  candidates.erase(previousId);
  candidates.erase(currentId);
  std::vector<std::pair<double, StateId>> ranked{{2.0, previousId}};
  if (multiview) {
    // The best reference is chosen per track after geometric verification.
    for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) ranked.emplace_back(0.0, *it);
  } else {
    std::vector<MultiFramePtr> olderFrames;
    for (const auto& id : candidates) olderFrames.push_back(estimator.multiFrame(id));
    const auto scores = estimator.overlapFractions(estimator.multiFrame(previousId), olderFrames);
    for (size_t i = 0; i < scores.size(); ++i) {
      ranked.emplace_back(scores[i], StateId(olderFrames[i]->id()));
    }
    std::sort(ranked.rbegin(), ranked.rend());
  }
  rankingTiming.stop();

  // Track IDs are shared between cameras (VINS stereo tracking: cam1 inherits cam0 IDs).
  // Index every observation of a track so a landmark created in one camera is reused,
  // instead of duplicated, by the same physical point in the other camera.
  using TrackIndex = std::unordered_map<uint64_t, std::vector<std::pair<size_t, size_t>>>;
  const auto indexTracks = [](const MultiFrame& frame) {
    TrackIndex index;
    index.reserve(frame.numKeypoints());
    for (size_t im = 0; im < frame.numFrames(); ++im)
      for (size_t k = 0; k < frame.numKeypoints(im); ++k) {
        const auto track = frame.featureTrack(im, k);
        if (track.id) index[track.id].emplace_back(im, k);
      }
    return index;
  };
  const auto trackLandmark = [](const MultiFrame& frame, const TrackIndex& index, uint64_t id) {
    const auto entries = index.find(id);
    if (entries == index.end()) return uint64_t(0);
    for (const auto& entry : entries->second)
      if (const uint64_t landmark = frame.landmarkId(entry.first, entry.second)) return landmark;
    return uint64_t(0);
  };
  auto indexStart = timings.now();
  const TrackIndex currentTracks = multiview ? TrackIndex{} : indexTracks(*current);
  auto indexTime = timings.now() - indexStart;
  timing::FrameTimings::Clock::duration pairingTime{}, ransacTime{}, updateTime{};
  struct CameraVerification {
    double f0;
    double f1;
    std::vector<TemporalPair> pairs;
    std::vector<bool> inliers;
    bool rotationOnly = true;
  };
  std::vector<CameraVerification> verification(current->numFrames());
  std::vector<size_t> camerasToVerify;
  camerasToVerify.reserve(current->numFrames());

  for (const auto& candidate : ranked) {
    const auto older = estimator.multiFrame(candidate.second);
    indexStart = timings.now();
    const TrackIndex olderTracks = multiview ? TrackIndex{} : indexTracks(*older);
    indexTime += timings.now() - indexStart;
    const auto pairingStart = timings.now();
    camerasToVerify.clear();
    for (size_t im = 0; im < current->numFrames(); ++im) {
      if (multiview && !current->cameraSystem().cameraType(im).isUsed) continue;
      auto& data = verification[im];
      data.pairs = temporalTrackPairs(*older, *current, im, params.frontend.track_min_length);
      if (multiview) {
        if (tracks.empty()) tracks.resize(current->numKeypoints(im));
        // A rejected pair cannot supply geometry, but its graph binding still
        // prevents creation of a second landmark for the same live track.
        for (const auto& pair : data.pairs) {
          const LandmarkId id(older->landmarkId(im, pair.previous));
          if (!id.isInitialised()) continue;
          auto& track = tracks[pair.current];
          if (track.landmark.isInitialised() && track.landmark != id) track.conflicting = true;
          track.landmark = id;
        }
      }
      const bool verifyTracks = data.pairs.size() >= 8
          && (checkMotion || std::any_of(data.pairs.begin(), data.pairs.end(), [&](const TemporalPair& pair) {
               return current->landmarkId(im, pair.current) == 0;
             }));
      if (!verifyTracks) continue;
      const auto camera0 = older->geometryAs<CAMERA_GEOMETRY>(im);
      const auto camera1 = current->geometryAs<CAMERA_GEOMETRY>(im);
      data.f0 = .5 * (camera0->focalLengthU() + camera0->focalLengthV());
      data.f1 = .5 * (camera1->focalLengthU() + camera1->focalLengthV());
      camerasToVerify.push_back(im);
    }
    pairingTime += timings.now() - pairingStart;
    if (camerasToVerify.empty()) continue;

    const auto ransacStart = timings.now();
    const size_t numWorkers = std::min(camerasToVerify.size(),
        size_t(std::max(1, params.frontend.num_matching_threads)));
    // RANSAC reads immutable track rays. Its results are applied to the graph in camera order.
    matchingWorkerPool().runParallel(numWorkers, [&](size_t worker) {
      for (size_t i = worker; i < camerasToVerify.size(); i += numWorkers) {
        const size_t im = camerasToVerify[i];
        auto& data = verification[im];
        data.inliers = temporalRansac(*older, *current, im, data.pairs,
                                     2.5 / std::min(data.f0, data.f1), &data.rotationOnly);
      }
    });
    ransacTime += timings.now() - ransacStart;

    const auto updateStart = timings.now();
    for (const size_t im : camerasToVerify) {
      const auto& [f0, f1, pairs, inliers, pairRotationOnly] = verification[im];
      const auto camera0 = older->geometryAs<CAMERA_GEOMETRY>(im);
      const auto camera1 = current->geometryAs<CAMERA_GEOMETRY>(im);
      const kinematics::Transformation T_WC0 =
          estimator.pose(candidate.second) * estimator.extrinsics(candidate.second, im);
      const kinematics::Transformation T_WC1 = estimator.pose(currentId) * estimator.extrinsics(currentId, im);
      for (size_t i = 0; i < pairs.size(); ++i) {
        const auto& pair = pairs[i];
        if (!inliers[i]) continue;
        const auto bound = current->landmarkId(im, pair.current);
        if (bound && (!checkMotion || bound != older->landmarkId(im, pair.previous))) continue;
        if (multiview) {
          auto& track = tracks[pair.current];
          if (track.views.empty() && !appendMonocularView(
              track, *current, im, pair.current, T_WC1, f1, false)) continue;
          appendMonocularView(track, *older, im, pair.previous, T_WC0, f0, pairRotationOnly);
          continue;
        }
        uint64_t landmarkId = older->landmarkId(im, pair.previous);
        const uint64_t trackId = current->featureTrack(im, pair.current).id;
        if (!landmarkId) landmarkId = trackLandmark(*older, olderTracks, trackId);
        if (!landmarkId) landmarkId = trackLandmark(*current, currentTracks, trackId);
        if (landmarkId && (!estimator.isLandmarkAdded(LandmarkId(landmarkId))
            || estimator.isLandmarkInitialised(LandmarkId(landmarkId)))) continue;
        Eigen::Vector3d e0, e1;
        if (!older->getBackProjection(im, pair.previous, e0)
            || !current->getBackProjection(im, pair.current, e1)) continue;
        e0 = (T_WC0.C() * e0).normalized(); e1 = (T_WC1.C() * e1).normalized();
        if (e0.dot(e1) < .8) continue;
        double size0, size1;
        older->getKeypointSize(im, pair.previous, size0);
        current->getKeypointSize(im, pair.current, size1);
        bool valid = false, parallel = false;
        Eigen::Vector4d point = triangulation::triangulateFast(T_WC0.r(), e0, T_WC1.r(), e1,
            .125 * std::max(size0 / f0, size1 / f1), valid, parallel);
        if (!valid || parallel || !point.allFinite() || std::abs(point[3]) < 1.e-12) continue;
        point /= point[3];
        const Eigen::Vector4d p0 = T_WC0.inverse() * point, p1 = T_WC1.inverse() * point;
        if (p0.z() < .2 || p1.z() < .2) continue;
        Eigen::Vector2d measured0, measured1, projected0, projected1;
        older->getKeypoint(im, pair.previous, measured0);
        current->getKeypoint(im, pair.current, measured1);
        if (camera0->projectHomogeneous(p0, &projected0) != cameras::ProjectionStatus::Successful
            || camera1->projectHomogeneous(p1, &projected1) != cameras::ProjectionStatus::Successful
            || !projected0.allFinite() || !projected1.allFinite()
            || (measured0 - projected0).norm() >= 4 || (measured1 - projected1).norm() >= 4) continue;
        const double quality = std::acos(std::max(-1.0, std::min(1.0, e0.dot(e1))));
        const MatchInfo match{point, pair.current, true, true, quality};
        if (landmarkId) {
          // Updating an existing immature point must also respect all of its observations.
          if (!consistentWithLandmark(estimator, LandmarkId(landmarkId), point)) continue;
          estimator.setLandmark(LandmarkId(landmarkId), match.hp_W, match.initialisable);
          if (!older->landmarkId(im, pair.previous))
            older->setLandmarkId(im, pair.previous, landmarkId, FeatureAssociation::MotionStereo);
        } else {
          landmarkId = estimator.addLandmark(match.hp_W, match.initialisable).value();
          older->setLandmarkId(im, pair.previous, landmarkId, FeatureAssociation::MotionStereo);
        }
        if (!estimator.isObserved(KeypointIdentifier{candidate.second.value(), im, pair.previous}))
          estimator.addObservation<CAMERA_GEOMETRY>(LandmarkId(landmarkId), candidate.second, im, pair.previous);
        current->setLandmarkId(im, match.k1, landmarkId, FeatureAssociation::MotionStereo);
        estimator.addObservation<CAMERA_GEOMETRY>(LandmarkId(landmarkId), currentId, im, match.k1);
        // A finite, non-parallel triangulation with both reprojections checked is
        // sufficient parallax even if rotation RANSAC also explains this pair.
        rotationOnly = false;
        ++count;
      }
    }
    updateTime += timings.now() - updateStart;
  }
  if (multiview) {
    const auto start = timings.now();
    size_t dropped = 0, skipped = 0, seeds = 0;
    if (checkMotion) {
      for (auto& track : tracks) {
        if (track.views.empty()) continue;
        const auto& key = track.views.front().key;
        const auto bound = current->landmarkId(active, key.keypointIndex);
        if (motion.inconsistent(track)) {
          if (bound && estimator.isObserved(key)) {
            estimator.removeObservation(currentId, active, key.keypointIndex);
            ++dropped;
          } else ++skipped;
          track.views.clear();
        } else if (bound) track.views.clear();
      }
    }
    TemporalFeatureTracker::PredictionHints flow{current->timestamp(), {}};
    std::vector<DepthHint> hints;
    std::vector<MonocularDepthPrior> priors;
    if (monocularDepth_ && isInitialized_)
      hints = monocularDepth_->update(estimator, *current, active);
    std::vector<size_t> inliers;
    for (const auto& track : tracks) {
      if (track.views.empty()) continue;
      const auto& view = track.views.front();
      const DepthHint hint = hints.empty() ? DepthHint{} : hints.at(view.key.keypointIndex);
      LandmarkId id = track.landmark;
      if (id.isInitialised() && (!estimator.isLandmarkAdded(id)
          || estimator.isLandmarkInitialised(id))) continue;
      Eigen::Vector4d point;
      const bool geometric = triangulation::triangulateMonocular(track, point, inliers);
      if (!geometric) {
        if (id.isInitialised() || !hint.inverse) continue;
        const auto use = triangulation::seedFromInverseDepth(track, hint.inverse, point, inliers);
        if (use == triangulation::DepthUse::Reject) continue;
        if (use == triangulation::DepthUse::PredictOnly) {
          if (params.frontend.track_use_prediction && !params.frontend.useDeepFeatures())
            flow.points.emplace(current->featureTrack(active, view.key.keypointIndex).id, point.head<3>());
          continue;
        }
        if (seeds >= 8 || !estimator.allowMonocularDepthSeeds(current->timestamp().toSec())) continue;
      }
      if (id.isInitialised()) {
        if (!consistentWithLandmark(estimator, id, point)) continue;
        estimator.setLandmark(id, point, true);
      } else {
        id = estimator.addLandmark(point, geometric);
      }
      for (const auto index : inliers) {
        const auto& key = track.views[index].key;
        if (estimator.isObserved(key)) continue;
        const StateId state(key.frameId);
        estimator.multiFrame(state)->setLandmarkId(key.cameraIndex, key.keypointIndex,
                                                   id.value(), FeatureAssociation::MotionStereo);
        estimator.addObservation<CAMERA_GEOMETRY>(id, state, key.cameraIndex, key.keypointIndex);
      }
      if (geometric) {
        rotationOnly = false;
      } else {
        // Never put a learned prior on a geometric point or an existing binding.
        ++seeds;
        if (params.frontend.moge_depth_factors)
          priors.push_back({view.key, id, hint.inverse, hint.sigma, hint.previous, view.pixel});
      }
      ++count;
    }
    const auto predictions = flow.points.size();
    if (monocularDepth_) {
      // The seeds share one fitted scale and offset. Cap their total relative
      // information at the equivalent of two independent predictions.
      const double inflation = std::sqrt(std::max(1., priors.size() / 2.));
      for (auto& prior : priors) prior.sigma *= inflation;
      estimator.setMonocularDepthPriors(std::move(priors), params.frontend.moge_ordinal);
      if (!flow.points.empty()) {
        std::lock_guard<std::mutex> lock(trackPointFeedbackMutex_);
        pendingDepthHints_ = std::move(flow);
      }
    }
    if (timings.enabled() && (monocularDepth_ || checkMotion))
      LOG(INFO) << "MonoVIO state=" << currentFrameId << " motion=" << checkMotion
                << " removed=" << dropped << " skipped=" << skipped
                << " geometric=" << (count - seeds) << " seeds=" << seeds
                << " flow_hints=" << predictions;
    updateTime += timings.now() - start;
  }
  timings.record("motion_stereo_index_tracks", timing::FrameTimings::milliseconds(indexTime));
  timings.record("motion_stereo_pair_tracks", timing::FrameTimings::milliseconds(pairingTime));
  timings.record("motion_stereo_ransac", timing::FrameTimings::milliseconds(ransacTime));
  timings.record("motion_stereo_triangulate_and_update", timing::FrameTimings::milliseconds(updateTime));
  return count;
}
