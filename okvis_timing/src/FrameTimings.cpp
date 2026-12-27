// SPDX-License-Identifier: BSD-3-Clause
#include <okvis/timing/FrameTimings.hpp>

#include <ostream>

#include <glog/logging.h>

namespace okvis::timing {
namespace {

constexpr char kPrefix[] = "[FrameTiming] ";

}  // namespace

std::ostream& operator<<(std::ostream& out, const FrameTimings& timings) {
  for (const auto& sample : timings.samples_) {
    out << ' ' << sample.name << "_ms=" << sample.ms;
    if (sample.cpuMs >= 0.) out << ' ' << sample.name << "_cpu_ms=" << sample.cpuMs;
  }
  return out;
}

void FrameTimings::logHfNetFeatures(std::uint64_t timestampNs, std::size_t camera,
                                   bool prefetched, TimePoint startedAt, bool superPoint) const {
  if (!enabled_) return;
  const double elapsedMs = milliseconds(now() - startedAt);
  LOG(INFO) << kPrefix << "phase=features extractor="
            << (superPoint ? "superpoint_lightglue" : "hfnet") << " timestamp_ns=" << timestampNs
            << " camera=" << camera << " prefetched=" << prefetched
            << " features_ms=" << elapsedMs << *this;
}

void FrameTimings::logBriskFeatures(std::uint64_t timestampNs, std::size_t camera,
                                   TimePoint startedAt, const FrameTimings& stereo) const {
  if (!enabled_) return;
  const double elapsedMs = milliseconds(now() - startedAt);
  LOG(INFO) << kPrefix << "phase=features extractor=brisk timestamp_ns=" << timestampNs
            << " camera=" << camera << " features_ms=" << elapsedMs << *this << stereo;
}

void FrameTimings::logIndependentFrontend(std::uint64_t timestampNs, std::uint64_t trackingId,
                                         bool trackingValid, bool backendAdmitted,
                                         TimePoint startedAt, TimePoint finishedAt) const {
  if (!enabled_) return;
  const double elapsedMs = milliseconds(finishedAt - startedAt);
  LOG(INFO) << kPrefix << "phase=frontend mode=independent timestamp_ns=" << timestampNs
            << " tracking_id=" << trackingId << " tracking_valid=" << trackingValid
            << " backend_admitted=" << backendAdmitted << " frontend_ms=" << elapsedMs << *this;
  if (!backendAdmitted) logTotal(timestampNs, "frontend_only", elapsedMs);
}

void FrameTimings::logCoupledFrontend(std::uint64_t timestampNs, const char* status,
                                     TimePoint startedAt, bool frontendOnly) const {
  if (!enabled_) return;
  const double elapsedMs = milliseconds(now() - startedAt);
  LOG(INFO) << kPrefix << "phase=frontend mode=coupled status=" << status
            << " timestamp_ns=" << timestampNs << " frontend_ms=" << elapsedMs << *this;
  if (frontendOnly) logTotal(timestampNs, status, elapsedMs);
}

void FrameTimings::logBackend(std::uint64_t timestampNs, std::uint64_t stateId, const char* status,
                              bool finalDrain, TimePoint frameStart, TimePoint backendStart,
                              TimePoint queuedAt) const {
  if (!enabled_) return;
  const auto finishedAt = now();
  const double queueWaitMs = queuedAt == TimePoint{} ? 0.0 : milliseconds(backendStart - queuedAt);
  LOG(INFO) << kPrefix << "phase=backend status=" << status
            << " timestamp_ns=" << timestampNs << " state_id=" << stateId
            << " final_drain=" << finalDrain << " backend_wait_ms=" << queueWaitMs
            << " backend_ms=" << milliseconds(finishedAt - backendStart)
            << " total_ms=" << milliseconds(finishedAt - frameStart) << *this;
}

void FrameTimings::logVisualAssociation(std::uint64_t timestampNs, std::uint64_t stateId) const {
  if (!enabled_) return;
  LOG(INFO) << kPrefix << "phase=visual_association timestamp_ns=" << timestampNs
            << " state_id=" << stateId << *this;
}

void FrameTimings::logFullGraph(std::uint64_t timestampNs) const {
  if (!enabled_) return;
  LOG(INFO) << kPrefix << "phase=full_graph timestamp_ns=" << timestampNs << *this;
}

void FrameTimings::logPublication(std::uint64_t timestampNs, std::uint64_t stateId) const {
  if (!enabled_) return;
  LOG(INFO) << kPrefix << "phase=publication timestamp_ns=" << timestampNs
            << " state_id=" << stateId << *this;
}

void FrameTimings::logTotal(std::uint64_t timestampNs, const char* status, double elapsedMs) {
  LOG(INFO) << kPrefix << "phase=total status=" << status
            << " timestamp_ns=" << timestampNs << " total_ms=" << elapsedMs;
}

}  // namespace okvis::timing
