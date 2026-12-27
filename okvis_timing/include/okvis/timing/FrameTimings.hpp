// SPDX-License-Identifier: BSD-3-Clause
#ifndef INCLUDE_OKVIS_TIMING_FRAMETIMINGS_HPP_
#define INCLUDE_OKVIS_TIMING_FRAMETIMINGS_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <iosfwd>
#include <string_view>
#include <vector>

namespace okvis::timing {

/// Collects and logs wall-clock measurements for one frame or background job.
/// Each instance is owned by one processing thread at a time.
class FrameTimings {
 public:
  using Clock = std::chrono::steady_clock;
  using TimePoint = Clock::time_point;

  explicit FrameTimings(bool enabled = loggingEnabled()) : enabled_(enabled) {}

  static bool loggingEnabled() {
    static const bool enabled = [] {
      const char* value = std::getenv("OKVIS_FRAME_TIMING");
      return value && std::string_view(value) == "1";
    }();
    return enabled;
  }

  bool enabled() const { return enabled_; }

  TimePoint now() const { return enabled_ ? Clock::now() : TimePoint{}; }

  static double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
  }

  void record(const char* name, double ms) {
    if (enabled_) samples_.push_back({name, ms});
  }

  void logHfNetFeatures(std::uint64_t timestampNs, std::size_t camera,
                        bool prefetched, TimePoint startedAt, bool superPoint = false) const;
  void logBriskFeatures(std::uint64_t timestampNs, std::size_t camera,
                        TimePoint startedAt, const FrameTimings& stereo) const;
  void logIndependentFrontend(std::uint64_t timestampNs, std::uint64_t trackingId,
                              bool trackingValid, bool backendAdmitted,
                              TimePoint startedAt, TimePoint finishedAt) const;
  void logCoupledFrontend(std::uint64_t timestampNs, const char* status,
                          TimePoint startedAt, bool frontendOnly) const;
  void logBackend(std::uint64_t timestampNs, std::uint64_t stateId, const char* status,
                  bool finalDrain, TimePoint frameStart, TimePoint backendStart,
                  TimePoint queuedAt) const;
  void logVisualAssociation(std::uint64_t timestampNs, std::uint64_t stateId) const;
  void logFullGraph(std::uint64_t timestampNs) const;
  void logPublication(std::uint64_t timestampNs, std::uint64_t stateId) const;

  class Stage {
   public:
    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;
    ~Stage() { stop(); }

    void stop() {
      if (timings_) {
        const double cpu = threadMilliseconds();
        timings_->samples_.push_back({name_, milliseconds(Clock::now() - start_),
            startCpu_ < 0 || cpu < startCpu_ ? -1. : cpu - startCpu_});
        timings_ = nullptr;
      }
    }

   private:
    friend class FrameTimings;
    Stage(FrameTimings* timings, const char* name)
        : timings_(timings), name_(name), start_(timings ? Clock::now() : TimePoint{}),
          startCpu_(timings ? threadMilliseconds() : -1.) {}

    // Only charge the calling thread. Waiting for the GPU consumes wall time.
    static double threadMilliseconds() {
#ifdef CLOCK_THREAD_CPUTIME_ID
      timespec t{};
      if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) == 0)
        return double(t.tv_sec) * 1000. + double(t.tv_nsec) * 1.e-6;
#endif
      return -1.;
    }

    FrameTimings* timings_;
    const char* name_;
    TimePoint start_;
    double startCpu_;
  };

  /// The stage name must remain valid through logging (normally a string literal).
  Stage measure(const char* name) { return Stage(enabled_ ? this : nullptr, name); }

  friend std::ostream& operator<<(std::ostream& out, const FrameTimings& timings);

 private:
  static void logTotal(std::uint64_t timestampNs, const char* status, double elapsedMs);

  struct Sample {
    const char* name;
    double ms;
    double cpuMs = -1.;
  };

  bool enabled_;
  std::vector<Sample> samples_;
};

}  // namespace okvis::timing
#endif  // INCLUDE_OKVIS_TIMING_FRAMETIMINGS_HPP_
