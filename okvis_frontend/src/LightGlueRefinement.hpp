// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <okvis/DescriptorMatching.hpp>
#include <okvis/FeatureTrack.hpp>
#include <okvis/Parameters.hpp>

namespace okvis {
/// Keep all assignments. Only update coordinates and the observation noise
/// for matches that pass the forward/backward and displacement checks.
size_t refineLightGlueMatches(const cv::Mat& previous, const cv::Mat& current,
                             const std::vector<cv::KeyPoint>& previousMeasurements,
                             const std::vector<HfNetMatch>& matches,
                             const FrontendParameters& params,
                             std::vector<cv::KeyPoint>& measurements,
                             std::vector<FeatureTrack>& tracks);
}  // namespace okvis
