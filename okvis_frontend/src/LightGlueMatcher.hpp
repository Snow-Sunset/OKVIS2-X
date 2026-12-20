// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <okvis/DescriptorMatching.hpp>
#include <memory>
#include <stdexcept>
#include <string>

namespace okvis {

inline std::vector<HfNetMatch> mutualAssignments(const cv::Mat& scores, float threshold) {
  std::vector<int> bestRow(scores.cols, -1);
  std::vector<int> bestCol(scores.rows, -1);
  for (int i = 0; i < scores.rows; ++i) {
    const float* row = scores.ptr<float>(i);
    for (int j = 0; j < scores.cols; ++j) {
      if (!(row[j] > threshold && row[j] <= 1.f)) continue;
      if (bestCol[i] < 0 || row[j] > row[bestCol[i]]) bestCol[i] = j;
      if (bestRow[j] < 0 || row[j] > scores.at<float>(bestRow[j], j)) bestRow[j] = i;
    }
  }
  std::vector<HfNetMatch> result;
  for (int i = 0; i < scores.rows; ++i) {
    const int j = bestCol[i];
    if (j >= 0 && bestRow[j] == i) result.push_back({i, j, 1.f - scores.at<float>(i, j)});
  }
  return result;
}

class LightGlueMatcher {
 public:
  LightGlueMatcher(const std::string& path, int maxPoints, float threshold);
  ~LightGlueMatcher();
  std::vector<HfNetMatch> match(const cv::Size& imageSize,
      const std::vector<cv::KeyPoint>& previous, const cv::Mat& previousDescriptors,
      const std::vector<cv::KeyPoint>& current, const cv::Mat& currentDescriptors);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace okvis
