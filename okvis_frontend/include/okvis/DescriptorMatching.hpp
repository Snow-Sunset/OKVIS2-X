/**
 * OKVIS2-X - Unified descriptor distance and matching helpers for BRISK (48-byte binary)
 * and HFNet (256-D float32 L2-normalized local descriptors + 4096-D NetVLAD global descriptors).
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef INCLUDE_OKVIS_DESCRIPTOR_MATCHING_HPP_
#define INCLUDE_OKVIS_DESCRIPTOR_MATCHING_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <Eigen/Core>
#include <brisk/brisk.h>
#include <opencv2/core.hpp>

namespace okvis {

constexpr size_t kBriskDescriptorBytes = 48;
constexpr size_t kHfNetDescriptorDim = 256;
constexpr size_t kHfNetDescriptorBytes = kHfNetDescriptorDim * sizeof(float);
constexpr size_t kHfNetGlobalDim = 4096;

/// SIMD-vectorized dot product between two 256-D float32 descriptors.
inline float hfnetDot256(const float* a, const float* b) {
  return Eigen::Map<const Eigen::Matrix<float, int(kHfNetDescriptorDim), 1>>(a).dot(
      Eigen::Map<const Eigen::Matrix<float, int(kHfNetDescriptorDim), 1>>(b));
}

/// Squared L2 distance between two L2-normalized 256-D float32 descriptors:
/// ||a - b||_2^2 = max(0, 2 - 2 * dot(a, b)), zero sqrt, Eigen SIMD vectorized.
inline float hfnetUnitL2DistanceSq256(const float* a, const float* b) {
  return std::max(0.0f, 2.0f - 2.0f * hfnetDot256(a, b));
}

/// Exact squared L2 distance for arbitrary dimension.
inline float hfnetL2DistanceSq(const float* a, const float* b,
                               size_t dim = kHfNetDescriptorDim) {
  const Eigen::Map<const Eigen::VectorXf> va(a, Eigen::Index(dim));
  const Eigen::Map<const Eigen::VectorXf> vb(b, Eigen::Index(dim));
  return (va - vb).squaredNorm();
}

inline float hfnetL2Distance(const float* a, const float* b,
                             size_t dim = kHfNetDescriptorDim) {
  if (dim == kHfNetDescriptorDim) {
    return std::sqrt(hfnetUnitL2DistanceSq256(a, b));
  }
  return std::sqrt(hfnetL2DistanceSq(a, b, dim));
}

/// SIMD-vectorized cosine similarity between two L2-normalized float32 vectors (e.g., 4096-D NetVLAD).
inline float hfnetCosineSimilarity(const float* a, const float* b, size_t dim) {
  const Eigen::Map<const Eigen::VectorXf> va(a, Eigen::Index(dim));
  const Eigen::Map<const Eigen::VectorXf> vb(b, Eigen::Index(dim));
  return va.dot(vb);
}

/// L2-normalize a float32 vector in-place. Returns the original norm.
inline float hfnetL2Normalize(float* data, size_t dim) {
  Eigen::Map<Eigen::VectorXf> v(data, Eigen::Index(dim));
  const float norm = v.norm();
  if (norm > 1e-12f) {
    v /= norm;
  }
  return norm;
}

/// Fast monotonic descriptor match metric (zero sqrt for HFNet):
/// - BRISK (CV_8UC1, 48B): Hamming distance in [0, 384].
/// - HFNet (CV_32FC1, 256F, L2-normalized): squared L2 distance 2 - 2*dot(a,b) in [0, 4].
inline double descriptorMatchMetric(const unsigned char* a, const unsigned char* b,
                                    bool isFloatDescriptor) {
  if (isFloatDescriptor) {
    return double(hfnetUnitL2DistanceSq256(reinterpret_cast<const float*>(a),
                                           reinterpret_cast<const float*>(b)));
  }
  return double(brisk::Hamming::PopcntofXORed(a, b, 3));
}

/// Matching threshold in the same metric space as descriptorMatchMetric().
inline double descriptorMatchThreshold(double briskThreshold, double hfnetL2Threshold,
                                       bool isFloatDescriptor) {
  return isFloatDescriptor ? (hfnetL2Threshold * hfnetL2Threshold) : briskThreshold;
}

/// Unified descriptor distance (Euclidean L2 for HFNet, Hamming for BRISK).
inline double descriptorDistance(const unsigned char* a, const unsigned char* b,
                                 bool isFloatDescriptor) {
  if (isFloatDescriptor) {
    return std::sqrt(double(hfnetUnitL2DistanceSq256(reinterpret_cast<const float*>(a),
                                                     reinterpret_cast<const float*>(b))));
  }
  return double(brisk::Hamming::PopcntofXORed(a, b, 3));
}

/// Descriptor row byte width.
inline size_t descriptorRowBytes(bool isFloatDescriptor) {
  return isFloatDescriptor ? kHfNetDescriptorBytes : kBriskDescriptorBytes;
}

/// OpenCV matrix descriptor shape helpers.
inline int descriptorMatCols(bool isFloatDescriptor) {
  return isFloatDescriptor ? int(kHfNetDescriptorDim) : int(kBriskDescriptorBytes);
}

inline int descriptorMatType(bool isFloatDescriptor) {
  return isFloatDescriptor ? CV_32FC1 : CV_8UC1;
}

/// Returns true if a cv::Mat stores 256-D float32 HFNet descriptors.
inline bool isHfNetDescriptorMat(const cv::Mat& descriptors) {
  return descriptors.type() == CV_32FC1 && descriptors.cols == int(kHfNetDescriptorDim);
}

/// Mutual nearest-neighbor matching between two sets of L2-normalized 256-D float32 descriptors
/// accelerated by Eigen GEMM (`S = Q * T^T`), with optional 2D search radius or stereo vertical band.
struct HfNetMatch {
  int queryIdx = -1;
  int trainIdx = -1;
  float distance = 0.0f;
};

inline std::vector<HfNetMatch> matchHfNetDescriptors(
    const cv::Mat& queryDesc,
    const cv::Mat& trainDesc,
    float maxL2Dist,
    float ratioTest = 0.85f,
    const std::vector<cv::Point2f>* predictedTrainPts = nullptr,
    const std::vector<cv::KeyPoint>* trainKpts = nullptr,
    float searchRadiusPx = 0.0f,
    const std::vector<cv::KeyPoint>* queryKpts = nullptr,
    float maxVerticalDiffPx = 0.0f) {
  std::vector<HfNetMatch> matches;
  if (queryDesc.empty() || trainDesc.empty() ||
      !isHfNetDescriptorMat(queryDesc) || !isHfNetDescriptorMat(trainDesc)) {
    return matches;
  }
  const int nQ = queryDesc.rows;
  const int nT = trainDesc.rows;
  const float maxDistSq = maxL2Dist * maxL2Dist;
  const float minSim = 1.0f - 0.5f * maxDistSq;
  const float ratioSq = ratioTest * ratioTest;
  const float radiusSq = searchRadiusPx * searchRadiusPx;
  const bool useSpatial = predictedTrainPts && trainKpts &&
                          int(predictedTrainPts->size()) == nQ &&
                          int(trainKpts->size()) == nT &&
                          searchRadiusPx > 0.0f;
  const bool useVerticalBand = queryKpts && trainKpts &&
                               int(queryKpts->size()) == nQ &&
                               int(trainKpts->size()) == nT &&
                               maxVerticalDiffPx > 0.0f;

  // Ensure contiguous float matrices for zero-copy Eigen::Map GEMM.
  const cv::Mat qCont = queryDesc.isContinuous() ? queryDesc : queryDesc.clone();
  const cv::Mat tCont = trainDesc.isContinuous() ? trainDesc : trainDesc.clone();
  using RowMatF = Eigen::Matrix<float, Eigen::Dynamic, int(kHfNetDescriptorDim), Eigen::RowMajor>;
  using SimMatF = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const Eigen::Map<const RowMatF> Q(qCont.ptr<float>(), nQ, int(kHfNetDescriptorDim));
  const Eigen::Map<const RowMatF> T(tCont.ptr<float>(), nT, int(kHfNetDescriptorDim));

  // Single vectorized SGEMM computes all nQ x nT cosine similarities in < 1 ms for 450 x 450.
  const SimMatF sim = Q * T.transpose();

  std::vector<int> qBestIdx(size_t(nQ), -1);
  std::vector<float> qBestDistSq(size_t(nQ), maxDistSq);
  std::vector<int> tBestIdx(size_t(nT), -1);
  std::vector<float> tBestSim(size_t(nT), minSim);

  for (int q = 0; q < nQ; ++q) {
    const float* simRow = sim.data() + size_t(q) * size_t(nT);
    float best1Sim = -2.0f;
    float best2Sim = -2.0f;
    int bestT = -1;
    const cv::Point2f pred = useSpatial ? (*predictedTrainPts)[size_t(q)] : cv::Point2f(0.f, 0.f);
    const float qy = useVerticalBand ? (*queryKpts)[size_t(q)].pt.y : 0.0f;

    for (int t = 0; t < nT; ++t) {
      if (useVerticalBand) {
        if (std::abs((*trainKpts)[size_t(t)].pt.y - qy) > maxVerticalDiffPx) continue;
      }
      if (useSpatial) {
        const cv::Point2f& pt = (*trainKpts)[size_t(t)].pt;
        const float dx = pt.x - pred.x;
        const float dy = pt.y - pred.y;
        if (dx * dx + dy * dy > radiusSq) continue;
      }
      const float s = simRow[t];
      if (s > best1Sim) {
        best2Sim = best1Sim;
        best1Sim = s;
        bestT = t;
      } else if (s > best2Sim) {
        best2Sim = s;
      }
      if (s > tBestSim[size_t(t)]) {
        tBestSim[size_t(t)] = s;
        tBestIdx[size_t(t)] = q;
      }
    }

    if (bestT >= 0 && best1Sim > minSim) {
      const float best1DistSq = std::max(0.0f, 2.0f - 2.0f * best1Sim);
      const float best2DistSq = best2Sim > -1.5f ? std::max(0.0f, 2.0f - 2.0f * best2Sim) : maxDistSq;
      if (best2DistSq >= maxDistSq || best1DistSq <= ratioSq * best2DistSq) {
        qBestIdx[size_t(q)] = bestT;
        qBestDistSq[size_t(q)] = best1DistSq;
      }
    }
  }

  matches.reserve(size_t(std::min(nQ, nT)));
  for (int q = 0; q < nQ; ++q) {
    const int t = qBestIdx[size_t(q)];
    if (t >= 0 && tBestIdx[size_t(t)] == q) {
      matches.push_back(HfNetMatch{q, t, std::sqrt(qBestDistSq[size_t(q)])});
    }
  }
  return matches;
}

}  // namespace okvis

#endif  // INCLUDE_OKVIS_DESCRIPTOR_MATCHING_HPP_
