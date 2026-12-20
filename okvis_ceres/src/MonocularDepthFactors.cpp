// SPDX-License-Identifier: BSD-3-Clause
#include "MonocularDepthFactors.hpp"
#include <okvis/ViSlamBackend.hpp>
#include <ceres/autodiff_cost_function.h>

namespace okvis {
namespace {
// OKVIS optimises a homogeneous world point, not an anchored inverse depth.
// Project it with both variable transforms so pose/extrinsic Jacobians are kept.
template<typename T>
T inverseDepth(const T* pose, const T* extrinsics, const T* point) {
  using Vector = Eigen::Matrix<T, 3, 1>;
  using Map = Eigen::Map<const Vector>;
  using Quaternion = Eigen::Map<const Eigen::Quaternion<T>>;
  const Vector pS = Quaternion(pose + 3).conjugate() * (Map(point) - Map(pose) * point[3]);
  const Vector pC = Quaternion(extrinsics + 3).conjugate()
      * (pS - Map(extrinsics) * point[3]);
  // No learned constraint at infinity or behind the camera. Positive depth
  // and cheirality are already enforced at admission.
  if (!(pC.z() * point[3] > T(.1) * point[3] * point[3])) return T(0);
  return point[3] / pC.z();
}

struct DepthCost {
  double target, sigma;
  template<typename T>
  bool operator()(const T* pose, const T* extrinsics, const T* point, T* error) const {
    const T rho = inverseDepth(pose, extrinsics, point);
    error[0] = rho > T(0) ? (rho - T(target)) / T(sigma) : T(0);
    return true;
  }
};

struct OrderCost {
  double sigma;
  template<typename T>
  bool operator()(const T* pose, const T* extrinsics, const T* nearPoint,
                  const T* farPoint, T* error) const {
    const T nearRho = inverseDepth(pose, extrinsics, nearPoint);
    const T farRho = inverseDepth(pose, extrinsics, farPoint);
    const T violation = farRho - T(.98) * nearRho;
    error[0] = nearRho > T(0) && farRho > T(0) && violation > T(0)
        ? violation / T(sigma) : T(0);
    return true;
  }
};
}  // namespace

MonocularDepthFactors::~MonocularDepthFactors() {
  for (auto id : ids_) problem_.RemoveResidualBlock(id);
}

void MonocularDepthFactors::add(const MonocularDepthPrior& p, double* pose,
                                double* extrinsics, double* point, bool ordinal) {
  if (!(p.sigma > 0 && p.inverseDepth > 0) || !std::isfinite(p.sigma)
      || !std::isfinite(p.inverseDepth)) return;
  using Unary = ::ceres::AutoDiffCostFunction<DepthCost, 1, 7, 7, 4>;
  costs_.push_back(std::make_unique<Unary>(new DepthCost{p.inverseDepth, p.sigma}));
  ids_.push_back(problem_.AddResidualBlock(costs_.back().get(), &loss_, pose, extrinsics, point));
  // Limit fill-in. Each pair retains one point outside Schur group 0.
  if (ordinal && retained_.size() < 8 && p.previousInverseDepth > 0) {
    for (const auto& other : entries_) {
      const auto& q = *other.prior;
      if (other.point == point || q.key.frameId != p.key.frameId || q.key.cameraIndex != p.key.cameraIndex
          || (p.pixel - q.pixel).squaredNorm() > 100. * 100. || q.previousInverseDepth <= 0) continue;
      const double delta = p.inverseDepth - q.inverseDepth;
      if (delta * (p.previousInverseDepth - q.previousInverseDepth) <= 0
          || std::abs(delta) < .1 * std::max(p.inverseDepth, q.inverseDepth)) continue;
      using Pair = ::ceres::AutoDiffCostFunction<OrderCost, 1, 7, 7, 4, 4>;
      costs_.push_back(std::make_unique<Pair>(new OrderCost{std::hypot(p.sigma, q.sigma)}));
      ids_.push_back(problem_.AddResidualBlock(costs_.back().get(), &loss_, pose, extrinsics,
          delta > 0 ? point : other.point, delta > 0 ? other.point : point));
      retained_.insert(point);
      break;
    }
  }
  entries_.push_back({&p, point});
}
}  // namespace okvis
