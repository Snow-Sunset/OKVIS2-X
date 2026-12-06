// SPDX-License-Identifier: BSD-3-Clause
#include <okvis/init/DrtInitializer.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <utility>

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <glog/logging.h>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <ceres/ceres.h>
#include <ceres/manifold.h>
#pragma GCC diagnostic pop

namespace okvis {
namespace init {

namespace {

// Tangent-space basis [b1, b2] orthonormal to unit vector gHat.
Eigen::Matrix<double, 3, 2> tangentBasis(const Eigen::Vector3d& gHat) {
  Eigen::Vector3d tmp = (std::abs(gHat.z()) < 0.9) ? Eigen::Vector3d::UnitZ()
                                                   : Eigen::Vector3d::UnitX();
  Eigen::Vector3d b1 = (tmp - gHat * (gHat.dot(tmp))).normalized();
  Eigen::Vector3d b2 = gHat.cross(b1).normalized();
  Eigen::Matrix<double, 3, 2> B;
  B.col(0) = b1;
  B.col(1) = b2;
  return B;
}

// Per-correspondence Normal Epipolar Constraint residual:
//   r = v^T * (f_i x (R_c_i_c_j(b_g) * f_j))
// where v in S^2 is the epipolar translation direction and
//   R_c_i_c_j(b_g) = R_bc^T * dR_ref * Exp(J_R_bg * (b_g - bg_ref)) * R_bc.
struct NecGyroBiasResidual {
  NecGyroBiasResidual(const Eigen::Vector3d& f_i,
                      const Eigen::Vector3d& f_j,
                      const Eigen::Matrix3d& dR_ref,
                      const Eigen::Matrix3d& J_R_bg,
                      const Eigen::Vector3d& bg_ref,
                      const Eigen::Matrix3d& R_bc,
                      double weight)
      : f_i_(f_i),
        f_j_in_S_(R_bc * f_j),
        dR_ref_(dR_ref),
        J_R_bg_(J_R_bg),
        bg_ref_(bg_ref),
        R_bc_(R_bc),
        weight_(weight) {}

  template <typename T>
  bool operator()(const T* const bg_ptr, const T* const v_ptr, T* residual) const {
    Eigen::Matrix<T, 3, 1> dbg(bg_ptr[0] - T(bg_ref_.x()),
                               bg_ptr[1] - T(bg_ref_.y()),
                               bg_ptr[2] - T(bg_ref_.z()));
    Eigen::Matrix<T, 3, 1> phi = J_R_bg_.cast<T>() * dbg;

    // SO(3) exponential map (Rodrigues, smooth near zero).
    const T theta2 = phi.squaredNorm();
    Eigen::Matrix<T, 3, 3> expPhi;
    Eigen::Matrix<T, 3, 3> phiX;
    phiX << T(0), -phi[2], phi[1],
            phi[2], T(0), -phi[0],
            -phi[1], phi[0], T(0);
    if (theta2 < T(1.0e-10)) {
      expPhi = Eigen::Matrix<T, 3, 3>::Identity() + phiX + T(0.5) * (phiX * phiX);
    } else {
      const T theta = sqrt(theta2);
      expPhi = Eigen::Matrix<T, 3, 3>::Identity()
               + (sin(theta) / theta) * phiX
               + ((T(1.0) - cos(theta)) / theta2) * (phiX * phiX);
    }

    const Eigen::Matrix<T, 3, 1> fj_rot =
        R_bc_.transpose().cast<T>() * (dR_ref_.cast<T>() * (expPhi * f_j_in_S_.cast<T>()));
    const Eigen::Matrix<T, 3, 1> n = f_i_.cast<T>().cross(fj_rot);
    Eigen::Map<const Eigen::Matrix<T, 3, 1>> v(v_ptr);
    residual[0] = T(weight_) * v.dot(n);
    return true;
  }

  Eigen::Vector3d f_i_;
  Eigen::Vector3d f_j_in_S_;
  Eigen::Matrix3d dR_ref_;
  Eigen::Matrix3d J_R_bg_;
  Eigen::Vector3d bg_ref_;
  Eigen::Matrix3d R_bc_;
  double weight_;
};

// Direct rotation alignment residual for pure-rotation pairs:
//   r = f_i x (R_c_i_c_j(b_g) * f_j) in R^3.
struct PureRotationGyroBiasResidual {
  PureRotationGyroBiasResidual(const Eigen::Vector3d& f_i,
                               const Eigen::Vector3d& f_j,
                               const Eigen::Matrix3d& dR_ref,
                               const Eigen::Matrix3d& J_R_bg,
                               const Eigen::Vector3d& bg_ref,
                               const Eigen::Matrix3d& R_bc,
                               double weight)
      : f_i_(f_i),
        f_j_in_S_(R_bc * f_j),
        dR_ref_(dR_ref),
        J_R_bg_(J_R_bg),
        bg_ref_(bg_ref),
        R_bc_(R_bc),
        weight_(weight) {}

  template <typename T>
  bool operator()(const T* const bg_ptr, T* residual) const {
    Eigen::Matrix<T, 3, 1> dbg(bg_ptr[0] - T(bg_ref_.x()),
                               bg_ptr[1] - T(bg_ref_.y()),
                               bg_ptr[2] - T(bg_ref_.z()));
    Eigen::Matrix<T, 3, 1> phi = J_R_bg_.cast<T>() * dbg;

    const T theta2 = phi.squaredNorm();
    Eigen::Matrix<T, 3, 3> expPhi;
    Eigen::Matrix<T, 3, 3> phiX;
    phiX << T(0), -phi[2], phi[1],
            phi[2], T(0), -phi[0],
            -phi[1], phi[0], T(0);
    if (theta2 < T(1.0e-10)) {
      expPhi = Eigen::Matrix<T, 3, 3>::Identity() + phiX + T(0.5) * (phiX * phiX);
    } else {
      const T theta = sqrt(theta2);
      expPhi = Eigen::Matrix<T, 3, 3>::Identity()
               + (sin(theta) / theta) * phiX
               + ((T(1.0) - cos(theta)) / theta2) * (phiX * phiX);
    }

    const Eigen::Matrix<T, 3, 1> fj_rot =
        R_bc_.transpose().cast<T>() * (dR_ref_.cast<T>() * (expPhi * f_j_in_S_.cast<T>()));
    const Eigen::Matrix<T, 3, 1> n = f_i_.cast<T>().cross(fj_rot);
    residual[0] = T(weight_) * n[0];
    residual[1] = T(weight_) * n[1];
    residual[2] = T(weight_) * n[2];
    return true;
  }

  Eigen::Vector3d f_i_;
  Eigen::Vector3d f_j_in_S_;
  Eigen::Matrix3d dR_ref_;
  Eigen::Matrix3d J_R_bg_;
  Eigen::Vector3d bg_ref_;
  Eigen::Matrix3d R_bc_;
  double weight_;
};

struct VectorPriorResidual3 {
  VectorPriorResidual3(const Eigen::Vector3d& mean, double invSigma)
      : mean_(mean), invSigma_(invSigma) {}

  template <typename T>
  bool operator()(const T* const x, T* residual) const {
    residual[0] = T(invSigma_) * (x[0] - T(mean_.x()));
    residual[1] = T(invSigma_) * (x[1] - T(mean_.y()));
    residual[2] = T(invSigma_) * (x[2] - T(mean_.z()));
    return true;
  }

  Eigen::Vector3d mean_;
  double invSigma_;
};

// Two-ray linear triangulation depth d1 along unit ray y1 given baseline t_12 = p2 - p1
// in a common frame: p1 + d1*y1 = p2 + d2*y2.
bool triangulateTwoRays(const Eigen::Vector3d& y1,
                        const Eigen::Vector3d& y2,
                        const Eigen::Vector3d& p2_minus_p1,
                        double& d1,
                        double& d2) {
  const Eigen::Vector3d a = y2.cross(y1);
  const double aNorm2 = a.squaredNorm();
  if (aNorm2 < 1.0e-10) return false;
  d1 = (a.cross(y2)).dot(p2_minus_p1) / aNorm2;
  d2 = (a.cross(y1)).dot(p2_minus_p1) / aNorm2;
  return std::isfinite(d1) && std::isfinite(d2);
}

}  // namespace

std::string toString(DrtFailureReason reason) {
  switch (reason) {
    case DrtFailureReason::None: return "None";
    case DrtFailureReason::InsufficientFrames: return "InsufficientFrames";
    case DrtFailureReason::InsufficientTracks: return "InsufficientTracks";
    case DrtFailureReason::InsufficientImuCoverage: return "InsufficientImuCoverage";
    case DrtFailureReason::GbeFailed: return "GbeFailed";
    case DrtFailureReason::DegenerateTranslation: return "DegenerateTranslation";
    case DrtFailureReason::InvalidDepthSign: return "InvalidDepthSign";
    case DrtFailureReason::IllConditionedAlignment: return "IllConditionedAlignment";
    case DrtFailureReason::InvalidScale: return "InvalidScale";
    case DrtFailureReason::InvalidGravity: return "InvalidGravity";
  }
  return "Unknown";
}

DrtInitializer::DrtInitializer(const DrtInitConfig& config) : config_(config) {}

Eigen::Matrix3d DrtInitializer::gravityAlignmentRotation(const Eigen::Vector3d& g_S0) {
  const Eigen::Vector3d gHat = g_S0.normalized();
  const Eigen::Vector3d ez = Eigen::Vector3d::UnitZ();
  Eigen::Quaterniond qAlign = Eigen::Quaterniond::FromTwoVectors(gHat, ez);
  Eigen::Matrix3d R_W_S0 = qAlign.toRotationMatrix();

  // Remove any residual yaw around world Z so initial yaw matches frame S0.
  const double yaw = std::atan2(R_W_S0(1, 0), R_W_S0(0, 0));
  const Eigen::Matrix3d R_z =
      Eigen::AngleAxisd(-yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  return R_z * R_W_S0;
}

bool DrtInitializer::estimateGyroBias(const DrtInitInput& input,
                                      std::vector<ceres::ImuPreintegrator>& preints,
                                      Eigen::Vector3d& bg,
                                      int& passes) const {
  const size_t N = input.timestamps.size();
  const Eigen::Matrix3d R_bc = input.T_SC0.C();

  // Build adjacent-pair feature correspondences (i, i+1).
  struct PairCorr {
    Eigen::Vector3d f_i;
    Eigen::Vector3d f_j;
  };
  std::vector<std::vector<PairCorr>> pairCorrs(N - 1);
  for (const auto& track : input.tracks) {
    if (track.cam0Obs.size() < 2) continue;
    // Map frameIdx -> observation for O(1) adjacent lookup.
    std::map<size_t, Eigen::Vector3d> byFrame;
    for (const auto& obs : track.cam0Obs) {
      if (obs.frameIdx < N && obs.bearing.allFinite() && obs.bearing.norm() > 1.0e-12) {
        byFrame[obs.frameIdx] = obs.bearing.normalized();
      }
    }
    for (size_t i = 0; i + 1 < N; ++i) {
      const auto it0 = byFrame.find(i);
      const auto it1 = byFrame.find(i + 1);
      if (it0 != byFrame.end() && it1 != byFrame.end()) {
        pairCorrs[i].push_back({it0->second, it1->second});
      }
    }
  }

  size_t usablePairs = 0;
  for (const auto& corrs : pairCorrs) {
    if (corrs.size() >= 8) ++usablePairs;
  }
  if (usablePairs == 0) return false;

  const Eigen::Vector3d ba =
      (config_.mode == DrtInitMode::StrictParity) ? Eigen::Vector3d::Zero() : input.initialBa;
  bg = (config_.mode == DrtInitMode::StrictParity) ? Eigen::Vector3d::Zero() : input.initialBg;

  passes = 0;
  for (int pass = 0; pass < 2; ++pass) {
    ++passes;
    for (auto& preint : preints) {
      if (preint.reintegrate(bg, ba) <= 0) return false;
    }

    ::ceres::Problem problem;
    Eigen::Vector3d bgOpt = bg;
    problem.AddParameterBlock(bgOpt.data(), 3);

    std::vector<Eigen::Vector3d> pairDirections(N - 1, Eigen::Vector3d::UnitX());
    size_t addedResiduals = 0;

    for (size_t i = 0; i + 1 < N; ++i) {
      const auto& corrs = pairCorrs[i];
      if (corrs.size() < 8) continue;

      const Eigen::Matrix3d dR = preints[i].deltaR();
      const Eigen::Matrix3d J_R_bg = preints[i].dR_dbg();
      const Eigen::Matrix3d R_ci_cj = R_bc.transpose() * dR * R_bc;

      // Compute epipolar normal scatter matrix M = sum n_k n_k^T.
      Eigen::Matrix3d M = Eigen::Matrix3d::Zero();
      for (const auto& c : corrs) {
        const Eigen::Vector3d n = c.f_i.cross(R_ci_cj * c.f_j);
        M += n * n.transpose();
      }
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(M);
      if (eig.info() != Eigen::Success) continue;

      const Eigen::Vector3d evals = eig.eigenvalues();
      const double meanTrace = M.trace() / double(corrs.size());
      const double invSqrtCount = 1.0 / std::sqrt(double(corrs.size()));

      // In Production mode, if the pair is near pure rotation (tiny normal norm),
      // use direct rotation-alignment residuals so all 3 axes of b_g remain observable.
      const bool pureRotationPair =
          (config_.mode == DrtInitMode::Production) && (meanTrace < 1.0e-5) && (evals[2] < 1.0e-3);

      if (pureRotationPair) {
        for (const auto& c : corrs) {
          auto* cost = new ::ceres::AutoDiffCostFunction<PureRotationGyroBiasResidual, 3, 3>(
              new PureRotationGyroBiasResidual(
                  c.f_i, c.f_j, dR, J_R_bg, bg, R_bc, invSqrtCount));
          problem.AddResidualBlock(
              cost, new ::ceres::CauchyLoss(config_.gbeCauchyScale), bgOpt.data());
          ++addedResiduals;
        }
      } else {
        pairDirections[i] = eig.eigenvectors().col(0).normalized();
        problem.AddParameterBlock(pairDirections[i].data(), 3, new ::ceres::SphereManifold<3>());
        for (const auto& c : corrs) {
          auto* cost = new ::ceres::AutoDiffCostFunction<NecGyroBiasResidual, 1, 3, 3>(
              new NecGyroBiasResidual(c.f_i, c.f_j, dR, J_R_bg, bg, R_bc, invSqrtCount));
          problem.AddResidualBlock(cost,
                                   new ::ceres::CauchyLoss(config_.gbeCauchyScale),
                                   bgOpt.data(),
                                   pairDirections[i].data());
          ++addedResiduals;
        }
      }
    }

    if (addedResiduals < 8) return false;

    // Optional soft prior from verified stationary calibration in Production mode.
    if (config_.mode == DrtInitMode::Production && input.hasStaticBgPrior &&
        input.staticBgSigma > 0.0) {
      auto* prior = new ::ceres::AutoDiffCostFunction<VectorPriorResidual3, 3, 3>(
          new VectorPriorResidual3(input.initialBg, 1.0 / input.staticBgSigma));
      problem.AddResidualBlock(prior, nullptr, bgOpt.data());
    }

    ::ceres::Solver::Options options;
    options.linear_solver_type = ::ceres::DENSE_SCHUR;
    options.trust_region_strategy_type = ::ceres::LEVENBERG_MARQUARDT;
    options.max_num_iterations = config_.gbeMaxIterations;
    options.minimizer_progress_to_stdout = false;
    options.num_threads = 1;

    ::ceres::Solver::Summary summary;
    ::ceres::Solve(options, &problem, &summary);
    if (!summary.IsSolutionUsable() || !bgOpt.allFinite()) return false;

    const double deltaNorm = (bgOpt - bg).norm();
    bg = bgOpt;
    if (bg.norm() > config_.maxGyroBiasNorm) return false;
    if (deltaNorm <= config_.gbeReintegrateThreshold) break;
  }

  // Final re-integration at converged b_g so all increments and rotations are exact.
  for (auto& preint : preints) {
    if (preint.reintegrate(bg, ba) <= 0) return false;
  }
  return true;
}

bool DrtInitializer::solveLiGT(const DrtInitInput& input,
                               const std::vector<Eigen::Matrix3d>& R_S0_Si,
                               std::vector<Eigen::Vector3d>& p_C_unscaled,
                               double& eigenRatio,
                               double& positiveDepthRatio,
                               DrtFailureReason& failureReason) const {
  const size_t N = input.timestamps.size();
  const Eigen::Matrix3d R_bc = input.T_SC0.C();

  std::vector<Eigen::Matrix3d> R_S0_Ci(N);
  for (size_t i = 0; i < N; ++i) {
    R_S0_Ci[i] = R_S0_Si[i] * R_bc;
  }

  const size_t dim = 3 * (N - 1);  // Fix p_C[0] = 0.
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(dim, dim);

  struct BasePairInfo {
    size_t l = 0;
    size_t r = 0;
    Eigen::Vector3d y_l;
    Eigen::Vector3d y_r;
  };
  std::vector<BasePairInfo> basePairs;
  basePairs.reserve(input.tracks.size());

  const double minSinParallax = std::sin(config_.minBaseParallaxRad);
  size_t equationsAdded = 0;

  for (const auto& track : input.tracks) {
    if (track.cam0Obs.size() < config_.minTrackLength) continue;

    // Deduplicate and rotate bearings into S0 frame.
    std::vector<std::pair<size_t, Eigen::Vector3d>> views;
    views.reserve(track.cam0Obs.size());
    for (const auto& obs : track.cam0Obs) {
      if (obs.frameIdx >= N || !obs.bearing.allFinite() || obs.bearing.norm() < 1.0e-12) continue;
      views.emplace_back(obs.frameIdx, (R_S0_Ci[obs.frameIdx] * obs.bearing.normalized()).normalized());
    }
    if (views.size() < config_.minTrackLength) continue;

    // Pick base pair (l, r) maximizing angular parallax ||y_r x y_l||.
    double bestSin = 0.0;
    size_t bestA = 0;
    size_t bestB = 0;
    for (size_t a = 0; a < views.size(); ++a) {
      for (size_t b = a + 1; b < views.size(); ++b) {
        if (views[a].first == views[b].first) continue;
        const double s = views[b].second.cross(views[a].second).norm();
        if (s > bestSin) {
          bestSin = s;
          bestA = a;
          bestB = b;
        }
      }
    }
    if (bestSin < minSinParallax) continue;

    const size_t l = views[bestA].first;
    const size_t r = views[bestB].first;
    const Eigen::Vector3d& y_l = views[bestA].second;
    const Eigen::Vector3d& y_r = views[bestB].second;
    const Eigen::Vector3d a_lr = y_r.cross(y_l);
    const Eigen::Vector3d aHat = a_lr / bestSin;
    const Eigen::RowVector3d c_lr = (aHat.cross(y_r)).transpose();

    basePairs.push_back({l, r, y_l, y_r});

    for (size_t idx = 0; idx < views.size(); ++idx) {
      const size_t k = views[idx].first;
      if (k == l) continue;
      const Eigen::Vector3d& y_k = views[idx].second;
      const Eigen::Matrix3d ykX = okvis::kinematics::crossMx(y_k);
      const Eigen::Matrix3d termBase = (ykX * y_l) * c_lr;

      // Normalized LiGT equation:
      //   sin(alpha) * [y_k]_x * (p_l - p_k) + ([y_k]_x * y_l) * (aHat x y_r)^T * (p_r - p_l) = 0
      // Accumulate sparse 3-block contribution into H = L^T L.
      Eigen::Matrix3d J_l = bestSin * ykX - termBase;
      Eigen::Matrix3d J_r = termBase;
      Eigen::Matrix3d J_k = -bestSin * ykX;

      // Merge blocks if k == r.
      std::vector<std::pair<size_t, Eigen::Matrix3d>> blocks;
      blocks.reserve(3);
      auto addBlock = [&](size_t frameIdx, const Eigen::Matrix3d& J) {
        if (frameIdx == 0) return;  // p_C[0] is fixed to 0.
        for (auto& existing : blocks) {
          if (existing.first == frameIdx) {
            existing.second += J;
            return;
          }
        }
        blocks.emplace_back(frameIdx, J);
      };
      addBlock(l, J_l);
      addBlock(r, J_r);
      addBlock(k, J_k);

      for (size_t u = 0; u < blocks.size(); ++u) {
        const size_t rowOff = 3 * (blocks[u].first - 1);
        for (size_t v = u; v < blocks.size(); ++v) {
          const size_t colOff = 3 * (blocks[v].first - 1);
          const Eigen::Matrix3d contrib = blocks[u].second.transpose() * blocks[v].second;
          H.block<3, 3>(rowOff, colOff) += contrib;
          if (u != v) {
            H.block<3, 3>(colOff, rowOff) += contrib.transpose();
          }
        }
      }
      ++equationsAdded;
    }
  }

  if (equationsAdded < 3 * (N - 1) || basePairs.size() < config_.minTracks) {
    failureReason = DrtFailureReason::InsufficientTracks;
    return false;
  }

  H = 0.5 * (H + H.transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(H);
  if (eig.info() != Eigen::Success) {
    failureReason = DrtFailureReason::DegenerateTranslation;
    return false;
  }

  const Eigen::VectorXd evals = eig.eigenvalues();
  const double lambda0 = std::max(0.0, evals[0]);
  const double lambda1 = evals.size() > 1 ? evals[1] : 0.0;
  eigenRatio = (lambda1 > 1.0e-12) ? (lambda0 / lambda1) : 1.0;

  if (lambda1 <= 1.0e-10 || eigenRatio > config_.maxEigenRatio) {
    failureReason = DrtFailureReason::DegenerateTranslation;
    return false;
  }

  const Eigen::VectorXd sol = eig.eigenvectors().col(0);
  p_C_unscaled.assign(N, Eigen::Vector3d::Zero());
  for (size_t i = 1; i < N; ++i) {
    p_C_unscaled[i] = sol.segment<3>(3 * (i - 1));
  }

  // Disambiguate global translation sign using positive depth count.
  size_t posCount = 0;
  size_t negCount = 0;
  for (const auto& bp : basePairs) {
    double d_l = 0.0;
    double d_r = 0.0;
    if (!triangulateTwoRays(bp.y_l, bp.y_r, p_C_unscaled[bp.r] - p_C_unscaled[bp.l], d_l, d_r)) {
      continue;
    }
    if (d_l > 0.0 && d_r > 0.0) {
      ++posCount;
    } else if (d_l < 0.0 && d_r < 0.0) {
      ++negCount;
    }
  }

  const size_t totalSigned = posCount + negCount;
  if (totalSigned < config_.minTracks / 2) {
    failureReason = DrtFailureReason::InvalidDepthSign;
    return false;
  }
  if (negCount > posCount) {
    for (auto& p : p_C_unscaled) p = -p;
    std::swap(posCount, negCount);
  }
  positiveDepthRatio = double(posCount) / double(totalSigned);
  if (positiveDepthRatio < config_.minPositiveDepthRatio) {
    failureReason = DrtFailureReason::InvalidDepthSign;
    return false;
  }
  return true;
}

bool DrtInitializer::estimateStereoScale(const DrtInitInput& input,
                                         const std::vector<Eigen::Matrix3d>& R_S0_Si,
                                         const std::vector<Eigen::Vector3d>& p_C_unscaled,
                                         double& stereoScale) const {
  if (!input.hasStereo) return false;
  const size_t N = input.timestamps.size();
  const kinematics::Transformation T_C0C1 = input.T_SC0.inverse() * input.T_SC1;
  const Eigen::Matrix3d R_C0C1 = T_C0C1.C();
  const Eigen::Vector3d t_C0C1 = T_C0C1.r();
  if (t_C0C1.norm() < 1.0e-3) return false;

  const Eigen::Matrix3d R_bc0 = input.T_SC0.C();
  std::vector<Eigen::Matrix3d> R_S0_Ci(N);
  for (size_t i = 0; i < N; ++i) R_S0_Ci[i] = R_S0_Si[i] * R_bc0;

  std::vector<double> scaleSamples;
  for (const auto& track : input.tracks) {
    if (track.cam0Obs.size() < 2 || track.cam1Obs.empty()) continue;

    std::map<size_t, Eigen::Vector3d> cam0ByFrame;
    for (const auto& o : track.cam0Obs) {
      if (o.frameIdx < N && o.bearing.allFinite() && o.bearing.norm() > 1.0e-12) {
        cam0ByFrame[o.frameIdx] = o.bearing.normalized();
      }
    }
    if (cam0ByFrame.size() < 2) continue;

    // For each frame observed in both cam0 and cam1, compare stereo metric depth
    // against LiGT unscaled depth triangulated with the best other cam0 frame.
    for (const auto& o1 : track.cam1Obs) {
      const auto it0 = cam0ByFrame.find(o1.frameIdx);
      if (it0 == cam0ByFrame.end() || !o1.bearing.allFinite() || o1.bearing.norm() < 1.0e-12) {
        continue;
      }
      const Eigen::Vector3d f0 = it0->second;
      const Eigen::Vector3d f1_in_C0 = (R_C0C1 * o1.bearing.normalized()).normalized();
      double dStereo0 = 0.0;
      double dStereo1 = 0.0;
      if (!triangulateTwoRays(f0, f1_in_C0, t_C0C1, dStereo0, dStereo1)) continue;
      if (dStereo0 <= 0.2 || dStereo0 > 150.0 || dStereo1 <= 0.2) continue;

      const Eigen::Vector3d y0 = (R_S0_Ci[o1.frameIdx] * f0).normalized();
      double bestSin = 0.0;
      double dMono0 = 0.0;
      for (const auto& kv : cam0ByFrame) {
        if (kv.first == o1.frameIdx) continue;
        const Eigen::Vector3d yOther = (R_S0_Ci[kv.first] * kv.second).normalized();
        const double s = yOther.cross(y0).norm();
        if (s > bestSin) {
          double dA = 0.0;
          double dB = 0.0;
          if (triangulateTwoRays(y0, yOther,
                                 p_C_unscaled[kv.first] - p_C_unscaled[o1.frameIdx], dA, dB) &&
              dA > 1.0e-4 && dB > 1.0e-4) {
            bestSin = s;
            dMono0 = dA;
          }
        }
      }
      if (bestSin >= std::sin(config_.minBaseParallaxRad) && dMono0 > 1.0e-4) {
        const double ratio = dStereo0 / dMono0;
        if (ratio >= config_.minScale && ratio <= config_.maxScale) {
          scaleSamples.push_back(ratio);
        }
      }
    }
  }

  if (scaleSamples.size() < 5) return false;
  std::sort(scaleSamples.begin(), scaleSamples.end());
  stereoScale = scaleSamples[scaleSamples.size() / 2];
  return std::isfinite(stereoScale) && stereoScale >= config_.minScale &&
         stereoScale <= config_.maxScale;
}

bool DrtInitializer::linearAlignment(const DrtInitInput& input,
                                     const std::vector<ceres::ImuPreintegrator>& preints,
                                     const std::vector<Eigen::Matrix3d>& R_S0_Si,
                                     const std::vector<Eigen::Vector3d>& p_C_unscaled,
                                     bool fixScale,
                                     double& scale,
                                     std::vector<Eigen::Vector3d>& v_S0,
                                     Eigen::Vector3d& g_S0,
                                     double& conditionNumber) const {
  const size_t N = input.timestamps.size();
  const Eigen::Vector3d p_bc = input.T_SC0.r();

  // Collect verified stationary frames eligible for ZUPT zero-velocity equations.
  std::vector<size_t> zuptFrameIndices;
  if (config_.mode == DrtInitMode::Production && config_.enableZupt &&
      config_.zuptVelSigma > 0.0 && input.staticFrames.size() == N) {
    for (size_t i = 0; i < N; ++i) {
      if (input.staticFrames[i]) zuptFrameIndices.push_back(i);
    }
  }
  const double wZupt = (config_.zuptVelSigma > 0.0) ? (1.0 / config_.zuptVelSigma) : 0.0;
  const size_t imuRows = 6 * (N - 1);
  const size_t rows = imuRows + 3 * zuptFrameIndices.size();
  const size_t cols = fixScale ? (3 * N + 3) : (3 * N + 4);

  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(rows, cols);
  Eigen::VectorXd b = Eigen::VectorXd::Zero(rows);

  for (size_t i = 0; i + 1 < N; ++i) {
    const double dt = preints[i].dt();
    if (dt <= 0.0) return false;
    const Eigen::Matrix3d& R_i = R_S0_Si[i];
    const Eigen::Matrix3d& R_j = R_S0_Si[i + 1];
    const Eigen::Vector3d dp_c = p_C_unscaled[i + 1] - p_C_unscaled[i];

    // Weight by inverse position/velocity noise std in Production mode for balanced conditioning.
    double wPos = 1.0;
    double wVel = 1.0;
    if (config_.mode == DrtInitMode::Production) {
      const double posVar = preints[i].covariance().block<3, 3>(0, 0).trace() / 3.0;
      const double velVar = preints[i].covariance().block<3, 3>(6, 6).trace() / 3.0;
      wPos = 1.0 / std::sqrt(std::max(posVar, 1.0e-6));
      wVel = 1.0 / std::sqrt(std::max(velVar, 1.0e-6));
    }

    const size_t rPos = 6 * i;
    const size_t rVel = 6 * i + 3;

    // Position equation (OKVIS convention, g_W = [0, 0, +g]^T):
    //   -dt * v_i + 0.5 * dt^2 * g_S0 + dp_c * s = R_i * deltaP + (R_j - R_i) * p_bc
    A.block<3, 3>(rPos, 3 * i) = -wPos * dt * Eigen::Matrix3d::Identity();
    A.block<3, 3>(rPos, 3 * N) = wPos * 0.5 * dt * dt * Eigen::Matrix3d::Identity();
    Eigen::Vector3d rhsPos = R_i * preints[i].deltaP() + (R_j - R_i) * p_bc;
    if (fixScale) {
      rhsPos -= dp_c * scale;
    } else {
      A.block<3, 1>(rPos, 3 * N + 3) = wPos * dp_c;
    }
    b.segment<3>(rPos) = wPos * rhsPos;

    // Velocity equation:
    //   -v_i + v_{i+1} + dt * g_S0 = R_i * deltaV
    A.block<3, 3>(rVel, 3 * i) = -wVel * Eigen::Matrix3d::Identity();
    A.block<3, 3>(rVel, 3 * (i + 1)) = wVel * Eigen::Matrix3d::Identity();
    A.block<3, 3>(rVel, 3 * N) = wVel * dt * Eigen::Matrix3d::Identity();
    b.segment<3>(rVel) = wVel * (R_i * preints[i].deltaV());
  }

  // ZUPT zero-velocity equations: wZupt * v_k = 0 for verified stationary frames.
  for (size_t z = 0; z < zuptFrameIndices.size(); ++z) {
    const size_t rZupt = imuRows + 3 * z;
    A.block<3, 3>(rZupt, 3 * zuptFrameIndices[z]) = wZupt * Eigen::Matrix3d::Identity();
  }

  Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
  const Eigen::VectorXd sv = svd.singularValues();
  if (sv.size() == 0 || sv[sv.size() - 1] <= 1.0e-12) {
    conditionNumber = std::numeric_limits<double>::infinity();
    return false;
  }
  conditionNumber = sv[0] / sv[sv.size() - 1];
  if (!std::isfinite(conditionNumber) || conditionNumber > config_.maxAlignmentCond) {
    return false;
  }

  const Eigen::VectorXd x = svd.solve(b);
  if (!x.allFinite()) return false;

  g_S0 = x.segment<3>(3 * N);
  if (!fixScale) scale = x[3 * N + 3];
  if (g_S0.norm() < 0.2 * input.gravityMagnitude || g_S0.norm() > 5.0 * input.gravityMagnitude) {
    return false;
  }
  if (!fixScale && (scale < config_.minScale || scale > config_.maxScale)) {
    return false;
  }

  // Gravity magnitude refinement on S^2: constrain ||g_S0|| = input.gravityMagnitude.
  g_S0 = g_S0.normalized() * input.gravityMagnitude;
  const size_t refCols = fixScale ? (3 * N + 2) : (3 * N + 3);

  for (int iter = 0; iter < config_.gravityRefineIterations; ++iter) {
    const Eigen::Matrix<double, 3, 2> B = tangentBasis(g_S0.normalized());
    Eigen::MatrixXd Ar = Eigen::MatrixXd::Zero(rows, refCols);
    Eigen::VectorXd br = Eigen::VectorXd::Zero(rows);

    for (size_t i = 0; i + 1 < N; ++i) {
      const double dt = preints[i].dt();
      const Eigen::Matrix3d& R_i = R_S0_Si[i];
      const Eigen::Matrix3d& R_j = R_S0_Si[i + 1];
      const Eigen::Vector3d dp_c = p_C_unscaled[i + 1] - p_C_unscaled[i];

      double wPos = 1.0;
      double wVel = 1.0;
      if (config_.mode == DrtInitMode::Production) {
        const double posVar = preints[i].covariance().block<3, 3>(0, 0).trace() / 3.0;
        const double velVar = preints[i].covariance().block<3, 3>(6, 6).trace() / 3.0;
        wPos = 1.0 / std::sqrt(std::max(posVar, 1.0e-6));
        wVel = 1.0 / std::sqrt(std::max(velVar, 1.0e-6));
      }

      const size_t rPos = 6 * i;
      const size_t rVel = 6 * i + 3;

      Ar.block<3, 3>(rPos, 3 * i) = -wPos * dt * Eigen::Matrix3d::Identity();
      Ar.block<3, 2>(rPos, 3 * N) = wPos * 0.5 * dt * dt * B;
      Eigen::Vector3d rhsPos =
          R_i * preints[i].deltaP() + (R_j - R_i) * p_bc - 0.5 * dt * dt * g_S0;
      if (fixScale) {
        rhsPos -= dp_c * scale;
      } else {
        Ar.block<3, 1>(rPos, 3 * N + 2) = wPos * dp_c;
      }
      br.segment<3>(rPos) = wPos * rhsPos;

      Ar.block<3, 3>(rVel, 3 * i) = -wVel * Eigen::Matrix3d::Identity();
      Ar.block<3, 3>(rVel, 3 * (i + 1)) = wVel * Eigen::Matrix3d::Identity();
      Ar.block<3, 2>(rVel, 3 * N) = wVel * dt * B;
      br.segment<3>(rVel) = wVel * (R_i * preints[i].deltaV() - dt * g_S0);
    }

    for (size_t z = 0; z < zuptFrameIndices.size(); ++z) {
      const size_t rZupt = imuRows + 3 * z;
      Ar.block<3, 3>(rZupt, 3 * zuptFrameIndices[z]) = wZupt * Eigen::Matrix3d::Identity();
    }

    const Eigen::VectorXd xr = Ar.colPivHouseholderQr().solve(br);
    if (!xr.allFinite()) return false;

    const Eigen::Vector2d dg = xr.segment<2>(3 * N);
    g_S0 = (g_S0 + B * dg).normalized() * input.gravityMagnitude;
    if (!fixScale) scale = xr[3 * N + 2];

    v_S0.resize(N);
    for (size_t i = 0; i < N; ++i) {
      v_S0[i] = xr.segment<3>(3 * i);
    }
    if (dg.norm() < 1.0e-5) break;
  }

  return std::isfinite(scale) && scale >= config_.minScale && scale <= config_.maxScale &&
         g_S0.allFinite();
}

DrtInitResult DrtInitializer::solve(const DrtInitInput& input) const {
  DrtInitResult result;
  result.timestamps = input.timestamps;

  const size_t N = input.timestamps.size();
  if (N < config_.minFrames) {
    result.failureReason = DrtFailureReason::InsufficientFrames;
    return result;
  }
  if (input.preintegrations.size() + 1 != N) {
    result.failureReason = DrtFailureReason::InsufficientImuCoverage;
    return result;
  }
  for (const auto& p : input.preintegrations) {
    if (!p.valid()) {
      result.failureReason = DrtFailureReason::InsufficientImuCoverage;
      return result;
    }
  }
  if (input.tracks.size() < config_.minTracks) {
    result.failureReason = DrtFailureReason::InsufficientTracks;
    return result;
  }

  // Stage 1: Gyroscope Bias Estimation & rotation integration.
  std::vector<ceres::ImuPreintegrator> preints = input.preintegrations;
  Eigen::Vector3d bg = Eigen::Vector3d::Zero();
  int gbePasses = 0;
  if (!estimateGyroBias(input, preints, bg, gbePasses)) {
    result.failureReason = DrtFailureReason::GbeFailed;
    return result;
  }
  result.gbePasses = gbePasses;
  result.b_g = bg;
  result.b_a =
      (config_.mode == DrtInitMode::StrictParity) ? Eigen::Vector3d::Zero() : input.initialBa;

  std::vector<Eigen::Matrix3d> R_S0_Si(N, Eigen::Matrix3d::Identity());
  for (size_t i = 0; i + 1 < N; ++i) {
    R_S0_Si[i + 1] = R_S0_Si[i] * preints[i].deltaR();
  }

  // Stage 2: Linear Global Translation (LiGT).
  std::vector<Eigen::Vector3d> p_C_unscaled;
  DrtFailureReason ligtFailure = DrtFailureReason::None;
  if (!solveLiGT(input, R_S0_Si, p_C_unscaled, result.ligtEigenRatio,
                 result.positiveDepthRatio, ligtFailure)) {
    result.failureReason = ligtFailure;
    return result;
  }

  // Stage 3: Visual-inertial linear alignment (+ stereo scale rescue in Production mode).
  double scale = 1.0;
  std::vector<Eigen::Vector3d> v_S0;
  Eigen::Vector3d g_S0 = Eigen::Vector3d::Zero();
  double cond = 0.0;

  bool aligned = linearAlignment(
      input, preints, R_S0_Si, p_C_unscaled, /*fixScale=*/false, scale, v_S0, g_S0, cond);

  if (!aligned && config_.mode == DrtInitMode::Production &&
      config_.allowStereoScaleRescue && input.hasStereo) {
    double stereoScale = 1.0;
    if (estimateStereoScale(input, R_S0_Si, p_C_unscaled, stereoScale)) {
      scale = stereoScale;
      aligned = linearAlignment(
          input, preints, R_S0_Si, p_C_unscaled, /*fixScale=*/true, scale, v_S0, g_S0, cond);
      if (aligned) {
        result.usedStereoScaleRescue = true;
      }
    }
  }

  result.alignmentConditionNumber = cond;
  if (!aligned) {
    result.failureReason =
        (scale < config_.minScale || scale > config_.maxScale)
            ? DrtFailureReason::InvalidScale
            : DrtFailureReason::IllConditionedAlignment;
    return result;
  }

  // Convert camera trajectory to metric IMU trajectory in S0, then align gravity to OKVIS W.
  const Eigen::Vector3d p_bc = input.T_SC0.r();
  std::vector<Eigen::Vector3d> p_S0(N, Eigen::Vector3d::Zero());
  for (size_t i = 0; i < N; ++i) {
    p_S0[i] = scale * p_C_unscaled[i] - (R_S0_Si[i] - R_S0_Si[0]) * p_bc;
  }

  const Eigen::Matrix3d R_W_S0 = gravityAlignmentRotation(g_S0);
  result.T_WS.resize(N);
  result.v_W.resize(N);
  for (size_t i = 0; i < N; ++i) {
    const Eigen::Matrix3d R_WS = R_W_S0 * R_S0_Si[i];
    const Eigen::Vector3d p_WS = R_W_S0 * p_S0[i];
    result.T_WS[i] = kinematics::Transformation(p_WS, Eigen::Quaterniond(R_WS).normalized());
    result.v_W[i] = R_W_S0 * v_S0[i];
  }

  result.g_S0 = g_S0;
  result.scale = scale;
  result.preintegrations = std::move(preints);
  result.success = true;
  result.failureReason = DrtFailureReason::None;
  return result;
}

}  // namespace init
}  // namespace okvis
