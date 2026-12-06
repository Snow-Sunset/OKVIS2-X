// SPDX-License-Identifier: BSD-3-Clause
#include <okvis/init/ShortWindowViRefiner.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <glog/logging.h>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <ceres/ceres.h>
#include <ceres/crs_matrix.h>
#include <ceres/manifold.h>
#pragma GCC diagnostic pop

namespace okvis {
namespace init {

namespace {

Eigen::Matrix<double, 3, 2> rayTangentBasis(const Eigen::Vector3d& rayUnit) {
  Eigen::Vector3d tmp = (std::abs(rayUnit.z()) < 0.9) ? Eigen::Vector3d::UnitZ()
                                                      : Eigen::Vector3d::UnitX();
  Eigen::Vector3d e1 = (tmp - rayUnit * rayUnit.dot(tmp)).normalized();
  Eigen::Vector3d e2 = rayUnit.cross(e1).normalized();
  Eigen::Matrix<double, 3, 2> B;
  B.col(0) = e1;
  B.col(1) = e2;
  return B;
}

template <typename T>
Eigen::Matrix<T, 3, 3> expSO3T(const Eigen::Matrix<T, 3, 1>& phi) {
  const T theta2 = phi.squaredNorm();
  Eigen::Matrix<T, 3, 3> phiX;
  phiX << T(0), -phi[2], phi[1],
          phi[2], T(0), -phi[0],
          -phi[1], phi[0], T(0);
  if (theta2 < T(1.0e-10)) {
    return Eigen::Matrix<T, 3, 3>::Identity() + phiX + T(0.5) * (phiX * phiX);
  }
  const T theta = sqrt(theta2);
  return Eigen::Matrix<T, 3, 3>::Identity() + (sin(theta) / theta) * phiX +
         ((T(1.0) - cos(theta)) / theta2) * (phiX * phiX);
}

template <typename T>
Eigen::Matrix<T, 3, 1> logSO3T(const Eigen::Matrix<T, 3, 3>& R) {
  // Smooth quaternion-based Log(R) safe for Jet autodiff near identity.
  const Eigen::Quaternion<T> q(R);
  Eigen::Matrix<T, 3, 1> v = q.vec();
  T w = q.w();
  if (w < T(0.0)) {
    v = -v;
    w = -w;
  }
  const T vNorm2 = v.squaredNorm();
  if (vNorm2 < T(1.0e-12)) {
    return T(2.0) * v;
  }
  const T vNorm = sqrt(vNorm2);
  const T angle = T(2.0) * atan2(vNorm, w);
  return (angle / vNorm) * v;
}

// Whitened 9-DoF preintegrated IMU factor with shared (bg, ba) blocks.
// Residual order matches ImuPreintegrator covariance: [dp (0..2), dphi_R (3..5), dv (6..8)].
struct SharedBiasImuResidual {
  SharedBiasImuResidual(const ceres::ImuPreintegrator* preint, double gravityMag)
      : preint_(preint), g_W_(0.0, 0.0, gravityMag) {}

  template <typename T>
  bool operator()(const T* const p_i_ptr,
                  const T* const q_i_ptr,
                  const T* const v_i_ptr,
                  const T* const p_j_ptr,
                  const T* const q_j_ptr,
                  const T* const v_j_ptr,
                  const T* const bg_ptr,
                  const T* const ba_ptr,
                  T* residual_ptr) const {
    Eigen::Map<const Eigen::Matrix<T, 3, 1>> p_i(p_i_ptr);
    Eigen::Map<const Eigen::Quaternion<T>> q_i(q_i_ptr);
    Eigen::Map<const Eigen::Matrix<T, 3, 1>> v_i(v_i_ptr);
    Eigen::Map<const Eigen::Matrix<T, 3, 1>> p_j(p_j_ptr);
    Eigen::Map<const Eigen::Quaternion<T>> q_j(q_j_ptr);
    Eigen::Map<const Eigen::Matrix<T, 3, 1>> v_j(v_j_ptr);
    Eigen::Map<const Eigen::Matrix<T, 3, 1>> bg(bg_ptr);
    Eigen::Map<const Eigen::Matrix<T, 3, 1>> ba(ba_ptr);

    const Eigen::Matrix<T, 3, 1> dbg = bg - preint_->bgRef().cast<T>();
    const Eigen::Matrix<T, 3, 1> dba = ba - preint_->baRef().cast<T>();

    const Eigen::Matrix<T, 3, 3> dR_corr =
        preint_->deltaR().cast<T>() * expSO3T(Eigen::Matrix<T, 3, 1>(preint_->dR_dbg().cast<T>() * dbg));
    const Eigen::Matrix<T, 3, 1> dV_corr =
        preint_->deltaV().cast<T>() + preint_->dv_dbg().cast<T>() * dbg +
        preint_->dv_dba().cast<T>() * dba;
    const Eigen::Matrix<T, 3, 1> dP_corr =
        preint_->deltaP().cast<T>() + preint_->dp_dbg().cast<T>() * dbg +
        preint_->dp_dba().cast<T>() * dba;

    const T dt = T(preint_->dt());
    const Eigen::Matrix<T, 3, 1> gW = g_W_.cast<T>();
    const Eigen::Matrix<T, 3, 3> R_i = q_i.toRotationMatrix();
    const Eigen::Matrix<T, 3, 3> R_j = q_j.toRotationMatrix();
    const Eigen::Matrix<T, 3, 3> R_iT = R_i.transpose();

    Eigen::Matrix<T, 9, 1> err;
    err.template segment<3>(0) =
        R_iT * (p_j - p_i - v_i * dt + T(0.5) * gW * dt * dt) - dP_corr;
    err.template segment<3>(3) = logSO3T(Eigen::Matrix<T, 3, 3>(dR_corr.transpose() * (R_iT * R_j)));
    err.template segment<3>(6) = R_iT * (v_j - v_i + gW * dt) - dV_corr;

    Eigen::Map<Eigen::Matrix<T, 9, 1>> res(residual_ptr);
    res = preint_->sqrtInformation().cast<T>() * err;
    return true;
  }

  const ceres::ImuPreintegrator* preint_;
  Eigen::Vector3d g_W_;
};

// 2D tangent-plane bearing reprojection residual for any calibrated camera model.
struct BearingReprojResidual {
  BearingReprojResidual(const Eigen::Vector3d& bearingUnit,
                        const kinematics::Transformation& T_SC,
                        double invSigmaRad)
      : B_(rayTangentBasis(bearingUnit)),
        R_CS_(T_SC.C().transpose()),
        t_SC_(T_SC.r()),
        invSigma_(invSigmaRad) {}

  template <typename T>
  bool operator()(const T* const p_i_ptr,
                  const T* const q_i_ptr,
                  const T* const lm_ptr,
                  T* residual_ptr) const {
    Eigen::Map<const Eigen::Matrix<T, 3, 1>> p_i(p_i_ptr);
    Eigen::Map<const Eigen::Quaternion<T>> q_i(q_i_ptr);
    Eigen::Map<const Eigen::Matrix<T, 3, 1>> lm_W(lm_ptr);

    const Eigen::Matrix<T, 3, 1> p_S = q_i.toRotationMatrix().transpose() * (lm_W - p_i);
    const Eigen::Matrix<T, 3, 1> p_C = R_CS_.cast<T>() * (p_S - t_SC_.cast<T>());
    const T norm = sqrt(p_C.squaredNorm() + T(1.0e-12));
    const Eigen::Matrix<T, 3, 1> rayHat = p_C / norm;
    const Eigen::Matrix<T, 2, 1> e = B_.transpose().cast<T>() * rayHat;
    residual_ptr[0] = T(invSigma_) * e[0];
    residual_ptr[1] = T(invSigma_) * e[1];
    return true;
  }

  Eigen::Matrix<double, 3, 2> B_;
  Eigen::Matrix3d R_CS_;
  Eigen::Vector3d t_SC_;
  double invSigma_;
};

// 1-DoF yaw gauge anchor on frame 0 (leaves roll & pitch free for gravity refinement).
struct YawAnchorResidual {
  YawAnchorResidual(double refYaw, double weight) : refYaw_(refYaw), weight_(weight) {}

  template <typename T>
  bool operator()(const T* const q0_ptr, T* residual_ptr) const {
    Eigen::Map<const Eigen::Quaternion<T>> q0(q0_ptr);
    const Eigen::Matrix<T, 3, 3> R = q0.toRotationMatrix();
    const T yaw = atan2(R(1, 0), R(0, 0));
    // Smooth sin(yaw - refYaw) avoids wrap discontinuities.
    residual_ptr[0] = T(weight_) * sin(yaw - T(refYaw_));
    return true;
  }

  double refYaw_;
  double weight_;
};

struct PriorResidual3 {
  PriorResidual3(const Eigen::Vector3d& mean, double invSigma)
      : mean_(mean), invSigma_(invSigma) {}

  template <typename T>
  bool operator()(const T* const x, T* residual_ptr) const {
    residual_ptr[0] = T(invSigma_) * (x[0] - T(mean_.x()));
    residual_ptr[1] = T(invSigma_) * (x[1] - T(mean_.y()));
    residual_ptr[2] = T(invSigma_) * (x[2] - T(mean_.z()));
    return true;
  }

  Eigen::Vector3d mean_;
  double invSigma_;
};

// ZUPT zero-relative-pose constraint (zero translation + zero angular rate) over a
// dual visual+IMU verified stationary interval (i, j):
//   r_pos = invPosSigma * (p_j - p_i)
//   r_rot = invRotSigma * Log(R_i^T * R_j)
struct ZuptRelativePoseResidual {
  ZuptRelativePoseResidual(double invPosSigma, double invRotSigma)
      : invPosSigma_(invPosSigma), invRotSigma_(invRotSigma) {}

  template <typename T>
  bool operator()(const T* const p_i_ptr,
                  const T* const q_i_ptr,
                  const T* const p_j_ptr,
                  const T* const q_j_ptr,
                  T* residual_ptr) const {
    Eigen::Map<const Eigen::Matrix<T, 3, 1>> p_i(p_i_ptr);
    Eigen::Map<const Eigen::Quaternion<T>> q_i(q_i_ptr);
    Eigen::Map<const Eigen::Matrix<T, 3, 1>> p_j(p_j_ptr);
    Eigen::Map<const Eigen::Quaternion<T>> q_j(q_j_ptr);

    const Eigen::Matrix<T, 3, 1> dp = p_j - p_i;
    const Eigen::Matrix<T, 3, 3> dR = q_i.toRotationMatrix().transpose() * q_j.toRotationMatrix();
    const Eigen::Matrix<T, 3, 1> dphi = logSO3T(dR);

    residual_ptr[0] = T(invPosSigma_) * dp[0];
    residual_ptr[1] = T(invPosSigma_) * dp[1];
    residual_ptr[2] = T(invPosSigma_) * dp[2];
    residual_ptr[3] = T(invRotSigma_) * dphi[0];
    residual_ptr[4] = T(invRotSigma_) * dphi[1];
    residual_ptr[5] = T(invRotSigma_) * dphi[2];
    return true;
  }

  double invPosSigma_;
  double invRotSigma_;
};

// Multi-view linear triangulation (minimizes sum ||y_k x (X - c_k)||^2).
bool triangulateMultiView(const std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>>& rays,
                          Eigen::Vector3d& X_W) {
  if (rays.size() < 2) return false;
  Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
  Eigen::Vector3d b = Eigen::Vector3d::Zero();
  for (const auto& [center, dirUnit] : rays) {
    const Eigen::Matrix3d P = Eigen::Matrix3d::Identity() - dirUnit * dirUnit.transpose();
    A += P;
    b += P * center;
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(A);
  if (eig.info() != Eigen::Success) return false;
  const Eigen::Vector3d evals = eig.eigenvalues();
  if (evals[0] < 1.0e-5 || evals[2] / evals[0] > 1.0e5) return false;
  X_W = A.ldlt().solve(b);
  if (!X_W.allFinite()) return false;

  // Check positive depth in at least 2 rays and reasonable range.
  size_t validDepths = 0;
  for (const auto& [center, dirUnit] : rays) {
    const double d = (X_W - center).dot(dirUnit);
    if (d > 0.15 && d < 200.0) ++validDepths;
  }
  return validDepths >= 2;
}

double angularErrorRad(const kinematics::Transformation& T_WS,
                       const kinematics::Transformation& T_SC,
                       const Eigen::Vector3d& bearingUnit,
                       const Eigen::Vector3d& lm_W,
                       bool& inFront) {
  const kinematics::Transformation T_WC = T_WS * T_SC;
  const Eigen::Vector3d p_C = T_WC.C().transpose() * (lm_W - T_WC.r());
  inFront = (p_C.z() > 0.1);
  if (p_C.norm() < 1.0e-9) return M_PI;
  const double dot = std::clamp(p_C.normalized().dot(bearingUnit.normalized()), -1.0, 1.0);
  return std::acos(dot);
}

// Compute 6x6 measurement-only Schur-complement information matrix Lambda_b for [bg, ba].
// Ceres Problem::Evaluate outputs tangent-space Jacobians for every non-constant parameter
// block in opts.parameter_blocks, so passing only active blocks yields exact tangent
// normal equations directly.
bool computeBiasSchurInformation(::ceres::Problem& problem,
                                 const std::vector<::ceres::ResidualBlockId>& measResiduals,
                                 const std::vector<double*>& stateBlocks,
                                 const std::vector<double*>& landmarkBlocks,
                                 double* bgBlock,
                                 double* baBlock,
                                 Eigen::Matrix<double, 6, 6>& lambdaBias) {
  std::vector<double*> paramOrder;
  paramOrder.reserve(stateBlocks.size() + landmarkBlocks.size() + 2);

  int dimStates = 0;
  for (double* ptr : stateBlocks) {
    if (problem.IsParameterBlockConstant(ptr)) continue;
    paramOrder.push_back(ptr);
    dimStates += problem.ParameterBlockTangentSize(ptr);
  }
  int numActiveLm = 0;
  int dimLm = 0;
  for (double* ptr : landmarkBlocks) {
    if (problem.IsParameterBlockConstant(ptr)) continue;
    paramOrder.push_back(ptr);
    dimLm += problem.ParameterBlockTangentSize(ptr);
    ++numActiveLm;
  }
  int dimBg = 0;
  if (!problem.IsParameterBlockConstant(bgBlock)) {
    paramOrder.push_back(bgBlock);
    dimBg = problem.ParameterBlockTangentSize(bgBlock);
  }
  int dimBa = 0;
  if (!problem.IsParameterBlockConstant(baBlock)) {
    paramOrder.push_back(baBlock);
    dimBa = problem.ParameterBlockTangentSize(baBlock);
  }
  const int dimB = dimBg + dimBa;
  if (dimB == 0 || dimLm != 3 * numActiveLm) return false;

  ::ceres::Problem::EvaluateOptions opts;
  opts.parameter_blocks = paramOrder;
  opts.residual_blocks = measResiduals;
  opts.apply_loss_function = false;

  double cost = 0.0;
  ::ceres::CRSMatrix crsJ;
  if (!problem.Evaluate(opts, &cost, nullptr, nullptr, &crsJ)) return false;
  if (crsJ.num_cols != dimStates + dimLm + dimB) return false;

  const int dimR = dimStates + dimB;
  Eigen::MatrixXd H_rr = Eigen::MatrixXd::Zero(dimR, dimR);
  Eigen::MatrixXd H_rL = Eigen::MatrixXd::Zero(dimR, dimLm);
  std::vector<Eigen::Matrix3d> H_LL(size_t(numActiveLm), Eigen::Matrix3d::Zero());

  auto mapReducedCol = [&](int col) -> int {
    if (col < dimStates) return col;
    if (col >= dimStates + dimLm) return dimStates + (col - (dimStates + dimLm));
    return -1;
  };

  for (int row = 0; row < crsJ.num_rows; ++row) {
    const int start = crsJ.rows[size_t(row)];
    const int end = crsJ.rows[size_t(row) + 1];
    for (int a = start; a < end; ++a) {
      const int colA = crsJ.cols[size_t(a)];
      const double valA = crsJ.values[size_t(a)];
      const int rA = mapReducedCol(colA);

      for (int b = a; b < end; ++b) {
        const int colB = crsJ.cols[size_t(b)];
        const double valB = crsJ.values[size_t(b)];
        const double prod = valA * valB;
        const int rB = mapReducedCol(colB);

        if (rA >= 0 && rB >= 0) {
          H_rr(rA, rB) += prod;
          if (rA != rB) H_rr(rB, rA) += prod;
        } else if (rA >= 0 && rB < 0) {
          H_rL(rA, colB - dimStates) += prod;
        } else if (rA < 0 && rB >= 0) {
          H_rL(rB, colA - dimStates) += prod;
        } else {
          const int lA = colA - dimStates;
          const int lB = colB - dimStates;
          const int lmA = lA / 3;
          const int lmB = lB / 3;
          if (lmA == lmB && lmA < numActiveLm) {
            const int iA = lA % 3;
            const int iB = lB % 3;
            H_LL[size_t(lmA)](iA, iB) += prod;
            if (iA != iB) H_LL[size_t(lmA)](iB, iA) += prod;
          }
        }
      }
    }
  }

  // Eliminate block-diagonal landmarks: H_eff = H_rr - sum_k H_rL_k * H_LL_k^{-1} * H_rL_k^T.
  for (int k = 0; k < numActiveLm; ++k) {
    const Eigen::Matrix3d Hk = H_LL[size_t(k)] + 1.0e-9 * Eigen::Matrix3d::Identity();
    Eigen::LDLT<Eigen::Matrix3d> ldlt(Hk);
    if (ldlt.info() != Eigen::Success) continue;
    const Eigen::MatrixXd Jk = H_rL.middleCols(3 * k, 3);
    H_rr.noalias() -= Jk * ldlt.solve(Jk.transpose());
  }

  H_rr = 0.5 * (H_rr + H_rr.transpose());
  const Eigen::MatrixXd H_xx =
      H_rr.topLeftCorner(dimStates, dimStates) + 1.0e-9 * Eigen::MatrixXd::Identity(dimStates, dimStates);
  const Eigen::MatrixXd H_xb = H_rr.topRightCorner(dimStates, dimB);
  const Eigen::MatrixXd H_bb = H_rr.bottomRightCorner(dimB, dimB);

  Eigen::LDLT<Eigen::MatrixXd> ldltX(H_xx);
  if (ldltX.info() != Eigen::Success) return false;
  Eigen::MatrixXd schur = H_bb - H_xb.transpose() * ldltX.solve(H_xb);
  schur = 0.5 * (schur + schur.transpose());

  lambdaBias.setZero();
  if (dimBg == 3 && dimBa == 3) {
    lambdaBias = schur;
  } else if (dimBg == 3 && dimBa == 0) {
    lambdaBias.topLeftCorner<3, 3>() = schur;
  } else if (dimBg == 0 && dimBa == 3) {
    lambdaBias.bottomRightCorner<3, 3>() = schur;
  }
  return lambdaBias.allFinite();
}

}  // namespace

std::string toString(BiasObservabilityLevel level) {
  switch (level) {
    case BiasObservabilityLevel::Rejected: return "Rejected(L3)";
    case BiasObservabilityLevel::PoseAndGyroOnly: return "PoseAndGyroOnly(L2)";
    case BiasObservabilityLevel::FullTrust: return "FullTrust(L1)";
  }
  return "Unknown";
}

ShortWindowViRefiner::ShortWindowViRefiner(const ShortWindowRefineConfig& config)
    : config_(config) {}

ShortWindowRefineResult ShortWindowViRefiner::refine(const ShortWindowRefineInput& input) const {
  ShortWindowRefineResult result;
  result.timestamps = input.timestamps;

  const size_t N = input.timestamps.size();
  if (N < 2 || input.initialT_WS.size() != N || input.initialV_W.size() != N ||
      input.preintegrations.size() + 1 != N) {
    result.failureDetail = "Invalid window dimensions";
    return result;
  }

  // Mutable working state across outer re-preintegration passes.
  std::vector<Eigen::Vector3d> positions(N);
  std::vector<Eigen::Quaterniond> rotations(N);
  std::vector<Eigen::Vector3d> velocities = input.initialV_W;
  for (size_t i = 0; i < N; ++i) {
    positions[i] = input.initialT_WS[i].r();
    rotations[i] = input.initialT_WS[i].q().normalized();
  }
  const Eigen::Matrix3d R0Init = rotations[0].toRotationMatrix();
  const double refYaw = std::atan2(R0Init(1, 0), R0Init(0, 0));

  Eigen::Vector3d bg = input.initialBg;
  Eigen::Vector3d ba = input.initialBa;
  std::vector<ceres::ImuPreintegrator> preints = input.preintegrations;
  for (auto& pre : preints) {
    if (pre.reintegrate(bg, ba) <= 0) {
      result.failureDetail = "Initial reintegration failed";
      return result;
    }
  }

  // Triangulate initial landmarks from cam0 + optional cam1 observations.
  struct WorkingLandmark {
    uint64_t trackId = 0;
    Eigen::Vector3d pt_W = Eigen::Vector3d::Zero();
    std::vector<FeatureObservation> cam0Obs;
    std::vector<FeatureObservation> cam1Obs;
    bool active = true;
  };
  std::vector<WorkingLandmark> landmarks;
  landmarks.reserve(input.tracks.size());

  for (const auto& track : input.tracks) {
    std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> rays;
    rays.reserve(track.cam0Obs.size() + track.cam1Obs.size());
    for (const auto& obs : track.cam0Obs) {
      if (obs.frameIdx >= N || !obs.bearing.allFinite()) continue;
      const kinematics::Transformation T_WC =
          kinematics::Transformation(positions[obs.frameIdx], rotations[obs.frameIdx]) *
          input.T_SC0;
      rays.emplace_back(T_WC.r(), (T_WC.C() * obs.bearing.normalized()).normalized());
    }
    if (input.hasStereo) {
      for (const auto& obs : track.cam1Obs) {
        if (obs.frameIdx >= N || !obs.bearing.allFinite()) continue;
        const kinematics::Transformation T_WC =
            kinematics::Transformation(positions[obs.frameIdx], rotations[obs.frameIdx]) *
            input.T_SC1;
        rays.emplace_back(T_WC.r(), (T_WC.C() * obs.bearing.normalized()).normalized());
      }
    }
    Eigen::Vector3d X_W;
    if (!triangulateMultiView(rays, X_W)) continue;

    // Initial angular residual screen (generous 2 deg before optimization).
    size_t goodObs = 0;
    for (const auto& obs : track.cam0Obs) {
      bool inFront = false;
      const double err = angularErrorRad(
          kinematics::Transformation(positions[obs.frameIdx], rotations[obs.frameIdx]),
          input.T_SC0, obs.bearing, X_W, inFront);
      if (inFront && err < 0.035) ++goodObs;
    }
    if (input.hasStereo) {
      for (const auto& obs : track.cam1Obs) {
        bool inFront = false;
        const double err = angularErrorRad(
            kinematics::Transformation(positions[obs.frameIdx], rotations[obs.frameIdx]),
            input.T_SC1, obs.bearing, X_W, inFront);
        if (inFront && err < 0.035) ++goodObs;
      }
    }
    if (goodObs < 2) continue;

    WorkingLandmark wl;
    wl.trackId = track.trackId;
    wl.pt_W = X_W;
    wl.cam0Obs = track.cam0Obs;
    if (input.hasStereo) wl.cam1Obs = track.cam1Obs;
    landmarks.push_back(std::move(wl));
  }

  if (landmarks.size() < config_.minInlierLandmarks) {
    result.failureDetail = "Insufficient triangulated landmarks before refinement";
    return result;
  }

  if (config_.maxLandmarks > 0 && landmarks.size() > config_.maxLandmarks) {
    std::sort(landmarks.begin(), landmarks.end(),
              [](const WorkingLandmark& a, const WorkingLandmark& b) {
                const size_t obsA = a.cam0Obs.size() + a.cam1Obs.size();
                const size_t obsB = b.cam0Obs.size() + b.cam1Obs.size();
                if (obsA != obsB) return obsA > obsB;
                return a.trackId < b.trackId;
              });
    landmarks.resize(config_.maxLandmarks);
  }

  // Helper that runs the short-window Ceres optimization + outer explicit re-preintegration,
  // and computes measurement-only Schur-complement bias observability.
  struct SolveStats {
    bool solverOk = false;
    double medianReprojRad = 0.0;
    double meanImuChi2 = 0.0;
    size_t inlierLandmarks = 0;
    double bgWorstSigma = std::numeric_limits<double>::infinity();
    double baWorstSigma = std::numeric_limits<double>::infinity();
    int passes = 0;
  };

  auto runOptimization = [&](bool fixBa) -> SolveStats {
    SolveStats stats;
    const double invBearingSigma = 1.0 / std::max(config_.bearingSigmaRad, 1.0e-5);

    for (int pass = 0; pass < config_.maxOuterReintegratePasses; ++pass) {
      ++stats.passes;
      const Eigen::Vector3d bgBefore = bg;
      const Eigen::Vector3d baBefore = ba;

      ::ceres::Problem problem;
      std::vector<::ceres::ResidualBlockId> measResiduals;
      std::vector<double*> stateBlocks;
      std::vector<double*> landmarkBlocks;

      for (size_t i = 0; i < N; ++i) {
        problem.AddParameterBlock(positions[i].data(), 3);
        problem.AddParameterBlock(rotations[i].coeffs().data(), 4,
                                  new ::ceres::EigenQuaternionManifold());
        problem.AddParameterBlock(velocities[i].data(), 3);
        stateBlocks.push_back(positions[i].data());
        stateBlocks.push_back(rotations[i].coeffs().data());
        stateBlocks.push_back(velocities[i].data());
      }
      // Fix frame 0 position (3 DoF) and yaw (1 DoF); leave roll & pitch free.
      problem.SetParameterBlockConstant(positions[0].data());
      auto* yawCost = new ::ceres::AutoDiffCostFunction<YawAnchorResidual, 1, 4>(
          new YawAnchorResidual(refYaw, 1.0e3));
      measResiduals.push_back(
          problem.AddResidualBlock(yawCost, nullptr, rotations[0].coeffs().data()));

      problem.AddParameterBlock(bg.data(), 3);
      problem.AddParameterBlock(ba.data(), 3);
      if (fixBa) {
        problem.SetParameterBlockConstant(ba.data());
      }

      // IMU preintegration factors.
      std::vector<::ceres::ResidualBlockId> imuResidualIds;
      imuResidualIds.reserve(N - 1);
      for (size_t i = 0; i + 1 < N; ++i) {
        auto* imuCost = new ::ceres::AutoDiffCostFunction<
            SharedBiasImuResidual, 9, 3, 4, 3, 3, 4, 3, 3, 3>(
            new SharedBiasImuResidual(&preints[i], input.gravityMagnitude));
        const auto id = problem.AddResidualBlock(
            imuCost, nullptr,
            positions[i].data(), rotations[i].coeffs().data(), velocities[i].data(),
            positions[i + 1].data(), rotations[i + 1].coeffs().data(), velocities[i + 1].data(),
            bg.data(), ba.data());
        imuResidualIds.push_back(id);
        measResiduals.push_back(id);
      }

      // Visual bearing reprojection factors (cam0 + stereo cam1).
      for (auto& lm : landmarks) {
        if (!lm.active) continue;
        size_t obsAdded = 0;
        auto addObsList = [&](const std::vector<FeatureObservation>& obsVec,
                              const kinematics::Transformation& T_SC) {
          for (const auto& obs : obsVec) {
            if (obs.frameIdx >= N) continue;
            bool inFront = false;
            const double err = angularErrorRad(
                kinematics::Transformation(positions[obs.frameIdx], rotations[obs.frameIdx]),
                T_SC, obs.bearing, lm.pt_W, inFront);
            if (!inFront || (pass > 0 && err > config_.inlierReprojThresholdRad * 2.0)) continue;

            if (obsAdded == 0) {
              problem.AddParameterBlock(lm.pt_W.data(), 3);
              landmarkBlocks.push_back(lm.pt_W.data());
            }
            auto* visCost = new ::ceres::AutoDiffCostFunction<BearingReprojResidual, 2, 3, 4, 3>(
                new BearingReprojResidual(obs.bearing.normalized(), T_SC, invBearingSigma));
            measResiduals.push_back(problem.AddResidualBlock(
                visCost, new ::ceres::HuberLoss(config_.huberDelta),
                positions[obs.frameIdx].data(), rotations[obs.frameIdx].coeffs().data(),
                lm.pt_W.data()));
            ++obsAdded;
          }
        };
        addObsList(lm.cam0Obs, input.T_SC0);
        if (input.hasStereo) addObsList(lm.cam1Obs, input.T_SC1);
        if (obsAdded < 2) {
          lm.active = false;
        }
      }

      // Dual visual+IMU ZUPT constraints (pseudo-measurements, included in measResiduals so
      // Schur-complement observability reflects real zero-motion information).
      std::vector<bool> activeZuptFrames(N, false);
      std::vector<bool> activeZuptIntervals(N - 1, false);
      if (config_.enableZupt) {
        if (input.zuptFrames.size() == N) activeZuptFrames = input.zuptFrames;
        if (input.zuptIntervals.size() + 1 == N) {
          activeZuptIntervals = input.zuptIntervals;
          for (size_t i = 0; i + 1 < N; ++i) {
            if (activeZuptIntervals[i]) {
              activeZuptFrames[i] = true;
              activeZuptFrames[i + 1] = true;
            }
          }
        }
        if (input.isStaticAnchor) activeZuptFrames[0] = true;

        if (config_.zuptVelSigma > 0.0) {
          const double invVelSigma = 1.0 / config_.zuptVelSigma;
          for (size_t i = 0; i < N; ++i) {
            if (!activeZuptFrames[i]) continue;
            auto* zuptVel = new ::ceres::AutoDiffCostFunction<PriorResidual3, 3, 3>(
                new PriorResidual3(Eigen::Vector3d::Zero(), invVelSigma));
            ::ceres::LossFunction* loss =
                (config_.zuptHuberDelta > 0.0) ? new ::ceres::HuberLoss(config_.zuptHuberDelta)
                                               : nullptr;
            measResiduals.push_back(problem.AddResidualBlock(zuptVel, loss, velocities[i].data()));
          }
        }
        if (config_.zuptPosSigma > 0.0 && config_.zuptRotSigma > 0.0) {
          const double invPosSigma = 1.0 / config_.zuptPosSigma;
          const double invRotSigma = 1.0 / config_.zuptRotSigma;
          for (size_t i = 0; i + 1 < N; ++i) {
            if (!activeZuptIntervals[i]) continue;
            auto* zuptRel =
                new ::ceres::AutoDiffCostFunction<ZuptRelativePoseResidual, 6, 3, 4, 3, 4>(
                    new ZuptRelativePoseResidual(invPosSigma, invRotSigma));
            ::ceres::LossFunction* loss =
                (config_.zuptHuberDelta > 0.0) ? new ::ceres::HuberLoss(config_.zuptHuberDelta)
                                               : nullptr;
            measResiduals.push_back(problem.AddResidualBlock(
                zuptRel, loss,
                positions[i].data(), rotations[i].coeffs().data(),
                positions[i + 1].data(), rotations[i + 1].coeffs().data()));
          }
        }
      }

      // Physical priors (NOT added to measResiduals so Schur complement measures pure observability!).
      if (input.useBgPrior && input.bgPriorSigma > 0.0) {
        auto* bgPrior = new ::ceres::AutoDiffCostFunction<PriorResidual3, 3, 3>(
            new PriorResidual3(input.bgPriorMean, 1.0 / input.bgPriorSigma));
        problem.AddResidualBlock(bgPrior, nullptr, bg.data());
      }
      if (!fixBa && input.useBaPrior && input.baPriorSigma > 0.0) {
        auto* baPrior = new ::ceres::AutoDiffCostFunction<PriorResidual3, 3, 3>(
            new PriorResidual3(input.baPriorMean, 1.0 / input.baPriorSigma));
        problem.AddResidualBlock(baPrior, nullptr, ba.data());
      }
      if (!config_.enableZupt && input.isStaticAnchor && input.staticVelSigma > 0.0) {
        auto* velPrior = new ::ceres::AutoDiffCostFunction<PriorResidual3, 3, 3>(
            new PriorResidual3(Eigen::Vector3d::Zero(), 1.0 / input.staticVelSigma));
        problem.AddResidualBlock(velPrior, nullptr, velocities[0].data());
      }

      ::ceres::Solver::Options options;
      options.linear_solver_type = ::ceres::DENSE_SCHUR;
      options.trust_region_strategy_type = ::ceres::LEVENBERG_MARQUARDT;
      options.max_num_iterations = config_.maxIterationsPerPass;
      options.max_solver_time_in_seconds = config_.maxSolverTimeSec;
      options.minimizer_progress_to_stdout = false;
      options.num_threads = 1;

      ::ceres::Solver::Summary summary;
      ::ceres::Solve(options, &problem, &summary);
      if (!summary.IsSolutionUsable() || !bg.allFinite() || !ba.allFinite()) {
        stats.solverOk = false;
        return stats;
      }

      for (auto& q : rotations) q.normalize();

      const double dbgNorm = (bg - bgBefore).norm();
      const double dbaNorm = (ba - baBefore).norm();
      const bool needReint =
          (dbgNorm > config_.reintegrateBgThreshold || dbaNorm > config_.reintegrateBaThreshold);

      if (needReint) {
        for (auto& pre : preints) {
          if (pre.reintegrate(bg, ba) <= 0) {
            stats.solverOk = false;
            return stats;
          }
        }
      }

      // On the final pass (or if converged early), evaluate diagnostics & Schur observability.
      const bool isLastPass = (!needReint || pass + 1 == config_.maxOuterReintegratePasses);
      if (isLastPass) {
        stats.solverOk = true;

        // Evaluate whitened IMU chi^2 per segment.
        double imuChi2Sum = 0.0;
        ::ceres::Problem::EvaluateOptions imuEvalOpts;
        imuEvalOpts.residual_blocks = imuResidualIds;
        imuEvalOpts.apply_loss_function = false;
        std::vector<double> imuResVals;
        if (problem.Evaluate(imuEvalOpts, nullptr, &imuResVals, nullptr, nullptr) &&
            !imuResVals.empty()) {
          for (double r : imuResVals) imuChi2Sum += r * r;
          stats.meanImuChi2 = imuChi2Sum / double(imuResVals.size());
        }

        // Evaluate visual reprojection residuals & mark inliers.
        std::vector<double> allReprojErrors;
        stats.inlierLandmarks = 0;
        for (auto& lm : landmarks) {
          if (!lm.active) continue;
          size_t inlierObs = 0;
          auto evalList = [&](const std::vector<FeatureObservation>& obsVec,
                              const kinematics::Transformation& T_SC) {
            for (const auto& obs : obsVec) {
              if (obs.frameIdx >= N) continue;
              bool inFront = false;
              const double err = angularErrorRad(
                  kinematics::Transformation(positions[obs.frameIdx], rotations[obs.frameIdx]),
                  T_SC, obs.bearing, lm.pt_W, inFront);
              if (inFront && err <= config_.inlierReprojThresholdRad) {
                allReprojErrors.push_back(err);
                ++inlierObs;
              }
            }
          };
          evalList(lm.cam0Obs, input.T_SC0);
          if (input.hasStereo) evalList(lm.cam1Obs, input.T_SC1);
          if (inlierObs >= 2) {
            ++stats.inlierLandmarks;
          } else {
            lm.active = false;
          }
        }
        if (!allReprojErrors.empty()) {
          std::sort(allReprojErrors.begin(), allReprojErrors.end());
          stats.medianReprojRad = allReprojErrors[allReprojErrors.size() / 2];
        } else {
          stats.medianReprojRad = M_PI;
        }

        // Measurement-only Schur-complement bias observability.
        Eigen::Matrix<double, 6, 6> lambdaB;
        if (computeBiasSchurInformation(problem, measResiduals, stateBlocks, landmarkBlocks,
                                        bg.data(), ba.data(), lambdaB)) {
          const Eigen::Matrix3d Lgg = lambdaB.topLeftCorner<3, 3>();
          Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigBg(0.5 * (Lgg + Lgg.transpose()));
          if (eigBg.info() == Eigen::Success && eigBg.eigenvalues()[0] > 1.0e-12) {
            stats.bgWorstSigma = 1.0 / std::sqrt(eigBg.eigenvalues()[0]);
          }

          if (!fixBa) {
            const Eigen::Matrix3d Lga = lambdaB.topRightCorner<3, 3>();
            const Eigen::Matrix3d Laa = lambdaB.bottomRightCorner<3, 3>();
            const Eigen::Matrix3d LggReg = Lgg + 1.0e-12 * Eigen::Matrix3d::Identity();
            const Eigen::Matrix3d LaaEff = Laa - Lga.transpose() * LggReg.ldlt().solve(Lga);
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigBa(
                0.5 * (LaaEff + LaaEff.transpose()));
            if (eigBa.info() == Eigen::Success && eigBa.eigenvalues()[0] > 1.0e-12) {
              stats.baWorstSigma = 1.0 / std::sqrt(eigBa.eigenvalues()[0]);
            }
          }
        }
        break;
      }
    }
    return stats;
  };

  // Pass A: Full joint optimization with both b_g and b_a free.
  const SolveStats fullStats = runOptimization(/*fixBa=*/false);
  result.outerPasses = fullStats.passes;
  if (config_.enableZupt) {
    std::vector<bool> zf(N, false);
    if (input.zuptFrames.size() == N) zf = input.zuptFrames;
    if (input.zuptIntervals.size() + 1 == N) {
      for (size_t i = 0; i + 1 < N; ++i) {
        if (input.zuptIntervals[i]) {
          ++result.zuptIntervalCount;
          zf[i] = true;
          zf[i + 1] = true;
        }
      }
    }
    if (input.isStaticAnchor) zf[0] = true;
    for (bool f : zf) {
      if (f) ++result.zuptFrameCount;
    }
  }
  result.medianReprojRad = fullStats.medianReprojRad;
  result.meanImuChi2 = fullStats.meanImuChi2;
  result.gyroBiasWorstSigma = fullStats.bgWorstSigma;
  result.accBiasWorstSigma = fullStats.baWorstSigma;

  const bool residualsOk =
      fullStats.solverOk && fullStats.inlierLandmarks >= config_.minInlierLandmarks &&
      fullStats.medianReprojRad <= config_.maxMedianReprojRad &&
      fullStats.meanImuChi2 <= config_.maxMeanImuNormalizedChi2 &&
      bg.norm() <= config_.maxGyroBiasNorm;

  if (!residualsOk || fullStats.bgWorstSigma > config_.maxGyroBiasPosteriorSigma) {
    result.observability = BiasObservabilityLevel::Rejected;
    result.failureDetail =
        "Failed gate: solverOk=" + std::to_string(fullStats.solverOk) +
        ", inlierLm=" + std::to_string(fullStats.inlierLandmarks) +
        ", medReprojRad=" + std::to_string(fullStats.medianReprojRad) +
        ", meanImuChi2=" + std::to_string(fullStats.meanImuChi2) +
        ", bgSigma=" + std::to_string(fullStats.bgWorstSigma) +
        ", baSigma=" + std::to_string(fullStats.baWorstSigma) +
        ", |bg|=" + std::to_string(bg.norm());
    return result;
  }

  if (fullStats.baWorstSigma <= config_.maxAccBiasPosteriorSigma &&
      ba.norm() <= config_.maxAccBiasNorm) {
    // L1: Full trust in both b_g and b_a.
    result.observability = BiasObservabilityLevel::FullTrust;
  } else {
    // L2: Pose, scale, and b_g are trustworthy, but b_a is weakly observable (e.g. planar
    // constant velocity). Revert b_a to calibrated prior a0 and re-solve with b_a fixed so
    // an unobservable b_a cannot corrupt gravity roll/pitch or velocity.
    ba = input.baPriorMean;
    for (auto& pre : preints) {
      if (pre.reintegrate(bg, ba) <= 0) {
        result.observability = BiasObservabilityLevel::Rejected;
        result.failureDetail = "Reintegration failed during L2 b_a fallback";
        return result;
      }
    }
    const SolveStats l2Stats = runOptimization(/*fixBa=*/true);
    result.outerPasses += l2Stats.passes;
    result.medianReprojRad = l2Stats.medianReprojRad;
    result.meanImuChi2 = l2Stats.meanImuChi2;
    result.gyroBiasWorstSigma = l2Stats.bgWorstSigma;

    const bool l2Ok =
        l2Stats.solverOk && l2Stats.inlierLandmarks >= config_.minInlierLandmarks &&
        l2Stats.medianReprojRad <= config_.maxMedianReprojRad &&
        l2Stats.meanImuChi2 <= config_.maxMeanImuNormalizedChi2 &&
        l2Stats.bgWorstSigma <= config_.maxGyroBiasPosteriorSigma &&
        bg.norm() <= config_.maxGyroBiasNorm;
    if (!l2Ok) {
      result.observability = BiasObservabilityLevel::Rejected;
      result.failureDetail = "L2 fallback refinement failed residual/bg gate";
      return result;
    }
    result.observability = BiasObservabilityLevel::PoseAndGyroOnly;
  }

  // Final re-integration at accepted (bg, ba) so preintegrations are exact.
  for (auto& pre : preints) {
    pre.reintegrate(bg, ba);
  }

  // Pack final accepted window & inlier landmarks.
  result.T_WS.resize(N);
  for (size_t i = 0; i < N; ++i) {
    result.T_WS[i] = kinematics::Transformation(positions[i], rotations[i].normalized());
  }
  result.v_W = std::move(velocities);
  result.b_g = bg;
  result.b_a = ba;
  result.preintegrations = std::move(preints);

  result.landmarks.reserve(landmarks.size());
  for (const auto& lm : landmarks) {
    if (!lm.active) continue;
    TriangulatedLandmark out;
    out.trackId = lm.trackId;
    out.point_W = lm.pt_W;
    for (const auto& obs : lm.cam0Obs) {
      bool inFront = false;
      const double err =
          angularErrorRad(result.T_WS[obs.frameIdx], input.T_SC0, obs.bearing, lm.pt_W, inFront);
      if (inFront && err <= config_.inlierReprojThresholdRad) out.cam0Inliers.push_back(obs);
    }
    if (input.hasStereo) {
      for (const auto& obs : lm.cam1Obs) {
        bool inFront = false;
        const double err =
            angularErrorRad(result.T_WS[obs.frameIdx], input.T_SC1, obs.bearing, lm.pt_W, inFront);
        if (inFront && err <= config_.inlierReprojThresholdRad) out.cam1Inliers.push_back(obs);
      }
    }
    if (out.cam0Inliers.size() + out.cam1Inliers.size() >= 2) {
      result.landmarks.push_back(std::move(out));
    }
  }

  if (result.landmarks.size() < config_.minInlierLandmarks) {
    result.observability = BiasObservabilityLevel::Rejected;
    result.failureDetail = "Too few inlier landmarks after final packing";
    return result;
  }

  result.success = true;
  return result;
}

}  // namespace init
}  // namespace okvis
