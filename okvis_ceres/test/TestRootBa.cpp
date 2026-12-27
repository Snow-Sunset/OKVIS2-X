// SPDX-License-Identifier: BSD-3-Clause
#include "../src/root/Solver.hpp"
#include "../src/root/Reduced.hpp"
#include "../src/root/Marginalization.hpp"
#include <okvis/cameras/PinholeCamera.hpp>
#include <okvis/cameras/RadialTangentialDistortion.hpp>
#include <okvis/ceres/HomogeneousPointLocalParameterization.hpp>
#include <okvis/ceres/ReprojectionError.hpp>
#include <ceres/autodiff_cost_function.h>
#include <ceres/loss_function.h>
#include <Eigen/QR>
#include <iostream>
#include <stdexcept>
#ifdef OKVIS_ROOT_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {
using namespace okvis::root;
void check(bool value, const char* why) {
  if (!value) throw std::runtime_error(why);
}

template<class T> void tiles(bool gpu) {
  std::vector<Tile> desc;
  size_t length = 0;
  for (int i = 0; i < 97; ++i) {
    const int rows = 4 + i%17, stride = 8 * (1 + i%7);
    desc.push_back({length, rows, stride});
    length += rows*stride;
  }
  std::vector<T> data(length);
  for (const auto& t : desc) {
    Eigen::Map<Eigen::Matrix<T,-1,-1,Eigen::RowMajor>> A(data.data()+t.offset,t.rows,t.stride);
    A.setRandom();
    A.topRows(3).setZero();
    A.template topLeftCorner<3,3>().diagonal().setConstant(.1);
  }
  auto ref = data;
  eliminate(desc.data(), desc.size(), ref.data(), 1);
  auto actual = data;
#ifdef OKVIS_ROOT_CUDA
  if (gpu) {
    Device device;
    check(device.eliminate(desc.data(), desc.size(), actual.data(), length), "CUDA QR failed");
  } else
#else
  (void)gpu;
#endif
    eliminate(desc.data(), desc.size(), actual.data(), 3);
  using M = Eigen::Matrix<T,-1,-1,Eigen::RowMajor>;
  for (const auto& t : desc) {
    Eigen::Map<const M> a(data.data()+t.offset,t.rows,t.stride);
    Eigen::Map<const M> b(actual.data()+t.offset,t.rows,t.stride);
    Eigen::Map<const M> c(ref.data()+t.offset,t.rows,t.stride);
    double tol = sizeof(T) == 4 ? 3.e-5 : 1.e-12;
    check(b.isApprox(c,tol), "inconsistent parallel QR");
    check((b.transpose()*b).isApprox(a.transpose()*a,tol), "QR changed least squares objective");
    check(b.bottomRows(t.rows-3).leftCols(3).isZero(), "point not eliminated");
  }
}

void reducedSystem() {
  constexpr int n = 83, count = 130, rows = count*5;
  std::vector<Block> blocks(count);
  Matrix big = Matrix::Zero(rows+n,n);
  Vector rhs = Vector::Zero(rows+n), data(count*8*32), solution(n);
  const Vector damping = Vector::LinSpaced(n,.01,.2);
  big.bottomRows(n).diagonal() = damping;
  for (int i = 0; i < count; ++i) {
    auto& b = blocks[i];
    b.row = i*5;
    b.point = i%2 ? -1 : 0;
    b.tile = {size_t(i*8*32),5+b.skip(),32};
    for (int j = 0; j < i%23; ++j) b.columns.push_back((i*11+j*17)%n);
    auto a = b.view(data.data());
    a.setRandom();
    rhs.segment<5>(b.row) = a.col(b.rhs()).tail<5>();
    for (int j = 0; j < int(b.columns.size()); ++j)
      big.col(b.columns[j]).segment<5>(b.row) = a.col(b.skip()+j).tail<5>();
  }
  Vector expected = big.householderQr().solve(rhs);
  check(!Reduced::useIterative(14000,484,true) && Reduced::useIterative(1000,513,true)
        && Reduced::useIterative(40000,300,false), "QR workspace threshold");
  Reduced solver;
  for (bool global : {false,true}) {
    check(solver.solve(blocks,count,rows,data.data(),damping,global,solution), "reduced solve");
    check(solution.isApprox(expected,global ? 1.e-5 : 1.e-11), "wrong reduced solution");
  }
}

void marginal() {
  for (int n : {6,12}) {
    Marginalization prior(n);
    Matrix H = Matrix::Zero(n,n);
    Vector g = Vector::Zero(n);
    prior.begin(0);
    prior.eliminate(1.);
    for (int k = 0; k < 40; ++k) {
      Matrix a = Matrix::Random(8,n+4);
      if (k%4 == 0) a.col(2).setZero();
      prior.begin(4);
      for (int i = 0; i < 8; i += 2) {
        Marginalization::PoseJac ext = Marginalization::PoseJac::Zero();
        if (n == 12) ext = a.block<2,6>(i,9);
        prior.add(a.block<2,3>(i,0),a.block<2,6>(i,3),a.col(n+3).segment<2>(i),
                  6,n == 12 ? &ext : nullptr);
      }
      prior.eliminate(k%8 == 0 ? 1. : 5.);
      if (k%8 == 0) continue;
      const int rank = k%4 == 0 ? 2 : 3;
      auto point = a.leftCols(rank);
      Matrix projected = a.rightCols(n+1) - point * point.householderQr().solve(a.rightCols(n+1));
      H += projected.leftCols(n).transpose()*projected.leftCols(n);
      g += projected.leftCols(n).transpose()*projected.col(n);
    }
    prior.finish();
    check((prior.J.transpose()*prior.J).isApprox(H,1.e-10), "prior Hessian mismatch");
    check((H * prior.delta).isApprox(g,1.e-10), "prior gradient mismatch");
  }
}

struct Pair {
  template<class T> bool operator()(const T* a, const T* b, const T* state, T* r) const {
    for (int i = 0; i < 3; ++i) {
      r[i] = a[i] - T(i+1);
      r[3+i] = b[i] - a[i] - T(2);
    }
    r[6] = state[0] + b[0] - T(8);
    r[7] = state[1] - T(13);
    return true;
  }
};
struct Abort final : ::ceres::IterationCallback {
  ::ceres::CallbackReturnType operator()(const ::ceres::IterationSummary&) override {
    return ::ceres::SOLVER_ABORT;
  }
};
void nonlinear(const char* mode, bool global) {
  setenv(global ? "OKVIS_ROOT_GLOBAL" : "OKVIS_ROOT_BA",mode,1);
  ::ceres::Problem graph;
  double a[] = {0,0,0,1}, b[] = {0,0,0,1}, state[] = {1,7};
  graph.AddResidualBlock(new ::ceres::AutoDiffCostFunction<Pair,8,4,4,2>(new Pair),
                         new ::ceres::CauchyLoss(1.),a,b,state);
  auto* point = new okvis::ceres::HomogeneousPointManifold;
  graph.SetManifold(a,point);
  graph.SetManifold(b,point);
  graph.SetManifold(state,new ::ceres::SubsetManifold(2,{1}));
  Solver solver;
  ::ceres::Solver::Summary summary;
  ::ceres::Solver::Options options;
  if (!global) {
    options.trust_region_strategy_type = ::ceres::DOGLEG;
    options.initial_trust_region_radius = .05;
  }
  Abort abort;
  options.callbacks.push_back(&abort);
  check(solver.solve(graph,options,global,summary) && !summary.IsSolutionUsable(), "ignored abort");
  check(a[0] == 0 && b[1] == 0 && state[0] == 1, "partial commit");
  options.callbacks.clear();
  options.function_tolerance = 1.e-14;
  check(solver.solve(graph,options,global,summary) && summary.IsSolutionUsable(), "solver failure");
  check(summary.final_cost < summary.initial_cost && std::abs(state[0]-5)<1.e-5 &&
        state[1] == 7 && a[3] == 1 && b[3] == 1 && std::abs(b[2]-5)<1.e-5,
        "coupled landmark or manifold mismatch");
  graph.SetParameterLowerBound(a,0,0.);
  check(!solver.solve(graph,options,global,summary), "unsupported bounds silently ignored");
}

#ifdef OKVIS_ROOT_CUDA
void project() {
  using Camera = okvis::cameras::PinholeCamera<okvis::cameras::RadialTangentialDistortion>;
  auto camera = std::make_shared<Camera>(960,800,400,420,475,390,
      okvis::cameras::RadialTangentialDistortion(-.08,.09,-.012,.016));
  Eigen::Matrix2d info;
  info << 2,.2,.2,3;
  okvis::ceres::ReprojectionError<Camera> error(camera,0,{460,398},info);
  Observation o{{.2,-.3,.25,.05,.02,.03,.997},{.12,.8,4.,1.},
                {.12,-.08,.13,.01,-.1,.05,.992},{400,420,475,390,-.08,.09,-.012,.016},{460,398},{}};
  Eigen::Map<Eigen::Matrix<double,2,2,Eigen::RowMajor>>(o.weight) = error.squareRootInformation();
  Device device;
  for (double w : {1., -1., 0.}) {
    o.point[3] = w;
    Projection expected{}, got{};
    double a[14], b[8], c[14];
    double* ambient[] = {a,b,c};
    double* minimal[] = {expected.pose,expected.point,expected.extrinsics};
    const double* x[] = {o.pose,o.point,o.extrinsics};
    check(error.EvaluateWithMinimalJacobians(x,expected.residual,ambient,minimal),"reference projection");
    check(device.project(&o,&got,1),"CUDA projection failed");
    auto compare = [](const double* x, const double* y, int n) {
      check(Eigen::Map<const Vector>(x,n).isApprox(Eigen::Map<const Vector>(y,n),1.e-11),
            "CUDA projection mismatch");
    };
    compare(expected.residual,got.residual,2);
    compare(expected.pose,got.pose,12);
    compare(expected.point,got.point,6);
    compare(expected.extrinsics,got.extrinsics,12);
  }
}
#endif
}  // namespace

int main() {
  reducedSystem();
  marginal();
  tiles<float>(false);
  tiles<double>(false);
  for (bool global : {false,true}) {
    nonlinear("native",global);
    nonlinear("native-fp32",global);
  }
#ifdef OKVIS_ROOT_CUDA
  int count = 0;
  if (cudaGetDeviceCount(&count) == cudaSuccess && count) {
    project();
    tiles<float>(true);
    tiles<double>(true);
    nonlinear("cuda",true);
    nonlinear("cuda-fp32",false);
    std::cout << "CUDA projection and both QR precisions passed\n";
  } else std::cout << "No CUDA device, skipped GPU tests\n";
#endif
  std::cout << "Root BA checks passed\n";
}
