// SPDX-License-Identifier: BSD-3-Clause
#include "Solver.hpp"
#include "Reduced.hpp"
#include <okvis/cameras/PinholeCamera.hpp>
#include <okvis/cameras/RadialTangentialDistortion.hpp>
#include <okvis/ceres/HomogeneousPointLocalParameterization.hpp>
#include <okvis/ceres/ReprojectionError.hpp>
#include <ceres/loss_function.h>
#include <glog/logging.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <unordered_map>

namespace okvis::root {
namespace {
using Clock = std::chrono::steady_clock;
using Options = ::ceres::Solver::Options;
using Summary = ::ceres::Solver::Summary;
using Camera = cameras::PinholeCamera<cameras::RadialTangentialDistortion>;
using RadTan = ceres::ReprojectionError<Camera>;
double elapsed(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }
std::string_view mode(bool global) {
  auto key = std::getenv(global ? "OKVIS_ROOT_GLOBAL" : "OKVIS_ROOT_BA");
  return key ? key : "";
}

struct Parameter {
  double* original;
  const ::ceres::Manifold* manifold;
  int ambient, tangent, value, lift, step = -1, block = -1;
  bool landmark = false;
};
struct Link {
  int param, column = 0;
};
struct Factor {
  const ::ceres::CostFunction* cost;
  const ::ceres::LossFunction* loss;
  int first, count, rows, block = -1, row = 0, projection = -1;
  const ceres::ReprojectionError2dBase* visual = nullptr;
};
}  // namespace

// All growing arrays belong to the graph, not the short-lived tracking thread.
struct Solver::Impl {
  std::vector<Parameter> params;
  std::vector<Factor> factors;
  std::vector<Link> links;
  std::vector<Block> blocks;
  std::vector<Tile> tiles;
  std::vector<double*> pointers, arguments, jacobians;
  std::vector<const double*> inputs;
  std::vector<::ceres::ResidualBlockId> residuals;
  std::unordered_map<double*, int> index;
  std::vector<Observation> observations;
  std::vector<Projection> projections;
#ifdef OKVIS_ROOT_CUDA
  std::unique_ptr<Device> device;
#endif
  std::vector<float> fp32;
  std::vector<double> storage;
  Vector values, trial, lifts, residual, scratch, gradient, diagonal, damping, step;
  Vector scaling, direction, gather, product;
  Timings timings;
  Reduced reduced;
  int count = 0, retained = 0, rows = 0, threads = 1;
  bool mixed = false, cuda = false;
  size_t pointElements = 0;
  int addBlock(int point) {
    if (count == int(blocks.size())) blocks.emplace_back();
    auto& b = blocks[count];
    b.point = point;
    b.columns.clear();
    b.tile.rows = b.skip();
    return count++;
  }
  bool prepare(::ceres::Problem& graph, Summary& s);
  bool evaluate(const Vector& x, bool linearize, double& cost);
  double modelSquaredNorm(const Vector& x, double lambda);
  double restrictStep(double radius, double lambda);
  bool linearSolve(double lambda, bool iterative);
  bool minimize(const Options& options, bool global, Summary& summary, Clock::time_point start);
};

bool Solver::Impl::prepare(::ceres::Problem& graph, Summary& s) {
  graph.GetParameterBlocks(&pointers);
  graph.GetResidualBlocks(&residuals);
  s.num_parameter_blocks = graph.NumParameterBlocks();
  s.num_parameters = graph.NumParameters();
  s.num_residual_blocks = graph.NumResidualBlocks();
  s.num_residuals = graph.NumResiduals();
  s.num_parameters_reduced = s.num_parameter_blocks_reduced = s.num_effective_parameters = 0;
  params.clear();
  index.clear();
  index.reserve(pointers.size());
  int ambient = 0, lift = 0;
  for (auto* ptr : pointers) {
    const auto* manifold = graph.GetManifold(ptr);
    const int n = graph.ParameterBlockSize(ptr), d = graph.ParameterBlockTangentSize(ptr);
    s.num_effective_parameters += d;
    const int active = graph.IsParameterBlockConstant(ptr) ? 0 : d;
    Parameter p{ptr, manifold, n, active, ambient, lift};
    if (active) {
      for (int k = 0; k < n; ++k) {
        if (graph.GetParameterLowerBound(ptr,k) > -std::numeric_limits<double>::max() ||
            graph.GetParameterUpperBound(ptr,k) < std::numeric_limits<double>::max()) return false;
      }
      p.landmark = dynamic_cast<const ceres::HomogeneousPointManifold*>(manifold) != nullptr;
      ++s.num_parameter_blocks_reduced;
      s.num_parameters_reduced += n;
      if (manifold) lift += n*d;
    }
    ambient += n;
    index.emplace(ptr, int(params.size()));
    params.push_back(p);
  }
  values.resize(ambient);
  trial.resize(ambient);
  lifts.resize(lift);
  for (const auto& p : params) std::copy_n(p.original, p.ambient, values.data()+p.value);
  links.clear();
  factors.clear();
  observations.clear();
  int maxRows = 0, maxArguments = 0, maxScratch = 0;
  std::unordered_map<const Camera*, Eigen::VectorXd> cameras;
  // Import topology once. If a depth-order factor couples points, keep all
  // but one in the state system so no inter-landmark term can be lost.
  for (auto id : residuals) {
    graph.GetParameterBlocksForResidualBlock(id, &arguments);
    auto* cost = graph.GetCostFunctionForResidualBlock(id);
    Factor f{cost, graph.GetLossFunctionForResidualBlock(id), int(links.size()),
             int(arguments.size()), cost->num_residuals()};
    int cols = 0;
    bool seen = false;
    for (auto* ptr : arguments) {
      const int idx = index.at(ptr);
      auto& p = params[idx];
      if (p.landmark) {
        if (seen) p.landmark = false;
        seen = true;
      }
      if (p.tangent) cols += p.ambient;
      links.push_back({idx});
    }
    if (!cols) {
      links.resize(f.first);
      continue;  // constant offset does not influence step acceptance
    }
    f.visual = dynamic_cast<const ceres::ReprojectionError2dBase*>(cost);
    if (f.visual) {
      for (int j = 0; j < 3; ++j) {
        const auto& p = params[links[f.first+j].param];
        if (p.tangent && (j == 1 ?
            !dynamic_cast<const ceres::HomogeneousPointManifold*>(p.manifold) :
            !dynamic_cast<const ceres::PoseManifold*>(p.manifold))) f.visual = nullptr;
      }
    }
    if (cuda && f.visual) {
      if (auto* error = dynamic_cast<const RadTan*>(cost)) {
        auto& intrinsics = cameras[&error->geometry()];
        if (!intrinsics.size()) error->geometry().getIntrinsics(intrinsics);
        if (intrinsics.size() != 8) return false;
        f.projection = int(observations.size());
        auto& o = observations.emplace_back();
        std::copy_n(intrinsics.data(), 8, o.camera);
        std::copy_n(error->measurement().data(), 2, o.measurement);
        Eigen::Map<Eigen::Matrix<double,2,2,Eigen::RowMajor>>(o.weight) =
            error->squareRootInformation();
      }
    }
    maxRows = std::max(maxRows, f.rows);
    maxArguments = std::max(maxArguments, f.count);
    maxScratch = std::max(maxScratch, cols*f.rows);
    factors.push_back(f);
  }
  scratch.resize(maxScratch);
  inputs.resize(maxArguments);
  jacobians.resize(maxArguments);
  residual.resize(maxRows);
  projections.resize(observations.size());
  count = retained = rows = 0;
  for (auto& p : params) {
    if (!p.tangent) continue;
    if (p.landmark) p.block = addBlock(int(&p-params.data()));
    else {
      p.step = retained;
      retained += p.tangent;
    }
  }
  const int points = count;
  for (int i = 0; i < points; ++i) params[blocks[i].point].step = retained+3*i;
  for (auto& f : factors) {
    for (int j = 0; j < f.count; ++j) {
      auto& p = params[links[f.first+j].param];
      if (p.landmark) f.block = p.block;
    }
    if (f.block < 0) f.block = addBlock(-1);
    auto& b = blocks[f.block];
    f.row = b.tile.rows;
    b.tile.rows += f.rows;
    for (int j = 0; j < f.count; ++j) {
      auto& link = links[f.first+j];
      auto& p = params[link.param];
      if (!p.tangent || p.landmark) continue;
      auto it = std::find(b.columns.begin(), b.columns.end(), p.step);
      link.column = b.skip() + int(it - b.columns.begin());
      if (it == b.columns.end())
        for (int k = 0; k < p.tangent; ++k) b.columns.push_back(p.step+k);
    }
  }
  size_t elements = 0;
  tiles.clear();
  pointElements = 0;
  for (int i = 0; i < count; ++i) {
    auto& b = blocks[i];
    b.row = rows;
    rows += b.rows();
    b.tile.stride = (b.rhs()+8) & ~7;
    b.tile.offset = elements;
    elements += size_t(b.tile.rows)*b.tile.stride;
    if (b.point >= 0) {
      tiles.push_back(b.tile);
      pointElements = elements;
    }
  }
  // Guard pathological very long tracks before allocating their local tiles.
  if (!rows || elements > (size_t(1)<<27)) return false;
  storage.resize(elements);
  if (mixed) fp32.resize(pointElements);
  const int dim = retained + points*3;
  diagonal.resize(dim);
  gradient.resize(dim);
  step.resize(dim);
  damping.resize(retained);
  s.num_effective_parameters_reduced = dim;
  s.num_residual_blocks_reduced = int(factors.size());
  s.num_residuals_reduced = rows;
  return true;
}

bool Solver::Impl::evaluate(const Vector& x, bool linearize, double& cost) {
  cost = 0;
  if (linearize) {
    std::fill(storage.begin(), storage.end(), 0.);
    gradient.setZero();
    diagonal.setZero();
    for (const auto& p : params)
      if (p.tangent && p.manifold &&
          !p.manifold->PlusJacobian(x.data()+p.value, lifts.data()+p.lift)) return false;
#ifdef OKVIS_ROOT_CUDA
    if (!observations.empty()) {
      const auto gpuStart = Clock::now();
      for (const auto& f : factors) {
        if (f.projection < 0) continue;
        auto& o = observations[f.projection];
        const auto ptr = [&](int j) { return x.data()+params[links[f.first+j].param].value; };
        std::copy_n(ptr(0), 7, o.pose);
        std::copy_n(ptr(1), 4, o.point);
        std::copy_n(ptr(2), 7, o.extrinsics);
      }
      if (!device->project(observations.data(), projections.data(), observations.size())) return false;
      timings.cudaProjection += elapsed(gpuStart);
    }
#endif
  }
  for (const auto& f : factors) {
    auto r = residual.head(f.rows);
    const auto& b = blocks[f.block];
    const auto* args = links.data()+f.first;
    int used = 0;
    if (!linearize || f.projection < 0) {
      for (int i = 0; i < f.count; ++i) {
        const auto& p = params[args[i].param];
        inputs[i] = x.data()+p.value;
        if (linearize) {
          jacobians[i] = p.tangent ? scratch.data()+used : nullptr;
          if (p.tangent) used += f.rows*p.ambient;
        }
      }
    }
    Projection cpu;
    const Projection* proj = nullptr;
    if (linearize && f.visual) {
      if (f.projection >= 0) proj = &projections[f.projection];
      else {
        double* minimal[] = {cpu.pose, cpu.point, cpu.extrinsics};
        if (!f.visual->EvaluateWithMinimalJacobians(inputs.data(), cpu.residual,
                                                   jacobians.data(), minimal)) return false;
        proj = &cpu;
      }
      r = Eigen::Map<const Eigen::Vector2d>(proj->residual);
    } else if (!f.cost->Evaluate(inputs.data(), r.data(), linearize ? jacobians.data() : nullptr)) {
      return false;
    }
    const double squared = r.squaredNorm();
    double rho[] = {squared, 1., 0.};
    if (f.loss) f.loss->Evaluate(squared, rho);
    if (!std::isfinite(squared) || !std::isfinite(rho[0]) || rho[1] < 0.) return false;
    cost += .5*rho[0];
    if (!linearize || !rho[1]) continue;
    const double weight = std::sqrt(rho[1]);
    const double correction = rho[2] > 0 ? std::sqrt(1.+2.*squared*rho[2]/rho[1]) : 1.;
    auto mat = b.view(storage.data());
    auto rhs = mat.col(b.rhs()).segment(f.row, f.rows);
    rhs = (-weight / correction)*r;
    for (int i = 0; i < f.count; ++i) {
      const auto& p = params[args[i].param];
      if (!p.tangent) continue;
      auto J = mat.block(f.row, args[i].column, f.rows, p.tangent);
      if (proj) {
        if (i == 1)
          J = Eigen::Map<const Eigen::Matrix<double,2,3,Eigen::RowMajor>>(proj->point);
        else
          J = Eigen::Map<const Eigen::Matrix<double,2,6,Eigen::RowMajor>>(
              i ? proj->extrinsics : proj->pose);
      } else {
        const Eigen::Map<const Matrix> ambient(jacobians[i], f.rows, p.ambient);
        if (p.manifold)
          J.noalias() = ambient * Eigen::Map<const Matrix>(
              lifts.data()+p.lift, p.ambient, p.tangent);
        else J = ambient;
      }
      for (int k = 0; k < p.tangent; ++k) {
        auto col = J.col(k);
        if (correction != 1. && squared)
          col += ((correction-1.)*r.dot(col)/squared)*r;
        col *= weight;
        diagonal[p.step+k] += col.squaredNorm();
        gradient[p.step+k] += col.dot(rhs);  // -J^T r
      }
    }
  }
  return std::isfinite(cost) && (!linearize || (diagonal.allFinite() && gradient.allFinite()));
}

bool Solver::Impl::linearSolve(double lambda, bool iterative) {
  const auto qrStart = Clock::now();
  for (int i = 0; i < int(tiles.size()); ++i) {
    const auto& b = blocks[i];
    const int start = params[b.point].step;
    b.view(storage.data()).topLeftCorner<3,3>().diagonal() =
        (lambda * diagonal.segment<3>(start).array()).sqrt();
  }
  auto qr = [&](auto* data) {
#ifdef OKVIS_ROOT_CUDA
    if (cuda) return device->eliminate(tiles.data(), tiles.size(), data, pointElements);
#endif
    eliminate(tiles.data(), int(tiles.size()), data, threads);
    return true;
  };
  if (mixed) {
    Eigen::Map<Eigen::VectorXf> points(fp32.data(), pointElements);
    Eigen::Map<Vector> original(storage.data(), pointElements);
    points = original.cast<float>();
    if (!qr(fp32.data()) || !points.allFinite()) return false;
    original = points.cast<double>();
  } else if (!qr(storage.data())) return false;
  timings.landmarkQr += elapsed(qrStart);
  const auto stateStart = Clock::now();
  damping = (lambda * diagonal.head(retained).array()).sqrt();
  if (!reduced.solve(blocks, count, rows, storage.data(), damping, iterative, step)) return false;
  timings.reducedSolve += elapsed(stateStart);
  const auto backStart = Clock::now();
  // Each triangular solve only touches the visible state columns.
  for (int i = 0; i < int(tiles.size()); ++i) {
    const auto& b = blocks[i];
    const auto mat = b.view(storage.data());
    Eigen::Vector3d rhs = mat.col(b.rhs()).head<3>();
    for (int j = 0; j < int(b.columns.size()); ++j)
      rhs -= step[b.columns[j]] * mat.col(3+j).head<3>();
    step.segment<3>(params[b.point].step) =
        mat.topLeftCorner<3,3>().triangularView<Eigen::Upper>().solve(rhs);
  }
  timings.backSubstitution += elapsed(backStart);
  return step.allFinite();
}

// Orthogonal elimination preserves the squared norm of J*x. Subtract
// the three synthetic regularization rows per point after applying Q.
double Solver::Impl::modelSquaredNorm(const Vector& x, double lambda) {
  double norm = 0.;
  for (int i = 0; i < count; ++i) {
    const auto& b = blocks[i];
    if (!b.rhs()) continue;
    if (gather.size() < b.rhs()) gather.resize(b.rhs());
    if (product.size() < b.tile.rows) product.resize(b.tile.rows);
    if (b.point >= 0) gather.head<3>() = x.segment<3>(params[b.point].step);
    for (int j = 0; j < int(b.columns.size()); ++j)
      gather[b.skip()+j] = x[b.columns[j]];
    auto y = product.head(b.tile.rows);
    y.noalias() = b.view(storage.data()).leftCols(b.rhs()) * gather.head(b.rhs());
    norm += y.squaredNorm();
  }
  const int points = x.size()-retained;
  return norm - lambda * (x.tail(points).array().square()*diagonal.tail(points).array()).sum();
}

// Traditional dogleg in the metric D^2 = diag(J^T J). The full step is
// usually inside the trust region; only form the Cauchy point when needed.
double Solver::Impl::restrictStep(double radius, double lambda) {
  direction = gradient.array()/diagonal.array();
  const double norm2 = gradient.dot(direction);
  const double alpha = norm2 / modelSquaredNorm(direction,lambda);
  if (alpha*std::sqrt(norm2) >= radius) {
    step = direction * (radius/std::sqrt(norm2));
  } else {
    direction *= alpha;
    step -= direction;
    const double a = (diagonal.array()*step.array().square()).sum();
    const double b = (diagonal.array()*step.array()*direction.array()).sum();
    const double c = radius*radius - alpha*alpha*norm2;
    const double d = std::sqrt(b*b + a*c);
    const double t = b > 0 ? c/(d+b) : (d-b)/a;
    step = direction + t * step;
  }
  return step.dot(gradient) - .5*modelSquaredNorm(step,lambda);
}

bool Solver::Impl::minimize(const Options& options, bool global, Summary& s, Clock::time_point start) {
  s.num_successful_steps = s.num_unsuccessful_steps = s.num_linear_solves = 0;
  s.num_residual_evaluations = s.num_jacobian_evaluations = 0;
  s.residual_evaluation_time_in_seconds = s.jacobian_evaluation_time_in_seconds =
      s.linear_solver_time_in_seconds = 0.;
  s.termination_type = ::ceres::NO_CONVERGENCE;
  const bool iterative = Reduced::useIterative(rows, retained, global);
  const bool dogleg = !iterative && options.trust_region_strategy_type == ::ceres::DOGLEG;
  s.trust_region_strategy_type = dogleg ? ::ceres::DOGLEG : ::ceres::LEVENBERG_MARQUARDT;
  double radius = options.initial_trust_region_radius;
  double lambda = dogleg ? 1.e-8 : 1./radius, increase = 2.;
  for (int k = 1; k <= options.max_num_iterations; ++k) {
    const auto iteration = Clock::now();
    double cost;
    if (!evaluate(values, true, cost)) {
      s.message = "linearization failed";
      return false;
    }
    if (k == 1) s.initial_cost = s.final_cost = cost;
    ++s.num_jacobian_evaluations;
    s.jacobian_evaluation_time_in_seconds += elapsed(iteration);
    ::ceres::IterationSummary it;
    it.iteration = k;
    it.gradient_max_norm = gradient.lpNorm<Eigen::Infinity>();
    it.gradient_norm = gradient.norm();
    if (it.gradient_max_norm <= options.gradient_tolerance) {
      s.termination_type = ::ceres::CONVERGENCE;
      break;
    }
    // Equivalent to clamping after initial Jacobi scaling, in original units.
    if (k == 1) {
      scaling.setOnes(diagonal.size());
      if (options.jacobi_scaling) scaling = (1.+diagonal.array().sqrt()).square();
    }
    diagonal = diagonal.cwiseMax(options.min_lm_diagonal*scaling)
                       .cwiseMin(options.max_lm_diagonal*scaling);
    const auto linear = Clock::now();
    if (!linearSolve(lambda, iterative)) {
      s.message = "landmark QR, reduced solve or back substitution failed";
      return false;
    }
    it.step_solver_time_in_seconds = elapsed(linear);
    it.linear_solver_iterations = reduced.iterative ? reduced.iterations : 1;
    s.linear_solver_time_in_seconds += it.step_solver_time_in_seconds;
    ++s.num_linear_solves;
    const double weightedNorm = std::sqrt((diagonal.array()*step.array().square()).sum());
    double predicted = .5 * (step.dot(gradient) + lambda*weightedNorm*weightedNorm);
    if (dogleg && weightedNorm > radius) predicted = restrictStep(radius,lambda);
    else if (reduced.iterative) predicted = step.dot(gradient)-.5*modelSquaredNorm(step,lambda);
    double activeNorm = 0;
    trial = values;
    for (const auto& p : params) {
      if (!p.tangent) continue;
      activeNorm += values.segment(p.value,p.ambient).squaredNorm();
      if (p.manifold) {
        if (!p.manifold->Plus(values.data()+p.value, step.data()+p.step, trial.data()+p.value))
          return false;
      } else trial.segment(p.value,p.ambient) += step.segment(p.step,p.tangent);
    }
    it.step_norm = (trial-values).norm();
    const auto check = Clock::now();
    double candidate = 0;
    // Trial acceptance uses the original double-precision graph costs, also
    // in CUDA and mixed modes. Rejected steps never reach the graph.
    it.step_is_valid = predicted > 0. && trial.allFinite() && evaluate(trial, false, candidate);
    s.residual_evaluation_time_in_seconds += elapsed(check);
    ++s.num_residual_evaluations;
    it.cost_change = it.step_is_valid ? cost - candidate : 0.;
    it.relative_decrease = it.step_is_valid ? it.cost_change / predicted : 0.;
    if (it.step_is_valid && ((s.num_successful_steps > 0 && it.step_norm <=
            options.parameter_tolerance*(std::sqrt(activeNorm)+options.parameter_tolerance)) ||
        std::abs(it.cost_change) <= options.function_tolerance*cost)) {
      s.termination_type = ::ceres::CONVERGENCE;
      break;
    }
    it.step_is_successful = it.step_is_valid && it.relative_decrease > options.min_relative_decrease;
    if (it.step_is_successful) {
      values.swap(trial);
      ++s.num_successful_steps;
      s.final_cost = candidate;
      if (dogleg) {
        if (it.relative_decrease < .25) radius *= .5;
        if (it.relative_decrease > .75) radius = std::max(radius,3.*std::min(radius,weightedNorm));
      } else {
        lambda *= std::max(1./3., 1.-std::pow(2.*it.relative_decrease-1.,3));
        lambda = std::max(lambda, 1./options.max_trust_region_radius);
        increase = 2.;
      }
    } else {
      ++s.num_unsuccessful_steps;
      if (dogleg) radius *= .5;
      else {
        lambda *= increase;
        increase *= 2.;
      }
    }
    it.cost = s.final_cost;
    it.trust_region_radius = dogleg ? radius : 1./lambda;
    it.iteration_time_in_seconds = elapsed(iteration);
    it.cumulative_time_in_seconds = elapsed(start);
    s.iterations.push_back(it);
    for (auto* callback : options.callbacks) {
      auto result = (*callback)(it);
      if (result == ::ceres::SOLVER_ABORT) {
        s.termination_type = ::ceres::USER_FAILURE;
        return true;
      }
      if (result == ::ceres::SOLVER_TERMINATE_SUCCESSFULLY) {
        s.termination_type = ::ceres::USER_SUCCESS;
        return true;
      }
    }
    if (it.cumulative_time_in_seconds >= options.max_solver_time_in_seconds ||
        it.trust_region_radius < options.min_trust_region_radius) break;
  }
  return s.num_successful_steps > 0 || s.termination_type == ::ceres::CONVERGENCE;
}

Solver::Solver() : impl_(new Impl) {}
Solver::~Solver() = default;
const Solver::Timings& Solver::timings() const { return impl_->timings; }

bool Solver::enabled(bool global) {
  const auto m = mode(global);
  return m == "native" || m == "native-fp32" || m == "cuda" || m == "cuda-fp32";
}

bool Solver::solve(::ceres::Problem& graph, const Options& options, bool global, Summary& s) {
  const auto start = Clock::now();
  auto& w = *impl_;
  w.timings = {};
  const auto m = mode(global);
  s = Summary{};
  s.message = "unsupported options or graph layout";
  if (!enabled(global) || options.max_num_iterations < 1 || options.check_gradients ||
      options.update_state_every_iteration) return false;
  w.cuda = m == "cuda" || m == "cuda-fp32";
  w.mixed = m == "native-fp32" || m == "cuda-fp32";
  if (w.cuda) {
#ifdef OKVIS_ROOT_CUDA
    if (!w.device) w.device = std::make_unique<Device>();
#else
    s.message = "CUDA kernels not built";
    return false;
#endif
  }
  w.threads = options.num_threads;
  if (auto* threads = std::getenv("OKVIS_ROOT_THREADS"))
    w.threads = std::clamp(std::atoi(threads), 1, 32);
  if (!w.prepare(graph, s)) return false;
  s.preprocessor_time_in_seconds = elapsed(start);
  s.num_threads_given = options.num_threads;
  s.num_threads_used = w.cuda ? 1 : w.threads;
  s.message = "no usable trust-region step";
  if (!w.minimize(options, global, s, start)) return false;
  const auto finish = Clock::now();
  if (s.termination_type != ::ceres::USER_FAILURE) {
    if (!std::isfinite(s.final_cost) || s.final_cost > s.initial_cost) return false;
    for (const auto& p : w.params)
      if (p.tangent) std::copy_n(w.values.data()+p.value, p.ambient, p.original);
  }
  s.postprocessor_time_in_seconds = elapsed(finish);
  s.total_time_in_seconds = elapsed(start);
  s.minimizer_time_in_seconds = s.total_time_in_seconds -
      s.postprocessor_time_in_seconds - s.preprocessor_time_in_seconds;
  s.message = "Root BA " + std::string(m) + (s.num_linear_solves == 0 ? " stationary" :
      (w.reduced.iterative ? " LSQR" : " QR")) +
      " points=" + std::to_string(w.tiles.size()) + " states_dof=" + std::to_string(w.retained) +
      " gpu_obs=" + std::to_string(w.observations.size());
  LOG_IF(INFO, global || options.minimizer_progress_to_stdout)
      << (global ? "Global " : "Local ") << s.message
      << " cost=" << s.initial_cost << " -> " << s.final_cost
      << " steps=" << s.num_successful_steps << "/" << s.num_unsuccessful_steps
      << " termination=" << ::ceres::TerminationTypeToString(s.termination_type)
      << " ms=" << 1.e3*s.total_time_in_seconds;
  return true;
}
}  // namespace okvis::root
