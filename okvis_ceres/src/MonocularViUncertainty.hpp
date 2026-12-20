// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <okvis/MonocularViRefinement.hpp>
#include <Eigen/Core>
#include <vector>

namespace okvis {

// Whitened Jacobian after landmark elimination. Each state has tangent order
// [world translation, rotation, velocity, gyro bias, accelerometer bias].
MonocularViUncertainty localViUncertainty(Eigen::MatrixXd jacobian,
                                         const std::vector<Eigen::Vector3d>& positions);

}  // namespace okvis
