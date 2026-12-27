// SPDX-License-Identifier: BSD-3-Clause
#include "../../external/patches/ceres-solver/landmark_qr.hpp"
#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <iostream>

namespace {
struct Block { int size, position; };
struct Cell { int block_id, position; };
struct Row { Block block; std::vector<Cell> cells; };
struct Structure { std::vector<Block> cols; std::vector<Row> rows; };
}

int main() {
  using namespace okvis::landmark_qr;
  Structure bs{{{3,0},{3,3},{2,6},{3,8}}, {}};
  Rows j = Rows::Zero(16,11);
  std::vector<double> data;
  int offset = 0;
  auto add = [&](int height, std::initializer_list<int> blocks) {
    Row row{{height,offset}, {}};
    for (int id : blocks) {
      const auto col = bs.cols[id];
      const Rows block = Rows::Random(height,col.size);
      j.block(offset,col.position,height,col.size) = block;
      row.cells.push_back({id, int(data.size())});
      data.insert(data.end(),block.data(),block.data()+block.size());
    }
    bs.rows.push_back(row);
    offset += height;
  };
  add(2,{0,2}); add(2,{0,3}); add(2,{0,2,3});
  add(2,{1,3}); add(4,{1,2,3}); add(4,{2,3});
  Eigen::VectorXd b = Eigen::VectorXd::Random(16);
  for (const bool damped : {false,true}) {
    Eigen::VectorXd d = Eigen::VectorXd::Zero(11);
    if (damped) d.setRandom();
    Rows a(27,11);
    a.topRows(16) = j;
    a.bottomRows(11) = d.asDiagonal();
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(27);
    rhs.head(16) = b;
    const Eigen::VectorXd ref = a.colPivHouseholderQr().solve(rhs);
    for (const bool mixed : {false,true}) {
      Reduction qr;
      if (!qr.build(bs,2,11,data.data(),b.data(),damped ? d.data() : nullptr,mixed)) return 1;
      Eigen::VectorXd x(11);
      x.tail(5) = qr.h.llt().solve(qr.g);
      if (!qr.recover(x.data()+6,x.data())) return 2;
      const double error = (ref-x).norm()/ref.norm();
      std::cout << "damping=" << damped << " mixed=" << mixed << " relative error=" << error << '\n';
      if (!(error < (mixed ? 1.e-5 : 1.e-11))) return 3;
    }
  }
  Reduction qr;
  std::fill(data.begin(),data.end(),0.);
  if (qr.build(bs,2,11,data.data(),b.data(),nullptr,false)) return 4;
  return 0;
}
