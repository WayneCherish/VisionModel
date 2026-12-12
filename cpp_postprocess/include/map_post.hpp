// map_post.hpp -- static map element post-processing (numpy-free, C++ native)
#pragma once
#include "types.hpp"
#include <cmath>
#include <vector>

namespace pp {

class MapPostProcessor {
 public:
  MapPostProcessor(double dedup_dist = 1.5, double simplify_tol = 0.2)
      : dedup_dist_(dedup_dist), simplify_tol_(simplify_tol) {}

  // Symmetric chamfer distance between two polylines (world frame).
  static double chamfer(const Eigen::MatrixX2f& a, const Eigen::MatrixX2f& b) {
    if (a.rows() == 0 || b.rows() == 0) return 1e18;
    double sa = 0.0;
    for (int i = 0; i < a.rows(); ++i)
      sa += (b.rowwise() - a.row(i)).rowwise().squaredNorm().minCoeff();
    double sb = 0.0;
    for (int j = 0; j < b.rows(); ++j)
      sb += (a.rowwise() - b.row(j)).rowwise().squaredNorm().minCoeff();
    return 0.5 * (sa / a.rows() + sb / b.rows());
  }

  // Ramer-Douglas-Peucker simplification.
  static Eigen::MatrixX2f simplify(const Eigen::MatrixX2f& p, double tol) {
    if (p.rows() <= 2) return p;
    std::vector<char> keep(p.rows(), false);
    keep.front() = keep.back() = true;
    rdp(p, 0, p.rows() - 1, tol, keep);
    std::vector<int> idx;
    for (int i = 0; i < p.rows(); ++i)
      if (keep[i]) idx.push_back(i);
    Eigen::MatrixX2f out(idx.size(), 2);
    for (size_t k = 0; k < idx.size(); ++k) out.row(k) = p.row(idx[k]);
    return out;
  }

  // Geometric dedup: drop elements whose chamfer to an already-kept element is small.
  std::vector<Detection> dedup(const std::vector<Detection>& in) const {
    std::vector<Detection> out;
    for (const auto& d : in) {
      bool dup = false;
      for (const auto& k : out) {
        if (k.label != d.label) continue;
        if (chamfer(k.pts_world, d.pts_world) < dedup_dist_) { dup = true; break; }
      }
      if (!dup) out.push_back(d);
    }
    return out;
  }

 private:
  static void rdp(const Eigen::MatrixX2f& p, int first, int last, double tol,
                  std::vector<char>& keep) {
    if (last <= first + 1) return;
    Eigen::Vector2f a = p.row(first), b = p.row(last);
    Eigen::Vector2f line = b - a;
    double norm = line.norm();
    int worst = -1;
    double dmax = 0.0;
    if (norm < 1e-9) {
      for (int i = first + 1; i < last; ++i) {
        double d = (p.row(i).transpose() - a).norm();
        if (d > dmax) { dmax = d; worst = i; }
      }
    } else {
      for (int i = first + 1; i < last; ++i) {
        double t = (p.row(i).transpose() - a).dot(line) / (norm * norm);
        t = std::max(0.0, std::min(1.0, t));
        double d = (p.row(i).transpose() - (a + t * line)).norm();
        if (d > dmax) { dmax = d; worst = i; }
      }
    }
    if (dmax > tol && worst >= 0) {
      keep[worst] = true;
      rdp(p, first, worst, tol, keep);
      rdp(p, worst, last, tol, keep);
    }
  }

  double dedup_dist_, simplify_tol_;
};

}  // namespace pp
