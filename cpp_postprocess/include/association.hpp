// association.hpp -- Hungarian algorithm (Jonker-Volgenant style, O(n^3))
// for optimal one-to-one assignment between tracks and detections.
#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace pp {

struct Assignment {
  // For each row (track) i, assignment[i] = matched column (detection), or -1.
  std::vector<int> row_to_col;
  double total_cost = 0.0;
};

// Solve rectangular assignment (rows <= cols expected) by minimizing total cost.
// Implements the classic Hungarian algorithm for square matrices via padding.
inline Assignment hungarian(const Eigen::MatrixXd& cost) {
  const int rows = cost.rows();
  const int cols = cost.cols();
  const int n = std::max(rows, cols);
  const double INF = std::numeric_limits<double>::infinity();

  Eigen::MatrixXd a = Eigen::MatrixXd::Constant(n, n, INF);
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < cols; ++j)
      a(i, j) = cost(i, j);
  // Pad with a large but finite cost so dummy columns are never preferred
  // over real matches unless unavoidable.
  double big = 0.0;
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < cols; ++j)
      if (std::isfinite(a(i, j))) big = std::max(big, std::abs(a(i, j)));
  big = big * 100.0 + 1.0;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (!std::isfinite(a(i, j))) a(i, j) = big;

  std::vector<double> u(n + 1, 0.0), v(n + 1, 0.0);
  std::vector<int> p(n + 1, 0), way(n + 1, 0);

  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(n + 1, INF);
    std::vector<char> used(n + 1, false);
    do {
      used[j0] = true;
      int i0 = p[j0], j1 = -1;
      double delta = INF;
      for (int j = 1; j <= n; ++j) {
        if (used[j]) continue;
        double cur = a(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (int j = 0; j <= n; ++j) {
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
        else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] != 0);
    do {
      int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 != 0);
  }

  Assignment out;
  out.row_to_col.assign(rows, -1);
  Eigen::MatrixXd col_of(1, n);
  for (int j = 1; j <= n; ++j) {
    if (p[j] > 0 && p[j] <= rows && j <= cols) {
      out.row_to_col[p[j] - 1] = j - 1;
    }
  }
  for (int i = 0; i < rows; ++i) {
    int j = out.row_to_col[i];
    if (j >= 0 && j < cols) out.total_cost += cost(i, j);
  }
  return out;
}

// Chi-square gate for 2D Mahalanobis distance (95% -> 5.99, 99% -> 9.21).
inline bool gate(double mahal2, double threshold = 9.21) {
  return mahal2 <= threshold;
}

}  // namespace pp
