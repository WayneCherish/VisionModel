// parser.hpp -- explicit parsing of model output tensors into structured data.
// This is the "数据解析" layer that runs on the model output back end.
#pragma once
#include "types.hpp"
#include <cmath>

namespace pp {

class ModelParser {
 public:
  ModelParser(float score_thresh = 0.3f, double map_range_x = 15.0,
              double map_range_y = 30.0)
      : score_thresh_(score_thresh), map_range_x_(map_range_x),
        map_range_y_(map_range_y) {}

  // ---- MapTRv2 map element: raw BEV polyline (m0,m1) -> world (x,y) ----
  // CRITICAL axis convention (verified 2026-12-09 in the AR demo):
  //   pts_3d stores (m0, m1) where m0 = lateral (+-15m), m1 = longitudinal (+-30m, + = forward)
  //   ego frame is (x=forward, y=left); m0+ points to ego RIGHT, so y = -m0
  //   => ego = (m1, -m0), then rotate by ego yaw and translate to world.
  Detection parseMapElement(const Eigen::MatrixX2f& pts_bev, int label,
                            float score, const EgoPose& pose) const {
    Detection d;
    d.label = label;
    d.score = score;
    d.timestamp = pose.timestamp;
    const int K = pts_bev.rows();
    d.pts_world.resize(K, 2);
    const double c = std::cos(pose.yaw), s = std::sin(pose.yaw);
    for (int k = 0; k < K; ++k) {
      const double ego_x =  pts_bev(k, 1);   // forward  <- m1
      const double ego_y = -pts_bev(k, 0);   // left     <- -m0
      const double wx = c * ego_x - s * ego_y + pose.x;
      const double wy = s * ego_x + c * ego_y + pose.y;
      d.pts_world(k, 0) = wx;
      d.pts_world(k, 1) = wy;
    }
    d.center = d.pts_world.colwise().mean().hasNaN()
                   ? Eigen::Vector3f::Zero()
                   : Eigen::Vector3f(d.pts_world.col(0).mean(),
                                     d.pts_world.col(1).mean(), 0.0f);
    return d;
  }

  // ---- Dynamic object: ego center (x,y,z) -> world center ----
  Detection parseDynamicObject(const Eigen::Vector3f& center_ego, int label,
                               float score, const EgoPose& pose) const {
    Detection d;
    d.label = label;
    d.score = score;
    d.timestamp = pose.timestamp;
    const double c = std::cos(pose.yaw), s = std::sin(pose.yaw);
    d.center << c * center_ego(0) - s * center_ego(1) + pose.x,
                s * center_ego(0) + c * center_ego(1) + pose.y,
                center_ego(2);
    return d;
  }

  bool keep(float score) const { return score >= score_thresh_; }

 private:
  float score_thresh_;
  double map_range_x_, map_range_y_;
};

}  // namespace pp
