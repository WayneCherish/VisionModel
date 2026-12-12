// types.hpp -- shared data structures for the perception back end
#pragma once
#include <Eigen/Dense>
#include <cstdint>
#include <string>
#include <vector>

namespace pp {

// ---------- model output (raw tensors) ----------
// MapTRv2 / detector raw output after TRT inference, one frame.
struct RawDetection {
  int label;              // 0 divider, 1 ped_crossing, 2 boundary, 3 centerline (map)
                          // or dynamic class id depending on the model
  float score;
  Eigen::MatrixX2f pts;   // (K,2) polyline for map element; empty for box detection
  Eigen::Vector3f center; // (x,y,z) in ego frame, for dynamic object
};

struct EgoPose {
  double x = 0.0;
  double y = 0.0;
  double yaw = 0.0;       // radians
  double timestamp = 0.0; // seconds
};

// ---------- parsed detection ----------
struct Detection {
  int id = -1;
  int label = -1;
  float score = 0.0f;
  Eigen::Vector3f center;          // world frame, meters
  Eigen::MatrixX2f pts_world;      // world frame polyline (map elements)
  double timestamp = 0.0;
};

// ---------- Kalman filter state ----------
// Constant-acceleration model, 6D: [px, py, vx, vy, ax, ay]
// mu = mean, P = 6x6 covariance. sqrt(P(i,i)) is the std dev of that state.
static constexpr int kStateDim = 6;
using StateVec = Eigen::Matrix<double, kStateDim, 1>;
using StateMat = Eigen::Matrix<double, kStateDim, kStateDim>;
using ObsVec = Eigen::Vector2d;   // we observe position (px,py)
using ObsMat = Eigen::Matrix2d;

struct Belief {
  StateVec mu = StateVec::Zero();
  StateMat P = StateMat::Identity();
  double timestamp = 0.0;
};

// ---------- track ----------
enum class TrackState { Tentative, Confirmed, Deleted };

struct Track {
  int id = -1;
  int label = -1;
  TrackState state = TrackState::Tentative;
  Belief belief;
  int hits = 0;           // consecutive associated detections
  int misses = 0;         // consecutive missed frames
  int age = 0;            // total frames since creation
  double last_seen = 0.0;
  float score = 0.0f;     // latest associated detection score
};

// ---------- output ----------
struct TrackedObject {
  int id;
  int label;
  TrackState state;
  Eigen::Vector2d position;    // world (x,y)
  Eigen::Vector2d velocity;    // world (vx,vy)
  Eigen::Vector2d acceleration;// world (ax,ay)
  Eigen::Vector2d std_pos;     // sqrt of P diag for position
  Eigen::Vector2d std_vel;
  Eigen::Vector2d std_acc;
  double confidence;           // score, optional
};

}  // namespace pp
