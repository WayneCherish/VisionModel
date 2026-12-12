// tracker.hpp -- multi-object tracker: predict -> gate -> Hungarian assign
// -> Kalman update -> track lifecycle (ID allocation, birth/death).
#pragma once
#include "types.hpp"
#include "kalman.hpp"
#include "association.hpp"
#include <limits>
#include <vector>

namespace pp {

class Tracker {
 public:
  Tracker(double dt, double process_noise, double meas_noise,
          int n_init = 3, int max_age = 10, double gate_chi2 = 9.21)
      : kf_(dt, process_noise, meas_noise), n_init_(n_init),
        max_age_(max_age), gate_chi2_(gate_chi2), next_id_(1) {}

  std::vector<TrackedObject> step(const std::vector<Detection>& dets,
                                  double timestamp) {
    // 1) predict all live tracks
    std::vector<int> live;
    for (size_t t = 0; t < tracks_.size(); ++t) {
      if (tracks_[t].state == TrackState::Deleted) continue;
      tracks_[t].belief = kf_.predict(tracks_[t].belief);
      tracks_[t].age++;
      live.push_back(static_cast<int>(t));
    }

    // 2) build cost matrix (Mahalanobis^2) between tracks and detections
    const int R = static_cast<int>(live.size());
    const int C = static_cast<int>(dets.size());
    std::vector<TrackedObject> out;
    if (R == 0 || C == 0) {
      for (int t : live) advanceWithoutDetection(tracks_[t], out);
      if (C > 0) birthAll(dets, timestamp, out);
      return out;
    }

    Eigen::MatrixXd cost(R, C);
    const double BIG = 1e6;
    for (int i = 0; i < R; ++i) {
      for (int j = 0; j < C; ++j) {
        if (tracks_[live[i]].label != dets[j].label) { cost(i, j) = BIG; continue; }
        ObsVec z(dets[j].center(0), dets[j].center(1));
        double m2 = kf_.mahalanobis2(tracks_[live[i]].belief, z);
        cost(i, j) = gate(m2, gate_chi2_) ? m2 : BIG;
      }
    }

    // 3) optimal one-to-one assignment
    Assignment asg = hungarian(cost);
    std::vector<char> det_used(C, false), trk_used(R, false);
    for (int i = 0; i < R; ++i) {
      int j = asg.row_to_col[i];
      if (j >= 0 && j < C && cost(i, j) < BIG) {
        trk_used[i] = det_used[j] = true;
        Track& tr = tracks_[live[i]];
        ObsVec z(dets[j].center(0), dets[j].center(1));
        tr.belief = kf_.update(tr.belief, z);
        tr.hits++;
        tr.misses = 0;
        tr.last_seen = timestamp;
        tr.score = dets[j].score;
        if (tr.hits >= n_init_) tr.state = TrackState::Confirmed;
      }
    }

    // 4) unmatched tracks -> coast / delete
    for (int i = 0; i < R; ++i)
      if (!trk_used[i]) advanceWithoutDetection(tracks_[live[i]], out);

    // 5) unmatched detections -> new tentative tracks (ID allocation)
    for (int j = 0; j < C; ++j)
      if (!det_used[j]) birth(dets[j], timestamp, out);

    // 6) collect output
    for (int t : live) if (tracks_[t].state != TrackState::Deleted) out.push_back(toObject(tracks_[t]));
    return out;
  }

  const std::vector<Track>& tracks() const { return tracks_; }

 private:
  void advanceWithoutDetection(Track& tr, std::vector<TrackedObject>&) {
    tr.misses++;
    if (tr.misses > max_age_ || tr.age > max_age_ + n_init_)
      tr.state = TrackState::Deleted;
  }

  void birth(const Detection& d, double timestamp, std::vector<TrackedObject>&) {
    Track tr;
    tr.id = next_id_++;
    tr.label = d.label;
    tr.state = TrackState::Tentative;
    tr.belief = KalmanFilterCA::init(ObsVec(d.center(0), d.center(1)), timestamp);
    tr.hits = 1;
    tr.last_seen = timestamp;
    tr.score = d.score;
    tracks_.push_back(tr);
  }

  void birthAll(const std::vector<Detection>& dets, double timestamp,
                std::vector<TrackedObject>& out) {
    for (const auto& d : dets) birth(d, timestamp, out);
  }

  static TrackedObject toObject(const Track& tr) {
    TrackedObject o;
    o.id = tr.id;
    o.label = tr.label;
    o.state = tr.state;
    o.position = tr.belief.mu.head<2>();
    o.velocity = tr.belief.mu.segment<2>(2);
    o.acceleration = tr.belief.mu.segment<2>(4);
    o.std_pos << std::sqrt(tr.belief.P(0, 0)), std::sqrt(tr.belief.P(1, 1));
    o.std_vel << std::sqrt(tr.belief.P(2, 2)), std::sqrt(tr.belief.P(3, 3));
    o.std_acc << std::sqrt(tr.belief.P(4, 4)), std::sqrt(tr.belief.P(5, 5));
    o.confidence = tr.score;
    return o;
  }

  KalmanFilterCA kf_;
  int n_init_, max_age_;
  double gate_chi2_;
  int next_id_;
  std::vector<Track> tracks_;
};

}  // namespace pp
