// kalman.hpp -- linear Kalman filter, constant-acceleration (CA) model
// State x = [px, py, vx, vy, ax, ay]^T, observation z = [px, py]^T
#pragma once
#include "types.hpp"

namespace pp {

class KalmanFilterCA {
 public:
  KalmanFilterCA(double dt, double process_noise, double meas_noise)
      : dt_(dt), q_(process_noise), r_(meas_noise) {
    // State transition F: constant acceleration
    //   p' = p + v*dt + 0.5*a*dt^2
    //   v' = v + a*dt
    //   a' = a
    F_.setIdentity();
    for (int d = 0; d < 2; ++d) {
      F_(d, d + 2) = dt_;
      F_(d, d + 4) = 0.5 * dt_ * dt_;
      F_(d + 2, d + 4) = dt_;
    }
    // Observation H (2x6): we see position only
    H_.setZero();
    H_(0, 0) = 1.0;
    H_(1, 1) = 1.0;
    R_ = r_ * ObsMat::Identity();

    // Process noise Q from continuous white-noise acceleration (piecewise constant)
    // Standard CA model:
    //   Q_block = q * [[dt^5/20, dt^4/8, dt^3/6],
    //                  [dt^4/8,  dt^3/3, dt^2/2],
    //                  [dt^3/6,  dt^2/2, dt    ]]
    // placed on (px,vx,ax) and (py,vy,ay) blocks.
    Q_.setZero();
    const double dt2 = dt_ * dt_, dt3 = dt2 * dt_, dt4 = dt3 * dt_, dt5 = dt4 * dt_;
    auto put = [&](int o) {
      Q_(o + 0, o + 0) = q_ * dt5 / 20.0;
      Q_(o + 0, o + 2) = Q_(o + 2, o + 0) = q_ * dt4 / 8.0;
      Q_(o + 0, o + 4) = Q_(o + 4, o + 0) = q_ * dt3 / 6.0;
      Q_(o + 2, o + 2) = q_ * dt3 / 3.0;
      Q_(o + 2, o + 4) = Q_(o + 4, o + 2) = q_ * dt2 / 2.0;
      Q_(o + 4, o + 4) = q_ * dt_;
    };
    put(0);  // x channel: indices 0(px),2(vx),4(ax)
    put(1);  // y channel: indices 1(py),3(vy),5(ay)
  }

  // Predict mean and covariance one step.
  Belief predict(const Belief& b) const {
    Belief out;
    out.mu = F_ * b.mu;
    out.P = F_ * b.P * F_.transpose() + Q_;
    out.timestamp = b.timestamp + dt_;
    return out;
  }

  // Update with an observed 2D position. Uses Joseph form for numerical stability.
  Belief update(const Belief& b, const ObsVec& z) const {
    Belief out;
    const ObsVec y = z - H_ * b.mu;                       // innovation
    const ObsMat S = H_ * b.P * H_.transpose() + R_;      // innovation covariance
    using GainMat = Eigen::Matrix<double, kStateDim, 2>;  // 6x2
    const GainMat PHt = b.P * H_.transpose();
    const GainMat K = PHt * S.inverse();                  // Kalman gain (6x2)
    out.mu = b.mu + K * y;
    // Joseph form: P = (I-KH) P (I-KH)^T + K R K^T
    StateMat I = StateMat::Identity();
    StateMat A = I - K * H_;
    out.P = A * b.P * A.transpose() + K * R_ * K.transpose();
    out.timestamp = b.timestamp;
    return out;
  }

  // Squared Mahalanobis distance of an observation to a belief (for gating).
  double mahalanobis2(const Belief& b, const ObsVec& z) const {
    ObsVec y = z - H_ * b.mu;
    ObsMat S = H_ * b.P * H_.transpose() + R_;
    return y.transpose() * S.inverse() * y;
  }

  // Initialize a new track from the first measurement.
  static Belief init(const ObsVec& z, double timestamp) {
    Belief b;
    b.mu.setZero();
    b.mu(0) = z(0);
    b.mu(1) = z(1);
    b.P = StateMat::Identity() * 1.0;   // large initial uncertainty
    b.P(0, 0) = b.P(1, 1) = 0.5;        // position reasonably known
    b.timestamp = timestamp;
    return b;
  }

 private:
  double dt_, q_, r_;
  StateMat F_, Q_;
  Eigen::Matrix<double, 2, kStateDim> H_;  // 2x6 observation matrix
  ObsMat R_;
};

}  // namespace pp
