// main.cpp -- runnable demo of the perception back end
// Build: cmake .. && make && ./maptr2_pp
#include "types.hpp"
#include "parser.hpp"
#include "map_post.hpp"
#include "tracker.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>

using namespace pp;

static void banner(const std::string& s) {
  std::cout << "\n===== " << s << " =====\n";
}

int main() {
  // ---------- 1) model output parsing demo ----------
  banner("1. Model-output parsing (MapTRv2 BEV polyline -> world)");
  ModelParser parser(/*score_thresh=*/0.3f);
  EgoPose pose{10.0, 20.0, M_PI / 2, 0.0};  // yaw 90deg: ego-forward -> world +y
  Eigen::MatrixX2f poly(2, 2);
  poly << 0.0f, 5.0f,    // (m0=0 lateral, m1=5 forward)
          0.0f, 10.0f;   // (m0=0 lateral, m1=10 forward)
  Detection d = parser.parseMapElement(poly, /*label=*/0, /*score=*/0.9f, pose);
  std::cout << "ego forward 5m/10m, yaw=90deg -> world points:\n"
            << d.pts_world << "\n(expected x=10, y=25/30)\n";

  // ---------- 2) RDP simplify + chamfer dedup ----------
  banner("2. Map post-processing (RDP simplify + dedup)");
  Eigen::MatrixX2f collinear(4, 2);
  collinear << 0, 0, 1, 1, 2, 2, 3, 3;
  Eigen::MatrixX2f simp = MapPostProcessor::simplify(collinear, 0.2);
  std::cout << "collinear 4 pts -> " << simp.rows() << " pts\n";

  // ---------- 3) Kalman + Hungarian tracker with a moving object ----------
  banner("3. Tracker: ID assignment + Kalman state (pos/vel/acc + std)");
  // Simulate an object with constant acceleration ax=0.5 m/s^2, starting at (0,0), v=(1,0).
  Tracker tracker(/*dt=*/0.1, /*process_noise=*/0.5, /*meas_noise=*/0.2);
  for (int f = 0; f < 12; ++f) {
    double t = 0.1 * (f + 1);
    double gx = 0.0 * 1.0 * t + 0.5 * 0.5 * t * t;  // px = v0*t + 0.5*a*t^2
    gx = 1.0 * t + 0.5 * 0.5 * t * t;
    double gy = 0.0;
    // measurement with small noise
    Detection meas;
    meas.label = 0;
    meas.score = 0.95f;
    meas.center << static_cast<float>(gx + 0.05 * std::sin(f)),
                   static_cast<float>(gy + 0.03 * std::cos(f)), 0.0f;
    std::vector<TrackedObject> objs = tracker.step({meas}, t);
    if (f == 1 || f == 5 || f == 11) {
      const TrackedObject& o = objs.back();
      std::cout << std::fixed << std::setprecision(2)
                << "t=" << t << "s  id=" << o.id
                << "  pos=(" << o.position(0) << "," << o.position(1) << ")"
                << "  vel=(" << o.velocity(0) << "," << o.velocity(1) << ")"
                << "  acc=(" << o.acceleration(0) << "," << o.acceleration(1) << ")"
                << "  std_pos=(" << o.std_pos(0) << "," << o.std_pos(1) << ")"
                << "  state=" << (o.state == TrackState::Confirmed ? "CONFIRMED" : "TENTATIVE")
                << "\n";
    }
  }

  // ---------- 4) ID persistence across a missed frame ----------
  banner("4. ID persistence: one missed frame, then re-appearance");
  {
    Tracker trk(0.1, 0.5, 0.2);
    Detection a; a.label = 0; a.score = 0.9f; a.center << 1, 1, 0;
    Detection b; b.label = 0; b.score = 0.9f; b.center << 1.1f, 1.0f, 0;
    trk.step({a}, 0.1);
    trk.step({}, 0.2);        // missed frame
    auto o = trk.step({b}, 0.3);
    std::cout << "track count after miss+reappear = " << trk.tracks().size()
              << " (expected 1: same ID reused)\n";
    if (!o.empty())
      std::cout << "id=" << o.back().id << " pos=(" << o.back().position(0)
                << "," << o.back().position(1) << ")\n";
  }

  std::cout << "\nALL DEMOS FINISHED\n";
  return 0;
}
