#pragma once
// Fixed-size 200 Hz calculation for *offline* conformance tests. This library
// has no threads, sockets or SDK dependency. A rejected frame is NOT a stop
// command: only the site owner can safely handle loss of control or support.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

namespace supersonic {
using Body = std::array<double, 30>;
struct Gains { Body rest, scale, kp, kd, effort, stall, speed, lo, hi; };
enum class Stage { upper, lower, full };
struct Input {
    std::uint64_t seq, sample_ns, frame, action_ns;
    Body q, dq, action;
    bool valid;
};
struct Proposal {
    Body target{}, raw{}, limited{}; // MJCF; head efforts for diagnostics only
    std::array<bool, 30> saturated{}, outside{}, overspeed{};
    Stage stage{};
    static constexpr bool writable = false;
};

class Servo {
    Gains g;
    Stage stage;
    std::optional<Input> last;
    bool fault = false;
    std::optional<Proposal> reject() noexcept { fault = true; return {}; }
public:
    Servo(const Gains& gains, Stage s) : g(gains), stage(s) {}
    std::optional<Proposal> inspect(const Input& x, std::uint64_t now) noexcept {
        // Replay contract: one immutable action for four samples. Clock checks
        // detect faults in a trace, not certified timing limits for hardware.
        if (fault || !x.valid || now < x.sample_ns || now < x.action_ns ||
            now - x.sample_ns >= 5000000 || now - x.action_ns >= 20000000 ||
            x.frame != x.seq / 4 || (!last && x.seq != 0)) return reject();
        if (last && (x.seq != last->seq + 1 || x.sample_ns <= last->sample_ns ||
            x.sample_ns - last->sample_ns > 6000000 || x.sample_ns - last->sample_ns < 4000000 ||
            (x.frame == last->frame ? (x.action != last->action || x.action_ns != last->action_ns)
                                    : x.action_ns <= last->action_ns))) return reject();
        Proposal p;
        p.stage = stage;
        for (int i=0; i<30; ++i) {
            for (auto v : {x.q[i], x.dq[i], x.action[i], g.rest[i], g.scale[i], g.kp[i],
                           g.kd[i], g.effort[i], g.stall[i], g.speed[i], g.lo[i], g.hi[i]})
                if (!std::isfinite(v)) return reject();
            const double e = g.effort[i], s = g.stall[i];
            if (e <= 0 || s < e || g.kp[i] <= 0 || g.kd[i] <= 0 || g.scale[i] <= 0 ||
                g.speed[i] <= 0 || g.lo[i] >= g.hi[i]) return reject();
            p.target[i] = g.rest[i] + g.scale[i]*x.action[i];
            p.raw[i] = g.kp[i]*(p.target[i]-x.q[i])-g.kd[i]*x.dq[i];
            if (!std::isfinite(p.raw[i])) return reject();
            const double v = std::clamp(x.dq[i]/g.speed[i], -1-e/s, 1+e/s);
            p.limited[i] = std::clamp(p.raw[i], std::clamp(s*(-1-v),-e,e), std::clamp(s*(1-v),-e,e));
            p.saturated[i] = std::abs(p.raw[i]-p.limited[i])>1e-5;
            p.outside[i] = p.target[i]<g.lo[i] || p.target[i]>g.hi[i] || x.q[i]<g.lo[i] || x.q[i]>g.hi[i];
            p.overspeed[i] = std::abs(x.dq[i])>g.speed[i];
        }
        last = x;
        return p;
    }
};
} // namespace supersonic
