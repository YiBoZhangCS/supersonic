// Compile-only contract. No main, SDK instance, init, bus write or linked binary.
// MotorApi is stateful. A future approved owner must perform a single guarded
// handoff; this audit must never share ownership with the installed services.
#include <kpl/ethercat_comm/motor_api.h>
#include <type_traits>

namespace supersonic {
using Api = kpl::ethercat::MotorApi;
using J = sensor_msgs::msg::JointState;
using V = Eigen::VectorXd;
using Legs = bool (Api::*)(J, V, J&); // not the other overload (J,V,V&)
using Group = bool (Api::*)(J, V, V&);
using Head = bool (Api::*)(const std::array<double, 2>&);
using Feedback = bool (Api::*)(J&, V&, V&, V&);
static_assert(Api::all_leg_motor_num == 12 && Api::all_arm_motor_num == 14 &&
              Api::all_waist_motor_num == 2 && Api::motor_mode_tor == 10);
static_assert(std::is_same_v<decltype(static_cast<Legs>(&Api::joint_pos_vel_tor_set_leg)), Legs>);
static_assert(std::is_same_v<decltype(&Api::joint_pos_vel_tor_set_arm), Group>);
static_assert(std::is_same_v<decltype(&Api::joint_pos_vel_tor_set_waist), Group>);
static_assert(std::is_same_v<decltype(&Api::set_target_head_position_deg), Head>);
static_assert(std::is_same_v<decltype(static_cast<Feedback>(&Api::joint_pos_vel_tor_get_leg)), Feedback>);
static_assert(std::is_same_v<decltype(&Api::joint_pos_vel_tor_get_arm), Feedback>);
static_assert(std::is_same_v<decltype(&Api::joint_pos_vel_tor_get_waist), Feedback>);
static_assert(std::is_same_v<decltype(&Api::get_current_head_position_deg),
                             bool (Api::*)(std::array<double, 2>&)>);
} // namespace supersonic

#include "servo.hpp"
namespace supersonic {
// For inspection by the existing owner only. Allocate outside the servo loop.
// The group convention must be measured per SDK. There is no default polarity
// or wrist order. Do not use this joint-Nm contract with a raw rod-force setter.
struct JointConvention {
    std::array<unsigned, 28> source; // SDK group slots: leg, arm, waist
    Body sign; // Body30 -> SDK joint coordinates, indexed by Body30
    bool verified_joint_effort, verified_head;
};
struct GroupPreview {
    J measured_and_effort;
    V mode;
    bool selected = false;
    explicit GroupPreview(size_t n) : mode(V::Constant(n,Api::motor_mode_tor)) {
        measured_and_effort.position.resize(n);
        measured_and_effort.velocity.resize(n);
        measured_and_effort.effort.resize(n);
    }
};
struct SdkPreview {
    GroupPreview legs{12}, arms{14}, waist{2};
    std::optional<std::array<double,2>> head_yaw_pitch_deg;
    static constexpr bool writable = false;
    // No fingers: their separate owner must never receive policy outputs.
    bool preview(const Input& x,const Proposal& p,const JointConvention& c) {
        legs.selected = arms.selected = waist.selected = false;
        head_yaw_pitch_deg.reset();
        if (!c.verified_joint_effort || !x.valid || (p.stage!=Stage::lower && !c.verified_head)) return false;
        if (p.stage!=Stage::full && p.stage!=Stage::upper && p.stage!=Stage::lower) return false;
        std::array<bool,30> seen{};
        for (size_t n=0; n<28; ++n) {
            const auto i=c.source[n];
            // Leg slots fixed, waist reversed; only the two axes of a
            // given wrist may be interchanged by a verified convention.
            bool group_ok = false;
            if (n < 12) group_ok = (i == n);
            else if (n >= 26) group_ok = (i == (n == 26 ? 13u : 12u));
            else if (n == 17 || n == 18) group_ok = (i == 21 || i == 22);
            else if (n == 24 || n == 25) group_ok = (i == 28 || i == 29);
            else group_ok = (i == n+4);
            if (i>=30 || !group_ok || seen[i] || std::abs(c.sign[i])!=1.0) return false;
            seen[i]=true;
            auto& g = n<12 ? legs : n<26 ? arms : waist;
            const size_t j=n-(n<12 ? 0 : n<26 ? 12 : 26);
            if (p.outside[i] || p.overspeed[i] || !std::isfinite(p.limited[i]) ||
                !std::isfinite(x.q[i]) || !std::isfinite(x.dq[i])) return false;
            g.measured_and_effort.position[j]=c.sign[i]*x.q[i];
            g.measured_and_effort.velocity[j]=c.sign[i]*x.dq[i];
            g.measured_and_effort.effort[j]=c.sign[i]*p.limited[i];
        }
        if (p.stage != Stage::lower) {
            for (int i : {14,15}) if (p.outside[i] || p.overspeed[i] || std::abs(c.sign[i])!=1.0 ||
                !std::isfinite(p.target[i])) return false;
            constexpr double deg=180.0/3.14159265358979323846;
            head_yaw_pitch_deg=std::array<double,2>{deg*c.sign[14]*p.target[14],deg*c.sign[15]*p.target[15]};
        }
        arms.selected=p.stage!=Stage::lower;
        legs.selected=p.stage!=Stage::upper;
        waist.selected=p.stage==Stage::full;
        return true;
    }
};
} // namespace supersonic
