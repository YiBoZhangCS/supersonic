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
