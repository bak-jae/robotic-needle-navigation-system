// Copyright 2026 Pusan National University, Advanced Robotics Lab
// SPDX-License-Identifier: LicenseRef-PNU-ARL-Academic-Research-Only-1.0

//----------------------------------------------------------------------------
// ROS2 node: subscribe to command topics, command EPOS, publish encoder state
//----------------------------------------------------------------------------

#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/float64.hpp"

#include "Definitions.h"

namespace
{
std::string ErrorInfo(unsigned int code)
{
  char errorInfo[256] = {0};
  if (VCS_GetErrorInfo(code, errorInfo, sizeof(errorInfo)) != 0)
  {
    return std::string(errorInfo);
  }
  return std::string();
}

class EposMotionBridgeNode : public rclcpp::Node
{
public:
  EposMotionBridgeNode()
  : Node("epos_motion_bridge_node")
  {
    declare_parameter<int>("node_id_theta", 1);
    declare_parameter<int>("node_id_linear", 2);
    declare_parameter<std::string>("device_name", "EPOS4");
    declare_parameter<std::string>("protocol_stack_name", "CANopen");
    declare_parameter<std::string>("interface_name", "CAN_ix_usb_can 0");
    declare_parameter<std::string>("port_name", "CAN0");
    declare_parameter<int>("baudrate", 1000000);

    declare_parameter<double>("gear_ratio", 590.0);
    declare_parameter<int>("encoder_cpr", 2048);
    declare_parameter<bool>("invert_direction", false);
    declare_parameter<bool>("absolute", true);
    declare_parameter<int>("profile_velocity", 2000);
    declare_parameter<int>("profile_acceleration", 4000);
    declare_parameter<int>("profile_deceleration", 4000);
    declare_parameter<bool>("define_zero_on_start", true);

    declare_parameter<bool>("enable_linear", true);
    declare_parameter<double>("linear_mm_per_rev", 2.0);
    declare_parameter<double>("linear_gear_ratio", 57.0 / 13.0);
    declare_parameter<int>("linear_encoder_cpr", 2048);
    declare_parameter<bool>("linear_invert_direction", false);
    declare_parameter<bool>("linear_absolute", true);
    // Default to 60 mm/s for the configured 2 mm/rev lead and 57/13 gearbox:
    // 60 * 60 * (57/13) / 2 = 7892.3 motor rpm.
    declare_parameter<int>("linear_profile_velocity", 7892);
    declare_parameter<int>("linear_profile_acceleration", 4000);
    declare_parameter<int>("linear_profile_deceleration", 4000);
    declare_parameter<bool>("linear_define_zero_on_start", true);

    declare_parameter<std::string>("topic_cmd_theta", "/needle/cmd/theta_deg");
    declare_parameter<std::string>("topic_cmd_linear", "/needle/cmd/d_mm");
    declare_parameter<std::string>("topic_cmd_theta_velocity", "/needle/cmd/theta_velocity");
    declare_parameter<std::string>("topic_cmd_linear_velocity", "/needle/cmd/d_velocity");
    declare_parameter<std::string>("topic_execute_fast_mode", "/needle/cmd/execute_fast_mode");
    declare_parameter<std::string>("topic_state_theta", "/needle/state/theta_deg");
    declare_parameter<std::string>("topic_state_linear", "/needle/state/d_mm");
    declare_parameter<int>("fast_profile_velocity", 4000);
    declare_parameter<int>("fast_profile_acceleration", 8000);
    declare_parameter<int>("fast_profile_deceleration", 8000);
    // Fast-mode is retained for its separate acceleration/deceleration
    // profile, but it must not silently exceed the requested 60 mm/s speed.
    declare_parameter<int>("linear_fast_profile_velocity", 7892);
    declare_parameter<int>("linear_fast_profile_acceleration", 16000);
    declare_parameter<int>("linear_fast_profile_deceleration", 16000);

    declare_parameter<int>("state_period_ms", 30);
    declare_parameter<int>("status_period_ms", 500);

    ready_ = OpenAndConfigure();
    if (!ready_)
    {
      RCLCPP_ERROR(get_logger(), "Failed to open/configure EPOS");
      return;
    }

    auto topic_cmd_theta = get_parameter("topic_cmd_theta").as_string();
    theta_sub_ = create_subscription<std_msgs::msg::Float64>(
      topic_cmd_theta, 10, std::bind(&EposMotionBridgeNode::OnTargetDeg, this, std::placeholders::_1));
    RCLCPP_INFO(get_logger(), "Listening cmd theta on %s", topic_cmd_theta.c_str());

    auto topic_state_theta = get_parameter("topic_state_theta").as_string();
    theta_state_pub_ = create_publisher<std_msgs::msg::Float64>(topic_state_theta, 10);
    RCLCPP_INFO(get_logger(), "Publishing state theta on %s", topic_state_theta.c_str());

    auto topic_cmd_theta_velocity = get_parameter("topic_cmd_theta_velocity").as_string();
    theta_velocity_sub_ = create_subscription<std_msgs::msg::Float64>(
      topic_cmd_theta_velocity, 10,
      std::bind(&EposMotionBridgeNode::OnThetaVelocity, this, std::placeholders::_1));
    RCLCPP_INFO(get_logger(), "Listening theta velocity on %s", topic_cmd_theta_velocity.c_str());

    auto topic_execute_fast_mode = get_parameter("topic_execute_fast_mode").as_string();
    execute_mode_sub_ = create_subscription<std_msgs::msg::Bool>(
      topic_execute_fast_mode, 10,
      std::bind(&EposMotionBridgeNode::OnExecuteFastMode, this, std::placeholders::_1));
    RCLCPP_INFO(get_logger(), "Listening execute mode on %s", topic_execute_fast_mode.c_str());

    if (enable_linear_)
    {
      auto topic_cmd_linear = get_parameter("topic_cmd_linear").as_string();
      linear_sub_ = create_subscription<std_msgs::msg::Float64>(
        topic_cmd_linear, 10, std::bind(&EposMotionBridgeNode::OnTargetLinear, this, std::placeholders::_1));
      RCLCPP_INFO(get_logger(), "Listening cmd linear on %s", topic_cmd_linear.c_str());

      auto topic_state_linear = get_parameter("topic_state_linear").as_string();
      linear_state_pub_ = create_publisher<std_msgs::msg::Float64>(topic_state_linear, 10);
      RCLCPP_INFO(get_logger(), "Publishing state linear on %s", topic_state_linear.c_str());

      auto topic_cmd_linear_velocity = get_parameter("topic_cmd_linear_velocity").as_string();
      linear_velocity_sub_ = create_subscription<std_msgs::msg::Float64>(
        topic_cmd_linear_velocity, 10,
        std::bind(&EposMotionBridgeNode::OnLinearVelocity, this, std::placeholders::_1));
      RCLCPP_INFO(get_logger(), "Listening linear velocity on %s", topic_cmd_linear_velocity.c_str());
    }

    int state_period_ms = get_parameter("state_period_ms").as_int();
    if (state_period_ms > 0)
    {
      state_timer_ = create_wall_timer(
        std::chrono::milliseconds(state_period_ms),
        std::bind(&EposMotionBridgeNode::PublishState, this));
    }

    int status_period_ms = get_parameter("status_period_ms").as_int();
    if (status_period_ms > 0)
    {
      status_timer_ = create_wall_timer(
        std::chrono::milliseconds(status_period_ms),
        std::bind(&EposMotionBridgeNode::LogStatus, this));
    }
  }

  ~EposMotionBridgeNode() override
  {
    unsigned int errorCode = 0;
    if (key_handle_)
    {
      VCS_SetDisableState(key_handle_, theta_.node_id, &errorCode);
      if (enable_linear_)
      {
        VCS_SetDisableState(key_handle_, linear_.node_id, &errorCode);
      }
      VCS_CloseDevice(key_handle_, &errorCode);
      key_handle_ = nullptr;
    }
  }

  bool IsReady() const
  {
    return ready_;
  }

private:
  struct AxisConfig
  {
    unsigned short node_id = 0;
    int encoder_cpr = 0;
    double gear_ratio = 1.0;
    bool invert_direction = false;
    bool absolute = true;
    int profile_velocity = 0;
    int profile_acceleration = 0;
    int profile_deceleration = 0;
    double units_per_rev = 1.0;
    bool define_zero_on_start = true;
    const char * name = "";
  };

  bool OpenAndConfigure()
  {
    device_name_ = get_parameter("device_name").as_string();
    protocol_stack_name_ = get_parameter("protocol_stack_name").as_string();
    interface_name_ = get_parameter("interface_name").as_string();
    port_name_ = get_parameter("port_name").as_string();
    baudrate_ = get_parameter("baudrate").as_int();

    theta_.node_id = static_cast<unsigned short>(get_parameter("node_id_theta").as_int());
    theta_.gear_ratio = get_parameter("gear_ratio").as_double();
    theta_.encoder_cpr = get_parameter("encoder_cpr").as_int();
    theta_.invert_direction = get_parameter("invert_direction").as_bool();
    theta_.absolute = get_parameter("absolute").as_bool();
    theta_.profile_velocity = get_parameter("profile_velocity").as_int();
    theta_.profile_acceleration = get_parameter("profile_acceleration").as_int();
    theta_.profile_deceleration = get_parameter("profile_deceleration").as_int();
    theta_.define_zero_on_start = get_parameter("define_zero_on_start").as_bool();
    theta_.units_per_rev = 360.0;
    theta_.name = "theta";

    enable_linear_ = get_parameter("enable_linear").as_bool();
    linear_.node_id = static_cast<unsigned short>(get_parameter("node_id_linear").as_int());
    linear_.gear_ratio = get_parameter("linear_gear_ratio").as_double();
    linear_.encoder_cpr = get_parameter("linear_encoder_cpr").as_int();
    linear_.invert_direction = get_parameter("linear_invert_direction").as_bool();
    linear_.absolute = get_parameter("linear_absolute").as_bool();
    linear_.profile_velocity = get_parameter("linear_profile_velocity").as_int();
    linear_.profile_acceleration = get_parameter("linear_profile_acceleration").as_int();
    linear_.profile_deceleration = get_parameter("linear_profile_deceleration").as_int();
    linear_.define_zero_on_start = get_parameter("linear_define_zero_on_start").as_bool();
    linear_.units_per_rev = get_parameter("linear_mm_per_rev").as_double();
    linear_.name = "linear";

    fast_profile_velocity_ = get_parameter("fast_profile_velocity").as_int();
    fast_profile_acceleration_ = get_parameter("fast_profile_acceleration").as_int();
    fast_profile_deceleration_ = get_parameter("fast_profile_deceleration").as_int();
    linear_fast_profile_velocity_ = get_parameter("linear_fast_profile_velocity").as_int();
    linear_fast_profile_acceleration_ = get_parameter("linear_fast_profile_acceleration").as_int();
    linear_fast_profile_deceleration_ = get_parameter("linear_fast_profile_deceleration").as_int();

    char deviceName[255] = {0};
    char protocolStackName[255] = {0};
    char interfaceName[255] = {0};
    char portName[255] = {0};
    std::strncpy(deviceName, device_name_.c_str(), sizeof(deviceName) - 1);
    std::strncpy(protocolStackName, protocol_stack_name_.c_str(), sizeof(protocolStackName) - 1);
    std::strncpy(interfaceName, interface_name_.c_str(), sizeof(interfaceName) - 1);
    std::strncpy(portName, port_name_.c_str(), sizeof(portName) - 1);

    unsigned int errorCode = 0;
    key_handle_ = VCS_OpenDevice(deviceName, protocolStackName, interfaceName, portName, &errorCode);
    if (!key_handle_ || errorCode != 0)
    {
      RCLCPP_ERROR(get_logger(), "OpenDevice failed: 0x%08x %s", errorCode, ErrorInfo(errorCode).c_str());
      return false;
    }

    unsigned int currentBaudrate = 0;
    unsigned int timeout = 0;
    if (VCS_GetProtocolStackSettings(key_handle_, &currentBaudrate, &timeout, &errorCode) == 0)
    {
      RCLCPP_ERROR(get_logger(), "GetProtocolStackSettings failed: 0x%08x %s",
                   errorCode, ErrorInfo(errorCode).c_str());
      return false;
    }
    if (VCS_SetProtocolStackSettings(key_handle_, baudrate_, timeout, &errorCode) == 0)
    {
      RCLCPP_ERROR(get_logger(), "SetProtocolStackSettings failed: 0x%08x %s",
                   errorCode, ErrorInfo(errorCode).c_str());
      return false;
    }

    if (!PrepareAxis(theta_) || !ConfigureAxis(theta_))
    {
      return false;
    }

    if (enable_linear_)
    {
      if (linear_.units_per_rev <= 0.0)
      {
        RCLCPP_ERROR(get_logger(), "linear_mm_per_rev must be > 0");
        return false;
      }
      if (!PrepareAxis(linear_) || !ConfigureAxis(linear_))
      {
        RCLCPP_ERROR(get_logger(), "Linear axis not ready; disabling linear control");
        enable_linear_ = false;
      }
    }

    RCLCPP_INFO(get_logger(), "EPOS bridge ready");
    return true;
  }

  bool PrepareAxis(const AxisConfig & axis)
  {
    unsigned int errorCode = 0;
    int isFault = 0;
    if (VCS_GetFaultState(key_handle_, axis.node_id, &isFault, &errorCode) == 0)
    {
      RCLCPP_ERROR(get_logger(), "%s GetFaultState failed: 0x%08x %s",
                   axis.name, errorCode, ErrorInfo(errorCode).c_str());
      return false;
    }
    if (isFault)
    {
      // Read the EPOS device error history before clearing the fault.  The API
      // error returned by VCS_ClearFault only describes whether that API call
      // succeeded; it does not identify the drive fault that disabled the axis.
      RCLCPP_ERROR(get_logger(), "%s fault is active during startup", axis.name);
      DumpDeviceErrorHistory(axis, "startup-before-clear");

      if (VCS_ClearFault(key_handle_, axis.node_id, &errorCode) == 0)
      {
        RCLCPP_ERROR(get_logger(), "%s ClearFault failed: 0x%08x %s",
                     axis.name, errorCode, ErrorInfo(errorCode).c_str());
        return false;
      }
      RCLCPP_WARN(get_logger(), "%s startup fault cleared", axis.name);
    }

    // Never configure an enabled drive.  EPOS retains object 0x607A (Target
    // position) across a bridge restart.  Enabling the axis before replacing
    // that object can reactivate a target left by the previous process.  Halt
    // any still-running profile first, then keep the power stage disabled until
    // ConfigureAxis has synchronized target position with actual position.
    int isEnabled = 0;
    if (VCS_GetEnableState(key_handle_, axis.node_id, &isEnabled, &errorCode) == 0)
    {
      RCLCPP_ERROR(get_logger(), "%s GetEnableState failed: 0x%08x %s",
                   axis.name, errorCode, ErrorInfo(errorCode).c_str());
      return false;
    }
    if (isEnabled)
    {
      if (VCS_HaltPositionMovement(key_handle_, axis.node_id, &errorCode) == 0)
      {
        RCLCPP_ERROR(get_logger(), "%s HaltPositionMovement failed: 0x%08x %s",
                     axis.name, errorCode, ErrorInfo(errorCode).c_str());
        return false;
      }
      if (VCS_SetDisableState(key_handle_, axis.node_id, &errorCode) == 0)
      {
        RCLCPP_ERROR(get_logger(), "%s SetDisableState failed: 0x%08x %s",
                     axis.name, errorCode, ErrorInfo(errorCode).c_str());
        return false;
      }
      RCLCPP_INFO(get_logger(), "%s disabled for startup target synchronization", axis.name);
    }

    // PrepareAxis leaves the drive disabled and without an active fault.
    // Remember that state so LogAxisStatus can identify the next 0 -> 1 fault
    // transition and avoid printing the same history every 500 ms.
    last_fault_state_[axis.node_id] = false;
    return true;
  }

  bool SynchronizeTargetPosition(
    const AxisConfig & axis, int positionIs, const char * context)
  {
    // Write CiA 402 object 0x607A directly. This changes the stored target but,
    // unlike VCS_MoveToPosition, does not request that the motor move.
    unsigned int errorCode = 0;
    std::int32_t synchronizedTarget = static_cast<std::int32_t>(positionIs);
    unsigned int bytesWritten = 0;
    if (VCS_SetObject(
          key_handle_, axis.node_id, 0x607A, 0x00, &synchronizedTarget,
          sizeof(synchronizedTarget), &bytesWritten, &errorCode) == 0 ||
        bytesWritten != sizeof(synchronizedTarget))
    {
      RCLCPP_ERROR(
        get_logger(),
        "%s target synchronization failed context=%s: wrote=%u expected=%zu "
        "error=0x%08x %s",
        axis.name, context, bytesWritten, sizeof(synchronizedTarget), errorCode,
        ErrorInfo(errorCode).c_str());
      return false;
    }

    std::int32_t verifiedTarget = 0;
    unsigned int bytesRead = 0;
    if (VCS_GetObject(
          key_handle_, axis.node_id, 0x607A, 0x00, &verifiedTarget,
          sizeof(verifiedTarget), &bytesRead, &errorCode) == 0 ||
        bytesRead != sizeof(verifiedTarget) || verifiedTarget != synchronizedTarget)
    {
      RCLCPP_ERROR(
        get_logger(),
        "%s target synchronization verification failed context=%s: "
        "actual=%d target=%d read=%u expected=%zu error=0x%08x %s",
        axis.name, context, positionIs, static_cast<int>(verifiedTarget), bytesRead,
        sizeof(verifiedTarget), errorCode, ErrorInfo(errorCode).c_str());
      return false;
    }

    RCLCPP_INFO(
      get_logger(), "%s target synchronized to actual position %d counts context=%s",
      axis.name, positionIs, context);
    return true;
  }

  bool ConfigureAxis(const AxisConfig & axis)
  {
    unsigned int errorCode = 0;
    if (VCS_ActivateProfilePositionMode(key_handle_, axis.node_id, &errorCode) == 0)
    {
      RCLCPP_ERROR(get_logger(), "%s ActivateProfilePositionMode failed: 0x%08x %s",
                   axis.name, errorCode, ErrorInfo(errorCode).c_str());
      return false;
    }

    if (VCS_SetPositionProfile(
          key_handle_, axis.node_id, axis.profile_velocity, axis.profile_acceleration,
          axis.profile_deceleration, &errorCode) == 0)
    {
      RCLCPP_ERROR(get_logger(), "%s SetPositionProfile failed: 0x%08x %s",
                   axis.name, errorCode, ErrorInfo(errorCode).c_str());
      return false;
    }

    // DefinePosition is accepted by this EPOS only while the axis is enabled.
    // Before enabling, replace any target retained from the previous bridge with
    // the current physical position. Enabling therefore begins with zero
    // following error and cannot resume the old absolute command.
    int positionIs = 0;
    if (VCS_GetPositionIs(key_handle_, axis.node_id, &positionIs, &errorCode) == 0)
    {
      RCLCPP_ERROR(get_logger(), "%s GetPositionIs before enable failed: 0x%08x %s",
                   axis.name, errorCode, ErrorInfo(errorCode).c_str());
      return false;
    }
    if (!SynchronizeTargetPosition(axis, positionIs, "before-enable"))
    {
      return false;
    }

    if (VCS_SetEnableState(key_handle_, axis.node_id, &errorCode) == 0)
    {
      RCLCPP_ERROR(get_logger(), "%s SetEnableState failed: 0x%08x %s",
                   axis.name, errorCode, ErrorInfo(errorCode).c_str());
      return false;
    }

    if (axis.define_zero_on_start)
    {
      // Hold position while changing the coordinate reference. Immediately
      // after DefinePosition the actual count becomes zero but 0x607A may still
      // contain the pre-zero count; the halt prevents that transient mismatch
      // from becoming motion while the target is synchronized a second time.
      if (VCS_HaltPositionMovement(key_handle_, axis.node_id, &errorCode) == 0)
      {
        RCLCPP_ERROR(get_logger(), "%s startup halt failed: 0x%08x %s",
                     axis.name, errorCode, ErrorInfo(errorCode).c_str());
        return false;
      }
      if (VCS_DefinePosition(key_handle_, axis.node_id, 0, &errorCode) == 0)
      {
        RCLCPP_ERROR(get_logger(), "%s DefinePosition failed: 0x%08x %s",
                     axis.name, errorCode, ErrorInfo(errorCode).c_str());
        return false;
      }
      RCLCPP_INFO(get_logger(), "%s position defined as zero", axis.name);

      if (VCS_GetPositionIs(key_handle_, axis.node_id, &positionIs, &errorCode) == 0)
      {
        RCLCPP_ERROR(get_logger(), "%s GetPositionIs after zero failed: 0x%08x %s",
                     axis.name, errorCode, ErrorInfo(errorCode).c_str());
        return false;
      }
      if (!SynchronizeTargetPosition(axis, positionIs, "after-define-zero"))
      {
        return false;
      }
    }

    int isFault = 0;
    if (VCS_GetFaultState(key_handle_, axis.node_id, &isFault, &errorCode) == 0)
    {
      RCLCPP_ERROR(get_logger(), "%s GetFaultState after enable failed: 0x%08x %s",
                   axis.name, errorCode, ErrorInfo(errorCode).c_str());
      return false;
    }
    if (isFault)
    {
      RCLCPP_ERROR(get_logger(), "%s faulted immediately after synchronized enable", axis.name);
      DumpDeviceErrorHistory(axis, "startup-after-synchronized-enable");
      last_fault_state_[axis.node_id] = true;
      return false;
    }

    return true;
  }

  long TargetCounts(const AxisConfig & axis, double target_units) const
  {
    const double counts_per_rev = static_cast<double>(axis.encoder_cpr) * axis.gear_ratio;
    double target_counts = target_units * counts_per_rev / axis.units_per_rev;
    if (axis.invert_direction)
    {
      target_counts = -target_counts;
    }
    return static_cast<long>(std::llround(target_counts));
  }

  double CountsToUnits(const AxisConfig & axis, long counts) const
  {
    const double counts_per_rev = static_cast<double>(axis.encoder_cpr) * axis.gear_ratio;
    if (counts_per_rev == 0.0)
    {
      return 0.0;
    }
    double units = static_cast<double>(counts) * axis.units_per_rev / counts_per_rev;
    if (axis.invert_direction)
    {
      units = -units;
    }
    return units;
  }

  int LinearSpeedMmPerSecToProfileVelocity(double speed_mm_per_sec) const
  {
    if (linear_.units_per_rev <= 0.0 || linear_.gear_ratio <= 0.0)
    {
      return 0;
    }

    const double rpm = speed_mm_per_sec * 60.0 * linear_.gear_ratio / linear_.units_per_rev;
    return static_cast<int>(std::llround(rpm));
  }

  int ThetaSpeedTipRpmToProfileVelocity(double tip_rpm) const
  {
    if (theta_.gear_ratio <= 0.0)
    {
      return 0;
    }

    const double motor_rpm = tip_rpm * theta_.gear_ratio;
    return static_cast<int>(std::llround(motor_rpm));
  }

  void OnTargetDeg(const std_msgs::msg::Float64::SharedPtr msg)
  {
    int velocity = theta_.profile_velocity;
    int acceleration = theta_.profile_acceleration;
    int deceleration = theta_.profile_deceleration;
    // Fast mode is intentionally applied to linear axis only.
    if (!ApplyAxisProfile(theta_, velocity, acceleration, deceleration))
    {
      return;
    }

    long target = TargetCounts(theta_, msg->data);
    RCLCPP_INFO(
      get_logger(),
      "theta command target_units=%.3f target_counts=%ld absolute=%d "
      "profile_velocity=%d profile_acceleration=%d profile_deceleration=%d",
      msg->data, target, theta_.absolute ? 1 : 0,
      velocity, acceleration, deceleration);

    unsigned int errorCode = 0;
    int absolute = theta_.absolute ? 1 : 0;
    if (VCS_MoveToPosition(key_handle_, theta_.node_id, target, absolute, 1, &errorCode) == 0)
    {
      RCLCPP_ERROR(get_logger(), "theta MoveToPosition failed: 0x%08x %s",
                   errorCode, ErrorInfo(errorCode).c_str());
      DumpDeviceErrorHistory(theta_, "MoveToPosition-failed");
      return;
    }
  }

  void OnTargetLinear(const std_msgs::msg::Float64::SharedPtr msg)
  {
    if (!enable_linear_)
    {
      return;
    }
    int velocity = linear_.profile_velocity;
    int acceleration = linear_.profile_acceleration;
    int deceleration = linear_.profile_deceleration;
    if (execute_fast_mode_)
    {
      velocity = linear_fast_profile_velocity_;
      acceleration = linear_fast_profile_acceleration_;
      deceleration = linear_fast_profile_deceleration_;
    }
    if (!ApplyAxisProfile(linear_, velocity, acceleration, deceleration))
    {
      return;
    }

    long target = TargetCounts(linear_, msg->data);
    RCLCPP_INFO(
      get_logger(),
      "linear command target_units=%.3f target_counts=%ld absolute=%d fast_mode=%d "
      "profile_velocity=%d profile_acceleration=%d profile_deceleration=%d",
      msg->data, target, linear_.absolute ? 1 : 0, execute_fast_mode_ ? 1 : 0,
      velocity, acceleration, deceleration);

    unsigned int errorCode = 0;
    int absolute = linear_.absolute ? 1 : 0;
    if (VCS_MoveToPosition(key_handle_, linear_.node_id, target, absolute, 1, &errorCode) == 0)
    {
      RCLCPP_ERROR(get_logger(), "linear MoveToPosition failed: 0x%08x %s",
                   errorCode, ErrorInfo(errorCode).c_str());
      DumpDeviceErrorHistory(linear_, "MoveToPosition-failed");
      return;
    }
  }

  void PublishAxisState(
    const AxisConfig & axis,
    const rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr & pub)
  {
    if (!pub)
    {
      return;
    }

    int positionIs = 0;
    unsigned int errorCode = 0;
    if (VCS_GetPositionIs(key_handle_, axis.node_id, &positionIs, &errorCode) == 0)
    {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                           "%s GetPositionIs failed: 0x%08x %s",
                           axis.name, errorCode, ErrorInfo(errorCode).c_str());
      return;
    }

    std_msgs::msg::Float64 msg;
    msg.data = CountsToUnits(axis, positionIs);
    pub->publish(msg);
  }

  bool ApplyAxisProfile(const AxisConfig & axis, int velocity, int acceleration, int deceleration)
  {
    unsigned int errorCode = 0;
    if (VCS_SetPositionProfile(
          key_handle_, axis.node_id, static_cast<unsigned int>(velocity),
          static_cast<unsigned int>(acceleration), static_cast<unsigned int>(deceleration),
          &errorCode) == 0)
    {
      RCLCPP_ERROR(get_logger(), "%s SetPositionProfile failed: 0x%08x %s",
                   axis.name, errorCode, ErrorInfo(errorCode).c_str());
      return false;
    }
    return true;
  }

  void OnExecuteFastMode(const std_msgs::msg::Bool::SharedPtr msg)
  {
    execute_fast_mode_ = msg->data;
    RCLCPP_INFO(get_logger(), "Execute fast mode: %s", execute_fast_mode_ ? "ON" : "OFF");
  }

  void OnThetaVelocity(const std_msgs::msg::Float64::SharedPtr msg)
  {
    if (msg->data <= 0.0)
    {
      RCLCPP_WARN(get_logger(), "Ignoring non-positive theta velocity %.3f tip rpm", msg->data);
      return;
    }
    int velocity = ThetaSpeedTipRpmToProfileVelocity(msg->data);
    if (velocity <= 0)
    {
      RCLCPP_WARN(get_logger(), "Theta velocity %.3f tip rpm converted to invalid profile velocity %d rpm",
                  msg->data, velocity);
      return;
    }
    theta_.profile_velocity = velocity;
    RCLCPP_INFO(get_logger(), "Theta profile velocity set to %d rpm (from %.3f tip rpm)",
                theta_.profile_velocity, msg->data);
  }

  void OnLinearVelocity(const std_msgs::msg::Float64::SharedPtr msg)
  {
    if (msg->data <= 0.0)
    {
      RCLCPP_WARN(get_logger(), "Ignoring non-positive linear velocity %.3f mm/s", msg->data);
      return;
    }
    int velocity = LinearSpeedMmPerSecToProfileVelocity(msg->data);
    if (velocity <= 0)
    {
      RCLCPP_WARN(get_logger(), "Linear velocity %.3f mm/s converted to invalid profile velocity %d rpm",
                  msg->data, velocity);
      return;
    }
    linear_.profile_velocity = velocity;
    RCLCPP_INFO(get_logger(), "Linear profile velocity set to %d rpm (from %.3f mm/s)",
                linear_.profile_velocity, msg->data);
  }

  void PublishState()
  {
    if (!key_handle_)
    {
      return;
    }
    PublishAxisState(theta_, theta_state_pub_);
    if (enable_linear_)
    {
      PublishAxisState(linear_, linear_state_pub_);
    }
  }

  void LogStatus()
  {
    if (!key_handle_)
    {
      return;
    }

    LogAxisStatus(theta_);
    if (enable_linear_)
    {
      LogAxisStatus(linear_);
    }
  }

  void LogAxisStatus(const AxisConfig & axis)
  {
    unsigned int errorCode = 0;
    int isEnabled = 0;
    int isFault = 0;
    int positionIs = 0;
    int velocityIs = 0;
    int currentIs = 0;

    if (VCS_GetEnableState(key_handle_, axis.node_id, &isEnabled, &errorCode) == 0)
    {
      RCLCPP_WARN(get_logger(), "%s GetEnableState failed: 0x%08x %s",
                  axis.name, errorCode, ErrorInfo(errorCode).c_str());
      return;
    }
    if (VCS_GetFaultState(key_handle_, axis.node_id, &isFault, &errorCode) == 0)
    {
      RCLCPP_WARN(get_logger(), "%s GetFaultState failed: 0x%08x %s",
                  axis.name, errorCode, ErrorInfo(errorCode).c_str());
      return;
    }
    if (VCS_GetPositionIs(key_handle_, axis.node_id, &positionIs, &errorCode) == 0)
    {
      RCLCPP_WARN(get_logger(), "%s GetPositionIs failed: 0x%08x %s",
                  axis.name, errorCode, ErrorInfo(errorCode).c_str());
      return;
    }
    if (VCS_GetVelocityIs(key_handle_, axis.node_id, &velocityIs, &errorCode) == 0)
    {
      RCLCPP_WARN(get_logger(), "%s GetVelocityIs failed: 0x%08x %s",
                  axis.name, errorCode, ErrorInfo(errorCode).c_str());
      return;
    }
    if (VCS_GetCurrentIsEx(key_handle_, axis.node_id, &currentIs, &errorCode) == 0)
    {
      RCLCPP_WARN(get_logger(), "%s GetCurrentIsEx failed: 0x%08x %s",
                  axis.name, errorCode, ErrorInfo(errorCode).c_str());
      return;
    }

    const bool faultNow = isFault != 0;
    const auto previousFaultIt = last_fault_state_.find(axis.node_id);
    const bool faultWasKnown = previousFaultIt != last_fault_state_.end();
    const bool faultWasActive = faultWasKnown && previousFaultIt->second;
    last_fault_state_[axis.node_id] = faultNow;

    // Capture a detailed snapshot only at the instant the drive changes from
    // normal to fault.  Regular status output remains compact, while the first
    // fault line contains the commanded target, tracking error, actual motion,
    // current, and the active EPOS motion profile.
    if (faultNow && !faultWasActive)
    {
      unsigned int snapshotErrorCode = 0;
      long targetPosition = 0;
      const bool targetAvailable =
        VCS_GetTargetPosition(
          key_handle_, axis.node_id, &targetPosition, &snapshotErrorCode) != 0;
      if (!targetAvailable)
      {
        RCLCPP_WARN(
          get_logger(), "%s GetTargetPosition during fault failed: 0x%08x %s",
          axis.name, snapshotErrorCode, ErrorInfo(snapshotErrorCode).c_str());
      }

      // EPOS position objects are signed 32-bit values.  On 64-bit Linux the
      // vendor API still declares the output as long*, so a negative 32-bit
      // target may arrive without sign extension in the 64-bit long.  Normalize
      // it explicitly before reporting target position and following error.
      const long normalizedTargetPosition = targetAvailable
        ? static_cast<long>(
          static_cast<std::int32_t>(static_cast<std::uint32_t>(targetPosition)))
        : 0;

      unsigned int profileVelocity = 0;
      unsigned int profileAcceleration = 0;
      unsigned int profileDeceleration = 0;
      snapshotErrorCode = 0;
      const bool profileAvailable =
        VCS_GetPositionProfile(
          key_handle_, axis.node_id, &profileVelocity, &profileAcceleration,
          &profileDeceleration, &snapshotErrorCode) != 0;
      if (!profileAvailable)
      {
        RCLCPP_WARN(
          get_logger(), "%s GetPositionProfile during fault failed: 0x%08x %s",
          axis.name, snapshotErrorCode, ErrorInfo(snapshotErrorCode).c_str());
      }

      const long positionErrorCounts =
        targetAvailable ? normalizedTargetPosition - static_cast<long>(positionIs) : 0;
      const double actualUnits = CountsToUnits(axis, positionIs);
      const double targetUnits =
        targetAvailable ? CountsToUnits(axis, normalizedTargetPosition) : 0.0;
      const double positionErrorUnits =
        targetAvailable ? targetUnits - actualUnits : 0.0;

      RCLCPP_ERROR(
        get_logger(),
        "%s FAULT TRANSITION enabled=%d actual_counts=%d actual_units=%.6f "
        "target_available=%d target_counts=%ld target_units=%.6f "
        "position_error_counts=%ld position_error_units=%.6f velocity=%d current=%d "
        "profile_available=%d profile_velocity=%u profile_acceleration=%u "
        "profile_deceleration=%u",
        axis.name, isEnabled, positionIs, actualUnits,
        targetAvailable ? 1 : 0, normalizedTargetPosition, targetUnits,
        positionErrorCounts, positionErrorUnits, velocityIs, currentIs,
        profileAvailable ? 1 : 0, profileVelocity, profileAcceleration,
        profileDeceleration);

      DumpDeviceErrorHistory(axis, "runtime-fault-transition");
    }

    RCLCPP_INFO(get_logger(), "%s status enabled=%d fault=%d pos=%d vel=%d current=%d",
                axis.name, isEnabled, isFault, positionIs, velocityIs, currentIs);
  }

  void DumpDeviceErrorHistory(const AxisConfig & axis, const char * context)
  {
    unsigned int apiErrorCode = 0;
    unsigned char deviceErrorCount = 0;
    if (VCS_GetNbOfDeviceError(
          key_handle_, axis.node_id, &deviceErrorCount, &apiErrorCode) == 0)
    {
      RCLCPP_ERROR(
        get_logger(), "%s GetNbOfDeviceError failed context=%s: 0x%08x %s",
        axis.name, context, apiErrorCode, ErrorInfo(apiErrorCode).c_str());
      return;
    }

    if (deviceErrorCount == 0)
    {
      RCLCPP_WARN(
        get_logger(), "%s device error history is empty context=%s",
        axis.name, context);
      return;
    }

    RCLCPP_ERROR(
      get_logger(), "%s device error history context=%s count=%u",
      axis.name, context, static_cast<unsigned int>(deviceErrorCount));

    for (unsigned int index = 1;
         index <= static_cast<unsigned int>(deviceErrorCount); ++index)
    {
      unsigned int deviceErrorCode = 0;
      apiErrorCode = 0;
      if (VCS_GetDeviceErrorCode(
            key_handle_, axis.node_id, static_cast<unsigned char>(index),
            &deviceErrorCode, &apiErrorCode) == 0)
      {
        RCLCPP_ERROR(
          get_logger(),
          "%s GetDeviceErrorCode failed context=%s index=%u: 0x%08x %s",
          axis.name, context, index, apiErrorCode, ErrorInfo(apiErrorCode).c_str());
        continue;
      }

      std::string deviceErrorInfo = ErrorInfo(deviceErrorCode);
      if (deviceErrorInfo.empty())
      {
        deviceErrorInfo = "(no error text available)";
      }
      RCLCPP_ERROR(
        get_logger(), "%s DEVICE ERROR context=%s index=%u code=0x%08x info=%s",
        axis.name, context, index, deviceErrorCode, deviceErrorInfo.c_str());
    }
  }

private:
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr execute_mode_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr theta_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr linear_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr theta_velocity_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr linear_velocity_sub_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr theta_state_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr linear_state_pub_;
  rclcpp::TimerBase::SharedPtr state_timer_;
  rclcpp::TimerBase::SharedPtr status_timer_;

  void * key_handle_ = nullptr;
  std::string device_name_;
  std::string protocol_stack_name_;
  std::string interface_name_;
  std::string port_name_;
  int baudrate_ = 0;
  bool enable_linear_ = false;
  bool execute_fast_mode_ = false;
  int fast_profile_velocity_ = 0;
  int fast_profile_acceleration_ = 0;
  int fast_profile_deceleration_ = 0;
  int linear_fast_profile_velocity_ = 0;
  int linear_fast_profile_acceleration_ = 0;
  int linear_fast_profile_deceleration_ = 0;
  std::unordered_map<unsigned short, bool> last_fault_state_;
  AxisConfig theta_;
  AxisConfig linear_;
  bool ready_ = false;
};
}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<EposMotionBridgeNode>();
  if (!node->IsReady())
  {
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
