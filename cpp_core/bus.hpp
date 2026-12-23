#pragma once

/**
 * bus.hpp — Lightweight typed in-process Pub/Sub MessageBus (C++17)
 *
 * Architectural role:
 *   Mirrors ROS 2 Humble topic semantics (SI units + standard field names)
 *   so MissionBrain can later swap MessageBus::publish / subscribe directly
 *   for rclcpp::Publisher / rclcpp::Subscription without rewriting logic.
 *
 * Logging:
 *   Prints [SUB] and [PUB] trace lines to stderr so stdout stays strictly
 *   reserved for clean JSON-lines IPC with the Python vision/sim layer.
 */

#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <typeindex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace space_inspector {

// ============================================================================
// ROS 2–aligned SI message types (meters, radians, m/s, rad/s, seconds)
// ============================================================================

struct Header {
    double timestamp{0.0};            // seconds (ROS 2 clock / sim time)
    std::string frame_id{"odom"};     // reference TF frame
};

struct Vector3 {
    double x{0.0};
    double y{0.0};
    double z{0.0};
};

struct Pose2D {
    double x{0.0};                    // meters
    double y{0.0};                    // meters
    double theta{0.0};                // radians [-pi, pi]
};

// Equivalent to geometry_msgs/msg/TwistStamped
struct Twist {
    Header header;
    Vector3 linear;                   // m/s (body frame: base_link)
    Vector3 angular;                  // rad/s (angular.z = yaw rate)
};

// Equivalent to nav_msgs/msg/Odometry (2D planar subset for free-flyer)
struct Odometry {
    Header header;                    // frame_id = "odom"
    std::string child_frame_id{"base_link"};
    Pose2D pose;
    Vector3 linear_velocity;          // m/s
    double angular_velocity_z{0.0};   // rad/s
};

// Equivalent to sensor_msgs/msg/Imu (planar subset)
struct ImuData {
    Header header;                    // frame_id = "imu_link"
    double yaw{0.0};                  // radians
    double angular_velocity_z{0.0};   // rad/s
    double linear_accel_x{0.0};       // m/s^2
    double linear_accel_y{0.0};       // m/s^2
};

// Detection message matching YOLO11n classes:
//   0 = clean, 1 = crack, 2 = hotspot, 3 = dent
struct Detection {
    Header header;                    // frame_id = "camera_optical_frame"
    int class_id{0};
    std::string label{"clean"};
    double confidence{0.0};           // [0.0, 1.0]
    double x{0.0};                    // world x (meters)
    double y{0.0};                    // world y (meters)
    double temperature_c{0.0};        // peak thermal reading (°C)
    double depth_m{0.0};              // range to target (meters)
};

// Operator / supervisor mission command
struct MissionCommand {
    Header header;
    std::string command{"NONE"};      // START | PAUSE | RESUME | EMERGENCY_STOP | MANUAL | RETURN | RESET
    Vector3 manual_linear;            // used only in MANUAL (m/s)
    double manual_angular_z{0.0};     // used only in MANUAL (rad/s)
};

// MissionBrain high-level states
enum class MissionState {
    IDLE,
    UNDOCK,
    INSPECT,
    RETURN,
    DOCKED,
    PAUSED,
    EMERGENCY_STOP,
    MANUAL
};

inline std::string to_string(MissionState state) {
    switch (state) {
        case MissionState::IDLE:           return "IDLE";
        case MissionState::UNDOCK:         return "UNDOCK";
        case MissionState::INSPECT:        return "INSPECT";
        case MissionState::RETURN:         return "RETURN";
        case MissionState::DOCKED:         return "DOCKED";
        case MissionState::PAUSED:         return "PAUSED";
        case MissionState::EMERGENCY_STOP: return "EMERGENCY_STOP";
        case MissionState::MANUAL:         return "MANUAL";
    }
    return "UNKNOWN";
}

struct StateReport {
    Header header;
    MissionState state{MissionState::IDLE};
    MissionState prev_state{MissionState::IDLE};
    int waypoint_index{-1};           // 0..5 correspond to W1..W6
    int total_waypoints{6};
    double dist_to_target_m{0.0};     // meters
    std::string note;
};

// ============================================================================
// Standard topic names (matched 1-to-1 with config/ros_gz_bridge.yaml)
// ============================================================================
namespace topics {
    inline constexpr const char* ODOM        = "/inspector/odom";
    inline constexpr const char* IMU         = "/inspector/imu";
    inline constexpr const char* CMD_VEL     = "/inspector/cmd_vel";
    inline constexpr const char* DETECTIONS  = "/inspector/detections";
    inline constexpr const char* MISSION_CMD = "/inspector/mission_cmd";
    inline constexpr const char* STATE       = "/inspector/state";
}  // namespace topics

// ============================================================================
// Typed in-process Pub/Sub MessageBus
// ============================================================================

class MessageBus {
public:
    template <typename MsgT>
    using Callback = std::function<void(const MsgT&)>;

    explicit MessageBus(bool enable_logs = true) : enable_logs_(enable_logs) {}

    template <typename MsgT>
    void subscribe(const std::string& topic,
                   const std::string& subscriber_name,
                   Callback<MsgT> callback) {
        auto& entry = get_or_create_topic<MsgT>(topic);
        entry.subscribers.push_back(std::move(callback));

        if (enable_logs_) {
            std::cerr << "[SUB] node=" << subscriber_name
                      << " topic=" << topic << '\n';
        }
    }

    template <typename MsgT>
    void publish(const std::string& topic,
                 const MsgT& msg,
                 const std::string& summary = "") {
        if (enable_logs_) {
            std::cerr << "[PUB] topic=" << topic;
            if (!summary.empty()) {
                std::cerr << ' ' << summary;
            }
            std::cerr << '\n';
        }

        auto it = topics_.find(topic);
        if (it == topics_.end()) {
            return;
        }

        verify_type<MsgT>(topic, it->second->type);
        auto* typed = static_cast<TopicEntry<MsgT>*>(it->second.get());
        for (const auto& cb : typed->subscribers) {
            cb(msg);
        }
    }

    void set_logging(bool enabled) { enable_logs_ = enabled; }

private:
    struct ITopicEntry {
        explicit ITopicEntry(std::type_index t) : type(t) {}
        virtual ~ITopicEntry() = default;
        std::type_index type;
    };

    template <typename MsgT>
    struct TopicEntry : ITopicEntry {
        TopicEntry() : ITopicEntry(std::type_index(typeid(MsgT))) {}
        std::vector<Callback<MsgT>> subscribers;
    };

    template <typename MsgT>
    void verify_type(const std::string& topic, std::type_index existing) const {
        const std::type_index requested(typeid(MsgT));
        if (existing != requested) {
            std::ostringstream oss;
            oss << "MessageBus type mismatch on topic '" << topic << "'";
            throw std::runtime_error(oss.str());
        }
    }

    template <typename MsgT>
    TopicEntry<MsgT>& get_or_create_topic(const std::string& topic) {
        auto it = topics_.find(topic);
        if (it == topics_.end()) {
            auto created = std::make_unique<TopicEntry<MsgT>>();
            auto* raw = created.get();
            topics_.emplace(topic, std::move(created));
            return *raw;
        }
        verify_type<MsgT>(topic, it->second->type);
        return *static_cast<TopicEntry<MsgT>*>(it->second.get());
    }

    bool enable_logs_{true};
    std::unordered_map<std::string, std::unique_ptr<ITopicEntry>> topics_;
};

}  // namespace space_inspector
