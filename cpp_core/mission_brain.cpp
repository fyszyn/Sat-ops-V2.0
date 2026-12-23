/**
 * mission_brain.cpp — Space Inspector Mission State Machine & Waypoint Controller
 *
 * Build (no external dependencies):
 *   g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic cpp_core/mission_brain.cpp -o cpp_core/mission_brain
 *
 * Data flow (JSON-lines over stdin/stdout):
 *   stdin  <- /inspector/odom, /inspector/imu, /inspector/detections, /inspector/mission_cmd
 *   stdout -> /inspector/cmd_vel, /inspector/state
 *   stderr -> human-readable [PUB], [SUB], and [STATE] trace logs
 *
 * ROS 2 / Gazebo swap path:
 *   Keep MissionBrain untouched; replace main()'s stdin/stdout bridge with
 *   rclcpp publishers/subscribers wired to config/ros_gz_bridge.yaml topics.
 */

#include "bus.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

namespace space_inspector {

namespace {

constexpr double PI = 3.14159265358979323846;

double clamp(double value, double low, double high) {
    return std::max(low, std::min(value, high));
}

double wrap_angle(double rad) {
    while (rad > PI)  rad -= 2.0 * PI;
    while (rad < -PI) rad += 2.0 * PI;
    return rad;
}

std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size());
    for (char c : input) {
        if (c == '"' || c == '\\') out.push_back('\\');
        if (c == '\n' || c == '\r') {
            out.push_back(' ');
        } else {
            out.push_back(c);
        }
    }
    return out;
}

// ============================================================================
// Minimal dependency-free JSON reader (for flat/nested telemetry JSON-lines)
// ============================================================================

std::string find_raw_value(const std::string& json, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    std::size_t pos = 0;

    // Track brace depth so we only match top-level keys of the provided object.
    int depth = 0;
    bool in_string = false;
    while (pos < json.size()) {
        const char c = json[pos];
        if (c == '"' && (pos == 0 || json[pos - 1] != '\\')) {
            if (!in_string && depth == 1 && json.compare(pos, needle.size(), needle) == 0) {
                std::size_t colon = json.find(':', pos + needle.size());
                if (colon == std::string::npos) return "";
                std::size_t start = colon + 1;
                while (start < json.size() && std::isspace(static_cast<unsigned char>(json[start]))) {
                    ++start;
                }
                if (start >= json.size()) return "";

                if (json[start] == '"') {
                    std::size_t end = start + 1;
                    while (end < json.size()) {
                        if (json[end] == '"' && json[end - 1] != '\\') {
                            return json.substr(start, end - start + 1);
                        }
                        ++end;
                    }
                    return "";
                }

                if (json[start] == '{') {
                    int obj_depth = 0;
                    bool obj_str = false;
                    for (std::size_t end = start; end < json.size(); ++end) {
                        const char oc = json[end];
                        if (oc == '"' && (end == 0 || json[end - 1] != '\\')) {
                            obj_str = !obj_str;
                        } else if (!obj_str) {
                            if (oc == '{') ++obj_depth;
                            else if (oc == '}') {
                                --obj_depth;
                                if (obj_depth == 0) {
                                    return json.substr(start, end - start + 1);
                                }
                            }
                        }
                    }
                    return "";
                }

                std::size_t end = start;
                while (end < json.size() && json[end] != ',' && json[end] != '}') {
                    ++end;
                }
                while (end > start && std::isspace(static_cast<unsigned char>(json[end - 1]))) {
                    --end;
                }
                return json.substr(start, end - start);
            }
            in_string = !in_string;
        } else if (!in_string) {
            if (c == '{') ++depth;
            else if (c == '}') --depth;
        }
        ++pos;
    }
    return "";
}

std::string json_get_object(const std::string& json, const std::string& key) {
    const std::string raw = find_raw_value(json, key);
    if (!raw.empty() && raw.front() == '{') return raw;
    return "";
}

std::string json_get_string(const std::string& json, const std::string& key, const std::string& fallback = "") {
    const std::string raw = find_raw_value(json, key);
    if (raw.size() >= 2 && raw.front() == '"' && raw.back() == '"') {
        return raw.substr(1, raw.size() - 2);
    }
    return fallback;
}

double json_get_double(const std::string& json, const std::string& key, double fallback = 0.0) {
    const std::string raw = find_raw_value(json, key);
    if (raw.empty()) return fallback;
    try {
        return std::stod(raw);
    } catch (...) {
        return fallback;
    }
}

int json_get_int(const std::string& json, const std::string& key, int fallback = 0) {
    const std::string raw = find_raw_value(json, key);
    if (raw.empty()) return fallback;
    try {
        return std::stoi(raw);
    } catch (...) {
        return fallback;
    }
}

// ============================================================================
// JSON-lines serializers for outbound topics (stdout)
// ============================================================================

std::string serialize_cmd_vel(const Twist& cmd) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "{\"topic\":\"" << topics::CMD_VEL << "\""
        << ",\"timestamp\":" << cmd.header.timestamp
        << ",\"frame_id\":\"" << json_escape(cmd.header.frame_id) << "\""
        << ",\"linear\":{\"x\":" << cmd.linear.x
        << ",\"y\":" << cmd.linear.y
        << ",\"z\":" << cmd.linear.z << "}"
        << ",\"angular\":{\"x\":" << cmd.angular.x
        << ",\"y\":" << cmd.angular.y
        << ",\"z\":" << cmd.angular.z << "}}";
    return oss.str();
}

std::string serialize_state(const StateReport& rep) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "{\"topic\":\"" << topics::STATE << "\""
        << ",\"timestamp\":" << rep.header.timestamp
        << ",\"frame_id\":\"" << json_escape(rep.header.frame_id) << "\""
        << ",\"state\":\"" << to_string(rep.state) << "\""
        << ",\"prev_state\":\"" << to_string(rep.prev_state) << "\""
        << ",\"waypoint_index\":" << rep.waypoint_index
        << ",\"total_waypoints\":" << rep.total_waypoints
        << ",\"dist_to_target_m\":" << rep.dist_to_target_m
        << ",\"note\":\"" << json_escape(rep.note) << "\"}";
    return oss.str();
}

}  // namespace

// ============================================================================
// MissionBrain — State machine + body-frame proportional waypoint controller
// ============================================================================

class MissionBrain {
public:
    struct Config {
        Pose2D dock_pose{0.0, 0.0, 0.0};            // meters, radians
        Pose2D undock_pose{0.8, 0.0, 0.0};          // staging point clear of dock
        double sat_center_x{3.0};                   // target satellite center (m)
        double sat_center_y{0.0};
        double orbit_radius_m{1.8};                 // inspection ring radius (m)

        double kp_linear{0.8};                      // 1/s
        double kp_angular{1.6};                     // 1/s
        double max_linear_mps{0.50};                // m/s
        double max_angular_rps{0.80};               // rad/s
        double pos_tolerance_m{0.08};               // meters
        double yaw_tolerance_rad{0.10};             // radians
        double dwell_time_s{0.50};                  // hold time per waypoint (s)
    };

    MissionBrain(MessageBus& bus, Config cfg) : bus_(bus), cfg_(cfg) {
        build_waypoints();

        bus_.subscribe<Odometry>(
            topics::ODOM,
            "mission_brain",
            [this](const Odometry& msg) { on_odom(msg); }
        );

        bus_.subscribe<ImuData>(
            topics::IMU,
            "mission_brain",
            [this](const ImuData& msg) { on_imu(msg); }
        );

        bus_.subscribe<Detection>(
            topics::DETECTIONS,
            "mission_brain",
            [this](const Detection& msg) { on_detection(msg); }
        );

        bus_.subscribe<MissionCommand>(
            topics::MISSION_CMD,
            "mission_brain",
            [this](const MissionCommand& msg) { on_command(msg); }
        );
    }

    const std::array<Pose2D, 6>& waypoints() const { return waypoints_; }
    MissionState state() const { return state_; }

private:
    void build_waypoints() {
        // W1..W6 evenly spaced every 60° around the satellite, starting on the dock side (pi).
        for (int i = 0; i < 6; ++i) {
            const double orbit_angle = PI - static_cast<double>(i) * (PI / 3.0);
            const double wx = cfg_.sat_center_x + cfg_.orbit_radius_m * std::cos(orbit_angle);
            const double wy = cfg_.sat_center_y + cfg_.orbit_radius_m * std::sin(orbit_angle);
            const double look_yaw = std::atan2(cfg_.sat_center_y - wy, cfg_.sat_center_x - wx);
            waypoints_[static_cast<std::size_t>(i)] = Pose2D{wx, wy, wrap_angle(look_yaw)};
        }
    }

    void transition_to(MissionState next, double timestamp, const std::string& note) {
        if (next == state_) return;
        const MissionState prev = state_;
        state_ = next;
        dwell_started_ = false;

        std::cerr << "[STATE] " << to_string(prev) << " -> " << to_string(next)
                  << " t=" << std::fixed << std::setprecision(2) << timestamp << "s"
                  << " (" << note << ")\n";

        StateReport rep;
        rep.header.timestamp = timestamp;
        rep.header.frame_id = "odom";
        rep.state = state_;
        rep.prev_state = prev;
        rep.waypoint_index = wp_index_;
        rep.total_waypoints = static_cast<int>(waypoints_.size());
        rep.dist_to_target_m = last_dist_m_;
        rep.note = note;

        bus_.publish(topics::STATE, rep, "state=" + to_string(state_));
    }

    void on_command(const MissionCommand& cmd) {
        const double t = cmd.header.timestamp;
        const std::string& c = cmd.command;

        if (c == "EMERGENCY_STOP") {
            manual_linear_ = Vector3{};
            manual_angular_z_ = 0.0;
            transition_to(MissionState::EMERGENCY_STOP, t, "operator e-stop");
            publish_zero_cmd(t);
            return;
        }

        if (c == "RESET") {
            wp_index_ = 0;
            findings_count_ = 0;
            manual_linear_ = Vector3{};
            manual_angular_z_ = 0.0;
            transition_to(MissionState::IDLE, t, "system reset");
            publish_zero_cmd(t);
            return;
        }

        // Ignore all other commands while locked in EMERGENCY_STOP.
        if (state_ == MissionState::EMERGENCY_STOP) {
            std::cerr << "[STATE] IGNORED command=" << c << " (EMERGENCY_STOP active; send RESET)\n";
            publish_zero_cmd(t);
            return;
        }

        if (c == "START") {
            if (state_ == MissionState::IDLE || state_ == MissionState::DOCKED || state_ == MissionState::MANUAL) {
                wp_index_ = 0;
                transition_to(MissionState::UNDOCK, t, "mission started");
            }
        } else if (c == "PAUSE") {
            if (state_ == MissionState::UNDOCK || state_ == MissionState::INSPECT ||
                state_ == MissionState::RETURN || state_ == MissionState::MANUAL) {
                resume_state_ = state_;
                transition_to(MissionState::PAUSED, t, "mission paused");
                publish_zero_cmd(t);
            }
        } else if (c == "RESUME") {
            if (state_ == MissionState::PAUSED) {
                transition_to(resume_state_, t, "mission resumed");
            }
        } else if (c == "RETURN") {
            transition_to(MissionState::RETURN, t, "return to dock commanded");
        } else if (c == "MANUAL") {
            manual_linear_.x = clamp(cmd.manual_linear.x, -cfg_.max_linear_mps, cfg_.max_linear_mps);
            manual_linear_.y = clamp(cmd.manual_linear.y, -cfg_.max_linear_mps, cfg_.max_linear_mps);
            manual_angular_z_ = clamp(cmd.manual_angular_z, -cfg_.max_angular_rps, cfg_.max_angular_rps);
            transition_to(MissionState::MANUAL, t, "manual override");
        }
    }

    void on_imu(const ImuData& imu) {
        last_imu_ = imu;
        has_imu_ = true;
    }

    void on_detection(const Detection& det) {
        if (det.class_id != 0 && det.confidence >= 0.50) {
            ++findings_count_;
            std::cerr << "[STATE] FINDING #" << findings_count_
                      << " class=" << det.label
                      << " conf=" << std::fixed << std::setprecision(2) << det.confidence
                      << " temp=" << det.temperature_c << "C"
                      << " depth=" << det.depth_m << "m"
                      << " wp=W" << (wp_index_ + 1) << '\n';
        }
    }

    void on_odom(const Odometry& odom) {
        const double t = odom.header.timestamp;

        switch (state_) {
            case MissionState::IDLE:
            case MissionState::DOCKED:
            case MissionState::PAUSED:
            case MissionState::EMERGENCY_STOP:
                publish_zero_cmd(t);
                return;

            case MissionState::MANUAL: {
                Twist cmd;
                cmd.header.timestamp = t;
                cmd.header.frame_id = "base_link";
                cmd.linear = manual_linear_;
                cmd.angular.z = manual_angular_z_;
                publish_cmd(cmd);
                return;
            }

            case MissionState::UNDOCK: {
                if (drive_toward(odom, cfg_.undock_pose, t, false)) {
                    wp_index_ = 0;
                    transition_to(MissionState::INSPECT, t, "clear of dock, heading to W1");
                }
                return;
            }

            case MissionState::INSPECT: {
                const Pose2D& wp = waypoints_[static_cast<std::size_t>(wp_index_)];
                if (drive_toward(odom, wp, t, true)) {
                    if (wp_index_ + 1 < static_cast<int>(waypoints_.size())) {
                        ++wp_index_;
                        std::cerr << "[STATE] Waypoint complete -> advancing to W"
                                  << (wp_index_ + 1) << '\n';
                        publish_zero_cmd(t);
                    } else {
                        transition_to(MissionState::RETURN, t, "all waypoints W1-W6 inspected");
                    }
                }
                return;
            }

            case MissionState::RETURN: {
                if (drive_toward(odom, cfg_.dock_pose, t, false)) {
                    transition_to(MissionState::DOCKED, t, "docked safely");
                    publish_zero_cmd(t);
                }
                return;
            }
        }
    }

    // Returns true when target pose is reached (and optional dwell time completed).
    bool drive_toward(const Odometry& odom, const Pose2D& target, double t, bool use_dwell) {
        const double dx = target.x - odom.pose.x;
        const double dy = target.y - odom.pose.y;
        const double dist = std::hypot(dx, dy);
        last_dist_m_ = dist;

        // Fuse IMU yaw if fresh, otherwise fall back to odometry yaw.
        const double yaw = has_imu_ ? last_imu_.yaw : odom.pose.theta;
        const double e_yaw = wrap_angle(target.theta - yaw);

        const bool at_pose = (dist <= cfg_.pos_tolerance_m) && (std::fabs(e_yaw) <= cfg_.yaw_tolerance_rad);
        if (at_pose) {
            publish_zero_cmd(t);
            if (!use_dwell) return true;

            if (!dwell_started_) {
                dwell_started_ = true;
                dwell_start_t_ = t;
            }
            return (t - dwell_start_t_) >= cfg_.dwell_time_s;
        }

        dwell_started_ = false;

        // Rotate world error vector into body frame (base_link).
        const double c = std::cos(yaw);
        const double s = std::sin(yaw);
        const double ex_body =  c * dx + s * dy;
        const double ey_body = -s * dx + c * dy;

        Twist cmd;
        cmd.header.timestamp = t;
        cmd.header.frame_id = "base_link";
        cmd.linear.x  = clamp(cfg_.kp_linear * ex_body, -cfg_.max_linear_mps, cfg_.max_linear_mps);
        cmd.linear.y  = clamp(cfg_.kp_linear * ey_body, -cfg_.max_linear_mps, cfg_.max_linear_mps);
        cmd.angular.z = clamp(cfg_.kp_angular * e_yaw,  -cfg_.max_angular_rps, cfg_.max_angular_rps);

        publish_cmd(cmd);
        return false;
    }

    void publish_zero_cmd(double timestamp) {
        Twist cmd;
        cmd.header.timestamp = timestamp;
        cmd.header.frame_id = "base_link";
        publish_cmd(cmd);
    }

    void publish_cmd(const Twist& cmd) {
        std::ostringstream summary;
        summary << std::fixed << std::setprecision(3)
                << "linear.x=" << cmd.linear.x
                << " linear.y=" << cmd.linear.y
                << " angular.z=" << cmd.angular.z;
        bus_.publish(topics::CMD_VEL, cmd, summary.str());
    }

    MessageBus& bus_;
    Config cfg_;
    std::array<Pose2D, 6> waypoints_{};

    MissionState state_{MissionState::IDLE};
    MissionState resume_state_{MissionState::INSPECT};
    int wp_index_{0};
    int findings_count_{0};
    double last_dist_m_{0.0};

    bool has_imu_{false};
    ImuData last_imu_{};

    bool dwell_started_{false};
    double dwell_start_t_{0.0};

    Vector3 manual_linear_{};
    double manual_angular_z_{0.0};
};

}  // namespace space_inspector

// ============================================================================
// Entry point: JSON-lines bridge on stdin (in) / stdout (out)
// ============================================================================

int main() {
    using namespace space_inspector;

    MessageBus bus(/*enable_logs=*/true);

    // Bridge outbound MessageBus topics -> stdout JSON-lines
    bus.subscribe<Twist>(
        topics::CMD_VEL,
        "stdout_bridge",
        [](const Twist& cmd) {
            std::cout << serialize_cmd_vel(cmd) << '\n' << std::flush;
        }
    );

    bus.subscribe<StateReport>(
        topics::STATE,
        "stdout_bridge",
        [](const StateReport& rep) {
            std::cout << serialize_state(rep) << '\n' << std::flush;
        }
    );

    MissionBrain::Config cfg;
    MissionBrain brain(bus, cfg);

    // Print generated inspection ring W1..W6 for easy visual verification.
    std::cerr << "[STATE] Initialized in IDLE with W1-W6 orbit (radius="
              << std::fixed << std::setprecision(2) << cfg.orbit_radius_m
              << "m around satellite at (" << cfg.sat_center_x
              << ", " << cfg.sat_center_y << ")m)\n";
    for (std::size_t i = 0; i < brain.waypoints().size(); ++i) {
        const auto& wp = brain.waypoints()[i];
        std::cerr << "[STATE]   W" << (i + 1)
                  << ": x=" << wp.x << "m, y=" << wp.y
                  << "m, theta=" << wp.theta << "rad\n";
    }

    // Read JSON-lines from stdin until EOF.
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;

        const std::string topic = json_get_string(line, "topic");
        const double timestamp  = json_get_double(line, "timestamp", 0.0);
        const std::string frame = json_get_string(line, "frame_id", "odom");

        if (topic == topics::ODOM) {
            Odometry odom;
            odom.header = Header{timestamp, frame};
            odom.child_frame_id = json_get_string(line, "child_frame_id", "base_link");

            const std::string pose = json_get_object(line, "pose");
            odom.pose.x     = json_get_double(pose, "x", 0.0);
            odom.pose.y     = json_get_double(pose, "y", 0.0);
            odom.pose.theta = json_get_double(pose, "theta", 0.0);

            const std::string twist  = json_get_object(line, "twist");
            const std::string linear = json_get_object(twist, "linear");
            const std::string angular = json_get_object(twist, "angular");
            odom.linear_velocity.x   = json_get_double(linear, "x", 0.0);
            odom.linear_velocity.y   = json_get_double(linear, "y", 0.0);
            odom.angular_velocity_z  = json_get_double(angular, "z", 0.0);

            std::ostringstream s;
            s << std::fixed << std::setprecision(2)
              << "x=" << odom.pose.x << " y=" << odom.pose.y << " theta=" << odom.pose.theta;
            bus.publish(topics::ODOM, odom, s.str());
        } else if (topic == topics::IMU) {
            ImuData imu;
            imu.header = Header{timestamp, frame};
            imu.yaw = json_get_double(line, "yaw", 0.0);
            imu.angular_velocity_z = json_get_double(line, "angular_velocity_z", 0.0);
            imu.linear_accel_x = json_get_double(line, "linear_accel_x", 0.0);
            imu.linear_accel_y = json_get_double(line, "linear_accel_y", 0.0);
            bus.publish(topics::IMU, imu);
        } else if (topic == topics::DETECTIONS) {
            Detection det;
            det.header = Header{timestamp, frame};
            det.class_id      = json_get_int(line, "class_id", 0);
            det.label         = json_get_string(line, "label", "clean");
            det.confidence    = json_get_double(line, "confidence", 0.0);
            det.x             = json_get_double(line, "x", 0.0);
            det.y             = json_get_double(line, "y", 0.0);
            det.temperature_c = json_get_double(line, "temperature_c", 0.0);
            det.depth_m       = json_get_double(line, "depth_m", 0.0);
            bus.publish(topics::DETECTIONS, det, "class=" + det.label);
        } else if (topic == topics::MISSION_CMD) {
            MissionCommand cmd;
            cmd.header = Header{timestamp, frame};
            cmd.command = json_get_string(line, "command", "NONE");

            const std::string linear  = json_get_object(line, "linear");
            const std::string angular = json_get_object(line, "angular");
            cmd.manual_linear.x   = json_get_double(linear, "x", 0.0);
            cmd.manual_linear.y   = json_get_double(linear, "y", 0.0);
            cmd.manual_angular_z  = json_get_double(angular, "z", 0.0);

            bus.publish(topics::MISSION_CMD, cmd, "cmd=" + cmd.command);
        } else {
            std::cerr << "[WARN] Unknown topic ignored: '" << topic << "'\n";
        }
    }

    return 0;
}
