# Gazebo Fortress + ROS 2 Humble Digital Twin Checklist

This checklist maps the current standalone C++17 + Python 3 simulator straight into **Gazebo Fortress** with zero changes to `MissionBrain` (`cpp_core/mission_brain.cpp`) or `DefectDetector` (`vision_py/detector.py`).

## 1. World Settings (`space_arena.sdf`)

- Set `<gravity>0 0 0</gravity>` for orbital free-flyer motion.
- Place the **target satellite** model at `(3.0, 0.0, 0.0)` m (hull radius `0.90 m`, height `1.30 m`).
- Spawn the **inspector robot** at the dock pose `(0.0, 0.0, 0.0)` m, yaw `0.0 rad`.
- Load core Gazebo Fortress system plugins:
  - `gz-sim-physics-system`
  - `gz-sim-user-commands-system`
  - `gz-sim-scene-broadcaster-system`
  - `gz-sim-sensors-system` (`<render_engine>ogre2</render_engine>`)
  - `gz-sim-imu-system`

## 2. Required URDF / SDF Links & TF Tree

Keep these exact frame names so they match `cpp_core/bus.hpp` and `vision_py/`:

```text
odom
 └── base_link                  # Inspector center of mass (~0.22 m radius)
      ├── imu_link              # Fixed joint at (0, 0, 0)
      ├── camera_link           # Fixed joint at (+0.22, 0, 0) pointing +X forward
      │    └── camera_optical_frame  # Fixed rpy=(-pi/2, 0, -pi/2) (ROS optical Z-forward)
      ├── rgb_sensor            # Mounted on camera_link
      ├── thermal_sensor        # Mounted on camera_link (co-located with RGB)
      └── depth_sensor          # Mounted on camera_link (co-located with RGB)
```

## 3. Robot Motion & Odometry Plugins (on `inspector` model)

- **`gz-sim-velocity-control-system`**: subscribe to `/inspector/cmd_vel` to drive holonomic body-frame `(linear.x, linear.y, angular.z)` in SI units.
- **`gz-sim-odometry-publisher-system`**: publish `/inspector/odom` with `odom_frame=odom` and `robot_base_frame=base_link` (`20–50 Hz`).

## 4. Sensor Plugins

| Sensor | Link | Topic | Key Settings (match `WorldConfig`) |
| --- | --- | --- | --- |
| RGB camera (`type="camera"`) | `camera_link` | `/inspector/rgb/image_raw` | `horizontal_fov: 1.0472 rad` (60°), `240x180` (or `640x480` for YOLO), `R8G8B8`, `10–30 Hz` |
| Thermal camera (`type="thermal"`) | `camera_link` | `/inspector/thermal/image_raw` | Same FOV & resolution; Gazebo outputs **Kelvin** (`°C = K - 273.15`) |
| Depth camera (`type="depth_camera"`) | `camera_link` | `/inspector/depth/image_raw` | Same FOV & resolution, clip `0.1–6.0 m`; Gazebo outputs **meters** (`mm = m * 1000.0`) |
| IMU (`type="imu"`) | `imu_link` | `/inspector/imu` | `50–100 Hz`, realistic angular velocity & linear accel noise |

For thermal defects in Gazebo, add `gz-sim-thermal-system` on target satellite hotspot meshes with elevated temperature (`~361 K` ≈ `88 °C` to match `hotspot_w3_bus`).

## 5. Bridging & Drop-In Notes

1. Start Gazebo Fortress with your `space_arena.sdf`.
2. Start the bridge:
   ```bash
   ros2 run ros_gz_bridge parameter_bridge \
     --ros-args -p config_file:=config/ros_gz_bridge.yaml
   ```
3. Verify topics arrive in SI units:
   ```bash
   ros2 topic list | grep /inspector
   ros2 topic hz /inspector/odom /inspector/rgb/image_raw /inspector/imu
   ```
4. **Drop-in adapters (the only glue code you add):**
   - **C++**: Wrap `MissionBrain` in a small `rclcpp::Node` that maps `MessageBus::publish/subscribe` directly to `rclcpp::Publisher`/`rclcpp::Subscription` on `/inspector/cmd_vel`, `/inspector/odom`, `/inspector/imu`, `/inspector/detections`, `/inspector/mission_cmd`, and `/inspector/state`.
   - **Python**: Subscribe via `message_filters.ApproximateTimeSynchronizer` to `/inspector/{rgb,thermal,depth}/image_raw`, convert with `cv_bridge` (Thermal `K -> °C`, Depth `m -> mm`), and call `DefectDetector.detect(bundle, robot_pose)` unchanged.
