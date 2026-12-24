# Autonomous Vehicle Simulation (ROS 2 + Gazebo)

A camera-based self-driving car in Gazebo, built for the AIRE475 course.

## Features
- Lane keeping with a PID steering controller
- Traffic light detection and stop-line handling
- Slower speed near the stop line
- Obstacle detection and avoidance
- Straight and curved tracks

## Built with
Python, ROS 2, Gazebo, OpenCV, NumPy

## Scenarios
| Launch file | Scenario |
|---|---|
| `final_project.launch.py` | Lane keeping and traffic lights |
| `curved_project.launch.py` | Curved track |
| `obstacle_project.launch.py` | Obstacle avoidance |

## How to run
The launch files expect the package at `~/aire475_ws/src/aire475_autonomous`.

```bash
mkdir -p ~/aire475_ws/src
cd ~/aire475_ws/src
git clone https://github.com/shahedghazal/ros2-autonomous-vehicle.git aire475_autonomous
cd ~/aire475_ws
colcon build
source install/setup.bash
export GZ_SIM_RESOURCE_PATH=~/aire475_ws/src/aire475_autonomous/models:$GZ_SIM_RESOURCE_PATH
ros2 launch aire475_autonomous final_project.launch.py
```

Requires ROS 2, Gazebo (`gz sim`), `ros_gz_bridge`, `cv_bridge` and OpenCV.
