# Autonomous Vehicle Simulation (ROS 2 + Gazebo)

A camera-based self-driving car in Gazebo, built as a team project for the AIRE475 course.

**[Watch the demo video](https://youtu.be/X3IpOCFvC6M)**

## Features
- Lane keeping with a PID steering controller
- Traffic light and stop line detection
- Straight and curved tracks
- Obstacle avoidance and end-of-road stopping

## My contribution
I developed the obstacle avoidance scenario:
- Orange obstacle detection using HSV segmentation and contours
- A finite-state machine that overrides lane following when needed
- Partial heading correction to return to the road
- End-of-road detection and stopping

## Built with
Python, ROS 2 Jazzy, Gazebo, OpenCV, NumPy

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
