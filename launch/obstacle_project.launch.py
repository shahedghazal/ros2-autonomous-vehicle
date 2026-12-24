import os

from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch.actions import SetEnvironmentVariable
from launch_ros.actions import Node


def generate_launch_description():

    package_source = os.path.expanduser(
        "~/aire475_ws/src/"
        "aire475_autonomous"
    )

    world_path = os.path.join(
        package_source,
        "worlds",
        "aire475_obstacle_world.sdf",
    )

    model_path = os.path.join(
        package_source,
        "models",
    )

    existing_resource_path = os.environ.get(
        "GZ_SIM_RESOURCE_PATH",
        "",
    )

    resource_path = (
        model_path
        + (
            ":"
            + existing_resource_path
            if existing_resource_path
            else ""
        )
    )

    gazebo = ExecuteProcess(
        cmd=[
            "gz",
            "sim",
            "-r",
            "--render-engine",
            "ogre",
            world_path,
        ],
        output="screen",
    )

    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            (
                "/camera/image"
                "@sensor_msgs/msg/Image"
                "[gz.msgs.Image"
            ),
            (
                "/model/aire475_vehicle/cmd_vel"
                "@geometry_msgs/msg/Twist"
                "]gz.msgs.Twist"
            ),
        ],
        output="screen",
    )

    traffic_manager = Node(
        package="aire475_autonomous",
        executable=(
            "obstacle_traffic_light_manager"
        ),
        output="screen",
    )

    # Lane following and traffic-light controller.
    # Its command is redirected to the supervisor.
    lane_controller = Node(
        package="aire475_autonomous",
        executable=(
            "obstacle_lane_controller"
        ),
        remappings=[
            (
                "/model/aire475_vehicle/cmd_vel",
                "/lane_cmd_vel",
            ),
        ],
        output="screen",
    )

    # Obstacle supervisor publishes the final vehicle command.
    avoidance_supervisor = Node(
        package="aire475_autonomous",
        executable="obstacle_avoidance",
        output="screen",
    )

    return LaunchDescription([
        SetEnvironmentVariable(
            "GZ_SIM_RESOURCE_PATH",
            resource_path,
        ),
        gazebo,
        bridge,
        traffic_manager,
        lane_controller,
        avoidance_supervisor,
    ])
