from pathlib import Path

from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node


def generate_launch_description():
    world_file = str(
        Path.home()
        / "aire475_ws/src/aire475_autonomous/"
          "worlds/aire475_world.sdf"
    )

    gazebo = ExecuteProcess(
        cmd=[
            "gz",
            "sim",
            "-r",
            "--render-engine-gui",
            "ogre",
            "--render-engine-server",
            "ogre",
            world_file,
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
                "@gz.msgs.Image"
            ),
            (
                "/model/aire475_vehicle/cmd_vel"
                "@geometry_msgs/msg/Twist"
                "]gz.msgs.Twist"
            ),
        ],
        output="screen",
    )

    traffic_light_manager = Node(
        package="aire475_autonomous",
        executable="traffic_light_manager",
        output="screen",
    )

    final_controller = Node(
        package="aire475_autonomous",
        executable="final_controller",
        output="screen",
    )

    return LaunchDescription([
        gazebo,
        bridge,
        traffic_light_manager,
        final_controller,
    ])
