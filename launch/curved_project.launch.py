from pathlib import Path

from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node


def generate_launch_description():
    world_file = str(
        Path.home()
        / "aire475_ws/src/aire475_autonomous/"
          "worlds/aire475_curved_world.sdf"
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

    curved_traffic_light_manager = Node(
        package="aire475_autonomous",
        executable="curved_traffic_light_manager",
        output="screen",
    )

    curved_controller = Node(
        package="aire475_autonomous",
        executable="curved_controller",
        output="screen",
    )

    return LaunchDescription([
        gazebo,
        bridge,
        curved_traffic_light_manager,
        curved_controller,
    ])
