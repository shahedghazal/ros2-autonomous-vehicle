from glob import glob
import os

from setuptools import find_packages, setup


package_name = "aire475_autonomous"


setup(
    name=package_name,
    version="1.1.0",

    packages=find_packages(
        exclude=["test"]
    ),

    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        (
            "share/" + package_name,
            ["package.xml"],
        ),
        (
            os.path.join(
                "share",
                package_name,
                "launch",
            ),
            glob("launch/*.launch.py"),
        ),
    ],

    install_requires=["setuptools"],
    zip_safe=True,

    maintainer="Shahed Ghazal",
    maintainer_email="maintainer@example.com",

    description=(
        "AIRE 475 Gazebo autonomous vehicle "
        "with PID lane keeping, traffic-light "
        "response and adaptive speed control"
    ),

    license="Apache-2.0",

    entry_points={
        "console_scripts": [
            (
                "perception_check = "
                "aire475_autonomous.perception_check:main"
            ),
            (
                "traffic_light_manager = "
                "aire475_autonomous."
                "traffic_light_manager:main"
            ),
            (
                "final_controller = "
                "aire475_autonomous."
                "final_controller:main"
            ),
            (
                "curved_controller = "
                "aire475_autonomous."
                "curved_controller:main"
            ),
            (
                "curved_traffic_light_manager = "
                "aire475_autonomous."
                "curved_traffic_light_manager:main"
            ),
            "obstacle_avoidance = aire475_autonomous.obstacle_avoidance:main",
            "obstacle_traffic_light_manager = aire475_autonomous.obstacle_traffic_light_manager:main",
            "obstacle_lane_controller = aire475_autonomous.obstacle_lane_controller:main",
        ],
    },
)
