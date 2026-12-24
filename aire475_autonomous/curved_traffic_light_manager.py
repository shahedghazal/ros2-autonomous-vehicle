import subprocess
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class TrafficLightManager(Node):

    def __init__(self):
        super().__init__("curved_traffic_light_manager")

        self.state_publisher = self.create_publisher(
            String,
            "/traffic_light/state",
            10,
        )

        self.current_state = "RED"
        self.start_time = time.monotonic()
        self.initialized = False
        self.changed_to_green = False

        # Red once, then green permanently.
        self.red_duration = 30.0

        self.timer = self.create_timer(
            0.25,
            self.timer_callback,
        )

        self.get_logger().info(
            "Curved-road traffic-light manager started."
        )

    def timer_callback(self):
        elapsed = time.monotonic() - self.start_time

        # Wait for the Gazebo service.
        if not self.initialized:
            if elapsed < 3.0:
                return

            self.set_state("RED")
            self.start_time = time.monotonic()
            self.initialized = True
            return

        elapsed = time.monotonic() - self.start_time

        if (
            not self.changed_to_green
            and elapsed >= self.red_duration
        ):
            self.set_state("GREEN")
            self.changed_to_green = True

        # Publish continuously, so the controller cannot miss it.
        self.publish_state()

    def set_state(self, state):
        # Keep the current model positions already used
        # by your working simulation.
        visible = (2.52461, 2.57778, 0.0)
        parked = (50.0, 50.0, -5.0)

        if state == "RED":
            self.move_model(
                "traffic_light_green",
                *parked,
            )

            self.move_model(
                "traffic_light_red",
                *visible,
            )

        else:
            self.move_model(
                "traffic_light_red",
                *parked,
            )

            self.move_model(
                "traffic_light_green",
                *visible,
            )

        self.current_state = state
        self.publish_state()

        self.get_logger().info(
            f"TRAFFIC LIGHT CHANGED TO {state}"
        )

    def publish_state(self):
        message = String()
        message.data = self.current_state

        self.state_publisher.publish(message)

    def move_model(
        self,
        model_name,
        x,
        y,
        z,
    ):
        request = (
            f'name: "{model_name}", '
            f'position: {{x: {x}, y: {y}, z: {z}}}'
        )

        command = [
            "gz",
            "service",
            "-s",
            "/world/aire475_curved_world/set_pose",
            "--reqtype",
            "gz.msgs.Pose",
            "--reptype",
            "gz.msgs.Boolean",
            "--timeout",
            "2000",
            "--req",
            request,
        ]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=4.0,
                check=False,
            )

            if result.returncode != 0:
                self.get_logger().error(
                    f"Failed to move {model_name}: "
                    f"{result.stderr.strip()}"
                )

        except subprocess.TimeoutExpired:
            self.get_logger().error(
                f"Timed out moving {model_name}."
            )


def main(args=None):
    rclpy.init(args=args)

    node = TrafficLightManager()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
