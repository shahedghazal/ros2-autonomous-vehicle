import time

import cv2
import numpy as np
import rclpy

from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class ObstacleAvoidance(Node):

    FOLLOW = "FOLLOWING LANE"
    AVOID = "AVOIDING OBSTACLE"
    STRAIGHTEN = "STRAIGHTENING VEHICLE"
    ROAD_FOLLOW = "OBSTACLE PASSED - MOVING STRAIGHT"
    STOPPED_END = "STOPPED AT END OF ROAD"

    def __init__(self):
        super().__init__(
            "obstacle_avoidance"
        )

        self.bridge = CvBridge()

        # Command from the working lane and traffic-light
        # controller.
        self.create_subscription(
            Twist,
            "/lane_cmd_vel",
            self.lane_command_callback,
            10,
        )

        self.create_subscription(
            Image,
            "/camera/image",
            self.image_callback,
            qos_profile_sensor_data,
        )

        # Final command sent to Gazebo.
        self.command_publisher = self.create_publisher(
            Twist,
            "/model/aire475_vehicle/cmd_vel",
            10,
        )

        self.timer = self.create_timer(
            0.05,
            self.control_callback,
        )

        self.latest_lane_command = Twist()
        self.latest_final_command = Twist()

        self.state = self.FOLLOW
        self.state_start_time = time.monotonic()

        self.image_width = 640
        self.image_height = 480

        # Obstacle information.
        self.obstacle_detected = False
        self.obstacle_area = 0.0
        self.obstacle_bottom_ratio = 0.0
        self.obstacle_box = None
        self.obstacle_center_x = None

        # Road information.
        self.road_centroid_x = None
        self.road_left_x = None
        self.road_right_x = None
        self.road_width_pixels = 0
        self.road_ratio = 0.0

        self.avoidance_target_x = None

        # State confirmation counters.
        self.trigger_frames = 0
        self.required_trigger_frames = 3

        self.clear_frames = 0
        self.required_clear_frames = 8

        self.end_frames = 0
        self.required_end_frames = 8

        # Movement settings.
        self.avoidance_speed = 0.30
        self.road_follow_speed = 0.38

        self.avoidance_gain = 0.0035
        self.maximum_avoidance_turn = 0.48

        self.last_avoidance_steering = 0.0

        # Estimate how much the vehicle rotated while
        # avoiding the obstacle. The straightening state
        # applies the opposite rotation before moving ahead.
        self.heading_offset = 0.0
        self.last_control_time = time.monotonic()

        self.straighten_speed = 0.20
        self.straighten_gain = 1.2
        self.maximum_straighten_turn = 0.20

        self.straighten_frames = 0
        self.required_straighten_frames = 5
        self.heading_tolerance = 0.018

        self.get_logger().info(
            "Final vision-guided obstacle avoidance started."
        )

    def lane_command_callback(self, message):
        self.latest_lane_command = message

    def image_callback(self, message):
        frame = self.bridge.imgmsg_to_cv2(
            message,
            desired_encoding="bgr8",
        )

        self.image_height, self.image_width = (
            frame.shape[:2]
        )

        (
            self.obstacle_detected,
            self.obstacle_area,
            self.obstacle_box,
            self.obstacle_bottom_ratio,
            orange_mask,
        ) = self.detect_obstacle(frame)

        if self.obstacle_box is not None:
            (
                obstacle_x,
                _,
                obstacle_width,
                _,
            ) = self.obstacle_box

            self.obstacle_center_x = (
                obstacle_x
                + obstacle_width / 2.0
            )

        else:
            self.obstacle_center_x = None

        (
            road_mask,
            self.road_centroid_x,
            self.road_left_x,
            self.road_right_x,
            self.road_width_pixels,
            self.road_ratio,
        ) = self.detect_road(
            frame,
            orange_mask,
        )

        self.avoidance_target_x = (
            self.calculate_avoidance_target()
        )

        self.update_state_counters()

        self.draw_debug(
            frame,
            road_mask,
            orange_mask,
        )

    def update_state_counters(self):

        # Trigger only after the green light releases the
        # vehicle and the obstacle becomes close.
        trigger_condition = (
            self.state == self.FOLLOW
            and self.latest_lane_command.linear.x > 0.10
            and self.obstacle_detected
            and self.obstacle_area >= 500
            and self.obstacle_bottom_ratio >= 0.45
        )

        if trigger_condition:
            self.trigger_frames += 1
        else:
            self.trigger_frames = 0

        if (
            self.state == self.FOLLOW
            and self.trigger_frames
            >= self.required_trigger_frames
        ):
            self.enter_state(
                self.AVOID
            )

        # Confirm that the obstacle has left the camera
        # before moving straight.
        if self.state == self.AVOID:
            if self.obstacle_detected:
                self.clear_frames = 0
            else:
                self.clear_frames += 1
        else:
            self.clear_frames = 0

        avoid_elapsed = (
            time.monotonic()
            - self.state_start_time
        )

        if (
            self.state == self.AVOID
            and avoid_elapsed >= 1.0
            and self.clear_frames
            >= self.required_clear_frames
        ):
            self.enter_state(
                self.STRAIGHTEN
            )

        # Detect the end of the road only after the
        # obstacle has been passed.
        if self.state == self.ROAD_FOLLOW:

            road_missing = (
                self.road_centroid_x is None
                or self.road_ratio < 0.26
                or self.road_width_pixels
                < int(self.image_width * 0.28)
            )

            if road_missing:
                self.end_frames += 1
            else:
                self.end_frames = 0

            road_follow_elapsed = (
                time.monotonic()
                - self.state_start_time
            )

            if (
                road_follow_elapsed >= 1.5
                and self.end_frames
                >= self.required_end_frames
            ):
                self.enter_state(
                    self.STOPPED_END
                )

    def calculate_avoidance_target(self):

        if (
            self.obstacle_center_x is None
            or self.road_centroid_x is None
            or self.obstacle_box is None
        ):
            return None

        width = self.image_width
        clearance = int(width * 0.10)

        road_left = (
            self.road_left_x
            if self.road_left_x is not None
            else int(width * 0.12)
        )

        road_right = (
            self.road_right_x
            if self.road_right_x is not None
            else int(width * 0.88)
        )

        (
            obstacle_x,
            _,
            obstacle_width,
            _,
        ) = self.obstacle_box

        obstacle_left = obstacle_x
        obstacle_right = (
            obstacle_x + obstacle_width
        )

        # Obstacle on the right side:
        # select free road space on the left.
        if (
            self.obstacle_center_x
            >= self.road_centroid_x
        ):
            safe_right = max(
                road_left + 20,
                obstacle_left - clearance,
            )

            target = (
                road_left + safe_right
            ) / 2.0

        # Obstacle on the left side:
        # select free road space on the right.
        else:
            safe_left = min(
                road_right - 20,
                obstacle_right + clearance,
            )

            target = (
                safe_left + road_right
            ) / 2.0

        return float(
            np.clip(
                target,
                road_left + 15,
                road_right - 15,
            )
        )

    def control_callback(self):
        command = Twist()

        current_control_time = time.monotonic()

        delta_time = float(
            np.clip(
                current_control_time
                - self.last_control_time,
                0.01,
                0.10,
            )
        )

        self.last_control_time = current_control_time

        if self.state == self.FOLLOW:

            command = self.copy_twist(
                self.latest_lane_command
            )

        elif self.state == self.AVOID:

            command.linear.x = (
                self.avoidance_speed
            )

            if self.avoidance_target_x is not None:

                error = (
                    self.avoidance_target_x
                    - self.image_width / 2.0
                )

                # Same physical steering convention that
                # worked in the successful avoidance test.
                steering = (
                    -self.avoidance_gain
                    * error
                )

                steering = float(
                    np.clip(
                        steering,
                        -self.maximum_avoidance_turn,
                        self.maximum_avoidance_turn,
                    )
                )

                # Smooth steering changes.
                steering = (
                    0.75
                    * self.last_avoidance_steering
                    + 0.25
                    * steering
                )

                self.last_avoidance_steering = (
                    steering
                )

                command.angular.z = steering

            else:
                # Gradually straighten as the obstacle
                # leaves the image.
                command.angular.z = (
                    self.last_avoidance_steering
                    * 0.75
                )

                self.last_avoidance_steering = (
                    command.angular.z
                )

            # Accumulate the complete rotation commanded
            # during obstacle avoidance.
            self.heading_offset += (
                command.angular.z * delta_time
            )

        elif self.state == self.STRAIGHTEN:

            # Apply the opposite rotation until the estimated
            # heading returns to its original straight angle.
            command.linear.x = (
                self.straighten_speed
            )

            steering = float(
                np.clip(
                    -self.straighten_gain
                    * self.heading_offset,
                    -self.maximum_straighten_turn,
                    self.maximum_straighten_turn,
                )
            )

            if (
                abs(self.heading_offset)
                <= self.heading_tolerance
            ):
                command.angular.z = 0.0
                self.straighten_frames += 1

            else:
                command.angular.z = steering
                self.straighten_frames = 0

            # Update the remaining estimated angle.
            self.heading_offset += (
                command.angular.z * delta_time
            )

            if (
                self.straighten_frames
                >= self.required_straighten_frames
            ):
                self.heading_offset = 0.0
                command.angular.z = 0.0

                self.enter_state(
                    self.ROAD_FOLLOW
                )

        elif self.state == self.ROAD_FOLLOW:

            # Obstacle has been passed.
            # Wheels are straight and the vehicle continues
            # forward without another left/right maneuver.
            road_visible = (
                self.road_centroid_x is not None
                and self.road_ratio >= 0.26
                and self.road_width_pixels
                >= int(self.image_width * 0.28)
            )

            if road_visible:
                command.linear.x = (
                    self.road_follow_speed
                )
            else:
                # Slow while confirming the road ending.
                command.linear.x = 0.18

            command.angular.z = 0.0

        elif self.state == self.STOPPED_END:

            command.linear.x = 0.0
            command.angular.z = 0.0

        self.latest_final_command = command

        self.command_publisher.publish(
            command
        )

    @staticmethod
    def copy_twist(source):
        command = Twist()

        command.linear.x = source.linear.x
        command.linear.y = source.linear.y
        command.linear.z = source.linear.z

        command.angular.x = source.angular.x
        command.angular.y = source.angular.y
        command.angular.z = source.angular.z

        return command

    def enter_state(self, new_state):
        self.state = new_state
        self.state_start_time = (
            time.monotonic()
        )

        if new_state == self.AVOID:
            self.last_avoidance_steering = 0.0
            self.heading_offset = 0.0
            self.straighten_frames = 0

        if new_state == self.STRAIGHTEN:
            self.straighten_frames = 0

            # Apply only a partial right correction.
            # A full correction sends the vehicle back
            # toward the obstacle.
            self.heading_offset *= 0.65

        if new_state == self.ROAD_FOLLOW:
            self.last_avoidance_steering = 0.0
            self.heading_offset = 0.0
            self.straighten_frames = 0

        self.get_logger().info(
            f"OBSTACLE STATE: {new_state}"
        )

    @staticmethod
    def detect_obstacle(frame):
        height, width = frame.shape[:2]

        roi_x1 = int(width * 0.18)
        roi_x2 = int(width * 0.90)

        roi_y1 = int(height * 0.20)
        roi_y2 = int(height * 0.96)

        roi = frame[
            roi_y1:roi_y2,
            roi_x1:roi_x2,
        ]

        hsv = cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2HSV,
        )

        orange_mask = cv2.inRange(
            hsv,
            np.array([0, 120, 70]),
            np.array([24, 255, 255]),
        )

        kernel = np.ones(
            (5, 5),
            dtype=np.uint8,
        )

        orange_mask = cv2.morphologyEx(
            orange_mask,
            cv2.MORPH_OPEN,
            kernel,
        )

        orange_mask = cv2.morphologyEx(
            orange_mask,
            cv2.MORPH_CLOSE,
            kernel,
        )

        contours, _ = cv2.findContours(
            orange_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        best_area = 0.0
        best_box = None

        for contour in contours:
            area = cv2.contourArea(contour)

            if area < 70:
                continue

            x, y, box_width, box_height = (
                cv2.boundingRect(contour)
            )

            if (
                box_width < 8
                or box_height < 8
            ):
                continue

            aspect_ratio = (
                box_width
                / max(box_height, 1)
            )

            if not 0.30 <= aspect_ratio <= 3.5:
                continue

            if area > best_area:
                best_area = area

                best_box = (
                    x + roi_x1,
                    y + roi_y1,
                    box_width,
                    box_height,
                )

        full_mask = np.zeros(
            (height, width),
            dtype=np.uint8,
        )

        full_mask[
            roi_y1:roi_y2,
            roi_x1:roi_x2,
        ] = orange_mask

        if best_box is None:
            return (
                False,
                0.0,
                None,
                0.0,
                full_mask,
            )

        (
            box_x,
            box_y,
            box_width,
            box_height,
        ) = best_box

        bottom_ratio = (
            box_y + box_height
        ) / float(height)

        return (
            True,
            best_area,
            best_box,
            bottom_ratio,
            full_mask,
        )

    @staticmethod
    def detect_road(
        frame,
        orange_mask,
    ):
        height, width = frame.shape[:2]

        hsv = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV,
        )

        # Dark asphalt road mask.
        road_mask = cv2.inRange(
            hsv,
            np.array([0, 0, 0]),
            np.array([180, 255, 115]),
        )

        # Ignore sky and distant scenery.
        road_mask[
            0:int(height * 0.43),
            :,
        ] = 0

        expanded_obstacle = cv2.dilate(
            orange_mask,
            np.ones(
                (11, 11),
                dtype=np.uint8,
            ),
            iterations=1,
        )

        road_mask = cv2.bitwise_and(
            road_mask,
            cv2.bitwise_not(
                expanded_obstacle
            ),
        )

        road_mask = cv2.morphologyEx(
            road_mask,
            cv2.MORPH_CLOSE,
            np.ones(
                (11, 11),
                dtype=np.uint8,
            ),
        )

        analysis_y1 = int(height * 0.55)
        analysis_y2 = int(height * 0.86)

        analysis = road_mask[
            analysis_y1:analysis_y2,
            :,
        ]

        column_counts = np.count_nonzero(
            analysis,
            axis=0,
        )

        required_pixels = max(
            3,
            int(
                analysis.shape[0]
                * 0.18
            ),
        )

        valid_columns = np.where(
            column_counts >= required_pixels
        )[0]

        if valid_columns.size == 0:
            road_left = None
            road_right = None
            road_centroid = None
            road_width = 0

        else:
            road_left = int(
                valid_columns[0]
            )

            road_right = int(
                valid_columns[-1]
            )

            road_width = (
                road_right - road_left
            )

            moments = cv2.moments(
                analysis
            )

            if moments["m00"] > 0:
                road_centroid = (
                    moments["m10"]
                    / moments["m00"]
                )
            else:
                road_centroid = (
                    road_left + road_right
                ) / 2.0

        bottom = road_mask[
            int(height * 0.70):
            int(height * 0.94),
            int(width * 0.05):
            int(width * 0.95),
        ]

        road_ratio = (
            np.count_nonzero(bottom)
            / float(bottom.size)
            if bottom.size > 0
            else 0.0
        )

        return (
            road_mask,
            road_centroid,
            road_left,
            road_right,
            road_width,
            road_ratio,
        )

    def draw_debug(
        self,
        frame,
        road_mask,
        orange_mask,
    ):
        debug = frame.copy()

        if self.obstacle_box is not None:
            (
                x,
                y,
                box_width,
                box_height,
            ) = self.obstacle_box

            cv2.rectangle(
                debug,
                (x, y),
                (
                    x + box_width,
                    y + box_height,
                ),
                (0, 140, 255),
                3,
            )

            cv2.putText(
                debug,
                "OBSTACLE",
                (
                    x,
                    max(25, y - 8),
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 140, 255),
                2,
            )

        target_y = int(
            self.image_height * 0.68
        )

        if self.road_centroid_x is not None:
            cv2.circle(
                debug,
                (
                    int(self.road_centroid_x),
                    target_y,
                ),
                8,
                (255, 255, 0),
                -1,
            )

        if self.avoidance_target_x is not None:
            cv2.circle(
                debug,
                (
                    int(self.avoidance_target_x),
                    target_y,
                ),
                11,
                (255, 0, 255),
                -1,
            )

            cv2.line(
                debug,
                (
                    self.image_width // 2,
                    self.image_height - 1,
                ),
                (
                    int(self.avoidance_target_x),
                    target_y,
                ),
                (255, 0, 255),
                3,
            )

        information = [
            "BONUS CASE: VISION-GUIDED OBSTACLE AVOIDANCE",
            f"State: {self.state}",
            f"Obstacle detected: {self.obstacle_detected}",
            f"Obstacle area: {self.obstacle_area:.0f}",
            (
                f"Obstacle bottom: "
                f"{self.obstacle_bottom_ratio:.2f}"
            ),
            (
                f"Road centre: "
                f"{self.road_centroid_x}"
            ),
            (
                f"Avoidance target: "
                f"{self.avoidance_target_x}"
            ),
            (
                f"Road width: "
                f"{self.road_width_pixels} px"
            ),
            (
                f"Road ratio: "
                f"{self.road_ratio:.2f}"
            ),
            (
                f"Trigger: "
                f"{self.trigger_frames}/"
                f"{self.required_trigger_frames}"
            ),
            (
                f"Obstacle clear: "
                f"{self.clear_frames}/"
                f"{self.required_clear_frames}"
            ),
            (
                f"End detection: "
                f"{self.end_frames}/"
                f"{self.required_end_frames}"
            ),
            (
                f"Final speed: "
                f"{self.latest_final_command.linear.x:.2f}"
            ),
            (
                f"Heading offset: "
                f"{self.heading_offset:.3f}"
            ),
            (
                f"Straighten confirmation: "
                f"{self.straighten_frames}/"
                f"{self.required_straighten_frames}"
            ),
            (
                f"Final steering: "
                f"{self.latest_final_command.angular.z:.3f}"
            ),
        ]

        for index, text in enumerate(
            information
        ):
            cv2.putText(
                debug,
                text,
                (
                    10,
                    22 + index * 20,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (0, 255, 0),
                1,
            )

        cv2.imshow(
            "AIRE 475 COMPLEX CASE - FINAL",
            debug,
        )

        cv2.imshow(
            "Complex Case Road Mask",
            road_mask,
        )

        cv2.imshow(
            "Obstacle Orange Mask",
            orange_mask,
        )

        cv2.waitKey(1)

    def stop_vehicle(self):
        self.command_publisher.publish(
            Twist()
        )


def main(args=None):
    rclpy.init(args=args)

    node = ObstacleAvoidance()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.stop_vehicle()
        node.destroy_node()
        cv2.destroyAllWindows()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
