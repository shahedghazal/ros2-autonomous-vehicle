import cv2
import numpy as np
import rclpy

from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from aire475_autonomous.perception_check import PerceptionCheck


class FinalController(Node):

    def __init__(self):
        super().__init__("final_controller")

        self.bridge = CvBridge()

        self.create_subscription(
            Image,
            "/camera/image",
            self.image_callback,
            qos_profile_sensor_data,
        )

        self.velocity_publisher = self.create_publisher(
            Twist,
            "/model/aire475_vehicle/cmd_vel",
            10,
        )

        self.create_subscription(
            String,
            "/traffic_light/state",
            self.traffic_state_callback,
            10,
        )

        # State published by the Gazebo traffic-light manager.
        self.manager_light_state = "RED"
        self.manager_state_received = False

        # Full PID steering controller.
        self.kp = 0.0018
        self.ki = 0.000015
        self.kd = 0.00015

        self.integral = 0.0
        self.previous_error = 0.0
        self.previous_time = None

        self.integral_limit = 1500.0
        self.maximum_turn = 0.22

        # Requested demonstration speed.
        self.cruise_speed = 0.65

        # Only slightly slower and only near the stop line.
        self.slow_speed = 0.50

        self.valid_frames = 0
        self.required_valid_frames = 8

        self.last_light_state = "RED"

        # Require six consecutive green camera frames,
        # approximately 0.3 seconds at 20 FPS.
        self.green_frames = 0
        self.required_green_frames = 6

        # Once true, the vehicle stays stopped until
        # confirmed green.
        self.stop_latched = False

        # Short memory handles the stop line disappearing
        # beneath the camera at close range.
        self.last_stop_y = None
        self.last_stop_strength = 0
        self.last_stop_seen_time = None

        self.get_logger().info(
            "Final robust autonomous controller started."
        )

    def traffic_state_callback(self, message):
        state = message.data.strip().upper()

        if state in {"RED", "GREEN"}:
            self.manager_light_state = state
            self.manager_state_received = True

    def image_callback(self, message):
        frame = self.bridge.imgmsg_to_cv2(
            message,
            desired_encoding="bgr8",
        )

        height, width = frame.shape[:2]

        white_mask, yellow_mask, roi_top = (
            self.create_lane_masks(frame)
        )

        target_y = int(height * 0.55)

        dashed_fit, right_fit = (
            PerceptionCheck.detect_white_lines(
                white_mask,
                width,
                target_y,
            )
        )

        yellow_fit = (
            PerceptionCheck.detect_yellow_line(
                yellow_mask,
                width,
            )
        )

        dashed_x = PerceptionCheck.evaluate(
            dashed_fit,
            target_y,
        )

        right_x = PerceptionCheck.evaluate(
            right_fit,
            target_y,
        )

        yellow_x = PerceptionCheck.evaluate(
            yellow_fit,
            target_y,
        )

        lane_centre = None

        if (
            dashed_x is not None
            and right_x is not None
        ):
            dashed_x = float(
                np.clip(
                    dashed_x,
                    0,
                    width - 1,
                )
            )

            right_x = float(
                np.clip(
                    right_x,
                    0,
                    width - 1,
                )
            )

            if right_x - dashed_x > 20:
                lane_centre = (
                    dashed_x + right_x
                ) / 2.0

        (
            camera_light,
            red_area,
            green_area,
            light_debug,
        ) = self.detect_traffic_light(frame)

        # Camera perception remains the primary source.
        # At the stop line, the bulb can leave the image.
        # In that exact 0/0 case, use the manager state.
        camera_signal_visible = (
            red_area >= 6
            or green_area >= 6
        )

        if camera_signal_visible:
            control_light = camera_light
            signal_source = "CAMERA"

        elif self.manager_state_received:
            control_light = self.manager_light_state
            signal_source = "MANAGER FALLBACK"

        else:
            # Fail-safe until either source becomes available.
            control_light = "RED"
            signal_source = "SAFE DEFAULT"

        # No long delay: the manager publishes only after the
        # Gazebo model has been switched.
        self.green_frames = (
            self.required_green_frames
            if control_light == "GREEN"
            else 0
        )

        (
            stop_line_y,
            stop_strength,
        ) = self.detect_stop_line(
            white_mask
        )

        current_time = (
            self.get_clock().now().nanoseconds
            / 1_000_000_000.0
        )

        if stop_line_y is not None:
            self.last_stop_y = stop_line_y
            self.last_stop_strength = stop_strength
            self.last_stop_seen_time = current_time

        # Green releases the stop latch.
        if control_light == "GREEN":
            self.stop_latched = False

        else:
            # Normal stopping trigger:
            # the line must be both close and visually wide.
            if stop_line_y is not None:
                close_enough = (
                    stop_line_y
                    >= int(height * 0.54)
                )

                wide_enough = (
                    stop_strength >= 85
                )

                very_close = (
                    stop_line_y
                    >= int(height * 0.61)
                    and stop_strength >= 45
                )

                if (
                    close_enough
                    and wide_enough
                ) or very_close:
                    self.stop_latched = True

            # If the close line disappears for a fraction
            # of a second, latch before crossing it.
            elif (
                self.last_stop_seen_time is not None
                and current_time
                - self.last_stop_seen_time
                < 0.40
                and self.last_stop_y is not None
                and self.last_stop_y
                >= int(height * 0.52)
                and self.last_stop_strength >= 70
            ):
                self.stop_latched = True

        valid_lane = lane_centre is not None
        error = 0.0

        if valid_lane:
            error = (
                lane_centre - width / 2.0
            )

            if abs(error) > 130:
                valid_lane = False

        if valid_lane:
            self.valid_frames = min(
                self.valid_frames + 1,
                self.required_valid_frames,
            )
        else:
            self.valid_frames = 0
            self.reset_pid()

        command = Twist()

        p_term = 0.0
        i_term = 0.0
        d_term = 0.0
        pid_output = 0.0

        if self.stop_latched:
            # Stop even if lane detection temporarily changes.
            command.linear.x = 0.0
            command.angular.z = 0.0
            action = "STOPPED FOR RED"

        elif (
            valid_lane
            and self.valid_frames
            >= self.required_valid_frames
        ):
            (
                pid_output,
                p_term,
                i_term,
                d_term,
            ) = self.calculate_pid(error)

            command.angular.z = float(
                -np.clip(
                    pid_output,
                    -self.maximum_turn,
                    self.maximum_turn,
                )
            )

            # Slow only when the stop line is genuinely near.
            slow_for_red = (
                control_light == "RED"
                and stop_line_y is not None
                and stop_line_y
                >= int(height * 0.46)
                and stop_strength >= 55
            )

            if slow_for_red:
                command.linear.x = (
                    self.slow_speed
                )
                action = "SLOWING NEAR RED LINE"

            elif control_light == "RED":
                command.linear.x = (
                    self.cruise_speed
                )
                action = "APPROACHING RED"

            else:
                command.linear.x = (
                    self.cruise_speed
                )
                action = "GREEN - MOVING"

        elif valid_lane:
            action = (
                f"LOCKING LANE "
                f"{self.valid_frames}/"
                f"{self.required_valid_frames}"
            )

        else:
            action = "LANE LOST - STOPPED"

        self.velocity_publisher.publish(command)

        debug = frame.copy()

        cv2.line(
            debug,
            (0, roi_top),
            (width - 1, roi_top),
            (255, 100, 0),
            2,
        )

        PerceptionCheck.draw_fit(
            debug,
            yellow_fit,
            (0, 255, 255),
            "YELLOW",
        )

        PerceptionCheck.draw_fit(
            debug,
            dashed_fit,
            (255, 0, 255),
            "DASHED CENTRE",
        )

        PerceptionCheck.draw_fit(
            debug,
            right_fit,
            (0, 255, 0),
            "RIGHT WHITE",
        )

        if lane_centre is not None:
            cv2.circle(
                debug,
                (
                    int(lane_centre),
                    target_y,
                ),
                11,
                (0, 0, 255),
                -1,
            )

            cv2.line(
                debug,
                (
                    width // 2,
                    height - 1,
                ),
                (
                    int(lane_centre),
                    target_y,
                ),
                (0, 0, 255),
                3,
            )

        if stop_line_y is not None:
            cv2.line(
                debug,
                (0, int(stop_line_y)),
                (width - 1, int(stop_line_y)),
                (0, 165, 255),
                3,
            )

        information = [
            f"Camera light: {camera_light}",
            f"Control light: {control_light}",
            f"Signal source: {signal_source}",
            (
                f"Green confirmation: "
                f"{self.green_frames}/"
                f"{self.required_green_frames}"
            ),
            f"Stop line y: {stop_line_y}",
            f"Stop strength: {stop_strength}",
            f"Stop latched: {self.stop_latched}",
            f"Yellow detected: {yellow_x is not None}",
            f"Dashed detected: {dashed_x is not None}",
            f"Right detected: {right_x is not None}",
            f"Lane error: {error:.1f} px",
            f"P: {p_term:.4f}",
            f"I: {i_term:.4f}",
            f"D: {d_term:.4f}",
            f"Linear speed: {command.linear.x:.2f}",
            f"Angular speed: {command.angular.z:.3f}",
            f"Action: {action}",
        ]

        for index, text in enumerate(
            information
        ):
            cv2.putText(
                debug,
                text,
                (
                    10,
                    20 + index * 19,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (0, 255, 0),
                1,
            )

        cv2.imshow(
            "AIRE 475 FINAL Autonomous System",
            debug,
        )

        cv2.putText(
            light_debug,
            f"Detected: {camera_light}",
            (8, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            light_debug,
            f"Red: {red_area:.0f}",
            (8, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
        )

        cv2.putText(
            light_debug,
            f"Green: {green_area:.0f}",
            (8, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

        cv2.imshow(
            "Traffic Light Detection",
            light_debug,
        )

        cv2.waitKey(1)

    @staticmethod
    def create_lane_masks(frame):
        height, width = frame.shape[:2]

        hsv = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV,
        )

        white_hsv = cv2.inRange(
            hsv,
            np.array([0, 0, 120]),
            np.array([180, 125, 255]),
        )

        blue, green, red = cv2.split(frame)

        blue_i = blue.astype(np.int16)
        green_i = green.astype(np.int16)
        red_i = red.astype(np.int16)

        maximum = np.maximum.reduce(
            [blue_i, green_i, red_i]
        )

        minimum = np.minimum.reduce(
            [blue_i, green_i, red_i]
        )

        white_bgr = (
            (
                (minimum > 125)
                & ((maximum - minimum) < 90)
            ).astype(np.uint8)
            * 255
        )

        white_mask = cv2.bitwise_or(
            white_hsv,
            white_bgr,
        )

        yellow_hsv = cv2.inRange(
            hsv,
            np.array([10, 65, 65]),
            np.array([48, 255, 255]),
        )

        yellow_bgr = (
            (
                (red_i > 125)
                & (green_i > 85)
                & (blue_i < 175)
                & ((red_i - blue_i) > 35)
                & ((green_i - blue_i) > 20)
            ).astype(np.uint8)
            * 255
        )

        yellow_mask = cv2.bitwise_or(
            yellow_hsv,
            yellow_bgr,
        )

        roi_mask = np.zeros(
            (height, width),
            dtype=np.uint8,
        )

        roi_top = int(height * 0.30)

        cv2.rectangle(
            roi_mask,
            (0, roi_top),
            (width - 1, height - 1),
            255,
            -1,
        )

        white_mask = cv2.bitwise_and(
            white_mask,
            roi_mask,
        )

        yellow_mask = cv2.bitwise_and(
            yellow_mask,
            roi_mask,
        )

        kernel = np.ones(
            (3, 3),
            dtype=np.uint8,
        )

        white_mask = cv2.morphologyEx(
            white_mask,
            cv2.MORPH_CLOSE,
            kernel,
        )

        yellow_mask = cv2.morphologyEx(
            yellow_mask,
            cv2.MORPH_CLOSE,
            kernel,
        )

        return (
            white_mask,
            yellow_mask,
            roi_top,
        )

    def detect_traffic_light(self, frame):
        height, width = frame.shape[:2]

        # Search most of the upper image because the traffic
        # light moves across the frame as the vehicle approaches.
        # The circular-contour test rejects the large grass area.
        roi = frame[
            0:int(height * 0.65),
            int(width * 0.15):width,
        ].copy()

        hsv = cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2HSV,
        )

        red_1 = cv2.inRange(
            hsv,
            np.array([0, 120, 90]),
            np.array([12, 255, 255]),
        )

        red_2 = cv2.inRange(
            hsv,
            np.array([168, 120, 90]),
            np.array([180, 255, 255]),
        )

        red_mask = cv2.bitwise_or(
            red_1,
            red_2,
        )

        green_mask = cv2.inRange(
            hsv,
            np.array([35, 110, 90]),
            np.array([95, 255, 255]),
        )

        red_area = self.largest_round_area(
            red_mask
        )

        green_area = self.largest_round_area(
            green_mask
        )

        if (
            red_area >= 6
            and red_area > green_area
        ):
            state = "RED"

        elif (
            green_area >= 6
            and green_area > red_area
        ):
            state = "GREEN"

        else:
            state = self.last_light_state

        self.last_light_state = state

        return (
            state,
            red_area,
            green_area,
            roi,
        )

    @staticmethod
    def largest_round_area(mask):
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        best_area = 0.0

        for contour in contours:
            area = cv2.contourArea(contour)

            if not 8 <= area <= 3000:
                continue

            perimeter = cv2.arcLength(
                contour,
                True,
            )

            if perimeter <= 0:
                continue

            circularity = (
                4.0 * np.pi * area
                / (perimeter * perimeter)
            )

            _, _, box_width, box_height = (
                cv2.boundingRect(contour)
            )

            aspect_ratio = (
                box_width
                / max(box_height, 1)
            )

            if (
                circularity >= 0.35
                and 0.50
                <= aspect_ratio
                <= 1.50
            ):
                best_area = max(
                    best_area,
                    area,
                )

        return best_area

    @staticmethod
    def detect_stop_line(white_mask):
        height, width = white_mask.shape

        y_start = int(height * 0.34)
        y_end = int(height * 0.82)

        x_start = int(width * 0.38)
        x_end = int(width * 0.98)

        search = white_mask[
            y_start:y_end,
            x_start:x_end,
        ]

        row_counts = np.count_nonzero(
            search,
            axis=1,
        ).astype(np.float64)

        if row_counts.size == 0:
            return None, 0

        # Smooth over neighbouring rows because the line
        # occupies several pixels vertically.
        smoothed = np.convolve(
            row_counts,
            np.ones(3),
            mode="same",
        )

        best_index = int(
            np.argmax(smoothed)
        )

        best_strength = int(
            row_counts[best_index]
        )

        if best_strength < 35:
            return None, best_strength

        return (
            y_start + best_index,
            best_strength,
        )

    def calculate_pid(self, error):
        current_time = (
            self.get_clock().now().nanoseconds
            / 1_000_000_000.0
        )

        if self.previous_time is None:
            delta_time = 0.05
        else:
            delta_time = max(
                current_time - self.previous_time,
                0.01,
            )

        self.integral += (
            error * delta_time
        )

        self.integral = float(
            np.clip(
                self.integral,
                -self.integral_limit,
                self.integral_limit,
            )
        )

        derivative = (
            error - self.previous_error
        ) / delta_time

        derivative = float(
            np.clip(
                derivative,
                -400.0,
                400.0,
            )
        )

        p_term = self.kp * error
        i_term = self.ki * self.integral
        d_term = self.kd * derivative

        output = (
            p_term
            + i_term
            + d_term
        )

        self.previous_error = error
        self.previous_time = current_time

        return (
            output,
            p_term,
            i_term,
            d_term,
        )

    def reset_pid(self):
        self.integral = 0.0
        self.previous_error = 0.0
        self.previous_time = None

    def stop_vehicle(self):
        self.velocity_publisher.publish(
            Twist()
        )


def main(args=None):
    rclpy.init(args=args)

    node = FinalController()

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
