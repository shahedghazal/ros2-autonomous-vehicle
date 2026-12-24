import cv2
import numpy as np
import rclpy

from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class PerceptionCheck(Node):

    def __init__(self):
        super().__init__("perception_check")

        self.bridge = CvBridge()

        self.create_subscription(
            Image,
            "/camera/image",
            self.image_callback,
            qos_profile_sensor_data,
        )

        self.get_logger().info(
            "AIRE 475 perception detector started."
        )

    def image_callback(self, message):
        frame = self.bridge.imgmsg_to_cv2(
            message,
            desired_encoding="bgr8",
        )

        height, width = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # -------------------------------------------------
        # Robust white detection
        # -------------------------------------------------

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

        white_bgr_condition = (
            (minimum > 125)
            & ((maximum - minimum) < 90)
        )

        white_bgr = (
            white_bgr_condition.astype(np.uint8) * 255
        )

        white_mask = cv2.bitwise_or(
            white_hsv,
            white_bgr,
        )

        # -------------------------------------------------
        # Robust yellow detection
        # -------------------------------------------------

        yellow_hsv = cv2.inRange(
            hsv,
            np.array([10, 65, 65]),
            np.array([48, 255, 255]),
        )

        yellow_bgr_condition = (
            (red_i > 125)
            & (green_i > 85)
            & (blue_i < 175)
            & ((red_i - blue_i) > 35)
            & ((green_i - blue_i) > 20)
        )

        yellow_bgr = (
            yellow_bgr_condition.astype(np.uint8) * 255
        )

        yellow_mask = cv2.bitwise_or(
            yellow_hsv,
            yellow_bgr,
        )

        # -------------------------------------------------
        # Wide ROI: keep the complete road and markings
        # -------------------------------------------------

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

        white_roi = cv2.bitwise_and(
            white_mask,
            roi_mask,
        )

        yellow_roi = cv2.bitwise_and(
            yellow_mask,
            roi_mask,
        )

        kernel = np.ones((3, 3), np.uint8)

        white_roi = cv2.morphologyEx(
            white_roi,
            cv2.MORPH_CLOSE,
            kernel,
        )

        yellow_roi = cv2.morphologyEx(
            yellow_roi,
            cv2.MORPH_CLOSE,
            kernel,
        )

        target_y = int(height * 0.55)

        dashed_fit, right_fit = self.detect_white_lines(
            white_roi,
            width,
            target_y,
        )

        yellow_fit = self.detect_yellow_line(
            yellow_roi,
            width,
        )

        dashed_x = self.evaluate(
            dashed_fit,
            target_y,
        )

        right_x = self.evaluate(
            right_fit,
            target_y,
        )

        yellow_x = self.evaluate(
            yellow_fit,
            target_y,
        )

        lane_centre = None
        lane_width = None

        if dashed_x is not None and right_x is not None:
            # Keep evaluated positions inside the camera image.
            dashed_x = float(
                np.clip(dashed_x, 0, width - 1)
            )

            right_x = float(
                np.clip(right_x, 0, width - 1)
            )

            lane_width = right_x - dashed_x

            # The dashed line must simply be left of the
            # solid right boundary.
            if lane_width > 20:
                lane_centre = (
                    dashed_x + right_x
                ) / 2.0

        # -------------------------------------------------
        # Debug image
        # -------------------------------------------------

        debug = frame.copy()

        cv2.line(
            debug,
            (0, roi_top),
            (width - 1, roi_top),
            (255, 100, 0),
            2,
        )

        self.draw_fit(
            debug,
            yellow_fit,
            (0, 255, 255),
            "YELLOW BOUNDARY",
        )

        self.draw_fit(
            debug,
            dashed_fit,
            (255, 0, 255),
            "DASHED CENTRE",
        )

        self.draw_fit(
            debug,
            right_fit,
            (0, 255, 0),
            "RIGHT WHITE",
        )

        if lane_centre is not None:
            cv2.circle(
                debug,
                (int(lane_centre), target_y),
                11,
                (0, 0, 255),
                -1,
            )

            cv2.line(
                debug,
                (width // 2, height - 1),
                (int(lane_centre), target_y),
                (0, 0, 255),
                3,
            )

        statuses = [
            ("Yellow boundary", yellow_x),
            ("Dashed centre line", dashed_x),
            ("Right white boundary", right_x),
            ("Right-lane centre", lane_centre),
        ]

        for index, (label, value) in enumerate(statuses):
            detected = value is not None

            colour = (
                (0, 255, 0)
                if detected
                else (0, 0, 255)
            )

            status = (
                "DETECTED"
                if detected
                else "MISSING"
            )

            cv2.putText(
                debug,
                f"{label}: {status}",
                (12, 27 + index * 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                colour,
                2,
            )

        if lane_centre is not None:
            error = lane_centre - width / 2.0

            cv2.putText(
                debug,
                f"Lane centre: {lane_centre:.1f} px",
                (12, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 0, 255),
                2,
            )

            cv2.putText(
                debug,
                f"Lane width: {lane_width:.1f} px",
                (12, 172),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 0, 255),
                2,
            )

            cv2.putText(
                debug,
                f"Steering error: {error:.1f} px",
                (12, 199),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 0, 255),
                2,
            )

        white_display = cv2.cvtColor(
            white_roi,
            cv2.COLOR_GRAY2BGR,
        )

        yellow_display = cv2.cvtColor(
            yellow_roi,
            cv2.COLOR_GRAY2BGR,
        )

        cv2.putText(
            white_display,
            f"WHITE: {cv2.countNonZero(white_roi)} pixels",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            yellow_display,
            f"YELLOW: {cv2.countNonZero(yellow_roi)} pixels",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 255, 255),
            2,
        )

        masks = np.hstack(
            [white_display, yellow_display]
        )

        masks = cv2.resize(
            masks,
            (1000, 375),
        )

        cv2.imshow(
            "AIRE 475 Perception Check",
            debug,
        )

        cv2.imshow(
            "Lane Colour Masks",
            masks,
        )

        cv2.waitKey(1)

    @staticmethod
    def detect_white_lines(mask, width, target_y):
        """
        Detect the dashed centre line and solid right boundary
        by scanning the white-mask rows.

        This is more reliable for short dashed segments than Hough.
        """

        height = mask.shape[0]

        dashed_points = []
        right_points = []

        y_start = int(height * 0.36)
        y_end = int(height * 0.78)

        for y in range(y_start, y_end, 2):
            x_positions = np.flatnonzero(
                mask[y] > 0
            )

            if x_positions.size == 0:
                continue

            groups = np.split(
                x_positions,
                np.where(
                    np.diff(x_positions) > 2
                )[0] + 1,
            )

            centres = []

            for group in groups:
                # Ignore noise and wide horizontal stop-line sections.
                if not 2 <= group.size <= 80:
                    continue

                centres.append(
                    float(np.mean(group))
                )

            # Dashed centre marking is the closest white
            # marking to the camera centre from the left.
            dashed_candidates = [
                centre
                for centre in centres
                if centre < width * 0.58
            ]

            if dashed_candidates:
                dashed_x = max(
                    dashed_candidates
                )

                dashed_points.append(
                    (dashed_x, float(y))
                )

            # Right boundary is the farthest white marking
            # on the right side.
            right_candidates = [
                centre
                for centre in centres
                if centre > width * 0.52
            ]

            if right_candidates:
                right_x = max(
                    right_candidates
                )

                right_points.append(
                    (right_x, float(y))
                )

        return (
            PerceptionCheck.fit_points(
                dashed_points
            ),
            PerceptionCheck.fit_points(
                right_points
            ),
        )

    @staticmethod
    def detect_yellow_line(mask, width):
        edges = cv2.Canny(mask, 35, 120)

        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=8,
            minLineLength=8,
            maxLineGap=140,
        )

        points = []

        if lines is None:
            return None

        for x1, y1, x2, y2 in np.asarray(
            lines
        ).reshape(-1, 4):

            dx = x2 - x1
            dy = y2 - y1

            if abs(dx) < 2:
                continue

            slope = dy / dx
            average_x = (x1 + x2) / 2.0

            # Yellow boundary is shallow and on the left.
            if (
                slope < -0.015
                and average_x < width * 0.72
            ):
                points.extend(
                    [(x1, y1), (x2, y2)]
                )

        return PerceptionCheck.fit_points(points)

    @staticmethod
    def fit_points(points):
        if len(points) < 2:
            return None

        x_values = np.array(
            [point[0] for point in points],
            dtype=np.float64,
        )

        y_values = np.array(
            [point[1] for point in points],
            dtype=np.float64,
        )

        try:
            return np.polyfit(
                y_values,
                x_values,
                1,
            )

        except (
            ValueError,
            np.linalg.LinAlgError,
        ):
            return None

    @staticmethod
    def evaluate(fit, y_position):
        if fit is None:
            return None

        return float(
            np.polyval(fit, y_position)
        )

    @staticmethod
    def draw_fit(frame, fit, colour, label):
        if fit is None:
            return

        height, width = frame.shape[:2]

        y_top = int(height * 0.34)
        y_bottom = int(height * 0.90)

        x_top = int(
            np.polyval(fit, y_top)
        )

        x_bottom = int(
            np.polyval(fit, y_bottom)
        )

        cv2.line(
            frame,
            (x_top, y_top),
            (x_bottom, y_bottom),
            colour,
            4,
        )

        label_x = max(
            5,
            min(width - 210, x_top),
        )

        cv2.putText(
            frame,
            label,
            (label_x, max(20, y_top - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            colour,
            2,
        )


def main(args=None):
    rclpy.init(args=args)

    node = PerceptionCheck()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        cv2.destroyAllWindows()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
