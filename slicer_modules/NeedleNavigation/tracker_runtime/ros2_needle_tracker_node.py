# Copyright 2026 Pusan National University, Advanced Robotics Lab
# SPDX-License-Identifier: LicenseRef-PNU-ARL-Academic-Research-Only-1.0

"""ROS 2 adapter for the replaceable SmallUNet needle-tip detector.

This process is started and stopped by the Needle Navigation Slicer module, but
it is intentionally outside the Slicer process.  It subscribes to an ultrasound
image, encoder-derived pixel geometry, and the optional Adjust ROI control.  It
publishes a numeric detection result and a mono8 preview; it never publishes a
motor command.

The detector internally uses a canonical 512x512 coordinate system because the
trained SmallUNet and its priors were developed in that space.  Incoming native
pixel coordinates are scaled to 512 independently along X and Y.  The preview is
mapped back to the input width and height so its aspect ratio is unchanged.
"""

import argparse
import math
import time
import uuid
from pathlib import Path

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray, MultiArrayDimension

try:
    from .capture_io import process_requests
    from . import pixel_coordinates as pixels
    from .position_recording import TrackerPositionRecorder, atomic_json, utc
except ImportError:
    from capture_io import process_requests
    import pixel_coordinates as pixels
    from position_recording import TrackerPositionRecorder, atomic_json, utc

# ``run_tracker.sh`` executes this file directly, while tests may import it as a
# package module.  Support both contexts without modifying sys.path globally.
try:
    from .needle_realtime_tracker import (
        CANONICAL_SIZE,
        EncoderState,
        NeedleRealtimeTracker,
    )
except ImportError:
    from needle_realtime_tracker import (
        CANONICAL_SIZE,
        EncoderState,
        NeedleRealtimeTracker,
    )


DEFAULT_IMAGE_TOPIC = "/ultrasound/projection/max"
DEFAULT_ENCODER_GEOMETRY_TOPIC = "/needle/encoder/geometry_px"
DEFAULT_ADJUST_CONTROL_TOPIC = "/needle/tracking/adjust_roi"
DEFAULT_RESULT_TOPIC = "/needle/tracking/result_px"
DEFAULT_ERROR_TOPIC = "/needle/tracking/error_px"
DEFAULT_OVERLAY_TOPIC = "/needle/tracking/overlay"


def finite_or_none(value):
    """Return a finite float, or None for NaN/Inf/missing geometry."""
    value = float(value)
    return value if math.isfinite(value) else None


def scale_pixel(value, source_size):
    """Map one native pixel coordinate into the 512-pixel canonical axis."""
    value = finite_or_none(value)
    source_size = finite_or_none(source_size)
    if value is None or source_size is None or source_size <= 0.0:
        return None
    return pixels.scale_axis(value, source_size)


def encoder_state_from_geometry(values):
    """Convert Slicer [frame, tip x/y, base x/y, width, height] to 512px coordinates."""
    if len(values) < 7:
        raise ValueError(f"encoder geometry needs 7 values, received {len(values)}")

    _, tip_x, tip_y, base_x, base_y, width, height = values[:7]
    return EncoderState(
        tip_x=scale_pixel(tip_x, width),
        tip_y=scale_pixel(tip_y, height),
        line_x1=scale_pixel(tip_x, width),
        line_y1=scale_pixel(tip_y, height),
        line_x2=scale_pixel(base_x, width),
        line_y2=scale_pixel(base_y, height),
    )


class NeedleTrackerNode(Node):
    """Join Slicer image/geometry topics to the pure Python tracking algorithm."""

    def __init__(self, args):
        super().__init__("needle_tracker_node")
        self.bridge = CvBridge()
        self.tracker = NeedleRealtimeTracker(
            args.model,
            device=args.device,
            displacement_mode=args.displacement_mode,
            encoder_static_hold_threshold_px=args.cnn_hold_encoder_delta_threshold_px,
            encoder_static_hold_min_jump_px=args.cnn_hold_candidate_jump_threshold_px,
            cnn_static_hold_enabled=not args.disable_cnn_static_hold,
            cnn_hold_absolute_threshold=args.cnn_hold_absolute_threshold,
            cnn_hold_margin=args.cnn_hold_margin,
            cnn_hold_ratio=args.cnn_hold_ratio,
        )
        self.latest_encoder_state = EncoderState()
        self.latest_encoder_frame_index = -1
        self.latest_encoder_shape = None
        self.last_image_shape = None
        self.last_encoder_time = 0.0
        self.max_encoder_age_sec = args.max_encoder_age_sec
        self.display = args.display
        self.final_only = args.final_only
        self.image_sequence = 0
        self.position_recorder = TrackerPositionRecorder()
        self.tracker_run_id = uuid.uuid4().hex[:12]
        self._last_recording_warning = -math.inf
        self.capture_root = Path(__file__).resolve().parents[3] / "captures"
        self.capture_model_path = str(Path(args.model).resolve())

        # The Slicer publisher may be RELIABLE, but BEST_EFFORT is intentional for
        # live images: keeping only the newest frame prevents inference backlog.
        image_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.image_sub = self.create_subscription(
            Image, args.image_topic, self.on_image, image_qos
        )
        self.encoder_geometry_sub = self.create_subscription(
            Float64MultiArray,
            args.encoder_geometry_topic,
            self.on_encoder_geometry,
            10,
        )
        self.adjust_control_sub = self.create_subscription(
            Float64MultiArray,
            args.adjust_control_topic,
            self.on_adjust_control,
            10,
        )
        self.result_pub = self.create_publisher(
            Float64MultiArray, args.output_result_topic, 10
        )
        self.error_pub = self.create_publisher(
            Float64MultiArray, args.output_error_topic, 10
        )
        self.overlay_pub = self.create_publisher(Image, args.output_overlay_topic, 10)
        # Cache the exact last payload for future control-supervisor integration.
        # This node still publishes no motor command.
        self.latest_error_values = None
        self.get_logger().info(
            "Needle tracker ready: "
            f"image={args.image_topic}, encoder={args.encoder_geometry_topic}, "
            f"adjust={args.adjust_control_topic}, "
            f"result={args.output_result_topic}, error={args.output_error_topic}, "
            f"overlay={args.output_overlay_topic}"
        )
        self.get_logger().info(
            "Conditional candidate hold: "
            f"enabled={not args.disable_cnn_static_hold}, "
            f"encoder_delta<={args.cnn_hold_encoder_delta_threshold_px:g}px AND "
            f"candidate_jump>={args.cnn_hold_candidate_jump_threshold_px:g}px"
        )
        profile = self.tracker.args
        self.get_logger().info(
            f"Scoring profile: tip_sigma={profile.tip_sigma_px:g}px, "
            f"displacement={profile.displacement_mode}, sigma={profile.displacement_sigma_px:g}px, "
            f"trajectory_sigma={profile.trajectory_sigma_px:g}px; "
            f"weights CNN/tip/displacement/trajectory={profile.cnn_weight:g}/"
            f"{profile.tip_weight:g}/{profile.displacement_weight:g}/{profile.trajectory_weight:g}"
        )

    def on_encoder_geometry(self, msg: Float64MultiArray):
        """Cache the newest encoder prior and its arrival time for staleness checks."""
        try:
            values = [float(value) for value in msg.data]
            self.latest_encoder_state = encoder_state_from_geometry(values)
            self.latest_encoder_shape = (int(round(values[6])), int(round(values[5])))
            self.latest_encoder_frame_index = int(round(values[0]))
            self.last_encoder_time = time.monotonic()
        except (TypeError, ValueError) as exc:
            self.get_logger().warning(f"Ignoring invalid encoder geometry: {exc}")

    def on_adjust_control(self, msg: Float64MultiArray):
        """Apply Slicer's Adjust radius and phase-specific centre/motion policy.

        Payload: ``[enabled, center_x, center_y, radius, relative_motion, reset,
        follow_encoder_center]`` in canonical-512 coordinates. Six-value legacy
        messages keep a fixed centre. The optional seventh flag uses each image's
        associated encoder tip as centre without changing radius or score weights.
        """
        try:
            values = [float(value) for value in msg.data]
            if len(values) < 6:
                raise ValueError(
                    f"adjust control needs 6 values, received {len(values)}"
                )
            enabled = values[0] >= 0.5
            self.tracker.configure_adjust_roi(
                enabled=enabled,
                center_x=values[1] if enabled else None,
                center_y=values[2] if enabled else None,
                radius_px=values[3] if enabled else None,
                relative_motion_enabled=values[4] >= 0.5,
                reset_temporal=values[5] >= 0.5,
                follow_encoder_center=len(values) >= 7 and values[6] >= 0.5,
            )
        except (TypeError, ValueError) as exc:
            self.get_logger().warning(f"Ignoring invalid Adjust ROI control: {exc}")

    def on_image(self, msg: Image):
        """Run one inference update and publish result plus display-only preview."""
        recording_context = self.position_recorder.context()
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")
        except Exception as exc:
            self.get_logger().error(f"Image conversion failed: {exc}")
            return

        self.image_sequence += 1
        frame_shape = tuple(frame.shape[:2])
        if self.last_image_shape is not None and self.last_image_shape != frame_shape:
            # Crop changes alter every canonical X coordinate. Never retain a
            # static-hold candidate/Kalman estimate/Adjust circle from the old
            # 512-wide image when the 479-wide stream starts (or vice versa).
            self.tracker.reset()
            if hasattr(self.tracker, "configure_adjust_roi"):
                self.tracker.configure_adjust_roi(False, reset_temporal=True)
        self.last_image_shape = frame_shape
        # An old encoder prior is more dangerous than no prior.  Reset to an empty
        # state when geometry has not arrived within the configured age limit.
        encoder_state = self.latest_encoder_state
        encoder_age_at_input = max(0.0, time.monotonic() - self.last_encoder_time)
        if (
            self.latest_encoder_shape != frame_shape
            or time.monotonic() - self.last_encoder_time > self.max_encoder_age_sec
        ):
            encoder_state = EncoderState()

        result = self.tracker.update(frame, encoder_state)
        try:
            self.position_recorder.record(recording_context, frame, result, encoder_state,
                dict(image_sequence=self.image_sequence,
                     tracker_run_id=self.tracker_run_id,
                     encoder_frame=self.latest_encoder_frame_index,
                     image_header_stamp_sec=int(msg.header.stamp.sec),
                     image_header_stamp_nanosec=int(msg.header.stamp.nanosec),
                     encoder_age_sec=encoder_age_at_input,
                     model_path=self.capture_model_path,
                     tracking_parameters=vars(self.tracker.args).copy(),
                     conditional_hold=dict(encoder_delta_le_px=self.tracker.encoder_static_hold_threshold_px,
                                           candidate_jump_ge_px=self.tracker.encoder_static_hold_min_jump_px),
                     conditional_kalman_jump_threshold_px=self.tracker.conditional_kalman_jump_threshold_px,
                     adjust_roi_512=self.tracker.adjust_roi_512,
                     adjust_follow_encoder_center=self.tracker.adjust_follow_encoder_center,
                     adjust_relative_motion_enabled=self.tracker.adjust_relative_motion_enabled))
        except Exception as exc:
            # Recording failure must never suppress detection or motor feedback.
            if time.monotonic() - self._last_recording_warning > 5.0:
                self._last_recording_warning = time.monotonic()
                self.get_logger().warning("Position recording failed: " + str(exc))
            if recording_context is not None:
                try:
                    atomic_json(Path(recording_context['folder'])/'tracking_recording_status.json',
                                dict(utc=utc(), status='error', error=str(exc)))
                except OSError:
                    pass
        try:
            process_requests(self.capture_root, frame, result, encoder_state,
                dict(image_sequence=self.image_sequence,
                     encoder_frame_index=self.latest_encoder_frame_index,
                     image_header_stamp_sec=int(msg.header.stamp.sec),
                     image_header_stamp_nanosec=int(msg.header.stamp.nanosec),
                     model_path=self.capture_model_path,
                     tracking_parameters=vars(self.tracker.args).copy(),
                     conditional_hold=dict(encoder_delta_le_px=self.tracker.encoder_static_hold_threshold_px,
                                           candidate_jump_ge_px=self.tracker.encoder_static_hold_min_jump_px),
                     encoder_age_sec=max(0.0,time.monotonic()-self.last_encoder_time)),
                on_error=lambda text:self.get_logger().warning("Capture: "+text))
        except Exception as exc:
            # Full disk / permission errors in the optional export must never
            # terminate the running detector or suppress its ordinary topics.
            self.get_logger().warning("Capture export unavailable: "+str(exc))
        self.publish_result(result)
        self.publish_error(result)

        overlay_bgr = self.tracker.draw_overlay(
            frame, result, final_only=self.final_only
        )
        # The installed SlicerROS2 UInt8Image converter supports mono8 only.  Slicer
        # recolors the final tip red from the separate numeric result topic.
        overlay_gray = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2GRAY)
        overlay_msg = self.bridge.cv2_to_imgmsg(overlay_gray, encoding="mono8")
        overlay_msg.header = msg.header
        self.overlay_pub.publish(overlay_msg)

        if self.display:
            cv2.imshow("Needle Tracking ROS2", overlay_bgr)
            cv2.waitKey(1)

    def publish_result(self, result):
        """Publish the stable eight-value Float64MultiArray contract.

        A one-dimensional layout entry is required by the SlicerROS2 DoubleArray
        converter.  Tip coordinates remain in canonical 512 space; consumers can
        map them to native pixels using x*width/512 and y*height/512.
        """
        values = Float64MultiArray()
        values.layout.dim = [
            MultiArrayDimension(label="tracking_result", size=8, stride=1)
        ]
        values.data = [
            float(self.image_sequence),
            float(self.latest_encoder_frame_index),
            1.0 if result.detected else 0.0,
            float(result.final_x) if result.final_x is not None else math.nan,
            float(result.final_y) if result.final_y is not None else math.nan,
            float(result.cnn_value) if result.cnn_value is not None else math.nan,
            1.0 if result.used_kalman else 0.0,
            float(result.visible_run_count),
        ]
        self.result_pub.publish(values)

    def publish_error(self, result):
        """Publish a control-neutral encoder-to-detection error record.

        The error sign is ``detected - encoder`` in canonical 512x512 image
        coordinates: positive X points right and positive Y points down.  A future
        controller may subscribe to this topic, but it must perform calibration,
        limits, staleness checks, and safety supervision before issuing motion.

        Invalid frames are published explicitly with ``valid=0`` and NaN numeric
        fields.  This prevents a later consumer from reusing the previous valid
        correction after tracking or encoder geometry has been lost.
        """
        required = (
            result.encoder_x,
            result.encoder_y,
            result.final_x,
            result.final_y,
        )
        valid = bool(result.detected) and all(
            value is not None and math.isfinite(float(value)) for value in required
        )
        if valid:
            encoder_x = float(result.encoder_x)
            encoder_y = float(result.encoder_y)
            detected_x = float(result.final_x)
            detected_y = float(result.final_y)
            error_x = detected_x - encoder_x
            error_y = detected_y - encoder_y
            error_norm = math.hypot(error_x, error_y)
        else:
            encoder_x = encoder_y = math.nan
            detected_x = detected_y = math.nan
            error_x = error_y = error_norm = math.nan

        values = Float64MultiArray()
        values.layout.dim = [
            MultiArrayDimension(label="tracking_error", size=10, stride=1)
        ]
        values.data = [
            float(self.image_sequence),
            float(self.latest_encoder_frame_index),
            1.0 if valid else 0.0,
            encoder_x,
            encoder_y,
            detected_x,
            detected_y,
            error_x,
            error_y,
            error_norm,
        ]
        self.latest_error_values = tuple(values.data)
        self.error_pub.publish(values)

    def destroy_node(self):
        if self.display:
            cv2.destroyAllWindows()
        return super().destroy_node()


def main():
    """Parse ROS-facing configuration and spin until SIGINT/SIGTERM shutdown."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--displacement-mode", default="gaussian", choices=["gaussian", "penalty"])
    parser.add_argument("--image-topic", default=DEFAULT_IMAGE_TOPIC)
    parser.add_argument(
        "--encoder-geometry-topic", default=DEFAULT_ENCODER_GEOMETRY_TOPIC
    )
    parser.add_argument("--adjust-control-topic", default=DEFAULT_ADJUST_CONTROL_TOPIC)
    parser.add_argument("--output-result-topic", default=DEFAULT_RESULT_TOPIC)
    parser.add_argument("--output-error-topic", default=DEFAULT_ERROR_TOPIC)
    parser.add_argument("--output-overlay-topic", default=DEFAULT_OVERLAY_TOPIC)
    parser.add_argument("--max-encoder-age-sec", type=float, default=0.25)
    parser.add_argument(
        "--disable-cnn-static-hold",
        action="store_true",
        help="Disable large-candidate-jump rejection during small encoder motion.",
    )
    parser.add_argument(
        "--cnn-hold-encoder-delta-threshold-px", type=float, default=5.0
    )
    parser.add_argument(
        "--cnn-hold-candidate-jump-threshold-px", type=float, default=30.0
    )
    parser.add_argument("--cnn-hold-absolute-threshold", type=float, default=0.6)
    parser.add_argument("--cnn-hold-margin", type=float, default=0.1)
    parser.add_argument("--cnn-hold-ratio", type=float, default=1.3)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--final-only", action="store_true")
    args = parser.parse_args()

    rclpy.init()
    node = NeedleTrackerNode(args)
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
