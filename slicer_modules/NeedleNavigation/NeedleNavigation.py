# Copyright 2026 Pusan National University, Advanced Robotics Lab
# SPDX-License-Identifier: LicenseRef-PNU-ARL-Academic-Research-Only-1.0

"""Embedded ultrasound navigation, operator-triggered correction and evaluation.

The Slicer process owns MRML geometry, motor command sequencing and the English
control UI. PyTorch inference lives in tracker_runtime's independent ROS process.
Helper modules are loaded from adjacent paths to support Slicer developer reload.
The laboratory registration is bundled under config; checkpoints and experiment
records remain local.
"""

import __main__
import importlib.util
import math
import os
import pathlib
import signal
import time
import traceback

import ctk
import numpy as np
import qt
import slicer
import vtk
from slicer.ScriptedLoadableModule import ScriptedLoadableModule
from slicer.ScriptedLoadableModule import ScriptedLoadableModuleWidget
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

# Load the adjacent helper by path: Slicer reloads scripted modules without
# necessarily adding their directory to sys.path. This also avoids stale helper
# code after a developer reload, while keeping the helper import hardware-free.
_geometry_spec = importlib.util.spec_from_file_location(
    "NeedleNavigationImageGeometry",
    pathlib.Path(__file__).resolve().parent / "NeedleNavigationLib" / "image_geometry.py",
)
_geometry_module = importlib.util.module_from_spec(_geometry_spec)
_geometry_spec.loader.exec_module(_geometry_module)

_evaluation_spec = importlib.util.spec_from_file_location(
    "NeedleNavigationEvaluation",
    pathlib.Path(__file__).resolve().parent / "NeedleNavigationLib" / "evaluation.py",
)
_evaluation_module = importlib.util.module_from_spec(_evaluation_spec)
_evaluation_spec.loader.exec_module(_evaluation_module)

_capture_spec = importlib.util.spec_from_file_location(
    "NeedleNavigationCapture",
    pathlib.Path(__file__).resolve().parent / "NeedleNavigationLib" / "capture.py",
)
_capture_module = importlib.util.module_from_spec(_capture_spec)
_capture_spec.loader.exec_module(_capture_module)

# Share the CNN/capture scale and flip convention without importing their ML or
# ROS dependencies into Slicer. Canonical 512 units are not native image pixels.
_pixels_spec = importlib.util.spec_from_file_location(
    "NeedleNavigationPixelCoordinates",
    pathlib.Path(__file__).resolve().parent / "tracker_runtime" / "pixel_coordinates.py",
)
_pixels = importlib.util.module_from_spec(_pixels_spec)
_pixels_spec.loader.exec_module(_pixels)

_recording_spec = importlib.util.spec_from_file_location(
    "NeedleNavigationPositionRecording",
    pathlib.Path(__file__).resolve().parent / "tracker_runtime" / "position_recording.py",
)
_recording_module = importlib.util.module_from_spec(_recording_spec)
_recording_spec.loader.exec_module(_recording_module)


MODULE_TITLE = "Needle Navigation"
PROJECTION_TOPIC = "/ultrasound/projection/max"
ENCODER_GEOMETRY_TOPIC = "/needle/encoder/geometry_px"
ADJUST_TRACKING_CONTROL_TOPIC = "/needle/tracking/adjust_roi"
TRACKING_RESULT_TOPIC = "/needle/tracking/result_px"
TRACKING_OVERLAY_TOPIC = "/needle/tracking/overlay"

# A tracking correction is deliberately small, slow, and one-shot.  The EPOS
# bridge's theta-velocity topic is expressed in *tip rpm*, so 1 degree/second is
# 60 degrees/minute / 360 degrees/revolution = 1/6 rpm.  Keeping both the
# requested engineering unit and the transport unit here prevents a future UI
# change from silently treating rpm as degrees/second.
CORRECTION_ROTATION_SPEED_DEG_PER_SEC = 1.0
CORRECTION_ROTATION_SPEED_TIP_RPM = (
    CORRECTION_ROTATION_SPEED_DEG_PER_SEC / 6.0
)
CORRECTION_LINEAR_SPEED_MM_PER_SEC = 5.0
CORRECTION_MAX_THETA_STEP_DEG = 1.0
CORRECTION_MAX_D_STEP_MM = 2.0
# The operator-triggered adjustment is a separate action from biopsy sampling.
# It first retracts the tip to a physical offset below the upper edge of the
# Image_Reference ultrasound image, rotates to the absolute inverse-kinematic
# correction angle, and then moves to the corrected depth.
# There is deliberately no per-adjustment angular step limit: the final angle is
# constrained only by the mechanism workspace used by the IK solver.
ADJUST_RETRACT_OFFSET_MM = 3.0
ADJUST_ROTATION_SPEED_TIP_RPM = 2.0
# Amplify the IK correction relative to the *current encoder angle*, not the
# absolute angle. The computed insertion target remains unchanged. Clamp the
# amplified angle to the existing mechanism limits before validating the path.
ADJUST_ROTATION_CORRECTION_GAIN = 1.0
ADJUST_PHASE_TIMEOUT_SEC = 30.0
# Fixed canonical-512 radius for all Adjust phases, including post-stop detection.
# Do not shrink the search region as the measured target error decreases.
ADJUST_TRACKING_ROI_RADIUS_512_PX = 100.0
ADJUST_DEFAULT_CYCLES = 3
ADJUST_REDETECTION_TIMEOUT_SEC = 10.0
ADJUST_DETECTION_SETTLE_SEC = 0.5
CORRECTION_IMAGE_MARGIN_512_PX = 10.0
CORRECTION_ERROR_DEADBAND_512_PX = 3.0
CORRECTION_MAX_ERROR_512_PX = 120.0
CORRECTION_MAX_ENCODER_DRIFT_512_PX = 3.0
CORRECTION_MAX_RESULT_AGE_SEC = 0.75
CORRECTION_MAX_MOTOR_STATE_AGE_SEC = 0.50
CORRECTION_MOTION_TIMEOUT_SEC = 15.0
AUTO_CORRECTION_REQUIRED_STABLE_FRAMES = 3
AUTO_CORRECTION_COOLDOWN_SEC = 0.50
AUTO_CORRECTION_MAX_STEPS = 20
AUTO_CORRECTION_MAX_CUMULATIVE_THETA_DEG = 10.0
AUTO_CORRECTION_MAX_CUMULATIVE_D_MM = 20.0
AUTO_CORRECTION_MIN_ERROR_IMPROVEMENT_512_PX = 0.5
PROBE_TO_IMAGE_NODE_NAME = "ProbeToImage"
DEFAULT_PROBE_TO_IMAGE_PATH = pathlib.Path(__file__).resolve().parents[2] / "config" / "ProbeToImage.h5"
PROBE_TO_IMAGE_PATH = pathlib.Path(
    os.environ.get("NEEDLE_PROBE_TO_IMAGE", str(DEFAULT_PROBE_TO_IMAGE_PATH))
).expanduser()
LEGACY_SCRIPT_RELATIVE_PATH = pathlib.Path(
    "src/ros2_epos_cmd/scripts/preview_move_capture.py"
)
LEGACY_WINDOW_MARKER = "# Prevent duplicate windows when script is executed multiple times."


class NeedleNavigation(ScriptedLoadableModule):
    """Slicer module metadata."""

    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = MODULE_TITLE
        self.parent.categories = ["IGT"]
        self.parent.dependencies = ["ROS2", "OpenIGTLinkIF"]
        self.parent.contributors = ["Needle Navigation project"]
        self.parent.helpText = (
            "Embedded needle motion, volume preview, recording, and ROS 2 maximum-intensity "
            "projection publishing. CAN setup, homing, and the EPOS ROS 2 bridge are started "
            "outside Slicer."
        )
        self.parent.acknowledgementText = (
            "This compatibility module reuses the existing Preview Move Capture implementation "
            "without modifying its source file."
        )


class NeedleNavigationWidget(ScriptedLoadableModuleWidget):
    """Embed the existing control widget in the Slicer module panel."""

    def __init__(self, parent=None):
        ScriptedLoadableModuleWidget.__init__(self, parent)
        self._initialized = False
        self._evaluation = None
        self._capture = None
        self._position_recording = None
        self._capture_view_active = False
        self._adjustment_rotation_gain = ADJUST_ROTATION_CORRECTION_GAIN
        self._initialization_error = None
        self._initialization_scheduled = False
        self._legacy_namespace = None
        self._legacy_widget = None
        self._ros_node = None
        self._projection_publisher = None
        self._encoder_geometry_publisher = None
        self._adjust_tracking_control_publisher = None
        self._tracking_result_subscriber = None
        self._tracking_overlay_subscriber = None
        self._tracking_result_observer = None
        self._tracking_overlay_observer = None
        self._tracker_process = None
        self._external_tracker_process_ids = []
        self._retired_tracker_processes = []
        self._source_projection_volume = None
        self._tracking_overlay_volume = None
        self._latest_projection = None
        self._latest_tracking_gray = None
        self._latest_tracking_point_512 = None
        self._latest_tracking_encoder_point_512 = None
        self._latest_tracking_error_512 = None
        # Keep a short frame-indexed history instead of only the newest encoder
        # point.  Detection is asynchronous, so its matching encoder frame may be
        # one or more frames older than the newest ultrasound frame in Slicer.
        self._encoder_tip_history_512 = {}
        self._last_correction_image_sequence = None
        self._correction_monitor_timer = None
        self._correction_active = False
        self._correction_started_monotonic = None
        self._correction_target = None
        self._correction_saved_velocities = None
        self._correction_saved_control_states = None
        self._correction_step_delta = None
        self._auto_correction_stable_frames = 0
        self._auto_correction_steps = 0
        self._auto_correction_cumulative_theta = 0.0
        self._auto_correction_cumulative_d = 0.0
        self._auto_correction_last_completed_monotonic = None
        self._auto_correction_last_evaluated_image_sequence = None
        self._auto_correction_previous_source_error_norm = None
        self._adjustment_timer = None
        self._adjustment_active = False
        self._adjustment_iterative = False
        self._adjustment_phase = None
        self._adjustment_plan = None
        self._adjustment_phase_started_monotonic = None
        self._adjustment_cycle_index = 0
        self._adjustment_cycle_count = 0
        self._adjustment_goal_point_512 = None
        self._adjustment_detection_barrier_sequence = -1
        self._adjustment_detection_barrier_encoder_frame = -1
        self._adjustment_detection_settle_complete = False
        self._pending_adjustment_plan = None
        self._adjust_tracking_roi_512 = None
        # The comparison arrow points to the selected Red Slice goal.  Cache its
        # canonical pixel coordinate so encoder motion cannot drag the arrowhead.
        self._fixed_arrow_target_512 = None
        self._fixed_arrow_target_signature = None
        # Fixed pre-adjustment detection marker for visual before/after comparison.
        self._adjust_start_detection_512 = None
        self._slice_display_enabled = False
        self._slice_layout_configured = False
        # SlicerROS2 normally owns a 50 Hz Qt spin timer.  Keep a module-local
        # fallback because that timer can stop after scripted-module reloads,
        # leaving DDS endpoints visible while no subscriber callbacks are run.
        self._projection_timer = None
        self._metrics_timer = None
        self._theta_subscriber = None
        self._linear_subscriber = None
        self._input_volume_node = None
        self._theta_rate_observer = None
        self._linear_rate_observer = None
        self._input_volume_rate_observer = None
        self._theta_state_count = 0
        self._linear_state_count = 0
        self._last_theta_state_monotonic = None
        self._last_linear_state_monotonic = None
        self._input_volume_update_count = 0
        self._projection_sent_bytes = 0
        self._last_subscriber_count = 0
        self._metrics_window_start_sec = time.monotonic()
        self._last_metrics_theta_count = 0
        self._last_metrics_linear_count = 0
        self._last_metrics_volume_count = 0
        self._last_metrics_image_count = 0
        self._last_metrics_image_bytes = 0
        self._last_volume_frame_index = -1
        self._projection_attempt_count = 0
        self._projection_sent_count = 0
        self._tracking_result_count = 0
        self._last_metrics_tracking_count = 0
        self._last_status_update_sec = 0.0
        self._trace_projection_tick_seen = False
        self._trace_tracking_result_seen = False
        self._trace_tracking_overlay_seen = False
        self._trace_metrics_tick_seen = False
        self._probe_to_image_transform = None
        self._image_geometry = _geometry_module.ImageGeometryController(
            self, slicer, qt, vtk
        )

    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)

        projection_panel = ctk.ctkCollapsibleButton()
        projection_panel.text = "ROS 2 Ultrasound Projection"
        projection_panel.collapsed = False
        projection_form = qt.QFormLayout(projection_panel)

        self.inputVolumeSelector = slicer.qMRMLNodeComboBox()
        self.inputVolumeSelector.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        self.inputVolumeSelector.selectNodeUponCreation = False
        self.inputVolumeSelector.addEnabled = False
        self.inputVolumeSelector.removeEnabled = False
        self.inputVolumeSelector.renameEnabled = False
        self.inputVolumeSelector.noneEnabled = True
        self.inputVolumeSelector.showHidden = False
        self.inputVolumeSelector.showChildNodeTypes = True
        self.inputVolumeSelector.setMRMLScene(slicer.mrmlScene)
        self.inputVolumeSelector.currentNodeChanged.connect(self._on_input_volume_changed)

        self.projectionTopicLabel = qt.QLabel(PROJECTION_TOPIC)
        self.projectionTopicLabel.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)

        self.projectionPublishCheckBox = qt.QCheckBox("Publish full-resolution Max projection")
        self.projectionPublishCheckBox.checked = True
        self.projectionPublishCheckBox.toggled.connect(self._on_projection_publish_toggled)

        self.projectionStatusLabel = qt.QLabel(
            "Select this module to initialize the existing control interface."
        )
        self.projectionStatusLabel.wordWrap = True
        self.projectionStatusLabel.setSizePolicy(
            qt.QSizePolicy.Ignored,
            qt.QSizePolicy.Preferred,
        )

        self.communicationStatusLabel = qt.QLabel(
            "US OpenIGTLink RX: - Hz | Image ROS2 TX: - Hz | Motor ROS2 state RX: - Hz"
        )
        self.communicationStatusLabel.wordWrap = True
        self.communicationStatusLabel.setSizePolicy(
            qt.QSizePolicy.Ignored,
            qt.QSizePolicy.Preferred,
        )

        self.compatibilityWarningLabel = qt.QLabel(
            "Compatibility mode: selecting this module initializes the existing "
            "preview_move_capture behavior. If the EPOS bridge is already running, "
            "the legacy initialization may publish theta=0 and d=0 commands."
        )
        self.compatibilityWarningLabel.wordWrap = True
        self.compatibilityWarningLabel.setStyleSheet("color: #b45309;")

        projection_form.addRow("Input ultrasound volume", self.inputVolumeSelector)
        self._image_geometry.add_ui(projection_form)
        self._image_geometry.migrate.checked = (
            PROBE_TO_IMAGE_PATH.resolve() == DEFAULT_PROBE_TO_IMAGE_PATH.resolve()
        )
        projection_form.addRow("Topic", self.projectionTopicLabel)
        projection_form.addRow("", self.projectionPublishCheckBox)
        projection_form.addRow("Status", self.projectionStatusLabel)
        projection_form.addRow("Rates", self.communicationStatusLabel)
        projection_form.addRow("", self.compatibilityWarningLabel)
        self.layout.addWidget(projection_panel)

        tracking_panel = ctk.ctkCollapsibleButton()
        tracking_panel.text = "Needle Tracking"
        tracking_panel.collapsed = False
        tracking_form = qt.QFormLayout(tracking_panel)

        self.encoderGeometryTopicLabel = qt.QLabel(ENCODER_GEOMETRY_TOPIC)
        self.trackingResultTopicLabel = qt.QLabel(TRACKING_RESULT_TOPIC)
        self.registrationFileLabel = qt.QLabel(str(PROBE_TO_IMAGE_PATH))
        self.registrationFileLabel.wordWrap = True
        self.registrationFileLabel.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        self.registrationStatusLabel = qt.QLabel("ProbeToImage not loaded")
        self.registrationStatusLabel.wordWrap = True
        self.trackingStatusLabel = qt.QLabel("Tracker not connected")
        self.trackingStatusLabel.wordWrap = True
        self.trackerProcessStatusLabel = qt.QLabel("Tracker process: stopped")
        self.trackerProcessStatusLabel.wordWrap = True
        self.startTrackerButton = qt.QPushButton("Start Tracker")
        self.stopTrackerButton = qt.QPushButton("Stop Tracker")
        self.stopTrackerButton.enabled = False
        self.showTrackingSliceButton = qt.QPushButton(
            "Show Original + Detection in Slices"
        )
        self.showEncoderComparisonArrowCheckBox = qt.QCheckBox(
            "Show detection → selected target arrow"
        )
        self.showEncoderComparisonArrowCheckBox.checked = True
        self.correctionSpeedLabel = qt.QLabel(
            "rotation 1.0 deg/s (0.1667 tip rpm), linear 5.0 mm/s; "
            "max step 1.0 deg / 2.0 mm; image margin 10 px"
        )
        self.correctionSpeedLabel.wordWrap = True
        self.correctionArmCheckBox = qt.QCheckBox(
            "Enable one correction (safety interlock)"
        )
        self.autoCorrectionToggleButton = qt.QPushButton(
            "Automatic Correction: OFF"
        )
        self.autoCorrectionToggleButton.setCheckable(True)
        self.autoCorrectionToggleButton.setChecked(False)
        self.applyCorrectionButton = qt.QPushButton(
            "Apply One Detection Correction"
        )
        self.applyCorrectionButton.enabled = False
        self.adjustButton = qt.QPushButton("Adjust")
        self.adjustButton.enabled = False
        self.adjustButton.setToolTip("Perform one corrected reinsertion.")
        self.iterativeAdjustButton = qt.QPushButton("Iterative Adj.")
        self.iterativeAdjustButton.enabled = False
        self.iterativeAdjustButton.setToolTip(
            "Repeat corrected reinsertion for the selected cycle count, "
            "using a new detection for each cycle."
        )
        self.adjustCyclesSpinBox = qt.QSpinBox()
        self.adjustCyclesSpinBox.setRange(1, 20)
        self.adjustCyclesSpinBox.setValue(ADJUST_DEFAULT_CYCLES)
        self.adjustCyclesSpinBox.setSuffix(" cycles")
        self.adjustCyclesSpinBox.setMinimumWidth(90)
        self.adjustCyclesSpinBox.setToolTip(
            "Retract, rotate, and reinsert for each cycle. Recalculate from a new "
            "detection after each reinsertion. The initial Move is not counted."
        )
        self.retractOffsetSpinBox = qt.QDoubleSpinBox()
        self.retractOffsetSpinBox.setRange(0.0, 20.0)
        self.retractOffsetSpinBox.setDecimals(1)
        self.retractOffsetSpinBox.setSingleStep(0.5)
        self.retractOffsetSpinBox.setValue(ADJUST_RETRACT_OFFSET_MM)
        self.retractOffsetSpinBox.setSuffix(" mm")
        self.retractReferenceLabel = qt.QLabel(
            "Automatic: Image_Reference upper edge"
        )
        self.retractReferenceLabel.wordWrap = True
        self.adjustmentPlanLabel = qt.QLabel(
            "Move to the selected target, then wait for a tracked needle tip."
        )
        self.adjustmentPlanLabel.wordWrap = True
        self.adjustmentStatusLabel = qt.QLabel("Adjustment: idle")
        self.adjustmentStatusLabel.wordWrap = True
        self.adjustmentStatusLabel.setStyleSheet("color: #b45309;")
        self.correctionStatusLabel = qt.QLabel(
            "Safety locked. Research use only."
        )
        self.correctionStatusLabel.wordWrap = True
        self.correctionStatusLabel.setStyleSheet("color: #b45309;")
        tracker_buttons = qt.QHBoxLayout()
        tracker_buttons.addWidget(self.startTrackerButton)
        tracker_buttons.addWidget(self.stopTrackerButton)

        self.startTrackerButton.clicked.connect(self._start_tracker_process)
        self.stopTrackerButton.clicked.connect(self._stop_tracker_process)
        self.showTrackingSliceButton.clicked.connect(self._show_tracking_in_slice_views)
        self.showEncoderComparisonArrowCheckBox.toggled.connect(
            self._refresh_tracking_overlay
        )
        self.correctionArmCheckBox.toggled.connect(
            self._on_correction_arm_toggled
        )
        self.autoCorrectionToggleButton.toggled.connect(
            self._on_auto_correction_toggled
        )
        self.applyCorrectionButton.clicked.connect(
            self._apply_one_shot_correction
        )
        self.adjustButton.clicked.connect(self._on_adjust_clicked)
        self.iterativeAdjustButton.clicked.connect(self._on_iterative_adjust_clicked)
        self.retractOffsetSpinBox.valueChanged.connect(
            self._on_retract_offset_changed
        )

        # The legacy click move first rotates and then inserts.  This timer only
        # observes encoder feedback so correction-specific low velocities can be
        # restored after both axes have actually reached the bounded target.
        self._correction_monitor_timer = qt.QTimer()
        self._correction_monitor_timer.setInterval(50)
        self._correction_monitor_timer.timeout.connect(
            self._on_correction_motion_tick
        )
        self._adjustment_timer = qt.QTimer()
        self._adjustment_timer.setInterval(50)
        self._adjustment_timer.timeout.connect(self._on_adjustment_motion_tick)

        tracking_form.addRow("Encoder geometry TX", self.encoderGeometryTopicLabel)
        tracking_form.addRow("Tracking result RX", self.trackingResultTopicLabel)
        tracking_form.addRow("Registration file", self.registrationFileLabel)
        tracking_form.addRow("Registration", self.registrationStatusLabel)
        tracking_form.addRow("Process", self.trackerProcessStatusLabel)
        tracking_form.addRow("Status", self.trackingStatusLabel)
        tracking_form.addRow("", tracker_buttons)
        tracking_form.addRow("Comparison", self.showEncoderComparisonArrowCheckBox)
        tracking_form.addRow("", self.showTrackingSliceButton)
        # The legacy one-shot/automatic correction controls are retained in code
        # for compatibility, but are intentionally omitted from the operator UI.
        # The current workflow uses the separate Adjust sequence below, whose
        # rotation speed is fixed and whose translation speed comes from the
        # embedded motor control.
        tracking_form.addRow("Retract reference", self.retractReferenceLabel)
        tracking_form.addRow("Retract offset", self.retractOffsetSpinBox)
        tracking_form.addRow("Adjustment plan", self.adjustmentPlanLabel)
        adjustment_buttons = qt.QHBoxLayout()
        adjustment_buttons.addWidget(self.adjustButton)
        adjustment_buttons.addWidget(self.iterativeAdjustButton)
        adjustment_buttons.addWidget(self.adjustCyclesSpinBox)
        tracking_form.addRow("Adjustment", adjustment_buttons)
        tracking_form.addRow("Status", self.adjustmentStatusLabel)
        self.saveBeforeAdjustmentButton = qt.QPushButton("Save Before Adjustment")
        self.saveAfterAdjustmentButton = qt.QPushButton("Save After Adjustment")
        self.saveBeforeAdjustmentButton.clicked.connect(self._on_save_before_adjustment)
        self.saveAfterAdjustmentButton.clicked.connect(self._on_save_after_adjustment)
        self.evaluationStatusLabel = qt.QLabel("Manual recording: click Save Before / Save After")
        self.evaluationStatusLabel.wordWrap = True
        self.evaluationPathLabel = qt.QLabel(str(self._hello_epos_root() / "evaluation_recordings"))
        self.evaluationPathLabel.wordWrap = True
        self.evaluationPathLabel.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        save_buttons = qt.QHBoxLayout()
        save_buttons.addWidget(self.saveBeforeAdjustmentButton)
        save_buttons.addWidget(self.saveAfterAdjustmentButton)
        tracking_form.addRow("Evaluation", save_buttons)
        tracking_form.addRow("Save reference", qt.QLabel("Button click; d stable within 0.02 mm for 0.30 s"))
        tracking_form.addRow("Measurement", self.evaluationStatusLabel)
        tracking_form.addRow("Recording folder", self.evaluationPathLabel)
        self.captureButton = qt.QPushButton("Capture")
        self.resumeLiveButton = qt.QPushButton("Resume Live")
        self.captureButton.clicked.connect(self._on_capture_clicked)
        self.resumeLiveButton.clicked.connect(self._on_resume_live_clicked)
        self.openCaptureButton = qt.QPushButton("Open Capture")
        self.openCaptureButton.clicked.connect(self._on_open_capture_clicked)
        capture_buttons = qt.QHBoxLayout()
        capture_buttons.addWidget(self.captureButton)
        capture_buttons.addWidget(self.resumeLiveButton)
        capture_buttons.addWidget(self.openCaptureButton)
        self.markActualTipButton = qt.QPushButton("Mark Actual Tip")
        self.saveAnnotationButton = qt.QPushButton("Save Annotation")
        self.markActualTipButton.clicked.connect(self._on_mark_actual_tip_clicked)
        self.saveAnnotationButton.clicked.connect(self._on_save_annotation_clicked)
        self.cycleReviewCombo = qt.QComboBox()
        self.cycleReviewCombo.enabled = False
        self.openCycleReviewButton = qt.QPushButton("Open Cycle")
        self.openCycleReviewButton.enabled = False
        self.loadCycleSeriesButton = qt.QPushButton("Load Cycle Series")
        self.openCycleReviewButton.clicked.connect(self._on_open_cycle_review)
        self.loadCycleSeriesButton.clicked.connect(self._on_load_cycle_series)
        cycle_review = qt.QHBoxLayout()
        cycle_review.addWidget(self.cycleReviewCombo)
        cycle_review.addWidget(self.openCycleReviewButton)
        cycle_review.addWidget(self.loadCycleSeriesButton)
        annotation_buttons = qt.QHBoxLayout()
        annotation_buttons.addWidget(self.markActualTipButton)
        annotation_buttons.addWidget(self.saveAnnotationButton)
        self.captureBeforeAdjustmentButton = qt.QPushButton("Capture Before Adjustment")
        self.captureAfterAdjustmentButton = qt.QPushButton("Capture After Adjustment")
        self.captureBeforeAdjustmentButton.clicked.connect(self._on_capture_before_adjustment)
        self.captureAfterAdjustmentButton.clicked.connect(self._on_capture_after_adjustment)
        pair_buttons = qt.QVBoxLayout()
        pair_buttons.addWidget(self.captureBeforeAdjustmentButton)
        pair_buttons.addWidget(self.captureAfterAdjustmentButton)
        self.captureStatusLabel = qt.QLabel("Capture: original + CNN / encoder / multimodal positions")
        self.captureStatusLabel.wordWrap = True
        self.capturePathLabel = qt.QLabel(str(self._hello_epos_root() / "captures"))
        self.capturePathLabel.wordWrap = True
        self.capturePathLabel.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        tracking_form.addRow("Snapshot", capture_buttons)
        tracking_form.addRow("Manual reference", annotation_buttons)
        tracking_form.addRow("Cycle review", cycle_review)
        tracking_form.addRow("Actual / target comparison", pair_buttons)
        tracking_form.addRow("Capture status", self.captureStatusLabel)
        tracking_form.addRow("Capture folder", self.capturePathLabel)
        self.layout.addWidget(tracking_panel)

        self.legacyContainer = qt.QWidget()
        self.legacyContainerLayout = qt.QVBoxLayout(self.legacyContainer)
        self.legacyContainerLayout.setContentsMargins(0, 0, 0, 0)
        self.layout.addWidget(self.legacyContainer)
        self.layout.addStretch(1)

    def enter(self):
        if (
            self._initialized
            or self._initialization_error is not None
            or self._initialization_scheduled
        ):
            return
        # Defer ROS MRML-node creation until Slicer has completed its module
        # switch, avoiding re-entry into the Data/Subject Hierarchy Qt models.
        self._initialization_scheduled = True
        qt.QTimer.singleShot(0, self._initialize_after_enter)

    def _initialize_after_enter(self):
        self._initialization_scheduled = False
        try:
            self._initialize_compatibility_module()
        except Exception as exc:
            self._initialization_error = exc
            details = traceback.format_exc()
            self.projectionStatusLabel.setText(f"Initialization failed: {exc}")
            slicer.util.errorDisplay(
                f"{MODULE_TITLE} initialization failed.\n\n{exc}\n\n{details}"
            )

    def exit(self):
        if self._capture is not None:
            self._capture.stop_marking()
        # Keep the legacy timers and ROS subscriptions alive when another Slicer module is
        # temporarily selected. This matches the previous standalone-window behavior.
        pass

    def cleanup(self):
        if self._capture is not None:
            self._capture.close()
            self._capture = None
        if self._evaluation is not None:
            self._evaluation.close()
            self._evaluation = None
        self._initialization_scheduled = False
        if self._adjustment_timer is not None:
            self._adjustment_timer.stop()
            self._adjustment_timer = None
        self._adjustment_active = False

        if self._correction_monitor_timer is not None:
            self._correction_monitor_timer.stop()
            self._correction_monitor_timer = None
        self._correction_active = False

        if self._projection_timer is not None:
            self._projection_timer.stop()
            self._projection_timer = None

        if self._metrics_timer is not None:
            self._metrics_timer.stop()
            self._metrics_timer = None

        self._remove_communication_rate_observers()
        self._set_input_volume_rate_observer(None)
        self._remove_perception_interfaces()
        self._stop_tracker_process()

        if self._legacy_widget is not None:
            try:
                self._legacy_widget.cleanup()
            except Exception:
                pass
            self._legacy_widget = None

        self._remove_projection_publisher()
        self._legacy_namespace = None
        self._probe_to_image_transform = None
        self._initialized = False

    def _hello_epos_root(self):
        # .../HelloEposCmd/slicer_modules/NeedleNavigation/NeedleNavigation.py
        return pathlib.Path(__file__).resolve().parents[2]

    def _legacy_script_path(self):
        return self._hello_epos_root() / LEGACY_SCRIPT_RELATIVE_PATH

    def _close_interactor_widgets(self):
        # If one of the old scripts is still open from the Python Interactor, stop it before
        # creating the embedded copy. This prevents duplicate timers and ROS publishers.
        for widget_name in (
            "preview_move_capture_widget",
            "volume_capture_and_needle_move_widget",
            "rl_dataset_widget",
        ):
            old_widget = getattr(__main__, widget_name, None)
            if old_widget is None:
                continue
            try:
                old_widget.cleanup()
                old_widget.close()
            except Exception:
                pass
            try:
                delattr(__main__, widget_name)
            except Exception:
                pass

    def _load_legacy_namespace(self):
        script_path = self._legacy_script_path()
        if not script_path.is_file():
            raise RuntimeError(f"Legacy script not found: {script_path}")

        source = script_path.read_text(encoding="utf-8")
        marker_index = source.find(LEGACY_WINDOW_MARKER)
        if marker_index < 0:
            raise RuntimeError(
                "The legacy script window marker was not found; refusing to execute the "
                "script because it may create a separate top-level window."
            )

        source_without_window = source[:marker_index]
        namespace = {
            "__file__": str(script_path),
            "__name__": "needle_navigation_legacy_runtime",
        }
        exec(
            compile(source_without_window, str(script_path), "exec"),
            namespace,
            namespace,
        )
        return namespace

    def _initialize_compatibility_module(self):
        print("[NeedleNavigation:init] begin", flush=True)
        self.projectionStatusLabel.setText("Initializing existing Preview Move Capture logic...")
        slicer.app.processEvents()

        self._close_interactor_widgets()
        self._legacy_namespace = self._load_legacy_namespace()
        print("[NeedleNavigation:init] legacy ROS/MRML namespace ready", flush=True)
        self._select_initial_input_volume()
        selected_volume = self.inputVolumeSelector.currentNode()
        if selected_volume is not None:
            self._legacy_namespace["VOLUME_NODE_NAME"] = selected_volume.GetName()

        widget_class = self._legacy_namespace.get("NeedleSlicerClosedLoop")
        if widget_class is None:
            raise RuntimeError("NeedleSlicerClosedLoop class was not defined by the legacy script")

        self._legacy_widget = widget_class(self.legacyContainer)
        print("[NeedleNavigation:init] embedded control widget ready", flush=True)
        self._legacy_widget.setWindowFlags(qt.Qt.Widget)
        self._configure_legacy_widget_size_policy()
        self.legacyContainerLayout.addWidget(self._legacy_widget)
        self._legacy_widget.show()

        # The legacy Stop button cancels its sequencing timers.  Observe that same
        # operator action so this module never restores a prior (possibly faster)
        # velocity after the correction sequence was manually interrupted.
        legacy_stop_button = getattr(self._legacy_widget, "stopButton", None)
        if legacy_stop_button is not None:
            legacy_stop_button.clicked.connect(
                self._on_correction_operator_stop
            )
        legacy_move_button = getattr(self._legacy_widget, "moveButton", None)
        if legacy_move_button is not None:
            # A new nominal Move starts a fresh navigation attempt.  Return the
            # detector to its normal encoder-centred mode until Adjust is pressed.
            legacy_move_button.clicked.connect(self._disable_adjust_tracking_roi)
            legacy_move_button.clicked.connect(self._on_evaluation_move)

        self._load_probe_to_image_transform()
        print("[NeedleNavigation:init] ProbeToImage attached", flush=True)

        self._ros_node = self._legacy_namespace.get("rosNode")
        if self._ros_node is None:
            raise RuntimeError("The SlicerROS2 default node is unavailable")

        self._create_projection_publisher()
        print("[NeedleNavigation:init] projection publisher ready", flush=True)
        self._create_perception_interfaces()
        print("[NeedleNavigation:init] tracking ROS interfaces ready", flush=True)
        self._start_communication_metrics()
        self._start_projection_timer()
        print("[NeedleNavigation:init] module timers ready", flush=True)
        self._initialized = True
        self._evaluation = _evaluation_module.EvaluationController(self, qt)
        self._capture = _capture_module.CaptureController(self, qt, vtk)
        self._position_recording = _recording_module.RecordingController(self, qt)
        self._update_correction_controls()
        self._update_adjustment_controls()
        self.projectionStatusLabel.setText(
            f"Ready; waiting for Image_Reference frames on {PROJECTION_TOPIC}"
        )
        print("[NeedleNavigation:init] complete", flush=True)

    def _load_probe_to_image_transform(self):
        """Load the registration and parent both dynamic needle transforms."""
        transform_node = slicer.mrmlScene.GetFirstNodeByName(
            PROBE_TO_IMAGE_NODE_NAME
        )
        loaded_from_file = False
        if transform_node is None:
            if not PROBE_TO_IMAGE_PATH.is_file():
                raise RuntimeError(
                    f"ProbeToImage transform file not found: {PROBE_TO_IMAGE_PATH}"
                )
            transform_node = slicer.util.loadTransform(str(PROBE_TO_IMAGE_PATH))
            loaded_from_file = True

        if transform_node is None or not transform_node.IsA("vtkMRMLTransformNode"):
            raise RuntimeError(
                f"{PROBE_TO_IMAGE_NODE_NAME} is not a valid MRML transform node"
            )
        transform_node.SetName(PROBE_TO_IMAGE_NODE_NAME)

        child_nodes = {
            "NeedlePreview": self._legacy_namespace.get("previewTransformNode"),
            "NeedleReachBoundary": self._legacy_namespace.get("boundaryCurveNode"),
            "NeedleMoveEncoder": self._legacy_namespace.get("encoderTransformNode"),
            "NeedleMove": self._legacy_namespace.get("transformNode"),
        }
        missing_nodes = [name for name, node in child_nodes.items() if node is None]
        if missing_nodes:
            raise RuntimeError(
                "Legacy navigation nodes were not created: " + ", ".join(missing_nodes)
            )

        for child_node in child_nodes.values():
            child_node.SetAndObserveTransformNodeID(transform_node.GetID())
        self._probe_to_image_transform = transform_node

        source = "loaded" if loaded_from_file else "reused from scene"
        self.registrationStatusLabel.setText(
            f"{PROBE_TO_IMAGE_NODE_NAME} {source}; "
            "NeedlePreview, NeedleReachBoundary, NeedleMoveEncoder, and NeedleMove attached"
        )
        self._image_geometry.update()
        return transform_node

    def _configure_legacy_widget_size_policy(self):
        """Allow the embedded preview to shrink with Slicer's module panel."""
        self._legacy_widget.setMinimumWidth(0)
        self.legacyContainer.setMinimumWidth(0)

        preview_label = getattr(self._legacy_widget, "volumePreviewLabel", None)
        if preview_label is not None:
            preview_label.setMinimumWidth(0)
            preview_label.setSizePolicy(
                qt.QSizePolicy.Ignored,
                qt.QSizePolicy.Preferred,
            )

        info_label = getattr(self._legacy_widget, "volumeInfoLabel", None)
        if info_label is not None:
            info_label.setWordWrap(True)
            info_label.setSizePolicy(
                qt.QSizePolicy.Ignored,
                qt.QSizePolicy.Preferred,
            )

    def _create_projection_publisher(self):
        self._remove_projection_publisher()
        self._projection_publisher = self._ros_node.CreateAndAddPublisherNode(
            "UInt8Image",
            PROJECTION_TOPIC,
        )
        if self._projection_publisher is None:
            raise RuntimeError(f"Failed to create UInt8Image publisher for {PROJECTION_TOPIC}")

    def _create_perception_interfaces(self):
        self._remove_perception_interfaces()
        self._encoder_geometry_publisher = self._ros_node.CreateAndAddPublisherNode(
            "DoubleArray",
            ENCODER_GEOMETRY_TOPIC,
        )
        self._adjust_tracking_control_publisher = (
            self._ros_node.CreateAndAddPublisherNode(
                "DoubleArray",
                ADJUST_TRACKING_CONTROL_TOPIC,
            )
        )
        self._tracking_result_subscriber = self._ros_node.CreateAndAddSubscriberNode(
            "DoubleArray",
            TRACKING_RESULT_TOPIC,
        )
        self._tracking_overlay_subscriber = self._ros_node.CreateAndAddSubscriberNode(
            "UInt8Image",
            TRACKING_OVERLAY_TOPIC,
        )
        if self._encoder_geometry_publisher is None:
            raise RuntimeError(
                f"Failed to create DoubleArray publisher for {ENCODER_GEOMETRY_TOPIC}"
            )
        if self._adjust_tracking_control_publisher is None:
            raise RuntimeError(
                "Failed to create DoubleArray publisher for "
                f"{ADJUST_TRACKING_CONTROL_TOPIC}"
            )
        if self._tracking_result_subscriber is None:
            raise RuntimeError(
                f"Failed to create DoubleArray subscriber for {TRACKING_RESULT_TOPIC}"
            )
        if self._tracking_overlay_subscriber is None:
            raise RuntimeError(
                f"Failed to create UInt8Image subscriber for {TRACKING_OVERLAY_TOPIC}"
            )
        self._tracking_result_observer = self._tracking_result_subscriber.AddObserver(
            "ModifiedEvent",
            self._on_tracking_result_received,
        )
        self._tracking_overlay_observer = self._tracking_overlay_subscriber.AddObserver(
            "ModifiedEvent",
            self._on_tracking_overlay_received,
        )

    def _remove_perception_interfaces(self):
        if (
            self._tracking_result_subscriber is not None
            and self._tracking_result_observer is not None
        ):
            self._tracking_result_subscriber.RemoveObserver(self._tracking_result_observer)
        if (
            self._tracking_overlay_subscriber is not None
            and self._tracking_overlay_observer is not None
        ):
            self._tracking_overlay_subscriber.RemoveObserver(self._tracking_overlay_observer)

        if self._ros_node is not None:
            # Only delete interfaces owned by this widget instance. Calling the
            # SlicerROS2 remove API for a missing topic emits the misleading
            # "node referenced ... does not exist" warnings seen after reload.
            if self._tracking_result_subscriber is not None:
                try:
                    self._ros_node.RemoveAndDeleteSubscriberNode(
                        TRACKING_RESULT_TOPIC
                    )
                except Exception:
                    pass
            if self._tracking_overlay_subscriber is not None:
                try:
                    self._ros_node.RemoveAndDeleteSubscriberNode(
                        TRACKING_OVERLAY_TOPIC
                    )
                except Exception:
                    pass
            if self._encoder_geometry_publisher is not None:
                try:
                    self._ros_node.RemoveAndDeletePublisherNode(
                        ENCODER_GEOMETRY_TOPIC
                    )
                except Exception:
                    pass
            if self._adjust_tracking_control_publisher is not None:
                try:
                    self._ros_node.RemoveAndDeletePublisherNode(
                        ADJUST_TRACKING_CONTROL_TOPIC
                    )
                except Exception:
                    pass

        self._encoder_geometry_publisher = None
        self._adjust_tracking_control_publisher = None
        self._tracking_result_subscriber = None
        self._tracking_overlay_subscriber = None
        self._tracking_result_observer = None
        self._tracking_overlay_observer = None
        self._latest_tracking_encoder_point_512 = None
        self._latest_tracking_error_512 = None
        self._encoder_tip_history_512.clear()

    def _on_tracking_result_received(self, caller=None, event=None):
        if not self._trace_tracking_result_seen:
            print("[NeedleNavigation:callback] first tracking result", flush=True)
            self._trace_tracking_result_seen = True
        try:
            message = self._tracking_result_subscriber.GetLastMessage()
            if message is None or message.GetNumberOfValues() < 8:
                return
            values = [float(message.GetValue(i)) for i in range(8)]
            image_sequence, encoder_frame, detected, tip_x, tip_y, cnn_value, used_kalman, warmup = values
            if not self._image_geometry.update():
                return
            # A geometry change clears this history. Do not interpret delayed
            # results from the old crop/spacing as coordinates in the new image.
            if int(round(encoder_frame)) not in self._encoder_tip_history_512:
                return
            received_monotonic = time.monotonic()
            self._tracking_result_count += 1
            # Never draw an off-image estimate as a boundary detection or feed
            # its coordinates into the adjustment planner/manual evaluation.
            if detected >= 0.5 and not _pixels.inside_canonical((tip_x, tip_y)):
                detected = values[2] = 0.0
            if detected >= 0.5:
                self._latest_tracking_point_512 = (tip_x, tip_y)
                matching_encoder_point = self._encoder_tip_history_512.get(
                    int(round(encoder_frame))
                )
                self._latest_tracking_encoder_point_512 = matching_encoder_point
                offset_text = ""
                if matching_encoder_point is not None:
                    error_x = tip_x - matching_encoder_point[0]
                    error_y = tip_y - matching_encoder_point[1]
                    offset_px = math.hypot(error_x, error_y)
                    # Retain the same frame metadata with the vector so future
                    # command code can reject stale values before using it.
                    self._latest_tracking_error_512 = {
                        "valid": True,
                        "image_sequence": int(round(image_sequence)),
                        "encoder_frame": int(round(encoder_frame)),
                        "error_x": error_x,
                        "error_y": error_y,
                        "error_norm": offset_px,
                        "detected_tip": (tip_x, tip_y),
                        "encoder_tip": matching_encoder_point,
                        "cnn_value": cnn_value,
                        "received_monotonic": received_monotonic,
                    }
                    offset_text = f" | encoder→tip offset512={offset_px:.1f}px"
                else:
                    self._latest_tracking_error_512 = {
                        "valid": False,
                        "image_sequence": int(round(image_sequence)),
                        "encoder_frame": int(round(encoder_frame)),
                        "received_monotonic": received_monotonic,
                    }
                self.trackingStatusLabel.setText(
                    f"DETECTED | tip512=({tip_x:.1f}, {tip_y:.1f}) | "
                    f"cnn={cnn_value:.3f} | kalman={bool(used_kalman)} | "
                    f"image={int(image_sequence)}, encoder={int(encoder_frame)}"
                    f"{offset_text}"
                )
            else:
                self._latest_tracking_point_512 = None
                self._latest_tracking_encoder_point_512 = None
                self._latest_tracking_error_512 = {
                    "valid": False,
                    "image_sequence": int(round(image_sequence)),
                    "encoder_frame": int(round(encoder_frame)),
                    "received_monotonic": received_monotonic,
                }
                self.trackingStatusLabel.setText(
                    f"Not detected / warmup | valid encoder frames={int(warmup)} | "
                    f"image={int(image_sequence)}, encoder={int(encoder_frame)}"
                )
            if self._evaluation is not None:
                self._evaluation.safe(self._evaluation.result, values)
            self._update_correction_controls()
            self._maybe_run_automatic_correction()
            self._update_adjustment_controls()
        except Exception as exc:
            self.trackingStatusLabel.setText(f"Tracking result error: {exc}")

    def _on_correction_arm_toggled(self, *_args):
        """Refresh the one-shot interlock when the operator arms/disarms it."""
        self._update_correction_controls()

    def _automatic_correction_enabled(self):
        button = getattr(self, "autoCorrectionToggleButton", None)
        return button is not None and bool(button.isChecked())

    def _set_automatic_correction_checked(self, checked):
        """Change the toggle without recursively invoking its confirmation slot."""
        button = getattr(self, "autoCorrectionToggleButton", None)
        if button is None:
            return
        button.blockSignals(True)
        button.setChecked(bool(checked))
        button.blockSignals(False)
        button.setText(
            "Automatic Correction: ON" if checked else "Automatic Correction: OFF"
        )

    def _disable_automatic_correction(self, reason):
        """Latch automatic correction OFF after a fault or session limit."""
        self._set_automatic_correction_checked(False)
        self._auto_correction_stable_frames = 0
        self._set_legacy_controls_enabled_for_correction(True)
        self.correctionArmCheckBox.enabled = True
        self.applyCorrectionButton.enabled = False
        self.correctionStatusLabel.setText(f"Automatic correction OFF: {reason}")

    def _on_auto_correction_toggled(self, checked):
        """Enable a supervised sequence of bounded, image-gated corrections."""
        if checked:
            if self._adjustment_active:
                self._set_automatic_correction_checked(False)
                self.correctionStatusLabel.setText(
                    "Automatic correction remains OFF: Adjust is active"
                )
                return
            if self._correction_active:
                self._set_automatic_correction_checked(False)
                self.correctionStatusLabel.setText(
                    "Automatic correction remains OFF: a correction move is active"
                )
                return
            # Slicer 5.6 exposes confirmation dialogs through the *Display
            # helpers; ``confirmYesNo`` is not part of that release's API.
            confirmed = slicer.util.confirmYesNoDisplay(
                "Enable automatic detection correction?\n\n"
                "Each cycle waits for 3 consecutive safe image frames, moves one "
                "bounded step, waits for encoder completion, and recalculates from "
                "a new frame.\n\n"
                "Rotation: 1.0 deg/s, max 1.0 deg per step\n"
                "Translation: 5.0 mm/s, max 2.0 mm per step\n"
                "Image gate: 10 px margin for both tips and the full path\n"
                "Session limits: 20 steps, 10 deg cumulative, 20 mm cumulative\n\n"
                "Switching OFF prevents the next step but does not replace the "
                "current absolute motor target. Use the hardware emergency stop "
                "if motion must stop immediately."
            )
            if not confirmed:
                self._set_automatic_correction_checked(False)
                self.correctionStatusLabel.setText(
                    "Automatic correction OFF: activation cancelled"
                )
                return

            self.autoCorrectionToggleButton.setText("Automatic Correction: ON")
            self.correctionArmCheckBox.checked = False
            self.correctionArmCheckBox.enabled = False
            self.applyCorrectionButton.enabled = False
            self._set_legacy_controls_enabled_for_correction(False)
            self._auto_correction_stable_frames = 0
            self._auto_correction_steps = 0
            self._auto_correction_cumulative_theta = 0.0
            self._auto_correction_cumulative_d = 0.0
            self._auto_correction_last_completed_monotonic = None
            self._auto_correction_last_evaluated_image_sequence = None
            self._auto_correction_previous_source_error_norm = None
            self.correctionStatusLabel.setText(
                "Automatic correction ON: waiting for 3 safe image frames"
            )
            return

        self.autoCorrectionToggleButton.setText("Automatic Correction: OFF")
        self._auto_correction_stable_frames = 0
        self.correctionArmCheckBox.enabled = True
        self.applyCorrectionButton.enabled = False
        if self._correction_active:
            self.correctionStatusLabel.setText(
                "Automatic correction OFF: current bounded step is finishing; "
                "no next step will start"
            )
        else:
            self._set_legacy_controls_enabled_for_correction(True)
            self._update_correction_controls()

    def _maybe_run_automatic_correction(self):
        """Start at most one correction after three new safe result frames."""
        if not self._automatic_correction_enabled() or self._correction_active:
            return

        error = self._latest_tracking_error_512 or {}
        image_sequence = int(error.get("image_sequence", -1))
        if image_sequence == self._auto_correction_last_evaluated_image_sequence:
            return
        self._auto_correction_last_evaluated_image_sequence = image_sequence

        if self._auto_correction_steps >= AUTO_CORRECTION_MAX_STEPS:
            self._disable_automatic_correction("20-step session limit reached")
            return
        if (
            self._auto_correction_cumulative_theta
            >= AUTO_CORRECTION_MAX_CUMULATIVE_THETA_DEG
        ):
            self._disable_automatic_correction(
                "10 deg cumulative rotation limit reached"
            )
            return
        if self._auto_correction_cumulative_d >= AUTO_CORRECTION_MAX_CUMULATIVE_D_MM:
            self._disable_automatic_correction(
                "20 mm cumulative insertion limit reached"
            )
            return

        if self._auto_correction_last_completed_monotonic is not None:
            cooldown_age = (
                time.monotonic() - self._auto_correction_last_completed_monotonic
            )
            if cooldown_age < AUTO_CORRECTION_COOLDOWN_SEC:
                self._auto_correction_stable_frames = 0
                self.correctionStatusLabel.setText(
                    "Automatic correction ON: waiting for post-move cooldown"
                )
                return

        ready, reason = self._correction_readiness()
        if not ready:
            self._auto_correction_stable_frames = 0
            error_norm = float(error.get("error_norm", math.inf))
            if (
                math.isfinite(error_norm)
                and error_norm < CORRECTION_ERROR_DEADBAND_512_PX
            ):
                self.correctionStatusLabel.setText(
                    "Automatic correction ON: error is inside the 3 px deadband; "
                    "no motion"
                )
                return
            self.correctionStatusLabel.setText(
                f"Automatic correction ON, waiting: {reason}"
            )
            return

        self._auto_correction_stable_frames += 1
        if (
            self._auto_correction_stable_frames
            < AUTO_CORRECTION_REQUIRED_STABLE_FRAMES
        ):
            self.correctionStatusLabel.setText(
                "Automatic correction ON: safe frame "
                f"{self._auto_correction_stable_frames}/"
                f"{AUTO_CORRECTION_REQUIRED_STABLE_FRAMES}"
            )
            return

        previous_error = self._auto_correction_previous_source_error_norm
        current_error = float(error.get("error_norm", math.inf))
        if previous_error is not None:
            improvement = float(previous_error) - current_error
            if improvement < AUTO_CORRECTION_MIN_ERROR_IMPROVEMENT_512_PX:
                self._disable_automatic_correction(
                    "error did not improve by at least 0.5 px after the last step"
                )
                return

        self._auto_correction_stable_frames = 0
        self._apply_one_shot_correction(automatic=True)

    def _latest_encoder_point_512(self):
        """Return the newest valid encoder projection retained by the frame cache."""
        for frame_index in reversed(self._encoder_tip_history_512):
            point = self._encoder_tip_history_512.get(frame_index)
            if point is not None:
                return point
        return None

    @staticmethod
    def _point_inside_correction_image(point_512):
        """Return true only inside the canonical image's correction-safe area.

        Detection coordinates use a fixed 512 x 512 convention even when the
        ultrasound source has another native resolution.  A margin is retained
        on every edge so pixel noise cannot enable motion while the tip is about
        to disappear from the image.
        """
        if point_512 is None or len(point_512) < 2:
            return False
        x_coord, y_coord = float(point_512[0]), float(point_512[1])
        if not (math.isfinite(x_coord) and math.isfinite(y_coord)):
            return False
        lower = CORRECTION_IMAGE_MARGIN_512_PX
        upper = 512.0 - CORRECTION_IMAGE_MARGIN_512_PX
        return lower <= x_coord < upper and lower <= y_coord < upper

    @staticmethod
    def _point_inside_adjustment_depth(point_512):
        """Validate only ultrasound depth for the operator-triggered Adjust path.

        Adjust intentionally does not use the detector image's horizontal bounds:
        the mechanism may project beyond the left or right side while retracting or
        rotating.  Only the vertical detector coordinate represents ultrasound
        depth and must remain between the image's upper and lower edges.  X still
        has to be finite so invalid geometry cannot enter the kinematic solver.

        The physical retraction endpoint is calculated separately as
        ``Image_Reference upper edge + retract offset`` (3 mm by default), so no
        additional 10-pixel margin is applied here.
        """
        if point_512 is None or len(point_512) < 2:
            return False
        x_coord, y_coord = float(point_512[0]), float(point_512[1])
        if not (math.isfinite(x_coord) and math.isfinite(y_coord)):
            return False
        return 0.0 <= y_coord < 512.0

    def _correction_readiness(self):
        """Check every interlock without publishing or changing a motor command.

        The detector and encoder messages are asynchronous.  A correction is
        allowed only while the matched error is recent, the encoder has not moved
        appreciably since that image, and the legacy controller is idle at its
        commanded position.  The same checks gate every individual manual or
        stepwise-automatic move; ON never bypasses a per-frame interlock.
        """
        if self._correction_active:
            return False, "a correction move is already active"
        if not self._initialized or self._legacy_widget is None:
            return False, "module is not initialized"

        error = self._latest_tracking_error_512
        if not error or not error.get("valid", False):
            return False, "no matched encoder/detection result"

        received_monotonic = error.get("received_monotonic")
        if received_monotonic is None:
            return False, "tracking result has no receive timestamp"
        age_sec = time.monotonic() - float(received_monotonic)
        if age_sec > CORRECTION_MAX_RESULT_AGE_SEC:
            return False, f"tracking result is stale ({age_sec:.2f} s)"

        image_sequence = int(error.get("image_sequence", -1))
        if image_sequence == self._last_correction_image_sequence:
            return False, "this tracking frame was already used"

        error_norm = float(error.get("error_norm", math.inf))
        if not math.isfinite(error_norm):
            return False, "tracking error is not finite"
        if error_norm < CORRECTION_ERROR_DEADBAND_512_PX:
            return False, f"inside {CORRECTION_ERROR_DEADBAND_512_PX:.1f} px deadband"
        if error_norm > CORRECTION_MAX_ERROR_512_PX:
            return False, f"error exceeds {CORRECTION_MAX_ERROR_512_PX:.0f} px safety limit"

        detected_tip = error.get("detected_tip")
        matched_encoder_tip = error.get("encoder_tip")
        if detected_tip is None or matched_encoder_tip is None:
            return False, "tracking endpoints are incomplete"
        if not all(math.isfinite(float(value)) for value in (*detected_tip, *matched_encoder_tip)):
            return False, "tracking endpoints are not finite"
        if not self._point_inside_correction_image(matched_encoder_tip):
            return False, "encoder tip is outside the 10 px correction image margin"
        if not self._point_inside_correction_image(detected_tip):
            return False, "detected tip is outside the 10 px correction image margin"

        newest_encoder_tip = self._latest_encoder_point_512()
        if newest_encoder_tip is None:
            return False, "current encoder projection is unavailable"
        if not self._point_inside_correction_image(newest_encoder_tip):
            return False, "current encoder tip is outside the 10 px correction image margin"
        encoder_drift = math.hypot(
            float(newest_encoder_tip[0]) - float(matched_encoder_tip[0]),
            float(newest_encoder_tip[1]) - float(matched_encoder_tip[1]),
        )
        if encoder_drift > CORRECTION_MAX_ENCODER_DRIFT_512_PX:
            return False, f"encoder moved {encoder_drift:.1f} px after the matched frame"

        # Values initialize to zero before feedback arrives, so finite checks alone
        # cannot distinguish real zero from a disconnected bridge.
        if self._theta_state_count < 1 or self._linear_state_count < 1:
            return False, "motor encoder feedback has not been received"
        state_timestamps = (
            self._last_theta_state_monotonic,
            self._last_linear_state_monotonic,
        )
        if any(timestamp is None for timestamp in state_timestamps):
            return False, "motor encoder feedback has no receive timestamp"
        oldest_state_age = max(
            time.monotonic() - float(timestamp) for timestamp in state_timestamps
        )
        if oldest_state_age > CORRECTION_MAX_MOTOR_STATE_AGE_SEC:
            return False, f"motor encoder feedback is stale ({oldest_state_age:.2f} s)"

        busy_flags = (
            "_is_execute_running",
            "_click_move_pending",
            "_preview_move_running",
            "_home_move_pending",
        )
        if any(bool(getattr(self._legacy_widget, name, False)) for name in busy_flags):
            return False, "another motor move is active"

        enc_theta = float(getattr(self._legacy_widget, "_enc_theta", math.nan))
        enc_d = float(getattr(self._legacy_widget, "_enc_d", math.nan))
        cmd_theta = float(getattr(self._legacy_widget, "_cmd_theta", math.nan))
        cmd_d = float(getattr(self._legacy_widget, "_cmd_d", math.nan))
        if not all(math.isfinite(value) for value in (enc_theta, enc_d, cmd_theta, cmd_d)):
            return False, "motor state is not finite"
        if abs(cmd_theta - enc_theta) > 0.25 or abs(cmd_d - enc_d) > 0.25:
            return False, "motor has not settled at its current command"

        return True, f"ready; matched error={error_norm:.1f} px"

    def _update_correction_controls(self):
        """Expose readiness in the UI while keeping the command button disarmed."""
        self._update_adjustment_controls()
        if not hasattr(self, "applyCorrectionButton"):
            return
        if self._adjustment_active:
            self.correctionArmCheckBox.enabled = False
            self.applyCorrectionButton.enabled = False
            self.autoCorrectionToggleButton.enabled = False
            return
        self.autoCorrectionToggleButton.enabled = True
        if self._correction_active:
            self.applyCorrectionButton.enabled = False
            return

        if self._automatic_correction_enabled():
            self.correctionArmCheckBox.enabled = False
            self.applyCorrectionButton.enabled = False
            return

        ready, reason = self._correction_readiness()
        self.correctionArmCheckBox.enabled = True
        armed = bool(self.correctionArmCheckBox.checked)
        self.applyCorrectionButton.enabled = bool(armed and ready)
        prefix = "Correction enabled" if armed else "Safety locked"
        self.correctionStatusLabel.setText(f"{prefix}: {reason}")

    def _tracker_point_512_to_world_ras(self, point_512, allow_outside_x=False):
        """Map a detector point onto the current encoder tip's ultrasound plane.

        A maximum-intensity projection has no recoverable coordinate along the
        collapsed IJK K axis.  We therefore preserve the current encoder tip's K
        coordinate and replace only I/J from the detected 2-D pixel.  This makes
        the encoder point round-trip through the same mapping and states the one
        assumption explicitly instead of silently choosing K=0.
        """
        volume_node = self.inputVolumeSelector.currentNode()
        if volume_node is None:
            raise RuntimeError("No input ultrasound volume is selected")
        if self._latest_projection is None:
            raise RuntimeError("No ultrasound projection is available")

        height, width = self._latest_projection.shape[:2]
        x_512, y_512 = float(point_512[0]), float(point_512[1])
        if not (math.isfinite(x_512) and math.isfinite(y_512)):
            raise RuntimeError("Detected point is not finite")
        x_is_valid = bool(allow_outside_x or 0.0 <= x_512 < 512.0)
        if not (x_is_valid and 0.0 <= y_512 < 512.0):
            raise RuntimeError("Detected point is outside canonical 512-pixel space")

        # The detector consumes the legacy double-flipped frame.  Undo that flip
        # when converting detector pixels back to Slicer IJK coordinates.
        i_coord, j_coord = _pixels.to_slicer_ij((x_512, y_512), (height, width))

        reference_k = 0.0
        needle_tip_base_world_ras = getattr(
            self._legacy_widget, "needle_tip_base_world_ras", None
        )
        world_to_local = self._legacy_namespace.get(
            "world_ras_to_node_local_ras"
        )
        if needle_tip_base_world_ras is not None and world_to_local is not None:
            encoder_tip_world_ras, _ = needle_tip_base_world_ras()
            encoder_tip_local_ras = world_to_local(
                encoder_tip_world_ras, volume_node
            )
            ras_to_ijk = vtk.vtkMatrix4x4()
            volume_node.GetRASToIJKMatrix(ras_to_ijk)
            encoder_ijk_h = [0.0, 0.0, 0.0, 1.0]
            ras_to_ijk.MultiplyPoint(
                [
                    float(encoder_tip_local_ras[0]),
                    float(encoder_tip_local_ras[1]),
                    float(encoder_tip_local_ras[2]),
                    1.0,
                ],
                encoder_ijk_h,
            )
            if encoder_ijk_h[3] != 0.0:
                reference_k = encoder_ijk_h[2] / encoder_ijk_h[3]
            else:
                reference_k = encoder_ijk_h[2]

        ijk_to_ras = vtk.vtkMatrix4x4()
        volume_node.GetIJKToRASMatrix(ijk_to_ras)
        local_ras_h = [0.0, 0.0, 0.0, 1.0]
        ijk_to_ras.MultiplyPoint(
            [i_coord, j_coord, float(reference_k), 1.0], local_ras_h
        )
        homogeneous_scale = local_ras_h[3] if local_ras_h[3] != 0.0 else 1.0
        local_ras = (
            local_ras_h[0] / homogeneous_scale,
            local_ras_h[1] / homogeneous_scale,
            local_ras_h[2] / homogeneous_scale,
        )

        parent_transform = volume_node.GetParentTransformNode()
        if parent_transform is None:
            return local_ras
        local_to_world = vtk.vtkGeneralTransform()
        slicer.vtkMRMLTransformNode.GetTransformBetweenNodes(
            parent_transform, None, local_to_world
        )
        return local_to_world.TransformPoint(
            float(local_ras[0]), float(local_ras[1]), float(local_ras[2])
        )

    def _tracker_point_512_to_motion_xy(self, point_512, allow_outside_x=False):
        """Map one detector point into the calibrated two-axis mechanism plane."""
        world_ras = self._tracker_point_512_to_world_ras(
            point_512,
            allow_outside_x=allow_outside_x,
        )
        boundary_node = self._legacy_namespace.get("boundaryCurveNode")
        world_to_local = self._legacy_namespace.get(
            "world_ras_to_node_local_ras"
        )
        ras_to_motion_xy = self._legacy_namespace.get("ras_to_motion_xy")
        if any(
            item is None
            for item in (boundary_node, world_to_local, ras_to_motion_xy)
        ):
            raise RuntimeError("Calibrated image-to-mechanism geometry is unavailable")

        ik_ras = world_to_local(world_ras, boundary_node)
        motion_x, motion_y = ras_to_motion_xy(ik_ras)
        if not (math.isfinite(float(motion_x)) and math.isfinite(float(motion_y))):
            raise RuntimeError("Mapped mechanism target is not finite")
        return float(motion_x), float(motion_y)

    def _solve_motion_xy_motor_target(self, motion_x, motion_y):
        """Return a bounded inverse-kinematic target, or ``None`` if unreachable."""
        solve_target = self._legacy_namespace.get("solve_theta_d_from_xy")
        if solve_target is None:
            raise RuntimeError("Legacy inverse-kinematics function is unavailable")
        target = solve_target(
            motion_x,
            motion_y,
            float(self._legacy_namespace["THETA_MIN_DEG"]),
            float(self._legacy_namespace["THETA_MAX_DEG"]),
            float(self._legacy_namespace["D_MIN_MM"]),
            float(self._legacy_namespace["D_MAX_MM"]),
        )
        if target is None:
            return None
        return float(target[0]), float(target[1])

    def _detected_tip_motor_target(self, detected_tip_512, allow_outside_x=False):
        """Reuse the calibrated click-target inverse kinematics for detection."""
        motion_x, motion_y = self._tracker_point_512_to_motion_xy(
            detected_tip_512,
            allow_outside_x=allow_outside_x,
        )
        target = self._solve_motion_xy_motor_target(motion_x, motion_y)
        if target is None:
            raise RuntimeError("Detected tip maps outside the motor workspace")
        return target

    def _furthest_reachable_adjustment_target(
        self,
        current_theta,
        current_d,
        requested_motion_xy,
    ):
        """Clip an unreachable adjustment along its requested correction direction.

        The start of the line is the current encoder pose in the calibrated motion
        plane and its end is the full compensated target.  The scan finds the first
        workspace boundary along that line; bisection then returns the last valid
        theta/depth pair.  This preserves the requested correction direction while
        never expanding the configured 0--45 degree or 0--55 mm mechanism limits.
        """
        compute_pose = self._legacy_namespace.get("compute_pose")
        if compute_pose is None:
            raise RuntimeError("Legacy forward-kinematics function is unavailable")

        start_pose = compute_pose(float(current_theta), float(current_d))
        start_x, start_y = float(start_pose[0]), float(start_pose[1])
        requested_x = float(requested_motion_xy[0])
        requested_y = float(requested_motion_xy[1])
        if not all(
            math.isfinite(value)
            for value in (start_x, start_y, requested_x, requested_y)
        ):
            raise RuntimeError("Workspace-limited adjustment geometry is not finite")

        def solve_fraction(fraction):
            candidate_x = start_x + (requested_x - start_x) * float(fraction)
            candidate_y = start_y + (requested_y - start_y) * float(fraction)
            return self._solve_motion_xy_motor_target(candidate_x, candidate_y)

        # The current encoder pose is already known to be valid.  Walk outward
        # until the first invalid point so a disconnected portion of the workspace
        # cannot be selected across an unreachable gap.
        sample_count = 100
        last_valid_fraction = 0.0
        last_valid_target = (float(current_theta), float(current_d))
        first_invalid_fraction = None
        for sample_index in range(1, sample_count + 1):
            fraction = float(sample_index) / float(sample_count)
            candidate_target = solve_fraction(fraction)
            if candidate_target is None:
                first_invalid_fraction = fraction
                break
            last_valid_fraction = fraction
            last_valid_target = candidate_target

        if first_invalid_fraction is None:
            # Numerical roundoff should be the only way the full target becomes
            # reachable here after the direct solve rejected it.
            full_target = solve_fraction(1.0)
            if full_target is not None:
                return full_target[0], full_target[1], 1.0
            raise RuntimeError("could not locate the mechanism workspace boundary")

        low = last_valid_fraction
        high = first_invalid_fraction
        best_target = last_valid_target
        for _ in range(32):
            middle = 0.5 * (low + high)
            candidate_target = solve_fraction(middle)
            if candidate_target is None:
                high = middle
            else:
                low = middle
                best_target = candidate_target

        if low <= 1e-6:
            return self._closest_workspace_adjustment_target(
                current_theta, current_d, requested_motion_xy
            )
        return float(best_target[0]), float(best_target[1]), float(low)

    def _closest_workspace_adjustment_target(self, current_theta, current_d, requested_motion_xy):
        """Find the closest bounded endpoint when the direct ray exits at its start."""
        compute_pose = self._legacy_namespace["compute_pose"]
        theta_min = float(self._legacy_namespace["THETA_MIN_DEG"])
        theta_max = float(self._legacy_namespace["THETA_MAX_DEG"])
        d_min = float(self._legacy_namespace["D_MIN_MM"])
        d_max = float(self._legacy_namespace["D_MAX_MM"])
        requested_x, requested_y = map(float, requested_motion_xy)
        start_x, start_y = compute_pose(float(current_theta), float(current_d))[:2]
        if not all(math.isfinite(v) for v in (theta_min, theta_max, d_min, d_max,
                requested_x, requested_y, start_x, start_y)) or theta_max < theta_min or d_max <= d_min:
            raise RuntimeError("Workspace geometry or limits are invalid")

        best_theta = max(theta_min, min(theta_max, float(current_theta)))
        best_d = max(d_min, min(d_max, float(current_d)))
        best_error = (start_x - requested_x)**2 + (start_y - requested_y)**2
        interval_low, interval_high = theta_min, theta_max
        for _ in range(4):
            step = (interval_high - interval_low) / 70.0
            for index in range(71):
                theta = interval_low + index * step
                x_min, y_min = compute_pose(theta, d_min)[:2]
                x_max, y_max = compute_pose(theta, d_max)[:2]
                dx, dy = x_max - x_min, y_max - y_min
                denominator = dx*dx + dy*dy
                if denominator <= 1e-18:
                    continue
                fraction = max(0.0, min(1.0,
                    ((requested_x-x_min)*dx + (requested_y-y_min)*dy) / denominator))
                depth = d_min + fraction * (d_max-d_min)
                candidate_x, candidate_y = compute_pose(theta, depth)[:2]
                if candidate_x > 1e-9:
                    continue
                error = (candidate_x-requested_x)**2 + (candidate_y-requested_y)**2
                if error < best_error:
                    best_error, best_theta, best_d = error, theta, depth
            interval_low = max(theta_min, best_theta-step)
            interval_high = min(theta_max, best_theta+step)

        final_x, final_y = compute_pose(best_theta, best_d)[:2]
        wanted_x, wanted_y = requested_x-start_x, requested_y-start_y
        wanted_norm = wanted_x*wanted_x + wanted_y*wanted_y
        fraction = 0.0 if wanted_norm <= 1e-18 else max(0.0, min(1.0,
            ((final_x-start_x)*wanted_x + (final_y-start_y)*wanted_y) / wanted_norm))
        return float(best_theta), float(best_d), float(fraction)

    def _motor_target_to_tracker_point_512(self, theta_deg, d_mm):
        """Project an unexecuted motor target into canonical detector pixels.

        This is a read-only forward-kinematics check.  It reproduces the legacy
        encoder-tip projection without changing an MRML transform or publishing a
        motor command, so a proposed target can be rejected before motion starts.
        """
        compute_pose = self._legacy_namespace.get("compute_pose")
        motion_xy_to_ras = self._legacy_namespace.get("motion_xy_to_ras")
        encoder_transform = self._legacy_namespace.get("encoderTransformNode")
        if any(
            item is None
            for item in (compute_pose, motion_xy_to_ras, encoder_transform)
        ):
            raise RuntimeError("Legacy forward-kinematics functions are unavailable")

        motion_x, motion_y, _ = compute_pose(float(theta_deg), float(d_mm))
        local_tip_ras = motion_xy_to_ras(motion_x, motion_y)
        parent_transform = encoder_transform.GetParentTransformNode()
        if parent_transform is None:
            world_tip_ras = local_tip_ras
        else:
            local_to_world = vtk.vtkGeneralTransform()
            slicer.vtkMRMLTransformNode.GetTransformBetweenNodes(
                parent_transform, None, local_to_world
            )
            world_tip_ras = local_to_world.TransformPoint(
                float(local_tip_ras[0]),
                float(local_tip_ras[1]),
                float(local_tip_ras[2]),
            )

        volume_node = self.inputVolumeSelector.currentNode()
        if volume_node is None or self._latest_projection is None:
            raise RuntimeError("Ultrasound image geometry is unavailable")
        height, width = self._latest_projection.shape[:2]
        if width <= 0 or height <= 0:
            raise RuntimeError("Ultrasound image dimensions are invalid")
        native_point = self._legacy_widget.ras_to_frame_px(
            volume_node, world_tip_ras, (height, width)
        )
        if native_point is None or any(value is None for value in native_point):
            raise RuntimeError("Motor target cannot be projected into the image")
        point_512 = _pixels.to_canonical(native_point, (height, width))
        if not all(math.isfinite(value) for value in point_512):
            raise RuntimeError("Projected motor target is not finite")
        return point_512

    def _correction_path_stays_inside_image(
        self, current_theta, current_d, target_theta, target_d
    ):
        """Check the exact rotate-then-insert sequence before it is commanded.

        The legacy move rotates at the current insertion and then translates at
        the target angle.  Sampling both short, bounded phases catches an arc or
        insertion segment that would cross the image margin even when both final
        endpoints happen to be visible.
        """
        phase_samples = 21
        for fraction in np.linspace(0.0, 1.0, phase_samples):
            theta_sample = current_theta + (target_theta - current_theta) * float(fraction)
            point_512 = self._motor_target_to_tracker_point_512(
                theta_sample, current_d
            )
            if not self._point_inside_correction_image(point_512):
                return False, point_512
        for fraction in np.linspace(0.0, 1.0, phase_samples):
            d_sample = current_d + (target_d - current_d) * float(fraction)
            point_512 = self._motor_target_to_tracker_point_512(
                target_theta, d_sample
            )
            if not self._point_inside_correction_image(point_512):
                return False, point_512
        return True, None

    @staticmethod
    def _bounded_correction_target(
        current_theta,
        current_d,
        requested_theta,
        requested_d,
        theta_min,
        theta_max,
        d_min,
        d_max,
    ):
        """Clamp an absolute IK result to one deliberately small correction step."""
        theta_delta = max(
            -CORRECTION_MAX_THETA_STEP_DEG,
            min(CORRECTION_MAX_THETA_STEP_DEG, requested_theta - current_theta),
        )
        d_delta = max(
            -CORRECTION_MAX_D_STEP_MM,
            min(CORRECTION_MAX_D_STEP_MM, requested_d - current_d),
        )
        target_theta = max(theta_min, min(theta_max, current_theta + theta_delta))
        target_d = max(d_min, min(d_max, current_d + d_delta))
        return target_theta, target_d

    def _set_legacy_controls_enabled_for_correction(self, enabled):
        """Prevent legacy controls from overriding a correction; keep Stop enabled."""
        if self._legacy_widget is None:
            return
        controls = (
            getattr(self._legacy_widget, "thetaVelocitySpin", None),
            getattr(self._legacy_widget, "linearVelocitySpin", None),
            getattr(self._legacy_widget, "thetaSlider", None),
            getattr(self._legacy_widget, "dSlider", None),
            getattr(self._legacy_widget, "moveButton", None),
            getattr(self._legacy_widget, "executeButton", None),
            getattr(self._legacy_widget, "executeStrokeSpin", None),
            getattr(self._legacy_widget, "executeCountSpin", None),
            getattr(self._legacy_widget, "homeButton", None),
        )
        if not enabled:
            self._correction_saved_control_states = [
                bool(control.enabled) if control is not None else False
                for control in controls
            ]
            for control in controls:
                if control is not None:
                    control.enabled = False
            return

        saved_states = self._correction_saved_control_states or [True] * len(controls)
        for control, saved_enabled in zip(controls, saved_states):
            if control is not None:
                control.enabled = bool(saved_enabled)
        self._correction_saved_control_states = None

    def _publish_correction_velocities(
        self,
        linear_speed_mm_per_sec=None,
        rotation_speed_tip_rpm=None,
    ):
        """Publish correction rotation and the requested supervised linear speed."""
        theta_velocity_publisher = self._legacy_namespace.get("pubThetaVelocity")
        linear_velocity_publisher = self._legacy_namespace.get("pubLinearVelocity")
        if theta_velocity_publisher is None or linear_velocity_publisher is None:
            raise RuntimeError("Motor velocity publishers are unavailable")

        theta_spin = getattr(self._legacy_widget, "thetaVelocitySpin", None)
        linear_spin = getattr(self._legacy_widget, "linearVelocitySpin", None)
        self._correction_saved_velocities = (
            float(theta_spin.value) if theta_spin is not None else None,
            float(linear_spin.value) if linear_spin is not None else None,
        )
        if linear_speed_mm_per_sec is None:
            linear_speed_mm_per_sec = CORRECTION_LINEAR_SPEED_MM_PER_SEC
        if rotation_speed_tip_rpm is None:
            rotation_speed_tip_rpm = CORRECTION_ROTATION_SPEED_TIP_RPM
        theta_velocity_publisher.Publish(float(rotation_speed_tip_rpm))
        linear_velocity_publisher.Publish(float(linear_speed_mm_per_sec))

    def _restore_pre_correction_velocities(self):
        """Restore the legacy manual speeds only after encoder target arrival."""
        saved = self._correction_saved_velocities
        self._correction_saved_velocities = None
        if saved is None or self._legacy_namespace is None:
            return
        theta_velocity_publisher = self._legacy_namespace.get("pubThetaVelocity")
        linear_velocity_publisher = self._legacy_namespace.get("pubLinearVelocity")
        if theta_velocity_publisher is not None and saved[0] is not None:
            theta_velocity_publisher.Publish(float(saved[0]))
        if linear_velocity_publisher is not None and saved[1] is not None:
            linear_velocity_publisher.Publish(float(saved[1]))

    def _apply_one_shot_correction(self, automatic=False):
        """Convert the latest matched detection into one bounded motor command.

        Manual use requires the one-shot safety interlock and confirmation.
        Automatic use is called only by the ON-state supervisor after three new
        safe frames; it still performs all readiness, image-path, and step checks.
        """
        automatic = bool(automatic)
        ready, reason = self._correction_readiness()
        manual_interlock_enabled = bool(self.correctionArmCheckBox.checked)
        if automatic and not self._automatic_correction_enabled():
            return
        if (not automatic and not manual_interlock_enabled) or not ready:
            prefix = "Automatic correction ON, waiting" if automatic else "Blocked"
            self.correctionStatusLabel.setText(f"{prefix}: {reason}")
            if not automatic:
                self._update_correction_controls()
            return

        if not automatic:
            confirmed = slicer.util.confirmYesNoDisplay(
                "Publish one bounded correction to the motor controller?\n\n"
                "The newest valid matched frame will be used after confirmation.\n"
                "Rotation: 1.0 deg/s (0.1667 tip rpm), max 1.0 deg\n"
                "Translation: 5.0 mm/s, max 2.0 mm\n"
                "Image gate: both tips and the full path keep a 10 px margin\n\n"
                "Use only after registration, direction, limits, and emergency stop "
                "have been verified without a patient."
            )
            if not confirmed:
                self.correctionArmCheckBox.checked = False
                self.correctionStatusLabel.setText("Correction cancelled; disarmed")
                return

        # The confirmation dialog may remain open while new frames arrive.  Re-run
        # every temporal interlock and then use that newest snapshot, not the older
        # values that happened to enable the button.
        ready, reason = self._correction_readiness()
        if not ready:
            if automatic:
                self.correctionStatusLabel.setText(
                    f"Automatic correction ON, waiting: {reason}"
                )
            else:
                self.correctionArmCheckBox.checked = False
                self.correctionStatusLabel.setText(
                    f"Blocked after confirmation: {reason}"
                )
            return

        error = dict(self._latest_tracking_error_512)
        try:
            # Reconstruct the requested image point from the stored vector so the
            # motor path consumes the exact same encoder→detection error contract
            # that is logged/published for later control work.
            motor_target_point_512 = (
                float(error["encoder_tip"][0]) + float(error["error_x"]),
                float(error["encoder_tip"][1]) + float(error["error_y"]),
            )
            requested_theta, requested_d = self._detected_tip_motor_target(
                motor_target_point_512
            )
            current_theta = float(self._legacy_widget._enc_theta)
            current_d = float(self._legacy_widget._enc_d)
            target_theta, target_d = self._bounded_correction_target(
                current_theta,
                current_d,
                requested_theta,
                requested_d,
                float(self._legacy_namespace["THETA_MIN_DEG"]),
                float(self._legacy_namespace["THETA_MAX_DEG"]),
                float(self._legacy_namespace["D_MIN_MM"]),
                float(self._legacy_namespace["D_MAX_MM"]),
            )
            if (
                abs(target_theta - current_theta) < 0.005
                and abs(target_d - current_d) < 0.005
            ):
                raise RuntimeError("Bounded motor target is already at the encoder state")

            step_delta = (
                abs(target_theta - current_theta),
                abs(target_d - current_d),
            )
            if automatic and (
                self._auto_correction_cumulative_theta + step_delta[0]
                > AUTO_CORRECTION_MAX_CUMULATIVE_THETA_DEG
            ):
                raise RuntimeError("next step exceeds 10 deg cumulative rotation limit")
            if automatic and (
                self._auto_correction_cumulative_d + step_delta[1]
                > AUTO_CORRECTION_MAX_CUMULATIVE_D_MM
            ):
                raise RuntimeError("next step exceeds 20 mm cumulative insertion limit")

            path_is_visible, outside_point = self._correction_path_stays_inside_image(
                current_theta, current_d, target_theta, target_d
            )
            if not path_is_visible:
                raise RuntimeError(
                    "Correction path leaves the 10 px image margin at "
                    f"({outside_point[0]:.1f}, {outside_point[1]:.1f})"
                )

            if not automatic:
                self._set_legacy_controls_enabled_for_correction(False)
            self._publish_correction_velocities()
            self._correction_active = True
            self._correction_started_monotonic = time.monotonic()
            self._correction_target = (target_theta, target_d)
            self._correction_step_delta = step_delta
            if automatic:
                self._auto_correction_previous_source_error_norm = float(
                    error["error_norm"]
                )
            self._last_correction_image_sequence = int(error["image_sequence"])
            if not automatic:
                self.correctionArmCheckBox.checked = False

            # Reuse the established sequence: rotate at the current insertion, then
            # command the bounded insertion target after theta feedback arrives.
            self._legacy_widget.start_click_move(target_theta, target_d)
            self._correction_monitor_timer.start()
            self.correctionStatusLabel.setText(
                ("Automatic correction moving: " if automatic else "Correction moving: ")
                +
                f"theta {current_theta:.2f}→{target_theta:.2f} deg, "
                f"d {current_d:.2f}→{target_d:.2f} mm; "
                f"source error={float(error['error_norm']):.1f} px"
            )
            self._update_correction_controls()
        except Exception as exc:
            self._correction_active = False
            self._correction_target = None
            self._correction_step_delta = None
            if self._correction_monitor_timer is not None:
                self._correction_monitor_timer.stop()
            self._restore_pre_correction_velocities()
            self._set_legacy_controls_enabled_for_correction(True)
            if automatic:
                self._disable_automatic_correction(f"step blocked: {exc}")
            else:
                self.correctionArmCheckBox.checked = False
                self.correctionStatusLabel.setText(f"Correction blocked: {exc}")

    def _on_correction_motion_tick(self):
        """Finish on encoder arrival; on timeout leave the correction speeds low."""
        if not self._correction_active or self._correction_target is None:
            self._correction_monitor_timer.stop()
            return

        target_theta, target_d = self._correction_target
        enc_theta = float(getattr(self._legacy_widget, "_enc_theta", math.nan))
        enc_d = float(getattr(self._legacy_widget, "_enc_d", math.nan))
        reached = (
            math.isfinite(enc_theta)
            and math.isfinite(enc_d)
            and abs(enc_theta - target_theta) <= 0.1
            and abs(enc_d - target_d) <= 0.1
            and not bool(getattr(self._legacy_widget, "_click_move_pending", False))
        )
        if reached:
            completed_step_delta = self._correction_step_delta or (0.0, 0.0)
            self._correction_monitor_timer.stop()
            self._correction_active = False
            self._correction_target = None
            self._correction_step_delta = None
            self._restore_pre_correction_velocities()
            if self._automatic_correction_enabled():
                self._auto_correction_steps += 1
                self._auto_correction_cumulative_theta += float(
                    completed_step_delta[0]
                )
                self._auto_correction_cumulative_d += float(completed_step_delta[1])
                self._auto_correction_last_completed_monotonic = time.monotonic()
                # Keep the legacy command widgets disabled while automatic mode
                # waits for a new post-move image.  OFF re-enables them.
                self.correctionStatusLabel.setText(
                    "Automatic correction ON: "
                    f"step {self._auto_correction_steps} reached "
                    f"theta={enc_theta:.2f} deg, d={enc_d:.2f} mm; "
                    "waiting for a new safe frame"
                )
            else:
                self._set_legacy_controls_enabled_for_correction(True)
                self.correctionStatusLabel.setText(
                    f"Correction reached theta={enc_theta:.2f} deg, d={enc_d:.2f} mm; "
                    "review the new detection before enabling another step"
                )
            return

        elapsed_sec = time.monotonic() - float(self._correction_started_monotonic)
        if elapsed_sec <= CORRECTION_MOTION_TIMEOUT_SEC:
            return

        # stop_all_motion cancels the legacy sequencing timers.  It does not issue
        # a high-speed replacement command; the correction velocity publications
        # deliberately remain in force after a timeout for safer manual recovery.
        self._correction_monitor_timer.stop()
        self._legacy_widget.stop_all_motion()
        self._correction_active = False
        self._correction_target = None
        self._correction_step_delta = None
        self._correction_saved_velocities = None
        self._set_legacy_controls_enabled_for_correction(True)
        if self._automatic_correction_enabled():
            self._disable_automatic_correction(
                "motion timed out; low correction speeds remain published"
            )
        else:
            self.correctionStatusLabel.setText(
                "Correction timed out; sequencing stopped and low correction speeds "
                "remain published. Verify the mechanism and use Stop/E-stop as required."
            )

    def _on_correction_operator_stop(self):
        """Cancel correction bookkeeping when the legacy Stop button is pressed."""
        if self._adjustment_active:
            self._stop_adjustment(
                "Stopped by the operator; the last absolute target may remain active",
                keep_low_speed=True,
            )
        if not self._correction_active:
            return
        self._correction_monitor_timer.stop()
        self._correction_active = False
        self._correction_target = None
        self._correction_step_delta = None
        self._correction_saved_velocities = None
        self._set_legacy_controls_enabled_for_correction(True)
        if self._automatic_correction_enabled():
            self._disable_automatic_correction(
                "Stop was pressed; the last absolute target may remain active"
            )
        else:
            self.correctionStatusLabel.setText(
                "Correction sequencing cancelled by Stop; the last absolute motor target "
                "may remain active and low correction speeds remain published. Use the "
                "hardware emergency stop if motion must stop immediately."
            )

    def _adjustment_snapshot(self):
        """Return a fully validated image/encoder/goal snapshot without moving.

        Unlike the older encoder-to-detection correction, this operation is
        driven by the user-selected Red Slice goal.  The tracked detection is the
        measured tip and the matched encoder point is the kinematic reference
        used to translate the image-space goal error into a motor target.
        """
        if not self._initialized or self._legacy_widget is None:
            return False, "module is not initialized", None
        if self._correction_active:
            return False, "another correction move is active", None
        if self._automatic_correction_enabled():
            return False, "Automatic Correction must be OFF", None
        if not bool(getattr(self._legacy_widget, "_preview_has_target", False)):
            return False, "no Red Slice target has been selected", None

        error = self._latest_tracking_error_512
        if not error or not error.get("valid", False):
            return False, "no matched encoder/detection result", None
        received_monotonic = error.get("received_monotonic")
        if received_monotonic is None:
            return False, "tracking result has no receive timestamp", None
        age_sec = time.monotonic() - float(received_monotonic)
        if age_sec > CORRECTION_MAX_RESULT_AGE_SEC:
            return False, f"tracking result is stale ({age_sec:.2f} s)", None

        detected_tip = error.get("detected_tip")
        matched_encoder_tip = error.get("encoder_tip")
        if detected_tip is None or matched_encoder_tip is None:
            return False, "tracking endpoints are incomplete", None
        if not all(
            math.isfinite(float(value))
            for value in (*detected_tip, *matched_encoder_tip)
        ):
            return False, "tracking endpoints are not finite", None

        try:
            # Repeated corrections always target the original selected point,
            # not a compensated motor endpoint or a newly changed slider value.
            fixed_goal = (
                getattr(self, "_adjustment_goal_point_512", None)
                if self._adjustment_active else None
            )
            goal_point_512 = fixed_goal if fixed_goal is not None else (
                self._motor_target_to_tracker_point_512(
                    float(self._legacy_widget._preview_target_theta),
                    float(self._legacy_widget._preview_target_d),
                )
            )
        except Exception as exc:
            return False, f"selected target cannot be projected: {exc}", None

        for label, point in (
            ("selected target", goal_point_512),
            ("detected tip", detected_tip),
            ("matched encoder tip", matched_encoder_tip),
        ):
            if not self._point_inside_adjustment_depth(point):
                return False, f"{label} is outside the ultrasound depth range", None

        target_error_x = float(goal_point_512[0]) - float(detected_tip[0])
        target_error_y = float(goal_point_512[1]) - float(detected_tip[1])
        target_error_norm = math.hypot(target_error_x, target_error_y)
        if not math.isfinite(target_error_norm):
            return False, "target error is not finite", None
        if target_error_norm > CORRECTION_MAX_ERROR_512_PX:
            return (
                False,
                f"target error exceeds {CORRECTION_MAX_ERROR_512_PX:.0f} px safety limit",
                None,
            )

        newest_encoder_tip = self._latest_encoder_point_512()
        if newest_encoder_tip is None:
            return False, "current encoder projection is unavailable", None
        if not self._point_inside_adjustment_depth(newest_encoder_tip):
            return False, "current encoder tip is outside the ultrasound depth range", None
        encoder_drift = math.hypot(
            float(newest_encoder_tip[0]) - float(matched_encoder_tip[0]),
            float(newest_encoder_tip[1]) - float(matched_encoder_tip[1]),
        )
        if encoder_drift > CORRECTION_MAX_ENCODER_DRIFT_512_PX:
            return False, f"encoder moved {encoder_drift:.1f} px after the frame", None

        if self._theta_state_count < 1 or self._linear_state_count < 1:
            return False, "motor encoder feedback has not been received", None
        state_timestamps = (
            self._last_theta_state_monotonic,
            self._last_linear_state_monotonic,
        )
        if any(timestamp is None for timestamp in state_timestamps):
            return False, "motor encoder feedback has no receive timestamp", None
        oldest_state_age = max(
            time.monotonic() - float(timestamp) for timestamp in state_timestamps
        )
        if oldest_state_age > CORRECTION_MAX_MOTOR_STATE_AGE_SEC:
            return False, f"motor encoder feedback is stale ({oldest_state_age:.2f} s)", None

        busy_flags = (
            "_is_execute_running",
            "_click_move_pending",
            "_preview_move_running",
            "_home_move_pending",
        )
        if any(bool(getattr(self._legacy_widget, name, False)) for name in busy_flags):
            return False, "another motor move is active", None

        enc_theta = float(getattr(self._legacy_widget, "_enc_theta", math.nan))
        enc_d = float(getattr(self._legacy_widget, "_enc_d", math.nan))
        cmd_theta = float(getattr(self._legacy_widget, "_cmd_theta", math.nan))
        cmd_d = float(getattr(self._legacy_widget, "_cmd_d", math.nan))
        if not all(math.isfinite(value) for value in (enc_theta, enc_d, cmd_theta, cmd_d)):
            return False, "motor state is not finite", None
        if abs(cmd_theta - enc_theta) > 0.25 or abs(cmd_d - enc_d) > 0.25:
            return False, "motor has not settled at its current command", None

        snapshot = {
            "image_sequence": int(error.get("image_sequence", -1)),
            "encoder_frame": int(error.get("encoder_frame", -1)),
            "result_received_monotonic": float(received_monotonic),
            "detected_tip": tuple(float(value) for value in detected_tip),
            "encoder_tip": tuple(float(value) for value in matched_encoder_tip),
            "goal_point": tuple(float(value) for value in goal_point_512),
            "target_error_x": target_error_x,
            "target_error_y": target_error_y,
            "target_error_norm": target_error_norm,
            "current_theta": enc_theta,
            "current_d": enc_d,
        }
        return True, f"ready; target error={target_error_norm:.1f} px", snapshot

    def _adjustment_path_stays_inside_image(
        self, current_theta, current_d, retract_d, target_theta, target_d
    ):
        """Check ultrasound depth during retract, unloaded rotation, and advance.

        Horizontal detector coordinates are deliberately ignored for Adjust.
        Retraction depth is governed by the physical Image_Reference upper-edge
        offset; these samples only ensure that the predicted tip does not leave
        the image through its upper or lower depth boundary during the sequence.
        """
        phase_samples = 21
        for fraction in np.linspace(0.0, 1.0, phase_samples):
            d_sample = current_d + (retract_d - current_d) * float(fraction)
            point_512 = self._motor_target_to_tracker_point_512(
                current_theta, d_sample
            )
            if not self._point_inside_adjustment_depth(point_512):
                return False, point_512
        for fraction in np.linspace(0.0, 1.0, phase_samples):
            theta_sample = current_theta + (
                target_theta - current_theta
            ) * float(fraction)
            point_512 = self._motor_target_to_tracker_point_512(
                theta_sample, retract_d
            )
            if not self._point_inside_adjustment_depth(point_512):
                return False, point_512
        for fraction in np.linspace(0.0, 1.0, phase_samples):
            d_sample = retract_d + (target_d - retract_d) * float(fraction)
            point_512 = self._motor_target_to_tracker_point_512(
                target_theta, d_sample
            )
            if not self._point_inside_adjustment_depth(point_512):
                return False, point_512
        return True, None

    def _on_retract_offset_changed(self, _value):
        """Recalculate the read-only Adjust plan after its offset changes."""
        self._update_adjustment_controls()

    @staticmethod
    def _normalized_vector(start, end, description):
        """Return the unit vector from ``start`` to ``end`` or a clear error."""
        vector = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
        length = float(np.linalg.norm(vector))
        if not math.isfinite(length) or length <= 1e-9:
            raise RuntimeError(f"{description} has invalid geometry")
        return vector / length

    def _image_reference_retract_depth(self, current_theta, current_d):
        """Find where the current needle ray meets the image-top offset line.

        Detector Y=0 is the upper edge of ``Image_Reference`` and increasing Y
        points into the displayed ultrasound image.  Converting that geometry
        through the volume's IJK-to-RAS matrix makes the requested offset a true
        physical distance in millimetres, independent of Slice zoom or pixels.
        The offset line is then mapped into the calibrated mechanism plane and
        intersected with the needle path at the current angle.
        """
        volume_node = self.inputVolumeSelector.currentNode()
        if volume_node is None:
            raise RuntimeError("Image_Reference is not available")
        if self._latest_projection is None:
            raise RuntimeError("Image_Reference has no current ultrasound frame")

        offset_mm = float(self.retractOffsetSpinBox.value)
        if not math.isfinite(offset_mm) or offset_mm < 0.0:
            raise RuntimeError("retract offset must be a non-negative distance")

        # 511 instead of 512 keeps the geometry samples inside the canonical
        # detector domain while spanning essentially the complete image edge.
        top_left_world = np.asarray(
            self._tracker_point_512_to_world_ras((0.0, 0.0)), dtype=float
        )
        top_right_world = np.asarray(
            self._tracker_point_512_to_world_ras((511.0, 0.0)), dtype=float
        )
        bottom_left_world = np.asarray(
            self._tracker_point_512_to_world_ras((0.0, 511.0)), dtype=float
        )
        inside_world = self._normalized_vector(
            top_left_world,
            bottom_left_world,
            "Image_Reference vertical axis",
        )
        offset_start_world = top_left_world + inside_world * offset_mm
        offset_end_world = top_right_world + inside_world * offset_mm

        boundary_node = self._legacy_namespace.get("boundaryCurveNode")
        world_to_local = self._legacy_namespace.get(
            "world_ras_to_node_local_ras"
        )
        ras_to_motion_xy = self._legacy_namespace.get("ras_to_motion_xy")
        compute_pose = self._legacy_namespace.get("compute_pose")
        if any(
            item is None
            for item in (
                boundary_node,
                world_to_local,
                ras_to_motion_xy,
                compute_pose,
            )
        ):
            raise RuntimeError("calibrated image-to-mechanism geometry is unavailable")

        def world_to_motion_xy(world_point):
            local_ras = world_to_local(
                tuple(float(value) for value in world_point), boundary_node
            )
            motion_xy = ras_to_motion_xy(local_ras)
            return np.asarray((float(motion_xy[0]), float(motion_xy[1])))

        line_start = world_to_motion_xy(offset_start_world)
        line_end = world_to_motion_xy(offset_end_world)
        line_direction = line_end - line_start
        line_length = float(np.linalg.norm(line_direction))
        if not math.isfinite(line_length) or line_length <= 1e-9:
            raise RuntimeError(
                "Image_Reference upper edge cannot be mapped to the motion plane"
            )

        d_min = float(self._legacy_namespace["D_MIN_MM"])
        d_max = float(self._legacy_namespace["D_MAX_MM"])
        pose_at_min = np.asarray(
            compute_pose(float(current_theta), d_min)[:2], dtype=float
        )
        pose_at_next = np.asarray(
            compute_pose(float(current_theta), d_min + 1.0)[:2], dtype=float
        )
        insertion_direction = pose_at_next - pose_at_min

        # Solve the intersection without assuming either line is axis-aligned.
        def cross_2d(first, second):
            return float(first[0] * second[1] - first[1] * second[0])

        denominator = cross_2d(insertion_direction, line_direction)
        if abs(denominator) <= 1e-9:
            raise RuntimeError(
                "current needle path is parallel to the Image_Reference upper edge"
            )
        retract_d = d_min + cross_2d(
            line_start - pose_at_min, line_direction
        ) / denominator
        if not math.isfinite(retract_d):
            raise RuntimeError("calculated retract depth is not finite")
        if retract_d < d_min - 1e-6 or retract_d > d_max + 1e-6:
            raise RuntimeError(
                f"the {offset_mm:.1f} mm image-top offset is outside the mechanism workspace"
            )

        retract_distance = float(current_d) - retract_d
        if retract_distance <= 0.005:
            raise RuntimeError(
                f"the tip is not deeper than the {offset_mm:.1f} mm image-top offset"
            )
        return float(retract_d), float(retract_distance)

    def _update_adjustment_controls(self):
        """Preview the first cycle's correction plan after Move has settled.

        This function is read-only with respect to the motor.  It converts the
        current goal-minus-detection pixel error into an absolute motor target so
        the operator can review the requested theta/depth before pressing Adjust.
        The plan is refreshed with matched tracker results; pressing Adjust
        validates it again and fixes the goal/count for the complete cycle run.
        """
        button = getattr(self, "adjustButton", None)
        if button is None:
            return
        iterative_button = getattr(self, "iterativeAdjustButton", None)
        if self._capture is not None:
            self._capture.update_cycle_review_controls()
        offset_control = getattr(self, "retractOffsetSpinBox", None)
        if offset_control is not None:
            offset_control.enabled = bool(
                self._initialized
                and not self._adjustment_active
                and not self._correction_active
                and not self._automatic_correction_enabled()
            )
        cycle_control = getattr(self, "adjustCyclesSpinBox", None)
        if cycle_control is not None:
            cycle_control.enabled = bool(
                self._initialized and not self._adjustment_active
                and not self._correction_active
                and not self._automatic_correction_enabled()
            )
        if self._adjustment_active:
            iterative = self._adjustment_iterative
            button.enabled = not iterative
            button.setText("Adjust" if iterative else "Stop Adjust")
            if iterative_button is not None:
                iterative_button.enabled = iterative
                iterative_button.setText("Stop Iterative Adj." if iterative else "Iterative Adj.")
            return

        button.setText("Adjust")
        if iterative_button is not None:
            iterative_button.setText("Iterative Adj.")
        ready, reason, snapshot = self._adjustment_snapshot()
        if not ready:
            self._pending_adjustment_plan = None
            button.enabled = False
            if iterative_button is not None:
                iterative_button.enabled = False
            self.adjustmentPlanLabel.setText(f"Adjustment unavailable: {reason}")
            return

        try:
            plan = self._build_adjustment_plan(snapshot, allow_zero_correction=True)
        except Exception as exc:
            self._pending_adjustment_plan = None
            button.enabled = False
            if iterative_button is not None:
                iterative_button.enabled = False
            self.adjustmentPlanLabel.setText(f"Adjustment unavailable: {exc}")
            return

        self._pending_adjustment_plan = plan
        button.enabled = bool(
            self._initialized
            and not self._correction_active
            and not self._automatic_correction_enabled()
        )
        if iterative_button is not None:
            iterative_button.enabled = button.enabled
        workspace_limit_text = ""
        if plan["ik_workspace_limited"]:
            workspace_limit_text = (
                " | IK workspace limited: "
                f"{plan['reachable_fraction'] * 100.0:.1f}% of nominal correction"
            )
        if plan["angle_gain_limited"]:
            workspace_limit_text += " | amplified angle clamped to mechanism limits"
        self.adjustmentPlanLabel.setText(
            "Detected error: "
            f"dx={plan['target_error_x']:+.1f}px, "
            f"dy={plan['target_error_y']:+.1f}px, "
            f"distance={plan['source_error_norm']:.1f}px | "
            f"image top + {plan['retract_offset']:.1f}mm: "
            f"retract {plan['retract_distance']:.2f}mm | "
            f"theta {plan['current_theta']:.2f}→{plan['target_theta']:.2f}deg, "
            f"d {plan['current_d']:.2f}→{plan['target_d']:.2f}mm"
            f" | angle correction gain {plan['rotation_correction_gain']:.1f}x"
            f"{workspace_limit_text}"
        )

    def _build_adjustment_plan(self, snapshot, allow_zero_correction=False):
        """Map the measured tip error to one absolute retract/rotate/move plan.

        ``goal - detected`` is the motion needed by the real needle tip.  Adding
        that vector to the encoder-predicted pixel gives the compensated endpoint
        that the ideal kinematic model must reach.  The existing calibrated image
        mapping and inverse kinematics then produce the absolute theta and depth.
        If the full endpoint is outside the mechanism workspace, the command is
        clipped to the first workspace boundary along the same correction vector.

        Unlike the removed Sample-with-Adjustment supervisor, no 5-degree delta
        clamp is applied.  The IK solver still enforces the physical mechanism
        workspace.  Retraction is requested before rotation so the needle is less
        constrained by tissue while the new angle is established.
        Apply the configured angular gain to the feasible nominal IK delta,
        keeping its insertion depth. Validate the amplified path, not the old one.
        Later repeated cycles may have a zero correction delta: they still
        perform the requested retract and reinsert at the current endpoint.
        """
        current_theta = float(snapshot["current_theta"])
        current_d = float(snapshot["current_d"])
        motor_target_point_512 = (
            float(snapshot["encoder_tip"][0])
            + float(snapshot["target_error_x"]),
            float(snapshot["encoder_tip"][1])
            + float(snapshot["target_error_y"]),
        )
        if not self._point_inside_adjustment_depth(motor_target_point_512):
            raise RuntimeError(
                "compensated motor target is outside the ultrasound depth range"
            )

        requested_motion_xy = self._tracker_point_512_to_motion_xy(
            motor_target_point_512,
            allow_outside_x=True,
        )
        direct_target = self._solve_motion_xy_motor_target(*requested_motion_xy)
        workspace_limited = direct_target is None
        if direct_target is None:
            target_theta, target_d, reachable_fraction = (
                self._furthest_reachable_adjustment_target(
                    current_theta,
                    current_d,
                    requested_motion_xy,
                )
            )
        else:
            target_theta, target_d = direct_target
            reachable_fraction = 1.0

        theta_min = float(self._legacy_namespace["THETA_MIN_DEG"])
        theta_max = float(self._legacy_namespace["THETA_MAX_DEG"])
        d_min = float(self._legacy_namespace["D_MIN_MM"])
        d_max = float(self._legacy_namespace["D_MAX_MM"])
        nominal_target_theta = float(target_theta)
        nominal_theta_delta = nominal_target_theta - current_theta
        requested_theta = current_theta + ADJUST_ROTATION_CORRECTION_GAIN * nominal_theta_delta
        target_theta = max(theta_min, min(theta_max, requested_theta))
        angle_gain_limited = abs(target_theta - requested_theta) > 1e-9
        if not (
            theta_min <= target_theta <= theta_max
            and d_min <= target_d <= d_max
        ):
            raise RuntimeError("calculated correction is outside the mechanism workspace")
        if not allow_zero_correction and (
            abs(target_theta - current_theta) < 0.005
            and abs(target_d - current_d) < 0.005
        ):
            raise RuntimeError("calculated target is already at the encoder state")

        retract_d, retract_distance = self._image_reference_retract_depth(
            current_theta,
            current_d,
        )

        path_is_visible, outside_point = (
            self._adjustment_path_stays_inside_image(
                current_theta,
                current_d,
                retract_d,
                target_theta,
                target_d,
            )
        )
        if not path_is_visible:
            raise RuntimeError(
                "adjustment path leaves the ultrasound depth range at "
                f"({outside_point[0]:.1f}, {outside_point[1]:.1f})"
            )

        reachable_point_512 = self._motor_target_to_tracker_point_512(
            target_theta,
            target_d,
        )
        remaining_error_norm = math.hypot(
            float(motor_target_point_512[0]) - float(reachable_point_512[0]),
            float(motor_target_point_512[1]) - float(reachable_point_512[1]),
        )

        return {
            "image_sequence": int(snapshot["image_sequence"]),
            "source_detection": dict(snapshot),
            "goal_point": tuple(snapshot["goal_point"]),
            "current_theta": current_theta,
            "current_d": current_d,
            "retract_d": retract_d,
            "retract_distance": retract_distance,
            "retract_offset": float(self.retractOffsetSpinBox.value),
            "target_theta": float(target_theta),
            "target_d": float(target_d),
            "rotation_correction_gain": ADJUST_ROTATION_CORRECTION_GAIN,
            "nominal_target_theta": nominal_target_theta,
            "nominal_theta_delta": nominal_theta_delta,
            "requested_theta_after_gain": requested_theta,
            "applied_theta_delta": float(target_theta - current_theta),
            "angle_gain_limited": bool(angle_gain_limited),
            "target_error_x": float(snapshot["target_error_x"]),
            "target_error_y": float(snapshot["target_error_y"]),
            "source_error_norm": float(snapshot["target_error_norm"]),
            "workspace_limited": bool(workspace_limited or angle_gain_limited),
            "ik_workspace_limited": bool(workspace_limited),
            "reachable_fraction": float(reachable_fraction),
            "remaining_error_norm": float(remaining_error_norm),
        }

    def _publish_adjust_tracking_control(
        self,
        enabled,
        relative_motion_enabled=False,
        reset_temporal=False,
        follow_encoder_center=False,
    ):
        """Publish the Adjust radius and current motion-phase centre policy.

        Payload contract:
        ``[enabled, center_x, center_y, radius, relative_motion, reset, follow]``.
        Geometric values use canonical-512 pixels. During reinsertion follow=1
        moves the centre with live encoder geometry. At completion follow=0 fixes
        the centre at the last available encoder tip until the next nominal Move.
        """
        publisher = self._adjust_tracking_control_publisher
        if publisher is None:
            raise RuntimeError("Adjust tracking control publisher is unavailable")

        if enabled:
            if self._adjust_tracking_roi_512 is None:
                raise RuntimeError("Adjust tracking ROI has not been configured")
            center_x, center_y, radius = self._adjust_tracking_roi_512
        else:
            center_x = center_y = radius = 0.0

        values = (
            1.0 if enabled else 0.0,
            float(center_x),
            float(center_y),
            float(radius),
            1.0 if relative_motion_enabled else 0.0,
            1.0 if reset_temporal else 0.0,
            1.0 if follow_encoder_center else 0.0,
        )
        vtk_values = vtk.vtkDoubleArray()
        vtk_values.SetNumberOfValues(len(values))
        for index, value in enumerate(values):
            vtk_values.SetValue(index, value)
        publisher.Publish(vtk_values)

    def _configure_adjust_tracking_roi(self, snapshot):
        """Use a fixed 100px radius and the existing initial midpoint centre."""
        detected_tip = snapshot.get("detected_tip")
        goal_point = snapshot.get("goal_point")
        if detected_tip is None or goal_point is None:
            raise RuntimeError("Adjust tracking ROI endpoints are unavailable")
        detected_x, detected_y = (float(value) for value in detected_tip)
        goal_x, goal_y = (float(value) for value in goal_point)
        if not all(
            math.isfinite(value)
            for value in (detected_x, detected_y, goal_x, goal_y)
        ):
            raise RuntimeError("Adjust tracking ROI endpoints are not finite")

        center_x = 0.5 * (detected_x + goal_x)
        center_y = 0.5 * (detected_y + goal_y)
        radius = ADJUST_TRACKING_ROI_RADIUS_512_PX
        self._adjust_tracking_roi_512 = (center_x, center_y, radius)

    def _publish_adjust_tracking_phase(self, phase, reset_temporal=True):
        """Follow encoder tip during advance; retain the press-time radius."""
        if self._adjust_tracking_roi_512 is None:
            return
        relative_motion_enabled = phase in ("retract", "move_to_target")
        self._publish_adjust_tracking_control(
            enabled=True,
            relative_motion_enabled=relative_motion_enabled,
            reset_temporal=reset_temporal,
            follow_encoder_center=phase == "move_to_target",
        )

    def _disable_adjust_tracking_roi(self, _checked=False):
        """Restore normal encoder-centred tracking for a new nominal Move."""
        if self._adjust_tracking_control_publisher is not None:
            try:
                self._publish_adjust_tracking_control(
                    enabled=False,
                    reset_temporal=True,
                )
            except Exception as exc:
                print(
                    f"[NeedleNavigation:tracking] could not disable Adjust ROI: {exc}",
                    flush=True,
                )
        self._adjust_tracking_roi_512 = None

    def _on_adjust_clicked(self, _checked=False):
        """The ordinary Adjust button always requests exactly one cycle."""
        self._start_adjustment_run(iterative=False)

    def _on_iterative_adjust_clicked(self, _checked=False):
        """The iterative button uses the neighbouring cycle count input."""
        self._start_adjustment_run(iterative=True)

    def _start_adjustment_run(self, iterative=False):
        """Share execution while keeping single and iterative buttons distinct."""
        if self._adjustment_active:
            # Only the active mode's Stop button can cancel this run. A queued
            # click on the other (now disabled) button must not start or stop it.
            if bool(iterative) != self._adjustment_iterative:
                return
            if self._legacy_widget is not None:
                self._legacy_widget.stop_all_motion()
            self._stop_adjustment(
                "Stopped by the operator; adjustment velocities remain published",
                keep_low_speed=True,
            )
            return

        ready, reason, snapshot = self._adjustment_snapshot()
        if not ready:
            self.adjustmentStatusLabel.setText(f"Adjustment blocked: {reason}")
            self._update_adjustment_controls()
            return

        adjust_roi_configured = False
        try:
            # Recalculate at the click so a plan displayed from an older frame is
            # never sent after the encoder or detected tip has changed.
            plan = self._build_adjustment_plan(snapshot, allow_zero_correction=True)
            cycle_count = int(self.adjustCyclesSpinBox.value) if iterative else 1
            if not 1 <= cycle_count <= 20:
                raise RuntimeError("Adjust cycles must be between 1 and 20")
            plan["cycle_index"] = 1
            plan["cycle_count"] = cycle_count
            linear_speed_spin = getattr(
                self._legacy_widget, "linearVelocitySpin", None
            )
            if linear_speed_spin is None:
                raise RuntimeError("linear speed control is unavailable")
            linear_speed = float(linear_speed_spin.value)
            if linear_speed <= 0.0:
                raise RuntimeError("linear speed must be greater than zero")

            if iterative:
                if self._capture is None:
                    raise RuntimeError("Cycle review capture is unavailable")
                self._capture.start_cycle_series(snapshot["goal_point"], cycle_count)

            self._configure_adjust_tracking_roi(snapshot)
            adjust_roi_configured = True

            self._set_automatic_correction_checked(False)
            self.correctionArmCheckBox.checked = False
            self._set_legacy_controls_enabled_for_correction(False)
            self._publish_correction_velocities(
                linear_speed_mm_per_sec=linear_speed,
                rotation_speed_tip_rpm=ADJUST_ROTATION_SPEED_TIP_RPM,
            )
            self._fixed_arrow_target_512 = tuple(plan["goal_point"])
            self._fixed_arrow_target_signature = (
                float(self._legacy_widget._preview_target_theta),
                float(self._legacy_widget._preview_target_d),
            )
            self._adjustment_active = True
            self._adjustment_iterative = bool(iterative)
            self._adjustment_cycle_index = 1
            self._adjustment_cycle_count = cycle_count
            self._adjustment_goal_point_512 = tuple(snapshot["goal_point"])
            self._adjustment_plan = plan
            self._pending_adjustment_plan = None
            self._command_adjustment_phase("retract")
            if self._position_recording is not None:
                self._position_recording.safe(
                    self._position_recording.record_adjustment, "correction_used",
                    snapshot, 1, cycle_count, plan,
                )
            if self._evaluation is not None:
                self._evaluation.safe(self._evaluation.start_adjust, plan)
            self._update_adjustment_controls()
            self._update_correction_controls()
            self._adjust_start_detection_512 = tuple(
                float(value) for value in snapshot["detected_tip"]
            )
            self._refresh_tracking_overlay()
        except Exception as exc:
            if adjust_roi_configured:
                self._disable_adjust_tracking_roi()
            self._restore_pre_correction_velocities()
            self._set_legacy_controls_enabled_for_correction(True)
            self._adjustment_active = False
            self._adjustment_iterative = False
            self._adjustment_plan = None
            self._adjustment_goal_point_512 = None
            self.adjustmentStatusLabel.setText(
                f"Adjustment could not start: {exc}"
            )
            self._update_adjustment_controls()
            self._update_correction_controls()

    def _command_adjustment_phase(self, phase):
        """Command retract, unloaded rotation, and corrected final position."""
        plan = self._adjustment_plan
        if plan is None:
            raise RuntimeError("adjustment plan is unavailable")
        if phase == "retract":
            target_theta = float(plan["current_theta"])
            target_d = float(plan["retract_d"])
            action = "retracting before correction"
        elif phase == "rotate":
            target_theta = float(plan["target_theta"])
            target_d = float(plan["retract_d"])
            action = "rotating while retracted"
        elif phase == "move_to_target":
            target_theta = float(plan["target_theta"])
            target_d = float(plan["target_d"])
            action = "moving to corrected position"
        else:
            raise RuntimeError(f"unknown adjustment phase: {phase}")

        self._adjustment_phase = phase
        self._adjustment_phase_started_monotonic = time.monotonic()
        # Clear history at every phase boundary so rotation cannot contaminate
        # the relative forward/back displacement prior used by retract/advance.
        self._publish_adjust_tracking_phase(phase, reset_temporal=True)
        self._legacy_widget.set_sliders_to_command(target_theta, target_d)
        self.adjustmentStatusLabel.setText(
            f"Adjustment {self._adjustment_cycle_index}/{self._adjustment_cycle_count}: "
            f"{action} to theta={target_theta:.2f} deg, "
            f"d={target_d:.2f} mm"
        )
        self._adjustment_timer.start()

    def _begin_adjustment_redetection(self):
        """Wait asynchronously for one new matched result after insertion stops.

        Freeze the completed moving ROI, and reset the tracking history exactly
        as single-cycle completion does. Receipt time alone cannot exclude an
        already queued result: both the tracker image sequence and associated
        Slicer encoder/image-publication frame must advance past this boundary.
        Allow the tracker to settle before selecting a new matched result.
        """
        point = self._latest_encoder_point_512()
        if self._adjust_tracking_roi_512 is not None and point is not None:
            if all(math.isfinite(float(v)) for v in point):
                self._adjust_tracking_roi_512 = (
                    float(point[0]), float(point[1]), self._adjust_tracking_roi_512[2]
                )
        error = self._latest_tracking_error_512 or {}
        self._adjustment_detection_barrier_sequence = int(error.get("image_sequence", -1))
        self._adjustment_detection_barrier_encoder_frame = max(
            self._encoder_tip_history_512, default=-1
        )
        self._adjustment_phase = "await_detection"
        self._adjustment_phase_started_monotonic = time.monotonic()
        self._adjustment_detection_settle_complete = False
        if self._position_recording is not None:
            self._position_recording.safe(
                self._position_recording.begin_settle,
                self._adjustment_cycle_index, self._adjustment_cycle_count,
                self._adjustment_goal_point_512,
                self._adjustment_phase_started_monotonic, ADJUST_DETECTION_SETTLE_SEC,
            )
        self._publish_adjust_tracking_control(
            enabled=True, relative_motion_enabled=False, reset_temporal=True,
        )
        self.adjustmentStatusLabel.setText(
            f"Adjustment {self._adjustment_cycle_index}/{self._adjustment_cycle_count}: "
            "waiting 0.5 s before a new detection"
        )
        self._adjustment_timer.start()

    def _on_adjustment_redetection_tick(self):
        """Use post-insertion evidence for the next plan, or finish the last cycle."""
        if not self._adjustment_active or self._adjustment_phase != "await_detection":
            return
        elapsed_sec = time.monotonic() - self._adjustment_phase_started_monotonic
        if elapsed_sec > ADJUST_REDETECTION_TIMEOUT_SEC:
            self._stop_adjustment(
                f"Stopped after {self._adjustment_cycle_index}/{self._adjustment_cycle_count} "
                "reinsertions: detection refresh timed out"
            )
            return
        if not self._adjustment_detection_settle_complete:
            if elapsed_sec < ADJUST_DETECTION_SETTLE_SEC:
                return
            error = self._latest_tracking_error_512 or {}
            self._adjustment_detection_barrier_sequence = int(error.get("image_sequence", -1))
            self._adjustment_detection_barrier_encoder_frame = max(
                self._encoder_tip_history_512, default=-1
            )
            self._adjustment_detection_settle_complete = True
            self.adjustmentStatusLabel.setText(
                f"Adjustment {self._adjustment_cycle_index}/{self._adjustment_cycle_count}: "
                "waiting for a new detection after 0.5 s"
            )
            return
        error = self._latest_tracking_error_512 or {}
        fresh = (
            bool(error.get("valid", False))
            and float(error.get("received_monotonic", -math.inf))
                > self._adjustment_phase_started_monotonic
            and int(error.get("image_sequence", -1))
                > self._adjustment_detection_barrier_sequence
            and int(error.get("encoder_frame", -1))
                > self._adjustment_detection_barrier_encoder_frame
        )
        ready, reason, snapshot = (
            self._adjustment_snapshot() if fresh
            else (False, "no new post-insertion detection", None)
        )
        if not ready:
            self.adjustmentStatusLabel.setText(
                f"Adjustment {self._adjustment_cycle_index}/{self._adjustment_cycle_count}: "
                f"waiting for a new detection ({reason})"
            )
            return
        if self._position_recording is not None:
            self._position_recording.safe(
                self._position_recording.record_adjustment, "post_insertion_detection",
                snapshot, self._adjustment_cycle_index, self._adjustment_cycle_count,
            )
        if self._adjustment_iterative:
            try:
                self._capture.record_cycle(
                    self._adjustment_cycle_index,
                    self._adjustment_goal_point_512,
                    self._adjustment_cycle_count,
                )
            except Exception as exc:
                self._stop_adjustment(f"Stopped: cycle capture failed ({exc})")
                return
        if self._adjustment_cycle_index >= self._adjustment_cycle_count:
            self._stop_adjustment(
                f"Completed {self._adjustment_cycle_count}/{self._adjustment_cycle_count} "
                f"adjustment cycles; final target error={snapshot['target_error_norm']:.1f} px"
            )
            return
        try:
            # Each round starts from the new actual detection and current motor
            # feedback. Never replay the preceding round's compensated target.
            # A zero correction still permits the requested retract/reinsert.
            plan = self._build_adjustment_plan(snapshot, allow_zero_correction=True)
            self._configure_adjust_tracking_roi(snapshot)
            self._adjustment_cycle_index += 1
            plan["cycle_index"] = self._adjustment_cycle_index
            plan["cycle_count"] = self._adjustment_cycle_count
            self._adjustment_plan = plan
            if self._evaluation is not None:
                self._evaluation.safe(self._evaluation.start_adjust, plan)
            self._command_adjustment_phase("retract")
            if self._position_recording is not None:
                self._position_recording.safe(
                    self._position_recording.record_adjustment, "correction_used",
                    snapshot, self._adjustment_cycle_index, self._adjustment_cycle_count, plan,
                )
        except Exception as exc:
            self._stop_adjustment(f"Stopped: next adjustment cycle could not start ({exc})")

    def _on_adjustment_motion_tick(self):
        """Advance to the next phase only after encoder feedback reaches target."""
        if not self._adjustment_active:
            self._adjustment_timer.stop()
            return
        if self._adjustment_phase == "await_detection":
            self._on_adjustment_redetection_tick()
            return
        plan = self._adjustment_plan
        if plan is None:
            self._stop_adjustment("Stopped: adjustment plan was lost")
            return

        phase_targets = {
            "retract": (plan["current_theta"], plan["retract_d"]),
            "rotate": (plan["target_theta"], plan["retract_d"]),
            "move_to_target": (plan["target_theta"], plan["target_d"]),
        }
        target = phase_targets.get(self._adjustment_phase)
        if target is None:
            self._stop_adjustment("Stopped: invalid adjustment phase")
            return

        enc_theta = float(getattr(self._legacy_widget, "_enc_theta", math.nan))
        enc_d = float(getattr(self._legacy_widget, "_enc_d", math.nan))
        reached = (
            math.isfinite(enc_theta)
            and math.isfinite(enc_d)
            and abs(enc_theta - float(target[0])) <= 0.1
            and abs(enc_d - float(target[1])) <= 0.1
        )
        if reached:
            if self._adjustment_phase == "retract":
                self._command_adjustment_phase("rotate")
                return
            if self._adjustment_phase == "rotate":
                self._command_adjustment_phase("move_to_target")
                return
            try:
                self._begin_adjustment_redetection()
            except Exception as exc:
                self._stop_adjustment(f"Stopped: detection refresh could not start ({exc})")
            return

        elapsed_sec = time.monotonic() - float(
            self._adjustment_phase_started_monotonic
        )
        if elapsed_sec <= ADJUST_PHASE_TIMEOUT_SEC:
            return
        self._legacy_widget.stop_all_motion()
        self._stop_adjustment(
            "Stopped: adjustment phase timed out; adjustment velocities remain published",
            keep_low_speed=True,
        )

    def _stop_adjustment(self, reason, keep_low_speed=False):
        """Finish or cancel the full cycle run and restore manual controls."""
        if self._position_recording is not None:
            self._position_recording.safe(self._position_recording.end_settle, str(reason))
        if getattr(self, "_adjustment_iterative", False) and self._capture is not None:
            try:
                self._capture.record_cycle_status(
                    reason, self._adjustment_cycle_index,
                    self._adjustment_cycle_count, self._adjustment_phase,
                )
            except Exception as exc:
                print(f"[NeedleNavigation:adjust] could not save run status: {exc}", flush=True)
        if self._evaluation is not None:
            self._evaluation.safe(self._evaluation.finish_adjust, str(reason))
        if self._adjustment_timer is not None:
            self._adjustment_timer.stop()
        if (
            self._adjustment_phase == "move_to_target"
            and self._adjust_tracking_roi_512 is not None
        ):
            # Freeze the last available measured encoder centre, not the initial
            # detection/goal midpoint. Retain it locally as well so restarting
            # the tracker restores the same post-Adjust search circle.
            point = self._latest_encoder_point_512()
            if point is not None and all(math.isfinite(float(v)) for v in point):
                self._adjust_tracking_roi_512 = (
                    float(point[0]), float(point[1]), self._adjust_tracking_roi_512[2]
                )
        self._adjustment_active = False
        self._adjustment_iterative = False
        self._adjustment_goal_point_512 = None
        self._adjustment_phase = None
        self._adjustment_plan = None
        self._adjustment_phase_started_monotonic = None
        if self._adjust_tracking_roi_512 is not None:
            try:
                # Keep the final circle for post-Adjust detection and stop
                # applying relative encoder displacement after motion ends.
                self._publish_adjust_tracking_control(
                    enabled=True,
                    relative_motion_enabled=False,
                    reset_temporal=True,
                )
            except Exception as exc:
                print(
                    f"[NeedleNavigation:tracking] could not finalize Adjust ROI: {exc}",
                    flush=True,
                )
        if keep_low_speed:
            self._correction_saved_velocities = None
        else:
            self._restore_pre_correction_velocities()
        self._set_legacy_controls_enabled_for_correction(True)
        self.adjustmentStatusLabel.setText(str(reason))
        self._update_adjustment_controls()
        self._update_correction_controls()

    def _on_tracking_overlay_received(self, caller=None, event=None):
        if not self._trace_tracking_overlay_seen:
            print("[NeedleNavigation:callback] first tracking overlay", flush=True)
            self._trace_tracking_overlay_seen = True
        try:
            message = self._tracking_overlay_subscriber.GetLastMessage()
            if message is None:
                return
            height = int(message.GetNumberOfTuples())
            width = int(message.GetNumberOfComponents())
            if height <= 0 or width <= 0:
                return
            if not self._image_geometry.update():
                return
            _geometry_module.require_matching_frame(
                (height, width),
                self.inputVolumeSelector.currentNode().GetImageData().GetDimensions(),
            )
            gray = np.asarray(vtk_to_numpy(message), dtype=np.uint8).reshape(height, width)
            self._latest_tracking_gray = np.ascontiguousarray(gray)
            if self._slice_display_enabled and not self._capture_view_active:
                self._tracking_overlay_volume = self._update_display_volume(
                    self._tracking_overlay_volume,
                    "NeedleTrackingOverlay",
                    self._tracker_frame_to_slicer_array(
                        self._tracking_overlay_rgb(gray)
                    ),
                    self.inputVolumeSelector.currentNode(),
                )
                if not self._slice_layout_configured:
                    self._configure_tracking_slice_layout()
        except Exception as exc:
            self.trackingStatusLabel.setText(f"Tracking overlay error: {exc}")

    def _tracker_runtime_dir(self):
        return pathlib.Path(__file__).resolve().parent / "tracker_runtime"

    @staticmethod
    def _running_tracker_process_ids():
        """Find a detector left alive by an earlier Slicer process."""
        process_ids = []
        for process_dir in pathlib.Path("/proc").iterdir():
            if not process_dir.name.isdigit():
                continue
            try:
                command_line = (process_dir / "cmdline").read_bytes()
            except (OSError, PermissionError):
                continue
            if b"ros2_needle_tracker_node.py" in command_line:
                process_ids.append(int(process_dir.name))
        return sorted(process_ids)

    def _start_tracker_process(self):
        if self._tracker_process is not None and self._tracker_process.state() != qt.QProcess.NotRunning:
            self.trackerProcessStatusLabel.setText("Tracker process: already running")
            self._show_tracking_in_slice_views()
            return


        external_process_ids = self._running_tracker_process_ids()
        if external_process_ids:
            process_text = ", ".join(str(pid) for pid in external_process_ids)
            self._external_tracker_process_ids = list(external_process_ids)
            self.trackerProcessStatusLabel.setText(
                f"Tracker process: already running externally (PID {process_text})"
            )
            self.startTrackerButton.enabled = True
            self.stopTrackerButton.enabled = True
            self._slice_display_enabled = True
            self._show_tracking_in_slice_views()
            print(
                f"[NeedleNavigation:tracker] reused external PID {process_text}",
                flush=True,
            )
            return

        launcher = self._tracker_runtime_dir() / "run_tracker.sh"
        if not launcher.is_file():
            self.trackerProcessStatusLabel.setText(f"Tracker launcher missing: {launcher}")
            return

        self._tracker_process = qt.QProcess(self.legacyContainer)
        self._external_tracker_process_ids = []
        self._tracker_process.setProcessChannelMode(qt.QProcess.MergedChannels)
        self._tracker_process.readyReadStandardOutput.connect(self._on_tracker_output)
        self._tracker_process.started.connect(self._on_tracker_started)
        self._tracker_process.finished.connect(self._on_tracker_finished)
        if hasattr(self._tracker_process, "errorOccurred"):
            self._tracker_process.errorOccurred.connect(self._on_tracker_error)

        # Yellow is a clean clinical view: source ultrasound plus final tip only.
        arguments = [str(launcher), "--final-only"]
        self._slice_display_enabled = True
        self._slice_layout_configured = False
        self.trackerProcessStatusLabel.setText("Tracker process: starting...")
        self.startTrackerButton.enabled = False
        self.stopTrackerButton.enabled = True
        self._tracker_process.start("/bin/bash", arguments)

    def _stop_tracker_process(self, _checked=False, reason=None):
        """Stop the QProcess tracker or an exact tracker PID adopted at start."""
        if self._automatic_correction_enabled():
            # A stopped detector cannot provide the new safe frames required by
            # automatic mode. Disable future steps; an already-issued bounded
            # absolute target is still monitored until completion.
            self._set_automatic_correction_checked(False)
            self._on_auto_correction_toggled(False)

        running_tracker_ids = set(self._running_tracker_process_ids())
        for process_id in self._external_tracker_process_ids:
            if process_id not in running_tracker_ids:
                continue
            try:
                os.kill(process_id, signal.SIGTERM)
            except (OSError, ProcessLookupError):
                pass

        process = self._tracker_process
        if process is not None and process.state() != qt.QProcess.NotRunning:
            process.terminate()
            if not process.waitForFinished(3000):
                process.kill()
                process.waitForFinished(1000)
        if process is not None and self._tracker_process is process:
            self._retired_tracker_processes.append(process)
            self._tracker_process = None
        self._external_tracker_process_ids = []
        self._latest_tracking_point_512 = None
        self._latest_tracking_encoder_point_512 = None
        self._latest_tracking_error_512 = None
        if hasattr(self, "startTrackerButton"):
            self.startTrackerButton.enabled = True
            self.stopTrackerButton.enabled = False
            status = "Tracker process: stopped"
            if reason:
                status += f" ({reason})"
            self.trackerProcessStatusLabel.setText(status)
            self.trackingStatusLabel.setText(status)

    def _on_tracker_started(self):
        self.startTrackerButton.enabled = False
        self.stopTrackerButton.enabled = True
        self.trackerProcessStatusLabel.setText("Tracker process: running")
        if self._adjust_tracking_roi_512 is not None:
            # QProcess reports started before the ROS subscription is necessarily
            # discovered. Republish the retained post-Adjust ROI after discovery.
            qt.QTimer.singleShot(750, self._republish_active_adjust_tracking_roi)

    def _republish_active_adjust_tracking_roi(self):
        if self._adjust_tracking_roi_512 is None:
            return
        try:
            self._publish_adjust_tracking_control(
                enabled=True,
                relative_motion_enabled=False,
                reset_temporal=True,
            )
        except Exception as exc:
            print(
                f"[NeedleNavigation:tracking] could not republish Adjust ROI: {exc}",
                flush=True,
            )

    def _on_tracker_output(self):
        try:
            data = bytes(self._tracker_process.readAllStandardOutput()).decode(
                "utf-8", errors="replace"
            )
        except Exception:
            return
        lines = [line.strip() for line in data.splitlines() if line.strip()]
        if lines:
            self.trackerProcessStatusLabel.setText(lines[-1])

    def _on_tracker_finished(self, *args):
        process = self._tracker_process
        exit_code = args[0] if args else (process.exitCode() if process else -1)
        self.startTrackerButton.enabled = True
        self.stopTrackerButton.enabled = False
        self.trackerProcessStatusLabel.setText(
            f"Tracker process: stopped (exit code {int(exit_code)})"
        )
        if process is not None:
            self._retired_tracker_processes.append(process)
        self._tracker_process = None

    def _on_tracker_error(self, *args):
        error_text = self._tracker_process.errorString() if self._tracker_process else "unknown error"
        self.trackerProcessStatusLabel.setText(f"Tracker process error: {error_text}")

    @staticmethod
    def _tracker_frame_to_slicer_array(frame):
        """Undo the legacy OpenCV flip before placing pixels in Slicer IJK space."""
        return np.ascontiguousarray(np.flipud(np.fliplr(frame)), dtype=np.uint8)

    def _selected_target_for_arrow_512(self):
        """Return a cached click target that does not follow subsequent encoder motion."""
        if self._legacy_widget is None or not bool(
            getattr(self._legacy_widget, "_preview_has_target", False)
        ):
            self._adjust_start_detection_512 = None
            return None
        signature = (
            float(self._legacy_widget._preview_target_theta),
            float(self._legacy_widget._preview_target_d),
        )
        if (
            self._fixed_arrow_target_512 is None
            or signature != self._fixed_arrow_target_signature
        ):
            self._adjust_start_detection_512 = None
            try:
                self._fixed_arrow_target_512 = tuple(
                    self._motor_target_to_tracker_point_512(*signature)
                )
                self._fixed_arrow_target_signature = signature
            except Exception:
                return None
        return self._fixed_arrow_target_512

    def _tracking_overlay_rgb(self, gray):
        """Draw the result cross, fixed green target, and optional arrow.

        The live detection remains a red cross. A fixed red dot records the
        detection at the instant Adjust was pressed. The arrowhead and green dot
        are cached from the Red Slice click target. Motor boundaries and the Red
        Slice fiducial annotation are not added to Yellow. All points use canonical
        512-space coordinates and are scaled to the native image dimensions.
        """
        rgb = np.repeat(np.asarray(gray, dtype=np.uint8)[:, :, np.newaxis], 3, axis=2)
        height, width = gray.shape
        point = self._latest_tracking_point_512
        target_point = self._selected_target_for_arrow_512()
        show_arrow_widget = getattr(
            self, "showEncoderComparisonArrowCheckBox", None
        )
        show_arrow = (
            show_arrow_widget is None or bool(show_arrow_widget.checked)
        )

        center_x = center_y = None
        if point is not None:
            center = _pixels.raster_point(point, gray.shape)
            if center is None:
                point = None
            else:
                center_x, center_y = center
        target_x = target_y = None
        if target_point is not None:
            target = _pixels.raster_point(target_point, gray.shape)
            if target is None:
                target_point = None
            else:
                target_x, target_y = target

        if show_arrow and point is not None and target_point is not None:
            self._draw_rgb_arrow(
                rgb,
                (center_x, center_y),
                (target_x, target_y),
                color=(255, 255, 0),
            )

        if point is not None:
            arm_x = max(4, int(round(10.0 * width / 512.0)))
            arm_y = max(4, int(round(10.0 * height / 512.0)))
            thickness = max(2, int(round(min(width, height) / 256.0)))
            half_thickness = max(1, thickness // 2)

            # Draw the detected final tip as the existing true-RGB red cross.
            for step in range(-max(arm_x, arm_y), max(arm_x, arm_y) + 1):
                x_offset = int(round(step * arm_x / max(arm_x, arm_y)))
                y_offset = int(round(step * arm_y / max(arm_x, arm_y)))
                for y_coord in (center_y + y_offset, center_y - y_offset):
                    x_coord = center_x + x_offset
                    x0 = max(0, x_coord - half_thickness)
                    x1 = min(width, x_coord + half_thickness + 1)
                    y0 = max(0, y_coord - half_thickness)
                    y1 = min(height, y_coord + half_thickness + 1)
                    if x0 < x1 and y0 < y1:
                        rgb[y0:y1, x0:x1] = (255, 0, 0)

        adjust_start_point = self._adjust_start_detection_512
        adjust_start = _pixels.raster_point(adjust_start_point, gray.shape)
        if adjust_start is not None:
            adjust_start_x, adjust_start_y = adjust_start
            start_radius = max(
                3, int(round(4.0 * min(width, height) / 512.0))
            )
            self._draw_rgb_disk(
                rgb,
                (adjust_start_x, adjust_start_y),
                start_radius,
                color=(255, 0, 0),
            )

        # Draw last so the target remains visible when detection reaches the goal.
        if target_point is not None:
            target_radius = max(3, int(round(5.0 * min(width, height) / 512.0)))
            self._draw_rgb_disk(
                rgb,
                (target_x, target_y),
                target_radius,
                color=(0, 255, 0),
            )
        return np.ascontiguousarray(rgb)

    @staticmethod
    def _draw_rgb_disk(image, center, radius, color):
        """Draw a clipped filled disk using NumPy only."""
        height, width = image.shape[:2]
        center_x, center_y = int(center[0]), int(center[1])
        radius = max(1, int(radius))
        left = max(0, center_x - radius)
        right = min(width, center_x + radius + 1)
        top = max(0, center_y - radius)
        bottom = min(height, center_y + radius + 1)
        if left >= right or top >= bottom:
            return
        y_grid, x_grid = np.ogrid[top:bottom, left:right]
        mask = (
            (x_grid - center_x) * (x_grid - center_x)
            + (y_grid - center_y) * (y_grid - center_y)
            <= radius * radius
        )
        image[top:bottom, left:right][mask] = color

    @staticmethod
    def _draw_rgb_segment(image, start, end, color, thickness):
        """Rasterize a clipped line segment using NumPy only.

        Slicer's bundled Python does not need OpenCV for the Yellow Slice.  The
        square brush gives a stable line at all native ultrasound resolutions.
        """
        height, width = image.shape[:2]
        x0, y0 = float(start[0]), float(start[1])
        x1, y1 = float(end[0]), float(end[1])
        steps = max(1, int(math.ceil(max(abs(x1 - x0), abs(y1 - y0)))))
        x_values = np.rint(np.linspace(x0, x1, steps + 1)).astype(np.int32)
        y_values = np.rint(np.linspace(y0, y1, steps + 1)).astype(np.int32)
        radius = max(0, int(thickness) // 2)
        for x_coord, y_coord in zip(x_values, y_values):
            left = max(0, int(x_coord) - radius)
            right = min(width, int(x_coord) + radius + 1)
            top = max(0, int(y_coord) - radius)
            bottom = min(height, int(y_coord) + radius + 1)
            if left < right and top < bottom:
                image[top:bottom, left:right] = color

    @classmethod
    def _draw_rgb_arrow(cls, image, start, end, color=(255, 255, 0)):
        """Draw an arrow whose head points from detection to the selected target."""
        delta_x = float(end[0]) - float(start[0])
        delta_y = float(end[1]) - float(start[1])
        distance = math.hypot(delta_x, delta_y)
        if distance < 3.0:
            return

        height, width = image.shape[:2]
        thickness = max(2, int(round(min(width, height) / 256.0)))
        cls._draw_rgb_segment(image, start, end, color, thickness)

        unit_x = delta_x / distance
        unit_y = delta_y / distance
        head_length = min(
            distance * 0.40,
            max(8.0, 14.0 * min(width, height) / 512.0),
        )
        head_width = max(4.0, head_length * 0.55)
        base_x = float(end[0]) - unit_x * head_length
        base_y = float(end[1]) - unit_y * head_length
        perpendicular_x = -unit_y
        perpendicular_y = unit_x
        left = (
            base_x + perpendicular_x * head_width,
            base_y + perpendicular_y * head_width,
        )
        right = (
            base_x - perpendicular_x * head_width,
            base_y - perpendicular_y * head_width,
        )
        cls._draw_rgb_segment(image, left, end, color, thickness)
        cls._draw_rgb_segment(image, right, end, color, thickness)

    def _refresh_tracking_overlay(self, *_args):
        """Apply an arrow visibility change without waiting for a new ROS frame."""
        if (
            self._capture_view_active
            or not self._slice_display_enabled
            or self._latest_tracking_gray is None
            or self.inputVolumeSelector.currentNode() is None
        ):
            return
        self._tracking_overlay_volume = self._update_display_volume(
            self._tracking_overlay_volume,
            "NeedleTrackingOverlay",
            self._tracker_frame_to_slicer_array(
                self._tracking_overlay_rgb(self._latest_tracking_gray)
            ),
            self.inputVolumeSelector.currentNode(),
        )

    def _update_display_volume(
        self, volume_node, name, frame, reference_volume_node=None
    ):
        if reference_volume_node is not None:
            _geometry_module.require_matching_frame(
                frame.shape, reference_volume_node.GetImageData().GetDimensions()
            )
        is_color = frame.ndim == 3 and frame.shape[2] in (3, 4)
        expected_class = (
            "vtkMRMLVectorVolumeNode" if is_color else "vtkMRMLScalarVolumeNode"
        )
        if volume_node is not None and not volume_node.IsA(expected_class):
            slicer.mrmlScene.RemoveNode(volume_node)
            volume_node = None
        if volume_node is None or volume_node.GetScene() is None:
            try:
                volume_node = slicer.util.getNode(name)
            except slicer.util.MRMLNodeNotFoundException:
                volume_node = None
            if volume_node is not None and not volume_node.IsA(expected_class):
                slicer.mrmlScene.RemoveNode(volume_node)
                volume_node = None
            if volume_node is None:
                volume_node = slicer.mrmlScene.AddNewNodeByClass(expected_class, name)
                volume_node.CreateDefaultDisplayNodes()
        volume_array = (
            frame[np.newaxis, :, :, :]
            if is_color
            else frame[np.newaxis, :, :]
        )
        slicer.util.updateVolumeFromArray(
            volume_node,
            np.ascontiguousarray(volume_array, dtype=np.uint8),
        )
        if reference_volume_node is not None:
            # Keep the derived 2D projection in exactly the same physical image
            # coordinate system as the live ultrasound volume.  This preserves
            # orientation, spacing, and alignment with motor boundaries/markups.
            ijk_to_ras = vtk.vtkMatrix4x4()
            reference_volume_node.GetIJKToRASMatrix(ijk_to_ras)
            volume_node.SetIJKToRASMatrix(ijk_to_ras)
            volume_node.SetAndObserveTransformNodeID(
                reference_volume_node.GetTransformNodeID()
            )
        display_node = volume_node.GetDisplayNode()
        if display_node is not None and not is_color:
            display_node.SetAutoWindowLevel(True)
        return volume_node

    def _show_tracking_in_slice_views(self):
        self._capture_view_active = False
        if self._latest_projection is None or self._latest_tracking_gray is None:
            self.trackingStatusLabel.setText(
                "Original and tracking frames are not available yet; start the tracker first"
            )
            self._slice_display_enabled = True
            return

        self._slice_display_enabled = True
        self._source_projection_volume = self._update_display_volume(
            self._source_projection_volume,
            "NeedleUltrasoundProjection",
            self._tracker_frame_to_slicer_array(self._latest_projection),
            self.inputVolumeSelector.currentNode(),
        )
        self._tracking_overlay_volume = self._update_display_volume(
            self._tracking_overlay_volume,
            "NeedleTrackingOverlay",
            self._tracker_frame_to_slicer_array(
                self._tracking_overlay_rgb(self._latest_tracking_gray)
            ),
            self.inputVolumeSelector.currentNode(),
        )

        self._configure_tracking_slice_layout()

    def _configure_tracking_slice_layout(self):
        self._capture_view_active = False
        if self._source_projection_volume is None or self._tracking_overlay_volume is None:
            return

        layout_manager = slicer.app.layoutManager()
        if layout_manager is None:
            return
        layout_manager.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutSideBySideView)
        slice_widgets = {}
        for view_name, volume_node, label in (
            ("Red", self._source_projection_volume, "Original"),
            ("Yellow", self._tracking_overlay_volume, "Detection"),
        ):
            slice_widget = layout_manager.sliceWidget(view_name)
            if slice_widget is None:
                continue
            slice_node = slice_widget.mrmlSliceNode()
            slice_node.SetLayoutLabel(label)
            composite_node = slice_widget.mrmlSliceCompositeNode()
            composite_node.SetBackgroundVolumeID(volume_node.GetID())
            composite_node.SetForegroundVolumeID(None)
            slice_widgets[view_name] = slice_widget

        red_widget = slice_widgets.get("Red")
        yellow_widget = slice_widgets.get("Yellow")
        if red_widget is not None:
            # Establish one canonical view orientation from the original image.
            red_widget.sliceLogic().RotateSliceToLowestVolumeAxes(True)
        if red_widget is not None and yellow_widget is not None:
            # Do not let Yellow independently choose an equivalent volume axis: that
            # can differ by 90 degrees.  Use the exact same camera plane as Red.
            red_slice_to_ras = red_widget.mrmlSliceNode().GetSliceToRAS()
            yellow_slice_node = yellow_widget.mrmlSliceNode()
            yellow_slice_node.GetSliceToRAS().DeepCopy(red_slice_to_ras)
            yellow_slice_node.UpdateMatrices()
            self._hide_navigation_overlays_from_yellow(yellow_slice_node)

        for slice_widget in slice_widgets.values():
            slice_widget.sliceLogic().FitSliceToAll()
        self._slice_layout_configured = True

    def _hide_navigation_overlays_from_yellow(self, yellow_slice_node):
        """Keep motor geometry and click annotations out of the detection view."""
        yellow_view_id = yellow_slice_node.GetID()
        if not yellow_view_id:
            return

        all_other_view_ids = []
        nodes = slicer.mrmlScene.GetNodes()
        nodes.InitTraversal()
        while True:
            node = nodes.GetNextItemAsObject()
            if node is None:
                break
            if node.IsA("vtkMRMLAbstractViewNode") and node.GetID() != yellow_view_id:
                all_other_view_ids.append(node.GetID())

        hidden_name_prefixes = (
            "NeedleReachBoundary",
            "NeedleClickPoint",
            "NeedleEncoderModel",
            "NeedlePreviewModel",
        )
        nodes.InitTraversal()
        while True:
            node = nodes.GetNextItemAsObject()
            if node is None:
                break
            node_name = node.GetName() or ""
            if not node_name.startswith(hidden_name_prefixes):
                continue
            display_node = node.GetDisplayNode() if hasattr(node, "GetDisplayNode") else None
            if display_node is None:
                continue
            existing_view_ids = list(display_node.GetViewNodeIDs())
            if existing_view_ids:
                allowed_view_ids = [
                    view_id
                    for view_id in existing_view_ids
                    if view_id != yellow_view_id
                ]
            else:
                allowed_view_ids = list(all_other_view_ids)
            if not allowed_view_ids:
                allowed_view_ids = ["__NeedleNavigationHiddenView__"]
            display_node.SetViewNodeIDs(allowed_view_ids)

    def _start_communication_metrics(self):
        self._theta_subscriber = self._legacy_namespace.get("subTheta")
        self._linear_subscriber = self._legacy_namespace.get("subLinear")
        if self._theta_subscriber is not None:
            self._theta_rate_observer = self._theta_subscriber.AddObserver(
                "ModifiedEvent",
                self._on_theta_state_received,
            )
        if self._linear_subscriber is not None:
            self._linear_rate_observer = self._linear_subscriber.AddObserver(
                "ModifiedEvent",
                self._on_linear_state_received,
            )

        self._metrics_window_start_sec = time.monotonic()
        self._last_metrics_theta_count = self._theta_state_count
        self._last_metrics_linear_count = self._linear_state_count
        self._last_metrics_volume_count = self._input_volume_update_count
        self._last_metrics_image_count = self._projection_sent_count
        self._last_metrics_image_bytes = self._projection_sent_bytes
        self._last_metrics_tracking_count = self._tracking_result_count

        self._metrics_timer = qt.QTimer()
        self._metrics_timer.setInterval(1000)
        self._metrics_timer.timeout.connect(self._update_communication_metrics)
        self._metrics_timer.start()

    def _remove_communication_rate_observers(self):
        if self._theta_subscriber is not None and self._theta_rate_observer is not None:
            self._theta_subscriber.RemoveObserver(self._theta_rate_observer)
        if self._linear_subscriber is not None and self._linear_rate_observer is not None:
            self._linear_subscriber.RemoveObserver(self._linear_rate_observer)
        self._theta_subscriber = None
        self._linear_subscriber = None
        self._theta_rate_observer = None
        self._linear_rate_observer = None

    def _on_theta_state_received(self, caller=None, event=None):
        self._theta_state_count += 1
        self._last_theta_state_monotonic = time.monotonic()

    def _on_linear_state_received(self, caller=None, event=None):
        self._linear_state_count += 1
        self._last_linear_state_monotonic = time.monotonic()
        if self._evaluation is not None:
            try:
                depth = self._legacy_namespace["cmd_d_to_ui_d"](
                    float(self._linear_subscriber.GetLastMessage()))
                self._evaluation.window.add(self._last_linear_state_monotonic, depth)
            except Exception:
                pass

    def _on_evaluation_move(self, _checked=False):
        if self._evaluation is not None:
            self._evaluation.safe(self._evaluation.start_move)

    def _on_evaluation_interrupted(self, _checked=False):
        if self._evaluation is not None:
            self._evaluation.safe(self._evaluation.cancel, "Stop / Home / Sample pressed")

    def _on_save_before_adjustment(self, _checked=False):
        if self._evaluation is not None:
            self._evaluation.safe(self._evaluation.save_before)

    @staticmethod
    def slicer_layout_manager():
        manager = slicer.app.layoutManager()
        if manager is not None:
            manager.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutSideBySideView)
        return manager

    def _on_capture_clicked(self, _checked=False):
        if self._capture is not None:
            self._capture.request()

    def _on_resume_live_clicked(self, _checked=False):
        if self._capture is not None:
            self._capture.resume()

    def _on_open_capture_clicked(self, _checked=False):
        if self._capture is not None:
            self._capture.open_capture()

    def _on_mark_actual_tip_clicked(self, _checked=False):
        if self._capture is not None:
            self._capture.mark_actual_tip()

    def _on_save_annotation_clicked(self, _checked=False):
        if self._capture is not None:
            self._capture.save_annotation()

    def _on_open_cycle_review(self, _checked=False):
        if self._capture is not None:
            self._capture.open_cycle()

    def _on_load_cycle_series(self, _checked=False):
        if self._capture is not None:
            self._capture.load_cycle_series()

    def _on_capture_before_adjustment(self, _checked=False):
        if self._capture is not None:
            self._capture.capture_pair('before')

    def _on_capture_after_adjustment(self, _checked=False):
        if self._capture is not None:
            self._capture.capture_pair('after')

    def _on_save_after_adjustment(self, _checked=False):
        if self._evaluation is not None:
            self._evaluation.safe(self._evaluation.save_after)

    def _on_input_volume_received(self, caller=None, event=None):
        self._input_volume_update_count += 1

    def _set_input_volume_rate_observer(self, volume_node):
        if (
            self._input_volume_node is not None
            and self._input_volume_rate_observer is not None
        ):
            self._input_volume_node.RemoveObserver(self._input_volume_rate_observer)

        self._input_volume_node = volume_node
        self._input_volume_rate_observer = None
        if volume_node is not None:
            self._input_volume_rate_observer = volume_node.AddObserver(
                slicer.vtkMRMLVolumeNode.ImageDataModifiedEvent,
                self._on_input_volume_received,
            )
        self._last_metrics_volume_count = self._input_volume_update_count

    def _update_communication_metrics(self):
        if not self._trace_metrics_tick_seen:
            print("[NeedleNavigation:callback] first metrics tick", flush=True)
            self._trace_metrics_tick_seen = True
        now_sec = time.monotonic()
        elapsed_sec = max(now_sec - self._metrics_window_start_sec, 1e-6)

        theta_hz = (
            self._theta_state_count - self._last_metrics_theta_count
        ) / elapsed_sec
        linear_hz = (
            self._linear_state_count - self._last_metrics_linear_count
        ) / elapsed_sec
        volume_rx_hz = (
            self._input_volume_update_count - self._last_metrics_volume_count
        ) / elapsed_sec
        image_hz = (
            self._projection_sent_count - self._last_metrics_image_count
        ) / elapsed_sec
        image_mib_per_sec = (
            self._projection_sent_bytes - self._last_metrics_image_bytes
        ) / elapsed_sec / (1024.0 * 1024.0)
        tracking_hz = (
            self._tracking_result_count - self._last_metrics_tracking_count
        ) / elapsed_sec
        self.communicationStatusLabel.setText(
            f"US OpenIGTLink RX: {volume_rx_hz:.1f} Hz | "
            f"Image ROS2 TX: {image_hz:.1f} Hz, {image_mib_per_sec:.2f} MiB/s, "
            f"subs={self._last_subscriber_count} | "
            f"Motor ROS2 state RX: theta={theta_hz:.1f} Hz, d={linear_hz:.1f} Hz | "
            f"Tracking RX: {tracking_hz:.1f} Hz"
        )

        self._metrics_window_start_sec = now_sec
        self._last_metrics_theta_count = self._theta_state_count
        self._last_metrics_linear_count = self._linear_state_count
        self._last_metrics_volume_count = self._input_volume_update_count
        self._last_metrics_image_count = self._projection_sent_count
        self._last_metrics_image_bytes = self._projection_sent_bytes
        self._last_metrics_tracking_count = self._tracking_result_count

    def _remove_projection_publisher(self):
        if self._ros_node is not None and self._projection_publisher is not None:
            try:
                self._ros_node.RemoveAndDeletePublisherNode(PROJECTION_TOPIC)
            except Exception:
                pass
        self._projection_publisher = None

    def _start_projection_timer(self):
        interval_ms = int(
            self._legacy_namespace.get("VOLUME_PREVIEW_INTERVAL_MS", 50)
        )
        interval_ms = max(10, interval_ms)
        self._projection_timer = qt.QTimer()
        self._projection_timer.setInterval(interval_ms)
        self._projection_timer.timeout.connect(self._publish_new_max_projection)
        self._projection_timer.start()

    def _on_projection_publish_toggled(self, checked):
        if not checked:
            self.projectionStatusLabel.setText("Projection publishing paused")
        elif self._initialized:
            self.projectionStatusLabel.setText(
                f"Projection publishing enabled on {PROJECTION_TOPIC}"
            )

    def _select_initial_input_volume(self):
        if self.inputVolumeSelector.currentNode() is not None:
            return
        try:
            default_volume = slicer.util.getNode("Image_Reference")
        except slicer.util.MRMLNodeNotFoundException:
            default_volume = None
        if default_volume is not None and default_volume.IsA("vtkMRMLScalarVolumeNode"):
            self.inputVolumeSelector.setCurrentNode(default_volume)

    def _ensure_input_volume_preview_running(self):
        """Recover when OpenIGTLink creates the ultrasound volume after module entry.

        The legacy preview stops its timer after a missing or empty volume error.
        This can happen normally when Needle Navigation is entered before the
        connector has created ``Image_Reference``.  The ROS projection timer stays
        alive, so use it to select the late volume and restart the stopped preview.
        """
        if self.inputVolumeSelector.currentNode() is None:
            self._select_initial_input_volume()
        if self.inputVolumeSelector.currentNode() is None:
            return False

        volume_timer = getattr(self._legacy_widget, "_volume_timer", None)
        if volume_timer is not None and not volume_timer.isActive():
            self._legacy_widget.start_volume_preview()
        return True

    def _on_input_volume_changed(self, volume_node):
        self._set_input_volume_rate_observer(volume_node)
        self._last_volume_frame_index = -1
        if self._image_geometry.status is not None:
            self._image_geometry.update()
        if volume_node is None:
            self.projectionStatusLabel.setText("Select an input ultrasound volume")
            return

        volume_name = volume_node.GetName()
        if hasattr(self, "retractReferenceLabel"):
            self.retractReferenceLabel.setText(
                f"Automatic: {volume_name} upper edge"
            )
        if self._legacy_namespace is not None:
            self._legacy_namespace["VOLUME_NODE_NAME"] = volume_name

        if self._legacy_widget is not None:
            if getattr(self._legacy_widget, "_recording", False):
                self._legacy_widget.stop_recording()
            if hasattr(self._legacy_widget, "volumeNameLabel"):
                self._legacy_widget.volumeNameLabel.setText(f"Volume node: {volume_name}")
            if hasattr(self._legacy_widget, "start_volume_preview"):
                self._legacy_widget.start_volume_preview()

        self.projectionStatusLabel.setText(
            f"Input volume: {volume_name}; publishing on {PROJECTION_TOPIC}"
        )

    def _current_max_projection(self):
        volume_node = self.inputVolumeSelector.currentNode()
        if volume_node is None:
            raise RuntimeError("Select an input ultrasound volume")
        volume_array = slicer.util.arrayFromVolume(volume_node)

        if volume_array.ndim == 2:
            projection = volume_array
        elif volume_array.ndim == 3:
            projection = np.max(volume_array, axis=0)
        else:
            raise RuntimeError(f"Unsupported volume shape: {volume_array.shape}")

        # Match the orientation used by the existing Preview Move Capture display and recording.
        projection = np.flipud(np.fliplr(projection))
        normalize_to_uint8 = self._legacy_namespace.get("normalize_to_uint8")
        if normalize_to_uint8 is None:
            raise RuntimeError("normalize_to_uint8 is unavailable in the legacy script")
        projection = normalize_to_uint8(projection)
        return np.ascontiguousarray(projection, dtype=np.uint8)

    def _publish_new_max_projection(self):
        if not self._trace_projection_tick_seen:
            print("[NeedleNavigation:callback] first projection tick", flush=True)
            self._trace_projection_tick_seen = True
        if (
            not self._initialized
            or not self.projectionPublishCheckBox.checked
            or self._projection_publisher is None
            or self._legacy_widget is None
        ):
            return

        # Do not starve tracking permanently when the first legacy preview tick
        # occurred before the OpenIGTLink volume was ready.
        if not self._ensure_input_volume_preview_running():
            return

        frame_index = int(getattr(self._legacy_widget, "_volume_frame_index", -1))
        if frame_index < 0 or frame_index == self._last_volume_frame_index:
            return

        try:
            if not self._image_geometry.update():
                return
            self._last_volume_frame_index = frame_index
            projection = self._current_max_projection()
            self._latest_projection = np.ascontiguousarray(projection)
            if self._evaluation is not None:
                self._evaluation.safe(self._evaluation.frame, frame_index, projection)
            if self._slice_display_enabled:
                self._source_projection_volume = self._update_display_volume(
                    self._source_projection_volume,
                    "NeedleUltrasoundProjection",
                    self._tracker_frame_to_slicer_array(projection),
                    self.inputVolumeSelector.currentNode(),
                )
                if not self._slice_layout_configured:
                    self._configure_tracking_slice_layout()
            self._publish_encoder_geometry(frame_index, projection.shape)
            vtk_projection = numpy_to_vtk(
                num_array=projection,
                deep=True,
                array_type=vtk.VTK_UNSIGNED_CHAR,
            )
            subscriber_count = int(self._projection_publisher.Publish(vtk_projection))
            self._last_subscriber_count = subscriber_count
            self._projection_attempt_count += 1
            if subscriber_count > 0:
                self._projection_sent_count += 1
                self._projection_sent_bytes += int(projection.nbytes)

            now_sec = time.monotonic()
            if now_sec - self._last_status_update_sec >= 1.0:
                height, width = projection.shape
                self.projectionStatusLabel.setText(
                    f"Max projection {width}x{height} mono8 | frame={frame_index} | "
                    f"subscribers={subscriber_count} | sent={self._projection_sent_count}"
                )
                self._last_status_update_sec = now_sec
        except Exception as exc:
            now_sec = time.monotonic()
            if now_sec - self._last_status_update_sec >= 1.0:
                self.projectionStatusLabel.setText(f"Projection publish error: {exc}")
                self._last_status_update_sec = now_sec

    def _publish_encoder_geometry(self, frame_index, frame_shape):
        height, width = frame_shape[:2]
        values = [
            float(frame_index),
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            float(width),
            float(height),
        ]
        encoder_log = self._legacy_widget.current_encoder_log(frame_shape)
        predicted_tip = encoder_log.get("predicted_tip")
        predicted_line = encoder_log.get("predicted_line")
        encoder_point_512 = None
        if predicted_tip is not None and predicted_line is not None:
            values[1] = float(predicted_tip[0])
            values[2] = float(predicted_tip[1])
            values[3] = float(predicted_line[2])
            values[4] = float(predicted_line[3])
            if (
                width > 0
                and height > 0
                and math.isfinite(values[1])
                and math.isfinite(values[2])
                and 0.0 <= values[1] < float(width)
                and 0.0 <= values[2] < float(height)
            ):
                encoder_point_512 = _pixels.to_canonical(values[1:3], (height, width))

        self._encoder_tip_history_512[int(frame_index)] = encoder_point_512
        # Bound memory and preserve enough frames for normal inference latency.
        while len(self._encoder_tip_history_512) > 128:
            oldest_frame = next(iter(self._encoder_tip_history_512))
            self._encoder_tip_history_512.pop(oldest_frame, None)

        vtk_values = vtk.vtkDoubleArray()
        vtk_values.SetNumberOfValues(len(values))
        for index, value in enumerate(values):
            vtk_values.SetValue(index, value)
        self._encoder_geometry_publisher.Publish(vtk_values)
