# Copyright 2026 Pusan National University, Advanced Robotics Lab
# SPDX-License-Identifier: LicenseRef-PNU-ARL-Academic-Research-Only-1.0

"""PLUS image geometry support, separate from hardware and detector inference.

The cropped and full-canvas profiles describe the supplied Telemed XML files,
not arbitrary ultrasound devices. The full 512 canvas preserves its side padding;
no image stretching, motor publication, or calibration-file writes occur here.
NumPy-only helpers can be tested without starting Slicer or ROS.
"""
import numpy as np

CROPPED_SIZE = (479, 512)
CROPPED_SPACING = (38.5 / 479.0, 40.9 / 512.0, 0.2)
CROP_ORIGIN = (16.0, 0.0, 0.0)
PADDED_SIZE = (512, 512)
# The current 512 canvas uses square pixels, both calibrated from the vertical
# 40.9 mm extent. Its active 479 columns are then 38.2638671875 mm wide; the old
# 38.5 mm horizontal estimate no longer controls this profile. Retain old input
# profiles so switching XML files does not invalidate their registration mapping.
PADDED_SPACING = (40.9 / 512.0, 40.9 / 512.0, 0.2)
PREVIOUS_PADDED_SPACING = CROPPED_SPACING
PADDED_ORIGIN = (-CROP_ORIGIN[0] * PADDED_SPACING[0], 0.0, 0.0)
# RAS geometry recorded in the original Image_Reference.nrrd used with the
# existing ProbeToImage.h5. The tiny origin is OpenIGTLink float roundoff.
LEGACY_IJK_TO_RAS = np.diag(
    [0.083555996417999268, 0.083555996417999268, 0.20000000298023224, 1.0]
)
LEGACY_IJK_TO_RAS[:2, 3] = 1.9073486328125e-06
ADAPTER_NAME = "NeedleCroppedImageRegistration"
MIGRATION_ATTRIBUTE = "NeedleNavigation.MigrateLegacyImageGeometry"


def is_cropped_profile(dimensions, ijk_to_ras):
    """Match both size and spacing; never infer a crop from dark image pixels."""
    spacing = np.linalg.norm(np.asarray(ijk_to_ras)[:3, :3], axis=0)
    return tuple(dimensions[:2]) == CROPPED_SIZE and np.allclose(
        spacing, CROPPED_SPACING, rtol=1e-5, atol=1e-7
    )


def is_padded_profile(dimensions, ijk_to_ras):
    """Recognize the physical 512 canvas, never the old 0.083556 mm profile."""
    spacing = np.linalg.norm(np.asarray(ijk_to_ras)[:3, :3], axis=0)
    return tuple(dimensions[:2]) == PADDED_SIZE and any(
        np.allclose(spacing, profile, rtol=1e-5, atol=1e-7)
        for profile in (PADDED_SPACING, PREVIOUS_PADDED_SPACING)
    )


def migrated_registration(ijk_to_world, probe_to_legacy_ras, crop_origin=CROP_ORIGIN):
    """Preserve OLD pixel correspondences in the NEW physical image geometry.

    probe -> old image RAS -> old IJK -> current IJK -> new world RAS.
    Subtract the crop origin in IJK, BEFORE spacing/orientation is applied. Use
    (16,0,0) for the cropped frame, (0,0,0) for the full 512 canvas. The latter's
    XML origin compensates the 16 left padding columns in physical coordinates;
    subtracting the crop again would shift the overlay by another 16 pixels.
    Always compose from the original registration, never from a previous
    adapted matrix. Reloading therefore cannot accumulate scale/translation.

    This is an affine migration, NOT a new physical calibration: the original
    registration was estimated with the old image spacing. Independently verify
    the new mm scale and recalibrate before relying on physical accuracy.
    """
    crop = np.eye(4)
    origin = np.asarray(crop_origin, dtype=float)
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise ValueError("Crop origin must contain three finite coordinates")
    crop[:3, 3] = -origin
    return (
        np.asarray(ijk_to_world) @ crop @ np.linalg.inv(LEGACY_IJK_TO_RAS)
        @ np.asarray(probe_to_legacy_ras)
    )


def require_matching_frame(frame_shape, dimensions):
    """Prevent a late old-size overlay from being assigned new image spacing."""
    if tuple(frame_shape[:2]) != (int(dimensions[1]), int(dimensions[0])):
        raise ValueError(
            f"Frame {frame_shape[1]}x{frame_shape[0]} does not match "
            f"input {dimensions[0]}x{dimensions[1]}; waiting for a new tracker frame"
        )


class ImageGeometryController:
    """Manage the optional legacy registration adapter and geometry status UI."""

    def __init__(self, widget, slicer_module, qt_module, vtk_module):
        self.widget = widget
        self.slicer = slicer_module
        self.qt = qt_module
        self.vtk = vtk_module
        self.signature = None
        self.registration_id = None
        self.adapter = None
        self.status = None
        self.migrate = None

    def add_ui(self, form):
        self.status = self.qt.QLabel("Waiting for ultrasound image geometry")
        self.status.wordWrap = True
        self.migrate = self.qt.QCheckBox("Adapt legacy registration to PLUS image geometry")
        self.migrate.checked = True
        self.migrate.toolTip = (
            "For the existing 512x512 / 0.083556 mm calibration only. "
            "Supports the cropped image and the padded 512 canvas. "
            "Turn OFF after recalibrating ProbeToImage using the new image. "
            "The original transform file is never overwritten."
        )
        self.migrate.toggled.connect(self._on_migration_changed)
        form.addRow("Image geometry", self.status)
        form.addRow("", self.migrate)

    def _on_migration_changed(self, checked):
        registration = self.widget._probe_to_image_transform
        if registration is not None:
            registration.SetAttribute(MIGRATION_ATTRIBUTE, "1" if checked else "0")
        self.update()

    def _array(self, matrix):
        return np.array([[matrix.GetElement(r, c) for c in range(4)] for r in range(4)])

    def _world_matrix(self, transform):
        matrix = self.vtk.vtkMatrix4x4()
        if transform is not None and not transform.GetMatrixTransformToWorld(matrix):
            raise ValueError("Image geometry migration requires linear parent transforms")
        return self._array(matrix)

    def _motion_active(self):
        w = self.widget
        return bool(w._adjustment_active or w._correction_active) or any(
            bool(getattr(w._legacy_widget, name, False))
            for name in (
                "_is_execute_running", "_click_move_pending",
                "_preview_move_running", "_home_move_pending",
            )
        )

    def update(self):
        """Synchronize once per geometry change, not once per pixel modification.

        Return False while the input is missing or geometry cannot yet be used.
        Transform changes are deferred during existing motion; this method never
        issues a motor command, changes a speed, or stops/restarts the tracker.
        """
        w = self.widget
        volume = w.inputVolumeSelector.currentNode()
        if volume is None or volume.GetImageData() is None:
            self.status.setText("Waiting for ultrasound image geometry")
            return False
        dimensions = volume.GetImageData().GetDimensions()
        matrix = self.vtk.vtkMatrix4x4()
        volume.GetIJKToRASMatrix(matrix)
        ijk_to_ras = self._array(matrix)
        spacing = np.linalg.norm(ijk_to_ras[:3, :3], axis=0)
        if min(dimensions[:2]) <= 0 or not np.all(np.isfinite(spacing)) or min(spacing) <= 0:
            self.status.setText("Invalid ultrasound image geometry")
            return False
        cropped = is_cropped_profile(dimensions, ijk_to_ras)
        padded = is_padded_profile(dimensions, ijk_to_ras)
        known_profile = cropped or padded
        profile_label = "512 canvas PLUS" if padded else "Cropped PLUS"
        registration = w._probe_to_image_transform
        field_width = CROPPED_SIZE[0] if padded else dimensions[0]
        description = (
            f"{dimensions[0]}x{dimensions[1]} px | "
            f"X {spacing[0]:.8f}, Y {spacing[1]:.8f} mm/px | "
            f"{'US FOV' if padded else 'FOV'} {field_width*spacing[0]:.2f} x {dimensions[1]*spacing[1]:.2f} mm"
        )
        if padded:
            description += f" | Canvas {dimensions[0]*spacing[0]:.2f}mm wide, side padding kept"
        if registration is None:
            self.status.setText(description)
            return True
        if self.registration_id != registration.GetID():
            self.registration_id = registration.GetID()
            saved = registration.GetAttribute(MIGRATION_ATTRIBUTE)
            if saved is not None:
                self.migrate.blockSignals(True)
                self.migrate.checked = saved == "1"
                self.migrate.blockSignals(False)

        try:
            image_to_world = self._world_matrix(volume.GetParentTransformNode())
            probe_to_world = self._world_matrix(registration)
            use_adapter = known_profile and bool(self.migrate.checked)
            signature = (
                volume.GetID(), tuple(dimensions), use_adapter,
                tuple(np.round(ijk_to_ras.ravel(), 7)),
                tuple(np.round(image_to_world.ravel(), 7)),
                tuple(np.round(probe_to_world.ravel(), 7)),
            )
            if signature == self.signature:
                self.status.setText(description + (
                    f" | {profile_label}; legacy registration adapted"
                    if use_adapter else " | Native input geometry"
                ))
                return True
            if self._motion_active():
                self.status.setText(description + " | Stop motion before changing image geometry")
                return False

            effective_parent = registration
            if use_adapter:
                effective = migrated_registration(
                    image_to_world @ ijk_to_ras, probe_to_world,
                    crop_origin=(0.0, 0.0, 0.0) if padded else CROP_ORIGIN,
                )
                if self.adapter is None or self.adapter.GetScene() is None:
                    candidate = self.slicer.mrmlScene.GetFirstNodeByName(ADAPTER_NAME)
                    if (candidate is not None and candidate.IsA("vtkMRMLLinearTransformNode")
                            and candidate.GetAttribute("NeedleNavigation.GeometryAdapter") == "1"):
                        self.adapter = candidate
                    else:
                        self.adapter = self.slicer.mrmlScene.AddNewNodeByClass(
                            "vtkMRMLLinearTransformNode", ADAPTER_NAME
                        )
                    self.adapter.SetAttribute("NeedleNavigation.GeometryAdapter", "1")
                adapted_matrix = self.vtk.vtkMatrix4x4()
                for row in range(4):
                    for col in range(4):
                        adapted_matrix.SetElement(row, col, float(effective[row, col]))
                self.adapter.SetAndObserveTransformNodeID(None)
                self.adapter.SetMatrixTransformToParent(adapted_matrix)
                effective_parent = self.adapter

            # Red click IK uses the boundary's inverse parent; encoder projection
            # uses the encoder transform's forward parent. Sharing one adapter
            # makes both directions agree, including the non-square pixel spacing.
            for key in ("previewTransformNode", "boundaryCurveNode", "encoderTransformNode", "transformNode"):
                node = w._legacy_namespace.get(key)
                if node is not None:
                    node.SetAndObserveTransformNodeID(effective_parent.GetID())
            self.signature = signature
            self._clear_old_coordinates()
            mode = f"{profile_label}; legacy registration adapted" if use_adapter else "Native input geometry"
            if not cropped and tuple(dimensions[:2]) == CROPPED_SIZE:
                mode += "; spacing does not match the cropped XML (adapter OFF)"
            self.status.setText(description + " | " + mode)
            w.registrationStatusLabel.setText(
                f"Navigation parent: {effective_parent.GetName()}; original ProbeToImage preserved"
            )
            return True
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.status.setText(description + f" | Geometry error: {exc}")
            return False

    def _clear_old_coordinates(self):
        """Old canonical pixels are invalid after crop/spacing/registration changes."""
        w = self.widget
        for name in (
            "_latest_projection", "_latest_tracking_gray", "_latest_tracking_point_512",
            "_latest_tracking_encoder_point_512", "_latest_tracking_error_512",
            "_fixed_arrow_target_512", "_fixed_arrow_target_signature",
            "_adjust_start_detection_512", "_pending_adjustment_plan",
        ):
            setattr(w, name, None)
        w._encoder_tip_history_512.clear()
        w._slice_layout_configured = False
        w._last_volume_frame_index = -1
        if hasattr(w, "_disable_adjust_tracking_roi"):
            w._disable_adjust_tracking_roi()
        w._set_automatic_correction_checked(False)
        legacy = w._legacy_widget
        if legacy is not None:
            legacy._preview_has_target = False
            legacy.moveButton.setEnabled(False)
            legacy.set_preview_visibility(False)
            legacy.previewStatusLabel.setText("Image geometry changed; select a new Red Slice target")
        point = w._legacy_namespace.get("clickPointNode")
        if point is not None:
            point.RemoveAllControlPoints()
        # Do not leave a previous detection painted on the new image geometry.
        volume = w.inputVolumeSelector.currentNode()
        width, height = volume.GetImageData().GetDimensions()[:2]
        if w._tracking_overlay_volume is not None:
            w._tracking_overlay_volume = w._update_display_volume(
                w._tracking_overlay_volume, "NeedleTrackingOverlay",
                np.zeros((height, width, 3), dtype=np.uint8), volume,
            )
        w._update_correction_controls()
        w._update_adjustment_controls()

