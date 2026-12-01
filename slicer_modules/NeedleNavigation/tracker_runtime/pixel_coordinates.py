# Copyright 2026 Pusan National University, Advanced Robotics Lab
# SPDX-License-Identifier: LicenseRef-PNU-ARL-Academic-Research-Only-1.0

"""Shared tracker/native/Slicer coordinate contract; no ROS or hardware imports.

The supplied training scripts place heatmap labels at ``x * model_width / W``
and decode them by the inverse size ratio. Keep that convention throughout the
runtime, including Gaussian/ROI grids, captures, and Slicer world conversion.
OpenCV/Pillow resampling uses pixel centres internally, but adding a half-pixel
offset ONLY to decoding would contradict the labels learned by this checkpoint.

Canonical 512 coordinates are an algorithmic reference, not the source image
dimensions or a millimetre scale. Native images and their physical spacing are
always retained for display. Historical captures use this same size-ratio rule.
"""
import math

import numpy as np

CANONICAL_SIZE = 512
COORDINATE_CONVENTION = "training_size_ratio_v1"
PREPROCESSING = "native_gray_to_model_pillow_bilinear_v2"


def image_shape(shape):
    """Validate a NumPy-style (height, width, ...) shape without swapping axes."""
    height, width = shape[:2]
    if not all(math.isfinite(float(n)) and int(n) == n and n > 0
               for n in (height, width)):
        raise ValueError("Image height and width must be positive integers")
    return int(height), int(width)


def scale_axis(value, source_size, target_size=CANONICAL_SIZE):
    """Scale a continuous coordinate; allow off-image shaft endpoints for geometry."""
    if not all(math.isfinite(float(n)) for n in (value, source_size, target_size)):
        raise ValueError("Pixel coordinate and image sizes must be finite")
    if source_size <= 0 or target_size <= 0:
        raise ValueError("Image sizes must be positive")
    return float(value) * float(target_size) / float(source_size)


def to_canonical(point, shape):
    height, width = image_shape(shape)
    return scale_axis(point[0], width), scale_axis(point[1], height)


def from_canonical(point, shape):
    height, width = image_shape(shape)
    return (scale_axis(point[0], CANONICAL_SIZE, width),
            scale_axis(point[1], CANONICAL_SIZE, height))


def inside_canonical(point):
    return point is not None and len(point) == 2 and all(
        v is not None and math.isfinite(float(v)) and 0 <= float(v) < CANONICAL_SIZE
        for v in point
    )


def to_slicer_ij(point, shape):
    """Undo the published frame's two flips exactly once, before IJK-to-world."""
    height, width = image_shape(shape)
    x, y = from_canonical(point, shape)
    return width - 1.0 - x, height - 1.0 - y


def from_slicer_ij(ij, shape):
    height, width = image_shape(shape)
    return to_canonical((width - 1.0 - ij[0], height - 1.0 - ij[1]), shape)


def raster_point(point, shape):
    """Round an in-image canonical point once, clipping only raster edge rounding.

    Never turn an off-image estimate into an apparently valid boundary detection.
    Nearest-pixel rounding can reach W/H even for a valid continuous coordinate;
    clamp that final drawing index to W-1/H-1 without changing stored coordinates.
    """
    if not inside_canonical(point):
        return None
    height, width = image_shape(shape)
    x, y = from_canonical(point, shape)
    return min(width - 1, int(round(x))), min(height - 1, int(round(y)))


def canonical_grid(shape):
    """Location of every heatmap cell in the same coordinates as decoded peaks."""
    height, width = image_shape(shape)
    yy, xx = np.ogrid[:height, :width]
    return xx * (CANONICAL_SIZE / width), yy * (CANONICAL_SIZE / height)
