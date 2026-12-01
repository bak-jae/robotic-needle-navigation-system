# Geometry, evaluation, and capture helpers

These helpers are loaded by absolute module-relative paths so Slicer developer
reloads do not depend on a globally installed Python package.

| File | Responsibility |
|---|---|
| `image_geometry.py` | Recognize PLUS profiles, preserve physical matrices, optionally adapt legacy registration |
| `evaluation.py` | Explicit before/after measurements, linear-axis stability reference, source snapshot and event log |
| `capture.py` | Freeze/resume, synchronous capture requests, before/after and per-cycle review, save manual annotations |
| `annotation.py` | Draw markers and convert manual/native/canonical coordinates consistently |

## Current image geometry

The full 512 x 512 canvas retains the original padding. X and Y spacing are both
40.9/512 = 0.0798828125 mm/pixel; Z remains 0.2 mm. A 479-column active region has
nominal width 38.2638671875 mm under this square-pixel convention. The earlier
38.5 mm horizontal estimate does not control the current full-canvas profile.
The earlier cropped 479 x 512 profile, with X spacing 38.5/479 and Y spacing
40.9/512, remains recognized for backward compatibility.

Physical field of view uses N times spacing. A line between first and last pixel
centers measures (N-1) times spacing. The status row reports incoming dimensions,
spacing, field of view, and registration mode; no second image crop or resampling
is applied to the Slice volumes.

Legacy registration migration composes the original 0.083556 mm image mapping
with the new input IJK-to-world geometry. A cropped image subtracts (16,0,0) in
IJK; the padded canvas subtracts (0,0,0), because the PLUS physical origin already
accounts for the left padding. Migration always starts from the original
ProbeToImage node and never overwrites its source file. Repeated updates do not
accumulate corrections.

The adapter preserves calibrated pixel correspondences; it does not measure a new
physical calibration. Disable legacy adaptation for a newly calibrated transform.
Input geometry changes clear old click/detection coordinates; updates are deferred
while the module is executing motion. Frames with mismatched native dimensions
are rejected rather than being assigned the wrong geometry.
