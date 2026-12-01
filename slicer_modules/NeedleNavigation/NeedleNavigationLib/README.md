# Geometry, evaluation, and capture helpers

These helpers are loaded by absolute module-relative paths so Slicer developer
reloads do not depend on a globally installed Python package.

| File | Responsibility |
|---|---|
| `image_geometry.py` | Recognize PLUS profiles, preserve physical matrices, optionally adapt legacy registration |
| `evaluation.py` | Explicit before/after measurements, linear-axis stability reference, source snapshot and event log |
| `capture.py` | Freeze/resume, synchronous capture requests, before/after and per-cycle review, save manual annotations |
| `annotation.py` | Draw markers and convert manual/native/canonical coordinates consistently |

## Image geometry

The module reads the dimensions, pixel spacing, orientation and parent transform
from the selected volume. The original and detection views use the same geometry,
so a marked tip maps to the same location in both Slices and in saved annotations.

The registration adapter supports full-canvas and cropped inputs. It composes the
original registration with the received image geometry on each update. Disable
legacy adaptation after calibrating a transform for the current image. When input
geometry changes, the module clears old click and detection coordinates.
