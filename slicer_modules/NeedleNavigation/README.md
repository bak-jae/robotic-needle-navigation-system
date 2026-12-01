# Needle Navigation Slicer module

This is the current laboratory module, with an English UI embedded in 3D Slicer.
It reuses `src/ros2_epos_cmd/scripts/preview_move_capture.py` and launches the
adjacent ROS 2 tracker as a separate process. No separate tracking window opens.
The current registration and PLUS XML are bundled in `config`; trained checkpoints
and recorded experiments are excluded.

## Installation and local configuration

1. Add this repository's `slicer_modules` directory to **Edit > Application Settings >
   Modules > Additional module paths**, then restart Slicer.
2. Prepare ROS 2 Humble, SlicerROS2, OpenIGTLinkIF, and SlicerIGT as described in the
   repository installation guide. Start CAN, home the axes, and launch the EPOS
   bridge separately using the existing laboratory procedure.
3. Before launching Slicer, set `NEEDLE_PROBE_TO_IMAGE` to your fiducial-registration
   transform file, or load a valid `ProbeToImage` node into the scene. The bundled
   file location is `config/ProbeToImage.h5` under this repository.
4. Prepare the [external tracker environment](tracker_runtime/README.md), and supply
   your checkpoint through `NEEDLE_MODEL`. Select **IGT > Needle Navigation** and the
   incoming `Image_Reference` volume, then press **Start Tracker**.

The embedded control script retains its existing initialization: selecting or
reloading the module may publish theta=0 and d=0. It does not start CAN, homing, or
an EPOS bridge. Do not run the control script separately while this module is active.

## Views and coordinates

- **Red / Original:** original ultrasound, navigation boundary, encoder/preview model,
  and selected click target.
- **Yellow / Detection:** ultrasound, final red detection cross, green target point,
  and the optional detection-to-selected-target arrow. Navigation boundary and
  encoder/preview models are hidden here. The selected target stays fixed during motion.

Both Slices use the same SliceToRAS orientation. Derived volumes inherit the input
IJK-to-RAS matrix and parent transform. `pixel_coordinates.py` centralizes native,
model-128, canonical-512, and display-flip mappings so recording, inference, and
annotations agree. The network uses a single PIL bilinear resize to 128 x 128;
physical spacing stays attached to the native image, not the resized network input.

The current PLUS profile is a padded **512 x 512** canvas, with square X/Y spacing
`40.9/512 = 0.0798828125 mm/pixel`, Z spacing 0.2 mm. Side padding is retained.
The earlier 479 x 512 cropped profile remains supported. An optional affine adapter
preserves legacy registration correspondences for recognized profiles; turn it off
when using a newly calibrated transform. See [geometry details](NeedleNavigationLib/README.md).

## Motion and correction

Select a target in Red and press **Move**. **Sample Start** runs the existing sampling
stroke/count and remains independent of correction.

**Adjust** runs one retract/rotate/reinsert correction; **Iterative Adj.** repeats it
for the adjacent cycle count (default 3). The goal remains the originally selected
point. Each cycle recalculates from the latest detection and encoder state:

1. Compute the image error and solve for a corrected angular/insertion target.
2. Retract to a point **3 mm below the upper edge of Image_Reference**, configurable
   through **Retract offset**. This is an image-depth reference, not a fixed 3 mm stroke.
3. Rotate at **2 tip rpm**, then reinsert at the existing linear-speed setting
   (default **60 mm/s**). The angular correction gain is **1.0**.
4. Wait **0.5 s** after arrival for a new detection before the next cycle. The value
   actually used for the next correction is recorded when recording is enabled.

Targets are clamped/projected to the mechanism workspace (theta 0–35 degrees,
d 0–55 mm). Reaching a limit does not discard remaining requested cycles; correction
uses the reachable target. There is no additional per-correction maximum angle step.
The Adjust path considers image depth rather than rejecting lateral exits. Missing
tracking/state, phase failures, timeouts, and **Stop** still interrupt execution.

The Adjust search radius is currently **100 canonical pixels**. During reinsertion
its center follows the current encoder tip; after completion it freezes at the last
available encoder tip until the next ordinary Move. This is separate from the normal
encoder-centered candidate region. The tracker stays alive when the needle leaves the
image; detection pauses and clears its temporal state until valid geometry returns.

The tracker publishes observations only. The Slicer module owns the correction state
machine and sends commands through the EPOS bridge; the tracker never drives motors.

## Recording and manual evaluation

| Control / feature | Saved content | Location relative to repository |
|---|---|---|
| **Record Start / Stop** | Input frames, encoder geometry, CNN-only and multimodal positions, timestamps and parameters | `runtime/volume_recordings/seq_*` by default; override with `NEEDLE_RECORD_DIR` |
| Correction decision records | The detection actually selected for correction and associated state/target | Inside the active sequence recording |
| Adjust settling-period export | Detection frames/values observed during the 0.5 s wait | Dedicated subdirectories inside the active sequence recording |
| **Save Before / After Adjustment** | Explicit position/error measurements after linear-axis settling | `evaluation_recordings/<session>/measurements.csv` |
| **Capture / Resume Live / Open Capture** | Frozen image, CNN/encoder/multimodal positions, source metadata | `captures/<capture>/` |
| **Mark Actual Tip / Save Annotation** | Operator-selected actual tip and position errors | Annotation folder within the selected capture |
| **Capture Before / After Adjustment** | Paired actual-tip / target comparison | `capture_adjust comparison/<pair>/` |
| Per-cycle review | Arrival images for cycle 0 and each correction, manual annotations on selected cycle | `cycle_evaluation/<run>/cycle_*` |

Saving measurements is explicit; **Record Start** does not replace the before/after
measurement buttons. Per-frame tracker outputs are observations, while the correction
record identifies the exact observation used by the controller. Actual-tip references
come from manual annotations and are distinct from algorithm outputs.

These directories and local IPC files are ignored by Git. Recording indexes continue
from the highest existing sequence; a local `.sequence_start_index` marker can set a
numbering floor. It is not part of the distributed source.

## Reload and diagnostics

Enable **Developer mode** in Slicer application settings and use the module's **Reload**
control. Restart **Start Tracker** after tracker-source changes; it runs in a separate
Python process. Finish motion and stop the tracker before reloading.

Topic names and array layouts are documented in [`docs/topics.md`](../../docs/topics.md).
Common issues are covered in [`docs/troubleshooting.md`](../../docs/troubleshooting.md).

For the full current settings and PC-transfer instructions, see
[`config/README.md`](../../config/README.md). The bundled registration applies to
the original mechanism and probe mounting.
