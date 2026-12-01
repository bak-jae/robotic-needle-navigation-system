# Needle tracker runtime

This directory is the replaceable, out-of-process detection layer used by the
`NeedleNavigation` Slicer module. It contains the model definition and ROS 2 adapter, but
**does not contain trained weights**.

## Files

| File | Responsibility |
|---|---|
| `needle_realtime_tracker.py` | SmallUNet definition, heatmap inference, encoder prior, candidate selection, and conditional temporal filtering |
| `ros2_needle_tracker_node.py` | ROS 2 image/geometry subscribers and result/preview publishers |
| `run_tracker.sh` | Environment isolation, validation, and process launcher used by Slicer |
| `pixel_coordinates.py` | Shared model/native/canonical scale and flip conventions |
| `position_recording.py` | Per-inference image/position records, correction decisions, and settling exports |
| `capture_io.py` | Capture requests and synchronized export of CNN-only/encoder/fused points |
| `requirements.txt` | Python packages installed into the external virtual environment |

The detector has no publisher for `/needle/cmd/*`; it cannot command either motor. The
Slicer module displays these observations and can use them for operator-triggered Adjust.

## Model checkpoint contract

The default checkpoint path is:

```text
slicer_modules/NeedleNavigation/tracker_runtime/best_model.pt
```

That file is ignored by Git. Supply an authorized PyTorch `state_dict` produced for the
exact `SmallUNet(base_channels=16)` class in `needle_realtime_tracker.py`. Matching only the
`.pt` extension is not sufficient: layer names and tensor shapes must match.

To keep the checkpoint somewhere else, set:

```bash
export NEEDLE_MODEL=/absolute/path/to/best_model.pt
```

After changing a checkpoint, stop and restart the tracker so the new process loads it.

## External Python environment

Slicer and ROS 2 Humble use different Python runtimes in the verified development setup.
Create a repository-local Python 3.10 environment that can see ROS packages:

```bash
cd /path/to/robotic-needle-navigation-system
/usr/bin/python3 -m venv --system-site-packages .venv-needle-tracker
.venv-needle-tracker/bin/pip install -r \
  slicer_modules/NeedleNavigation/tracker_runtime/requirements.txt
```

Install the PyTorch build appropriate for the workstation separately. For the verified
CUDA 12.1 setup:

```bash
.venv-needle-tracker/bin/pip install torch==2.4.1 \
  --index-url https://download.pytorch.org/whl/cu121
```

`rclpy` and `cv_bridge` normally come from the ROS 2 installation through
`--system-site-packages`. Verify the complete runtime before opening Slicer:

```bash
source /opt/ros/humble/setup.bash
.venv-needle-tracker/bin/python -c \
  "import cv2, cv_bridge, numpy, rclpy, torch; print(torch.cuda.is_available())"
```

## Topic and coordinate contract

| Topic | Type | Direction relative to detector | Payload |
|---|---|---|---|
| `/ultrasound/projection/max` | `sensor_msgs/msg/Image` | input | native-size `mono8` ultrasound projection |
| `/needle/encoder/geometry_px` | `std_msgs/msg/Float64MultiArray` | input | `[frame, tip_x, tip_y, base_x, base_y, width, height]` in native pixels |
| `/needle/tracking/result_px` | `std_msgs/msg/Float64MultiArray` | output | `[image_seq, encoder_frame, detected, x_512, y_512, cnn, used_kalman, visible_run]` |
| `/needle/tracking/overlay` | `sensor_msgs/msg/Image` | output | native-size `mono8` preview |

The numeric detector coordinates remain in a canonical 512×512 space. The Slicer module
maps the final point back to the native image size and colors it red locally. Keeping ROS
image transport mono8 is required by the pinned SlicerROS2 `UInt8Image` converter.

## Current inference settings

The network input is a single PIL bilinear resize to 128 x 128. Numeric positions
use canonical 512 units even for a rectangular native image. Native spacing is
preserved separately; a canonical pixel is not universally a physical pixel.

Default fusion parameters are CNN weight 1.0, tip weight 0.5 / sigma 21.1 px,
displacement weight 0.5 / Gaussian sigma 7.3 px, and trajectory weight 0.25 /
sigma 5.7 px; motion-image weight is 0.0. Candidate hold applies when encoder
displacement is <=5 px and candidate jump is >=30 px. Conditional Kalman use also
has a 30 px jump threshold. These are algorithm settings, not motor speed limits.

`/needle/tracking/adjust_roi` carries
`[enabled, center_x, center_y, radius, relative_motion, reset, follow]` in canonical
units. Adjust uses a 100 px radius, follows live encoder geometry during reinsertion,
and then holds the last center. In this phase the normal absolute-tip and trajectory
priors are suppressed; the relative-displacement term is controlled by the motion
phase flag. The process remains running outside the ultrasound image while detection
and stale temporal state are cleared.

`/needle/tracking/error_px` contains
`[image_seq, encoder_frame, valid, encoder_x, encoder_y, detected_x, detected_y,
error_x, error_y, error_norm]`, with error = detected - encoder. This differs from
the target error used by Adjust. Invalid samples have `valid=0` and NaN coordinates.

The default launcher chooses CUDA when available and otherwise CPU (`NEEDLE_DEVICE=auto`).
Set `NEEDLE_DEVICE=cpu` for CPU-only inference. The launcher unsets Slicer's Python
runtime variables before starting ROS Python. Optional OpenCV display is off unless
explicitly enabled with `--display`.
