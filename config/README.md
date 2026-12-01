# Current laboratory setup and transfer to another PC

The files here preserve the current setup without changing algorithm or motion
settings. `current_settings.json` inventories the constants in the checked-in
module, control script, tracker, and evaluation helper. It is a readable snapshot,
not an additional configuration parser. The EPOS bridge reads the actual parameter
file at `src/ros2_epos_cmd/config/epos.yaml`; the PLUS server reads the XML below.

| Setting group | Current values / authoritative file |
|---|---|
| PLUS acquisition | `PlusDeviceSet_Server_TelemedVideoCapture_512Canvas_40p9mm_Isotropic.xml` |
| Image | 512 x 512 canvas, 479 active columns, 16 left / 17 right padding columns |
| Physical geometry | X=Y=0.0798828125 mm/px, Z=0.2 mm; X origin=-1.278125 mm |
| Ultrasound controls | Depth 40 mm, frequency 10 MHz, dynamic range 72 dB, gain 40%, power 0 dB, focus 57.1429% |
| OpenIGTLink | IMAGE / Image to Reference, port 18944; original sender reference IP 192.168.0.102 is PC-specific |
| Registration | `ProbeToImage.h5`, original fiducial-registration affine transform; legacy geometry adaptation enabled |
| Motion workspace | theta 0–35 degrees, insertion 0–55 mm; kinematic offset L=13.4 mm |
| Motor scales | rotation gear ratio 295; linear gear ratio 57/13; lead 2 mm/rev; both encoder scales 2048 counts/rev |
| Command directions | Bridge axis inversion false; Slicer linear command sign -1.0; see source axis/sign constants |
| Ordinary controls | Rotation 4 tip rpm, linear 60 mm/s, sample stroke 5 mm, sample count 3 |
| Adjust | Angular gain 1.0; rotation 2 tip rpm; current linear speed; retract to image upper edge +3 mm |
| Iterative Adj. | Default 3 cycles, wait 0.5 s after arrival before accepting fresh redetection |
| Tracking | SmallUNet base channels 16, input 128 x 128, output canonical 512 coordinates |
| Fusion | CNN 1.0; tip 0.5 / sigma 21.1; displacement 0.5 / Gaussian sigma 7.3; trajectory 0.25 / sigma 5.7 |
| Search / temporal rules | Normal and Adjust radius 100 px; hold at encoder delta <=5 px AND candidate jump >=30 px; Kalman threshold 30 px |
| Rates / freshness | Slicer preview timer 33 ms; bridge state period 30 ms; tracker encoder max age 0.25 s |
| Manual measurements | Linear-axis stability 0.02 mm over 0.30 s; explicit before/after save buttons |

All pixel thresholds above use canonical-512 coordinates unless explicitly stated
otherwise. The JSON includes additional thresholds, timing constants, axes and signs.
It also includes constants retained for older correction code; those do not imply
that the old automatic-correction controls are visible or active. The 0.5 s wait
uses a fresh result after settling, not an average over the waiting period.

The PLUS XML's VirtualCapture device requests 15 Hz for its optional capture channel;
this is distinct from the Slicer 33 ms preview/record timer and is not a guarantee
of live image arrival rate. Its header declares Plus 2.9 Win64. The older tested
software table records Plus 2.8 Win32; confirm the installed Telemed-compatible
Plus binary on the acquisition PC instead of treating an XML header as a binary
version check.

## On another Ubuntu workstation

1. Clone this repository. Install the pinned Slicer/ROS extensions, ROS 2 Humble,
   and the separately obtained Maxon SDK following `docs/installation.md`.
2. Build `ros2_epos_cmd`. Its launch file loads the included `epos.yaml`; copy or
   override that YAML with `config_file:=...` only when adapting hardware.
3. Prepare `.venv-needle-tracker` using the runtime README. Exact installed Python
   package versions from the source workstation are recorded in
   `python_versions.txt`; CPU or CUDA PyTorch can be selected for the new PC.
4. Supply the authorized SmallUNet checkpoint separately. The model architecture
   is included, but the trained weights remain excluded as requested.
5. In the terminal used to start Slicer, run:

   ```bash
   cd /path/to/robotic-needle-navigation-system
   source /opt/ros/humble/setup.bash
   source /path/to/ros2_ws/install/setup.bash
   source scripts/current_environment.sh
   # Source the SlicerROS2 environment as in docs/installation.md, then start Slicer.
   ```

   This environment helper only exports portable file locations. It does not start
   motor processes or move the mechanism. Existing NEEDLE_* overrides are preserved.
6. On the Windows ultrasound PC, select the included PLUS XML. In Slicer configure
   the OpenIGTLinkIF client with that PC's current IP and port 18944. Select the
   received `Image_Reference` volume and add this clone's `slicer_modules` path.
7. The bundled registration is for the original mechanism/probe mounting. It can
   be reused when only the PC changes. If the mounting or coordinate convention
   changes, calibrate a new transform, set `NEEDLE_PROBE_TO_IMAGE` before Slicer
   starts, and disable legacy adaptation for a transform calibrated in the new geometry.

CAN setup and homing still follow the external laboratory procedure. This snapshot
contains software conversion/profile settings, not an EPOS firmware/object-dictionary
backup. Hardware tuning stored inside a drive is not recreated by cloning GitHub.
Transient target points, slider positions and experiment records are not presets.
