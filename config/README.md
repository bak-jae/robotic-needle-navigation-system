# Set up Needle Navigation on another PC

Needle Navigation uses an ultrasound input, a registration transform and an external tracker. The steps below connect them to a new Slicer installation.

1. Install the [tested Slicer and ROS software](../docs/installation.md). In Slicer, add the clone’s `slicer_modules` directory under **Edit > Application Settings > Modules > Additional module paths**.
2. Prepare the [tracker Python environment](../slicer_modules/NeedleNavigation/tracker_runtime/README.md). Supply your compatible checkpoint at `slicer_modules/NeedleNavigation/tracker_runtime/best_model.pt`, or set `NEEDLE_MODEL` to its full path.
3. In the terminal used to launch Slicer, source the ROS workspace and load the module paths from the repository root.

   ```bash
   source /opt/ros/humble/setup.bash
   source /path/to/ros2_ws/install/setup.bash
   source scripts/current_environment.sh
   ```

4. Start Slicer from that terminal. Connect the ultrasound stream in **OpenIGTLinkIF**, open **IGT > Needle Navigation**, and select the incoming volume under **Input ultrasound volume**. Press **Start Tracker** to show the original image and detection together.

## Files used by the module

| File | Purpose |
|---|---|
| [Registration transform](ProbeToImage.h5) | Aligns navigation overlays with the ultrasound image. The bundled transform applies to the original probe mounting. For a different mounting, supply the corresponding registration through `NEEDLE_PROBE_TO_IMAGE`. |
| [PLUS configuration](PlusDeviceSet_Server_TelemedVideoCapture_512Canvas_40p9mm_Isotropic.xml) | Configures the image stream received by OpenIGTLinkIF. Enter the sender’s current address in the connector. |
| [Python environment record](python_versions.txt) | Lists the package versions used for tracking. |

To choose a different recording folder, set `NEEDLE_RECORD_DIR` before starting Slicer. The [module guide](../slicer_modules/NeedleNavigation/README.md) describes the saved frames, measurements and manual annotations.
