# Needle Navigation for 3D Slicer

Needle Navigation displays live ultrasound and needle-tip tracking side by side.
Select a target in the Red Slice and compare it with the detected tip in Yellow.
The module uses that target for navigation, repeated correction and evaluation.

| In Slicer | What you can do |
|---|---|
| **Start Tracker** | Display the ultrasound in both Slices. Yellow marks the detected tip with a red cross and the selected target with a green dot. |
| **Move** | Move to the target selected in Red. |
| **Adjust** / **Iterative Adj.** | Correct the insertion once or for the selected number of cycles. Each new cycle uses a fresh tip detection. |
| **Record Start** | Save the input frames with encoder, CNN-only and multimodal tip estimates. |
| **Capture** / **Mark Actual Tip** | Freeze a frame and mark the observed tip for comparison with the target or tracking output. |

## Use the module

Install the required Slicer extensions, add this repository’s `slicer_modules` directory to **Additional module paths**, and restart Slicer. Open **IGT > Needle Navigation** and choose the incoming ultrasound volume. Tracking requires a compatible SmallUNet checkpoint supplied separately.

- [Install on another PC](config/README.md)
- [Use the controls and locate saved results](slicer_modules/NeedleNavigation/README.md)
- [Connect the ultrasound input](docs/plus-artus.md)
- [Understand the ROS topics and coordinate conventions](docs/topics.md)

## Offline tests

From the repository root, run the tracking, correction and recording tests in the tracker environment.

```bash
.venv-needle-tracker/bin/python -m unittest discover -s scripts/tests -v
```

## License and third-party software

Original project content is licensed under the
[PNU Advanced Robotics Lab Academic Research License 1.0](LICENSE).

Copyright 2026 Pusan National University, Advanced Robotics Lab

The Maxon EPOS Command Library is a separate proprietary dependency. Users must obtain
it from an official Maxon source and comply with the applicable Maxon EULA. 3D Slicer,
ROS 2, Plus, and the Slicer extensions retain their respective upstream licenses. See
[`THIRD_PARTY.md`](THIRD_PARTY.md).

This research software is intended for laboratory and educational use. It is not a certified medical device.
