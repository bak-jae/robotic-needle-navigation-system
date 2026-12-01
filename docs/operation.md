# Operate Needle Navigation

Open **IGT > Needle Navigation** and choose the live ultrasound volume. The module connects to an existing ROS bridge for motion and encoder feedback. Selecting or reloading the module can publish zero position targets during initialization.

1. Press **Start Tracker**. Use **Show Original + Detection in Slices** to restore the paired layout after switching views.
2. Click the target in Red. Yellow shows the selected target in green and the detected tip as a red cross. The optional arrow points from the detection to the target.
3. Press **Move** for the initial insertion. Use **Adjust** for one correction or **Iterative Adj.** with the desired cycle count. The module waits for a fresh detection after reinsertion before planning the next cycle. **Sample Start** runs the selected sampling stroke and count.
4. To compare target error, use **Save Before Adjustment** after the initial move and **Save After Adjustment** after correction. To mark the observed tip yourself, use **Capture**, **Mark Actual Tip** and **Save Annotation**. **Resume Live** returns the display to the incoming stream.

The [module guide](../slicer_modules/NeedleNavigation/README.md) lists the per-frame, before/after and per-cycle outputs.
