# Configure the module on a workstation

Set these environment variables in the terminal used to launch Slicer. The [environment script](../scripts/current_environment.sh) supplies repository-relative defaults and preserves paths you have already set.

| Variable | Use |
|---|---|
| `NEEDLE_TRACKER_PYTHON` | Python executable for the external tracker |
| `NEEDLE_MODEL` | Compatible SmallUNet checkpoint |
| `NEEDLE_DEVICE` | Inference device (`auto`, `cpu` or `cuda`) |
| `NEEDLE_PROBE_TO_IMAGE` | Registration transform for the current mounting |
| `NEEDLE_RECORD_DIR` | Directory for sequence recordings |

Select the incoming scalar volume in **Input ultrasound volume**. Use **Retract offset** and the cycle count beside **Iterative Adj.** to change the correction workflow. See the [setup guide](../config/README.md) for the launch sequence.
