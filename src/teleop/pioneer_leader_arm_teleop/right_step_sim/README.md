# Right-arm LeaderArm preview

This MuJoCo viewer mirrors the right LeaderArm on the Pioneer 8-DOF model using read-only encoder polling. Each encoder drives its joint as soon as it responds. The preview has no pose engagement check or rotary joint clamp.

## Run on Linux

From this directory, install the dependencies in a Python environment and start the viewer.

```bash
python -m pip install 'mujoco>=3.5' feetech-servo-sdk pyserial
python run_step_redetect.py
# If more than one serial adapter is connected, select the LeaderArm explicitly.
python run_step_redetect.py --port /dev/ttyACM0
```

The same script runs on Windows with `--port COM3` or the WaveBoard's assigned port.

Put the LeaderArm in its default position and press **R** in the viewer to capture the current encoder readings. The viewer starts with this arm's recorded reference in `right_arm_reference.json` and saves subsequent captures to `right_arm_reference.local.json`. Each capture becomes active immediately. Keys **1–8** reverse individual channels and save those overrides locally.

## Encoder mapping

| Key | Channel | Bus ID | Joint | Direction |
| --- | --- | --- | --- | --- |
| 1 | A | 100 | Shoulder pitch | − |
| 2 | B | 3 | Shoulder yaw | − |
| 3 | C | 101 | Shoulder roll | + |
| 4 | D | 5 | Elbow flexion | + |
| 5 | E | 4 | Wrist yaw | + |
| 6 | F | 7 | Wrist pitch | − |
| 7 | G | 6 | Gripper | + |
| 8 | H | 8 | Forearm roll (wrist roll) | + |

Gripper travel spans **−7° fully open** to **+34° fully closed** relative to the saved encoder reference.
