"""ROS-free backend components for the WATO SLAM library.

IncrementalBackend is an incremental GTSAM (iSAM2) pose graph that takes keyframes, loop updates from the loop closure
detector (retractable, and checked against the rest of the graph) and, optionally, IMU data (preintegrated IMU factors
and gravity levelling). Feed the IMU either as a whole recording per add_keyframe call (replay) or live with add_imu.
ROS 2 message handling and node lifecycle belong in the ROS integration layer. Graph persistence is a future extension.
"""

from .incremental import ImuNotReadyError, IncrementalBackend

__all__ = ["ImuNotReadyError", "IncrementalBackend"]
