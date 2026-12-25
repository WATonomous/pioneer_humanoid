"""Predicts how far the camera turned between two frames from the gyro."""
import numpy as np
import cv2


class GyroPredictor:
    """stamp (N,) s, gyro (N, 3) rad/s in the IMU frame, R_cam_imu: rotation from the IMU to the camera frame."""

    def __init__(self, stamp, gyro, R_cam_imu, bias_gain=0.02):
        self.stamp, self.rate = np.asarray(stamp), np.asarray(gyro) @ np.asarray(R_cam_imu).T
        self.bias, self.bias_gain = np.zeros(3), bias_gain

    # Rotation of the camera at t1 seen from the camera at t0 (R_t0_t1), or None if the gyro doesn't cover it
    def between(self, t0, t1):
        if t0 < self.stamp[0] or t1 > self.stamp[-1] or t1 <= t0:
            return None
        i, j = np.searchsorted(self.stamp, t0, "right"), np.searchsorted(self.stamp, t1, "left")
        t = np.r_[t0, self.stamp[i:j], t1]
        w = np.stack([np.interp(t, self.stamp, self.rate[:, k]) for k in range(3)], axis=1) - self.bias
        R = np.eye(3)
        for a, b, dt in zip(w[:-1], w[1:], np.diff(t)):
            R = R @ cv2.Rodrigues((a + b) / 2 * dt)[0]
        return R

    # Learns the bias from a well tracked frame pair: R_seen is what the camera saw
    def learn(self, R_pred, R_seen, dt):
        err = cv2.Rodrigues(R_seen.T @ R_pred)[0].ravel() / dt
        if np.linalg.norm(err) < 0.3:       # more than that is a bad pose, not a bias
            self.bias += self.bias_gain * err
