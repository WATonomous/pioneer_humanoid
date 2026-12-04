from dataclasses import dataclass

from .imu import read_imu, imu_between
import numpy as np
import gtsam
from slam_core.types.pose import quat_to_rot, rotation_angle

# IMU noise, from our Kalibr run's imu yaml (d455_imu_calibration/kalibr_output/imu-datad455_imu_kalibr_mono.yaml,
# update_rate 200 Hz). Those are Allan-variance values: a still IMU at constant temperature.
# Previously: OpenVINS rs_d455 values (gyro 2.05e-4, accel 2.08e-3, gyro RW 1.11e-5, accel RW 4.13e-4).

GYRO_NOISE_DENSITY = 4.16e-4   # rad/s/sqrt(Hz), as measured
ACCEL_NOISE_DENSITY = 1.60e-3   # m/s^2/sqrt(Hz), as measured
GYRO_RANDOM_WALK = 2.57e-6   # rad/s^2/sqrt(Hz), as measured

ACCEL_RANDOM_WALK = 1.41e-4   # m/s^3/sqrt(Hz), as measured

# Allan values come from a still IMU at constant temperature; on a moving robot the IMU is worse (vibration,
# temperature, calibration and timing errors), and the raw values made the IMU trust itself over good VO (PR #625:
# raw values worse than VO on data/run1). So the backend inflates ALL FOUR terms by this factor. Chosen on EuRoC by
# ATE (slam_tools/euroc_imu_sweep.py, tuned on MH_01-05 only): x1, 2, 5, 10, 20, 50 gave IMU/no-IMU error ratios of
# 0.95, 0.67, 0.45, 0.39, 0.41, 0.46; x10 also gave the best ratio on the held-out Vicon rooms (0.65). Previously
# only the accel random walk was inflated (x10), picked from one D455 run's end gap.
IMU_NOISE_SCALE = 10


# The four IMU noise terms of one sensor (continuous-time densities, as Kalibr and EuRoC's sensor.yaml give them)
@dataclass(frozen=True)
class ImuNoise:
    gyro_noise: float           # rad/s/sqrt(Hz)
    accel_noise: float          # m/s^2/sqrt(Hz)
    gyro_random_walk: float     # rad/s^2/sqrt(Hz)
    accel_random_walk: float    # m/s^3/sqrt(Hz)

    # All four terms times k. Allan-variance values come from a still IMU at constant temperature; on a moving robot
    # (vibration, temperature, calibration and timing errors) the usual practice is to inflate all four, ~5-20x
    def scaled(self, k):
        return ImuNoise(self.gyro_noise * k, self.accel_noise * k, self.gyro_random_walk * k, self.accel_random_walk * k)


D455_ALLAN = ImuNoise(GYRO_NOISE_DENSITY, ACCEL_NOISE_DENSITY, GYRO_RANDOM_WALK, ACCEL_RANDOM_WALK)   # as measured
D455_NOISE = D455_ALLAN.scaled(IMU_NOISE_SCALE)                                                     # as used

# Camera-IMU time offset (s): the backend shifts every IMU stamp by it, so a reading stamped s happened at camera time
# s + IMU_TIME_OFFSET. Kalibr's "timeshift cam0 to imu0" (results-imucam.txt) is defined by t_imu = t_cam + shift, so
# IMU_TIME_OFFSET = -shift. 0 for now: our Kalibr run's offset is "about -2.8 ms" but the result file with its sign is
# not in the repo, and on the four D455 office recordings +2.8 and -2.8 ms both change the end gap by at most 1 cm and
# 0.1 deg, in no consistent direction, so the data can't settle the sign either. Set it once the file is checked.
IMU_TIME_OFFSET = 0.0

INTEGRATION_SIGMA_SQ = 1e-8  # covariance added for integration error (a fudge term)
GRAVITY = 9.81               # m/s^2

# T_cam_imu: pose of the IMU in the left IR camera frame (p_ir1 = T_cam_imu @ p_imu), Kalibr convention.
# The one camera-IMU extrinsic every tool uses. Derived, not measured by Kalibr directly:
# T_infra1_color (factory, from /tf_static) x T_color_imu (Kalibr result).
# Source: d455_imu_calibration/kalibr_output/T_infra1_imu.yaml
# Not the factory value rosbag_reader writes to imu_extrinsics.txt (that one is ~3 mm and ~0.3 deg off).
T_CAM_IMU = np.array([
    [0.9999892768399253, -0.004148029012896373, 0.0020591407152132164, 0.02816988878101279],
    [0.004143765359911823, 0.9999892709290251, 0.0020705640504841225, -0.008068887543765038],
    [-0.0020677073823052936, -0.0020620092515342657, 0.9999957363429309, -0.014059076567611293],
    [0.0, 0.0, 0.0, 1.0],
])


def preintegrate(gyro_seg, accel_seg, dt, params, bias):
    pim = gtsam.PreintegratedImuMeasurements(params, bias)

    for n in range(len(dt)):
        pim.integrateMeasurement(accel_seg[n], gyro_seg[n], dt[n])

    return pim


def make_params(T_cam_imu, noise=D455_NOISE):
    params = gtsam.PreintegrationParams(np.array([0, GRAVITY, 0]))

    params.setGyroscopeCovariance(noise.gyro_noise**2 * np.eye(3))
    params.setAccelerometerCovariance(noise.accel_noise**2 * np.eye(3))
    params.setIntegrationCovariance(INTEGRATION_SIGMA_SQ * np.eye(3))

    params.setBodyPSensor(gtsam.Pose3(T_cam_imu))

    return params


if __name__ == "__main__":

    stamp, gyro, accel = read_imu("data/run1/imu.txt")
    keyframes = np.loadtxt("data/run1/keyframes.txt")
    params = make_params(T_CAM_IMU)
    bias = gtsam.imuBias.ConstantBias()
    preintegrate_error = []

    for k in range(len(keyframes)-1):
        gyro_seg, accel_seg, dt = imu_between(stamp, gyro, accel, keyframes[k, 2], keyframes[k+1, 2])
        pim = preintegrate(gyro_seg, accel_seg, dt, params, bias)

        R_imu = pim.deltaRij().matrix()
        R_vo = quat_to_rot(keyframes[k+1, 6:10])

        err = np.degrees(rotation_angle(R_vo.T @ R_imu))

        preintegrate_error.append(err)

    print("preintegration max error", max(preintegrate_error))
    print("preintegration median error", np.median(preintegrate_error))

    # Gravity-sign test: a still IMU for 1 s should predict no motion
    n = 200                                # number of samples in 1 second
    still_gyro = np.zeros((n, 3))
    still_accel = np.tile([0, -GRAVITY, 0], (n, 1))
    still_dt = np.full(n, 0.005)          # each sample's duration in seconds

    pim = preintegrate(still_gyro, still_accel, still_dt, params, bias)
    start = gtsam.NavState(gtsam.Pose3(), np.zeros(3))
    end = pim.predict(start, bias)

    print("still test position", end.position())
    print("still test velocity", end.velocity())
