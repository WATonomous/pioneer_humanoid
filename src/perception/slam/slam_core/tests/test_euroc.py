"""EuRoC loader on small fake EuRoC folders built here (no download): stereo depth, frames and timestamps."""
import os

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from slam_core.io.euroc import EuRoCDataset, load_groundtruth, load_imu, load_imu_noise, stereo_calibration  # noqa: E402
from slam_core.types.pose import from_tum, make_T, rot_to_quat  # noqa: E402

FX, CX, CY, SIZE = 450.0, 376.0, 240.0, (752, 480)
BASELINE = 0.11


def rot(axis, deg):
    return cv2.Rodrigues(np.radians(deg) * np.eye(3)[axis])[0]


def write_sensor(path, T_BS, camera=True):
    os.makedirs(path, exist_ok=True)
    lines = ["%YAML:1.0", "T_BS:", "  cols: 4", "  rows: 4", f"  data: {list(map(float, T_BS.ravel()))}"]
    if camera:
        lines += [f"resolution: {list(SIZE)}", "camera_model: pinhole", f"intrinsics: [{FX}, {FX}, {CX}, {CY}]",
                  "distortion_model: radial-tangential", "distortion_coefficients: [0.0, 0.0, 0.0, 0.0]"]
    else:       # EuRoC's own IMU values, as in its imu0/sensor.yaml
        lines += ["rate_hz: 200", "gyroscope_noise_density: 1.6968e-04", "gyroscope_random_walk: 1.9393e-05",
                  "accelerometer_noise_density: 2.0000e-3", "accelerometer_random_walk: 3.0000e-3"]
    with open(os.path.join(path, "sensor.yaml"), "w") as f:
        f.write("\n".join(lines) + "\n")


# A fake sequence folder: the two cameras (cam1 placed at T_c0_c1 from cam0), an IMU at the body origin, and optional
# images, IMU rows and ground truth rows
def fake_sequence(root, T_c0_c1, T_B_c0, images=(), imu_rows=(), gt_rows=()):
    mav = os.path.join(root, "mav0")
    write_sensor(os.path.join(mav, "cam0"), T_B_c0)
    write_sensor(os.path.join(mav, "cam1"), T_B_c0 @ T_c0_c1)
    write_sensor(os.path.join(mav, "imu0"), np.eye(4), camera=False)
    for cam, idx in (("cam0", 0), ("cam1", 1)):
        os.makedirs(os.path.join(mav, cam, "data"), exist_ok=True)
        with open(os.path.join(mav, cam, "data.csv"), "w") as f:
            f.write("#timestamp [ns],filename\n")
            for t, pair in images:
                cv2.imwrite(os.path.join(mav, cam, "data", f"{t}.png"), pair[idx])
                f.write(f"{t},{t}.png\n")
    with open(os.path.join(mav, "imu0", "data.csv"), "w") as f:
        f.write("#timestamp [ns],w_RS_S_x,w_RS_S_y,w_RS_S_z,a_RS_S_x,a_RS_S_y,a_RS_S_z\n")
        f.writelines(",".join(map(str, r)) + "\n" for r in imu_rows)
    os.makedirs(os.path.join(mav, "state_groundtruth_estimate0"), exist_ok=True)
    with open(os.path.join(mav, "state_groundtruth_estimate0", "data.csv"), "w") as f:
        f.write("#timestamp,p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z\n")
        f.writelines(",".join(map(str, r)) + "\n" for r in gt_rows)
    return root


# Roughly how EuRoC mounts its left camera on the body: turned 90 deg about z, plus a small tilt and offset
T_B_C0 = make_T(rot(2, 90) @ rot(0, 2), [-0.02, -0.06, 0.01])
# The right camera 11 cm to the right, slightly turned and offset, as a real (imperfect) stereo rig
T_C0_C1_REAL = make_T(rot(1, 0.5) @ rot(0, 0.3), [BASELINE, 0.002, -0.001])


def test_rectified_cameras_differ_only_by_the_baseline(tmp_path):
    # The point of rectification: after it, the right camera is the left one moved along x by the baseline and nothing
    # else, so a point sits on the same row in both images
    calib = stereo_calibration(fake_sequence(str(tmp_path), T_C0_C1_REAL, T_B_C0))
    T_B_c1 = T_B_C0 @ T_C0_C1_REAL
    X_B = np.random.default_rng(0).uniform(-3, 3, (20, 3)) + [0, 0, 5]
    for x in X_B:
        x_c0 = (np.linalg.inv(T_B_C0) @ np.append(x, 1))[:3]
        x_c1 = (np.linalg.inv(T_B_c1) @ np.append(x, 1))[:3]
        assert np.allclose(calib.R2 @ x_c1, calib.R1 @ x_c0 - [calib.baseline, 0, 0], atol=1e-9)
    assert calib.baseline == pytest.approx(np.linalg.norm(T_C0_C1_REAL[:3, 3]), rel=1e-6)


def test_rectified_camera_pose_matches_the_rectified_image(tmp_path):
    # T_B_cam (and so T_cam_imu and the ground truth) must describe the camera that actually took the rectified image.
    # Checked against OpenCV's own rectification map: a rectified pixel, sent out along its ray with T_B_cam and K and
    # projected into the raw left camera, must land on the raw pixel the map says it came from
    calib = stereo_calibration(fake_sequence(str(tmp_path), T_C0_C1_REAL, T_B_C0))
    K_raw = np.array([[FX, 0, CX], [0, FX, CY], [0, 0, 1]])
    lx, ly = calib.maps[:2]
    for u, v in [(100, 80), (376, 240), (650, 400), (200, 420)]:
        x_rect = 3.0 * np.linalg.inv(calib.K) @ [u, v, 1]
        x_B = calib.T_B_cam @ np.append(x_rect, 1)
        x_raw = K_raw @ (np.linalg.inv(T_B_C0) @ x_B)[:3]
        assert np.allclose(x_raw[:2] / x_raw[2], [lx[v, u], ly[v, u]], atol=0.01)


def test_groundtruth_and_T_cam_imu_agree(tmp_path):
    # Ground truth is the body (IMU) pose, quaternion w first. Turned into the rectified camera's pose, then moved by
    # T_cam_imu, it must land back on the body pose
    T_world_B = make_T(rot(2, 30) @ rot(0, -10), [1.0, -2.0, 0.5])
    qx, qy, qz, qw = rot_to_quat(T_world_B[:3, :3])
    t_ns = 1403636579763555584
    root = fake_sequence(str(tmp_path), T_C0_C1_REAL, T_B_C0, gt_rows=[(t_ns, 1.0, -2.0, 0.5, qw, qx, qy, qz)])
    gt = load_groundtruth(root)
    assert gt.shape == (1, 8) and gt[0, 0] == pytest.approx(t_ns * 1e-9, abs=1e-6)
    T_world_cam = from_tum(gt[0, 1:])
    assert np.allclose(T_world_cam @ stereo_calibration(root).T_cam_imu, T_world_B, atol=1e-9)


def test_imu_noise_values(tmp_path):
    n = load_imu_noise(fake_sequence(str(tmp_path), T_C0_C1_REAL, T_B_C0))
    assert (n.gyro_noise, n.accel_noise, n.gyro_random_walk, n.accel_random_walk) == (1.6968e-04, 2.0e-3, 1.9393e-05, 3.0e-3)


def test_imu_columns_and_units(tmp_path):
    rows = [(1403636579758555392 + 5_000_000 * k, 0.1 * k, -0.2, 0.3, 9.8, 0.01 * k, -0.4) for k in range(3)]
    stamp, gyro, accel = load_imu(fake_sequence(str(tmp_path), T_C0_C1_REAL, T_B_C0, imu_rows=rows))
    assert np.allclose(np.diff(stamp), 0.005, atol=1e-6)      # ns -> s, without losing the 5 ms steps
    assert np.allclose(gyro[2], [0.2, -0.2, 0.3]) and np.allclose(accel[2], [9.8, 0.02, -0.4])


# Left and right images of a textured wall facing the cameras at depth z (cameras parallel, no distortion)
def wall_images(z, seed=0):
    res = 0.004                                                 # m per texture pixel
    tex = np.random.default_rng(seed).integers(0, 256, (int(2.4 / res), int(4.0 / res))).astype(np.uint8)
    tex = cv2.GaussianBlur(tex, (0, 0), 1.0)
    u, v = np.meshgrid(np.arange(SIZE[0], dtype=np.float32), np.arange(SIZE[1], dtype=np.float32))
    my = ((v - CY) * z / FX + 1.2) / res

    def view(cam_x):
        return cv2.remap(tex, ((u - CX) * z / FX + cam_x + 2.0) / res, my, cv2.INTER_LINEAR)
    return view(0.0), view(BASELINE)


def test_stereo_depth_of_a_wall(tmp_path):
    z = 2.0                                                     # 24.75 px of disparity
    parallel = make_T(np.eye(3), [BASELINE, 0, 0])
    t_ns = 1403636579763555584
    ds = EuRoCDataset(fake_sequence(str(tmp_path), parallel, T_B_C0, images=[(t_ns, wall_images(z))]))
    assert len(ds) == 1
    f = ds[0]
    assert f.image.dtype == np.uint8 and f.stamp == pytest.approx(t_ns * 1e-9) and np.allclose(f.K, ds.K)
    centre = f.depth[100:380, 150:600]
    assert (centre > 0).mean() > 0.9                            # depth almost everywhere on the textured wall
    assert np.median(centre[centre > 0]) == pytest.approx(z, rel=0.02)
    assert np.all(f.depth[:, :50] == 0)                         # the left edge has no right-image match: no depth


def test_unpaired_images_are_dropped(tmp_path):
    parallel = make_T(np.eye(3), [BASELINE, 0, 0])
    pair = wall_images(2.0)
    root = fake_sequence(str(tmp_path), parallel, T_B_C0, images=[(1_000_000_000, pair), (1_050_000_000, pair)])
    with open(os.path.join(root, "mav0", "cam1", "data.csv"), "w") as f:    # right camera: the 2nd image 10 ms late
        f.write("#timestamp [ns],filename\n1000000000,1000000000.png\n1060000000,1050000000.png\n")
    assert [p[0] for p in EuRoCDataset(root).pairs] == pytest.approx([1.0])


def test_scaling_inflates_all_four_noise_terms(tmp_path):
    n = load_imu_noise(fake_sequence(str(tmp_path), T_C0_C1_REAL, T_B_C0))
    s = n.scaled(10)
    assert np.allclose([s.gyro_noise, s.accel_noise, s.gyro_random_walk, s.accel_random_walk],
                       [10 * n.gyro_noise, 10 * n.accel_noise, 10 * n.gyro_random_walk, 10 * n.accel_random_walk])
