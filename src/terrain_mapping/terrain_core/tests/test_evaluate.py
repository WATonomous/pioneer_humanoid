"""Tests for terrain_tools.evaluate and terrain_tools.synthetic_maps (TR-11)."""
import numpy as np
import pytest
import yaml

from terrain_tools.evaluate import DEFAULT_CONFIG, evaluate, main
from terrain_tools.synthetic_maps import GridMap, build_course_map, build_synthetic_suite, save_map_npz


@pytest.fixture(scope="module")
def course():
    return yaml.safe_load(DEFAULT_CONFIG.read_text())


def test_synthetic_suite_verdicts(course):
    suite = build_synthetic_suite(course)
    assert set(suite) == {
        "perfect_course",
        "floor_shifted_up",
        "fake_blob_on_floor",
        "hole_under_feet",
    }

    # 1. Perfect map passes every check
    res_perfect = evaluate(suite["perfect_course"], course)
    assert all(m["pass"] for m in res_perfect.values())

    # 2. Floor shifted up (+5 cm) fails height checks on floor, step, ramp, and box,
    # while under-feet coverage passes and ramp slope angle stays ~9 deg
    res_shift = evaluate(suite["floor_shifted_up"], course)
    assert res_shift["under_feet"]["pass"] is True
    assert res_shift["flat_floor"]["pass"] is False
    assert res_shift["step"]["pass"] is False
    assert res_shift["ramp"]["pass"] is False
    assert res_shift["obstacle_box"]["pass"] is False
    assert abs(res_shift["ramp"]["slope_error_deg"]) <= course["regions"]["ramp"]["slope_tolerance_deg"]

    # 3. Fake blob on floor fails only flat_floor (false obstacles)
    res_blob = evaluate(suite["fake_blob_on_floor"], course)
    assert res_blob["flat_floor"]["pass"] is False
    assert res_blob["flat_floor"]["false_obstacle_cells"] > 0
    assert res_blob["under_feet"]["pass"] is True
    assert res_blob["step"]["pass"] is True
    assert res_blob["ramp"]["pass"] is True
    assert res_blob["obstacle_box"]["pass"] is True

    # 4. Hole under feet fails only under_feet coverage
    res_hole = evaluate(suite["hole_under_feet"], course)
    assert res_hole["under_feet"]["pass"] is False
    assert res_hole["under_feet"]["coverage"] == 0.0
    assert res_hole["flat_floor"]["pass"] is True
    assert res_hole["step"]["pass"] is True
    assert res_hole["ramp"]["pass"] is True
    assert res_hole["obstacle_box"]["pass"] is True


def test_check_map_npz_load_and_evaluate(course, tmp_path):
    """Verify GridMap.load() converts grid_map index order, uses floor_z = camera_z - mount_height, and centers on map_centre."""
    gm = build_course_map(course)
    mount_h = float(course["course_metadata"]["camera_height_m"])
    # Convert from GridMap (row=+y_course, col=+x_course, floor=0) into check_map.py's raw grid_map odom export:
    # row 0 = +x_odom (forward), col 0 = +y_odom (left), and heights in odom (floor = -mount_h when camera_z = 0).
    raw_grid_map = (gm.z - mount_h)[::-1, :].astype(np.float32)

    npz_path = tmp_path / "elevation.npz"
    save_map_npz(
        str(npz_path),
        heights=raw_grid_map,
        resolution=gm.res,
        map_centre=[2.2, 0.0],
        frame="odom",
        camera_z=0.0,
    )

    loaded = GridMap.load(npz_path, mount_height=mount_h)
    assert loaded.frame == "odom"
    assert loaded.camera_height == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(loaded.map_centre, [0.0, 2.2])
    assert np.allclose(loaded.origin, [-2.0, -0.8])

    res = evaluate(loaded, course)
    assert all(m["pass"] for m in res.values())
    assert main([str(npz_path), "--strict"]) == 0

    # Shifted floor (+5 cm) at camera_z=0.0 must fail flat_floor with +5 cm error
    shifted_npz = tmp_path / "shifted.npz"
    save_map_npz(
        str(shifted_npz),
        heights=(gm.z + 0.05 - mount_h)[::-1, :].astype(np.float32),
        resolution=gm.res,
        map_centre=[2.2, 0.0],
        frame="odom",
        camera_z=0.0,
    )
    res_shifted = evaluate(GridMap.load(shifted_npz, mount_height=mount_h), course)
    assert res_shifted["flat_floor"]["pass"] is False
    assert res_shifted["flat_floor"]["mean_cm"] == pytest.approx(5.0, abs=0.1)

    # Floor-origin odom (camera_z = +1.64 m, floor at 0.0 m) must pass with 0 cm error (not +164 cm)
    floor_odom_npz = tmp_path / "floor_odom.npz"
    save_map_npz(
        str(floor_odom_npz),
        heights=gm.z[::-1, :].astype(np.float32),
        resolution=gm.res,
        map_centre=[2.2, 0.0],
        frame="odom",
        camera_z=mount_h,
    )
    res_floor_odom = evaluate(GridMap.load(floor_odom_npz, mount_height=mount_h), course)
    assert all(m["pass"] for m in res_floor_odom.values())
    assert res_floor_odom["flat_floor"]["mean_cm"] == pytest.approx(0.0, abs=0.1)
