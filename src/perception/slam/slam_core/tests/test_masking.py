"""Arm masking on a tiny made-up robot. No network, GPU or simulator needed."""
import numpy as np
import pytest

pytest.importorskip("cv2")

from slam_core.frontend.masking import RobotMask  # noqa: E402

K = np.array([[400.0, 0, 320], [0, 400, 240], [0, 0, 1]])
# camera at the root looking along +z; an arm box 1 m ahead that swings about the camera's y axis, and a mimic of it
URDF = """<robot name="r">
<link name="cam"><collision><geometry><box size="9 9 9"/></geometry></collision></link>
<link name="arm"><collision><origin xyz="0 0 1"/><geometry><box size="0.2 0.2 0.2"/></geometry></collision></link>
<link name="copy"><collision><origin xyz="0 0 1"/><geometry><box size="0.2 0.2 0.2"/></geometry></collision></link>
<joint name="swing" type="revolute"><parent link="cam"/><child link="arm"/><origin xyz="0 0 0"/><axis xyz="0 1 0"/></joint>
<joint name="follow" type="revolute"><parent link="cam"/><child link="copy"/><axis xyz="0 1 0"/>
<mimic joint="swing" multiplier="-1"/></joint></robot>"""


@pytest.fixture
def urdf(tmp_path):
    p = tmp_path / "r.urdf"
    p.write_text(URDF)
    return str(p)


def test_mask_covers_the_box_and_follows_the_joint(urdf):
    m = RobotMask(urdf, "cam", np.eye(4), margin_px=0)
    usable = m({"swing": 0.0}, K, (640, 480))
    ys, xs = np.nonzero(~usable)
    half = 400 * 0.1 / 0.9      # the box's front face
    assert abs(xs.min() - (320 - half)) <= 1 and abs(ys.max() - (240 + half)) <= 1
    usable = m({"swing": 0.3}, K, (640, 480))
    dx = int(400 * np.tan(0.3))
    assert usable[240, 320] and not usable[240, 320 + dx] and not usable[240, 320 - dx]     # the arm, and its mimic


def test_margin_grows_the_mask(urdf):
    a, b = (np.sum(~RobotMask(urdf, "cam", np.eye(4), margin_px=k)({"swing": 0.0}, K, (640, 480))) for k in (0, 10))
    assert b > a


def test_box_around_or_behind_the_camera(urdf):
    back = np.diag([-1.0, 1, -1, 1])
    assert RobotMask(urdf, "cam", back)({"swing": 0.0}, K, (640, 480)).all()        # behind: nothing masked
    inside = np.eye(4)
    inside[2, 3] = 1.0
    assert not RobotMask(urdf, "cam", inside)({"swing": 0.0}, K, (640, 480))[240, 320]


def test_missing_joint_and_bad_calibration_are_errors(urdf):
    with pytest.raises(KeyError):
        RobotMask(urdf, "cam", np.eye(4))({}, K, (640, 480))
    with pytest.raises(ValueError):
        RobotMask(urdf, "cam", np.diag([1.0, 1, 0.5, 1]))
