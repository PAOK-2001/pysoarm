import time

import numpy as np
import pytest

TOLERANCE = 0.5


def test_connection(joint_driver):
    if not joint_driver._connected:
        pytest.skip("Could not connect to arm; skipping all tests")


def test_moveJ_and_read_back(joint_driver):
    drv = joint_driver
    drv.moveJ([0.0] * 5)
    time.sleep(1.0)
    positions = drv.get_joint_positions()
    assert positions is not None
    for i, pos in enumerate(positions):
        assert abs(pos - 0.0) <= TOLERANCE, f"Joint {i} out of tolerance: {pos:.4f} rad"


def test_moveJ_nonzero_and_read_back(joint_driver):
    drv = joint_driver
    target = [0.2, -0.1, 0.1, 0.0, 0.0]
    drv.moveJ(target)
    time.sleep(1.0)
    positions = drv.get_joint_positions()
    assert positions is not None
    for i, (pos, cmd) in enumerate(zip(positions, target, strict=True)):
        assert abs(pos - cmd) <= TOLERANCE, f"Joint {i} out of tolerance: got {pos:.4f}, expected {cmd:.4f}"
    drv.moveJ([0.0] * 5)
    time.sleep(1.0)


def test_get_state_joint_fields(joint_driver):
    drv = joint_driver
    state = drv.get_state()
    assert isinstance(state["joint_positions"], np.ndarray)
    assert len(state["joint_positions"]) == 5
    gripper = state["gripper_position"]
    assert isinstance(gripper, float)
    assert 0.0 <= gripper <= 1.0


def test_gripper_write_and_read_back(joint_driver):
    drv = joint_driver
    for target in (0.0, 1.0, 0.5):
        drv.move_gripper(target, speed=500, wait=True)
        time.sleep(1.0)
        actual = drv.get_gripper_position()
        assert actual is not None
        assert abs(actual - target) <= 0.05, f"Gripper out of tolerance: got {actual:.3f}, expected {target:.3f}"


# ---------------------------------------------------------------------------
# End-effector tests
# ---------------------------------------------------------------------------


def test_get_end_effector_pose_shape(ee_driver):
    drv = ee_driver
    drv.ee_filter.reset()
    drv.home(speed=500)
    time.sleep(1.0)
    pose = drv.get_end_effector_pose()
    assert pose is not None
    assert pose.shape == (6,)
    assert np.all(np.isfinite(pose))


def test_moveL_and_read_back(ee_driver):
    drv = ee_driver
    drv.ee_filter.reset()
    baseline = drv.get_end_effector_pose()
    assert baseline is not None

    target = baseline.copy()
    target[2] += 0.02  # +2 cm in Z

    drv.moveL(target.tolist(), gripper=0.5)
    time.sleep(1.0)

    drv.ee_filter.reset()
    actual = drv.get_end_effector_pose()
    assert actual is not None
    assert np.linalg.norm(actual[:3] - target[:3]) <= 0.02, (
        f"EE position error: {np.linalg.norm(actual[:3] - target[:3]):.4f} m"
    )


def test_get_state_ee_field(ee_driver):
    drv = ee_driver
    drv.ee_filter.reset()
    state = drv.get_state()
    ee_pose = state["end_effector_pose"]
    assert ee_pose is not None
    assert ee_pose.shape == (6,)
    assert np.all(np.isfinite(ee_pose))
