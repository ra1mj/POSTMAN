"""Regressions for the Luna Cartesian drag controller."""

from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.8.1")
pytest.importorskip("viser", minversion="1.1.1")

from postman.luna.control import PRECISION_WBC, anchor_target
from postman.luna.dds import Feedback, Limits
from postman.luna.drag import (
    DRAG_JOINT_RATE,
    TARGET_ACCELERATION,
    TARGET_SPEED,
    WAIST_SPEED,
    DragTeleop,
    DragView,
    advance_setpoints,
)
from postman.luna.model import (
    ACTION_SIZE,
    DT,
    GROUP_SLICES,
    HOME,
    LunaModel,
    default_urdf,
)
from postman.luna.mujoco_viewer import LunaView
from postman.luna.web import Jog


def test_drag_setpoints_brake_through_reversal():
    position = np.zeros((2, 3))
    velocity = np.zeros_like(position)
    for goal, steps in (([[.2, -.3, .4], [0., 0., 0.]], 20),
                        ([[-.1, .2, .1], [.1, .2, .3]], 150)):
        for _ in range(steps):
            before = velocity.copy()
            advance_setpoints(position, velocity, goal)
            assert np.linalg.norm(velocity, axis=1).max() <= TARGET_SPEED + 1e-10
            increment = np.linalg.norm(velocity - before, axis=1).max()
            assert increment <= TARGET_ACCELERATION * DT + 1e-10
    np.testing.assert_allclose(position, goal, atol=.0002)
    np.testing.assert_array_equal(velocity, np.zeros_like(velocity))


@pytest.fixture(scope="module")
def robot():
    urdf = default_urdf()
    if not urdf.is_file():
        pytest.skip("set POSTMAN_LUNA_URDF to the delivered Luna V3 680 model")
    return LunaModel(urdf)


def test_drag_waist_ignores_learned_residual(robot):
    policy = Mock(profile=PRECISION_WBC, return_value=np.ones((1, ACTION_SIZE)))
    limits = Limits(robot.bounds, DRAG_JOINT_RATE, np.zeros(3))
    control = DragTeleop(Mock(), robot, policy, limits, Mock())
    assert control.prepare_speed("waist") < control.prepare_speed("left_arm") == 100.
    assert control.prepare_speed("right_arm") == 100.
    control.anchor = anchor_target(robot, HOME[None])
    control.previous_target = HOME.copy()
    frame = Feedback(0, HOME, np.zeros(3), {})
    values = np.zeros(17)
    values[2] = .2
    jog = Jog(values, 1., 0)

    _, positive, _ = control.operator_targets(frame, jog)
    policy.return_value = -policy.return_value
    _, negative, _ = control.operator_targets(frame, jog)
    waist = GROUP_SLICES["waist"]
    arm = GROUP_SLICES["left_arm"]
    np.testing.assert_array_equal(positive[waist], negative[waist])
    assert np.max(np.abs(positive[waist] - HOME[waist])) <= WAIST_SPEED * DT
    assert np.linalg.norm(positive[arm] - negative[arm]) > 0.


def test_balance_task_penalizes_outward_whole_robot_com_motion(robot):
    policy = Mock(profile=PRECISION_WBC)
    limits = Limits(robot.bounds, DRAG_JOINT_RATE, np.zeros(3))
    control = DragTeleop(Mock(), robot, policy, limits, Mock())
    home = robot.center_of_mass(HOME)[0]
    normal, desired = control.balance_task(HOME)
    assert not normal.any() and not desired.any()

    q = HOME.copy()
    q[0] += .08
    normal, desired = control.balance_task(q)
    assert desired[0, 0] < 0.
    # The outward row must agree with the horizontal distance measured by MuJoCo FK.
    delta = np.eye(len(q))[0] * 1e-5
    before = np.linalg.norm((robot.center_of_mass(q)[0] - home)[:2])
    after = np.linalg.norm((robot.center_of_mass(q + delta)[0] - home)[:2])
    assert after > before
    assert (normal[0, 0] @ delta) > 0.


def test_reset_drops_old_drag_even_when_feedback_is_outside_joint_limits(robot):
    q = HOME.copy()
    q[7] = robot.bounds[7, 0] - 0.000009
    frame = Feedback(0, q, np.zeros(3), {}, np.array([.02, .01, .05]))
    view = DragView(MagicMock(), LunaView(robot.urdf), frame)
    view.owner = 1
    view.values[0] = .2
    view.request_reset()
    assert view.reset_requested.is_set() and view.jog().expires == 0.
    np.testing.assert_array_equal(view.jog().values, np.zeros(17))

    view.update(Feedback(1, HOME, np.zeros(3), {}), None, reset=True)
    assert not view.reset_requested.is_set() and view.message == "已回零"
    np.testing.assert_allclose(view.targets, robot.kinematics(HOME[None])[0][0])
