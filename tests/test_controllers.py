"""Controller tests against real MuJoCo arm models."""

import numpy as np
import pytest

from robobench.controllers import CONTROLLERS, make_controller
from robobench.registry import load_arm


@pytest.mark.parametrize("controller_id", list(CONTROLLERS.keys()))
def test_controller_produces_finite_ctrl(controller_id: str):
    robot = load_arm("panda")
    ctrl = make_controller(controller_id, robot)
    ee_pos = robot.data.xpos[robot.ee_body_id].copy()
    target = ee_pos + np.array([0.05, 0.05, 0.02])
    u = ctrl.compute_arm_ctrl(target)
    assert u.shape == (len(robot.arm_actuator_ids),)
    assert np.all(np.isfinite(u))
