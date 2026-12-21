"""Joint-space PD controller with Jacobian target mapping and gravity compensation."""

from __future__ import annotations

import numpy as np

from robobench.registry.loader import LoadedRobot

from .base import BaseController, ControllerSpec


class JointPDController(BaseController):
    spec = ControllerSpec(
        id="joint_pd",
        name="Joint-Space PD + Gravity Comp",
        family="analytical",
        action_space="joint_pos",
        notes="Simple joint-space PD baseline; fast and robust but less compliant in task space.",
    )

    def __init__(
        self,
        robot: LoadedRobot,
        kp: float = 100.0,
        kd: float = 16.0,
        ik_gain: float = 0.25,
    ) -> None:
        super().__init__(robot)
        self.kp = kp
        self.kd = kd
        self.ik_gain = ik_gain

    def compute_arm_ctrl(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray | None = None,
        stiffness_scale: float = 1.0,
    ) -> np.ndarray:
        q = self._qpos_arm()
        dq = self._qvel_arm()
        jp, _ = self._ee_jac()

        # Simple transpose-Jacobian joint step (pure joint-space baseline)
        pos_err = target_pos - self._ee_pos()
        dq_step = np.clip(self.ik_gain * (jp.T @ pos_err), -0.12, 0.12)
        q_des = q + dq_step

        tau_bias = self.data.qfrc_bias[self.robot.arm_dof_ids]
        tau_des = self.kp * stiffness_scale * (q_des - q) - self.kd * dq + tau_bias
        return self._apply_torque_or_position(q_des, tau_des)
