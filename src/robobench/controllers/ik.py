"""Damped Least-Squares (DLS) Jacobian Inverse Kinematics controller."""

from __future__ import annotations

import numpy as np

from robobench.registry.loader import LoadedRobot

from .base import BaseController, ControllerSpec


class DampedIKController(BaseController):
    spec = ControllerSpec(
        id="ik_dls",
        name="Damped Least-Squares IK",
        family="analytical",
        action_space="ee_pos",
        notes="Fast kinematic Jacobian-pseudoinverse tracker; strong on free-space reach/pick.",
    )

    def __init__(
        self,
        robot: LoadedRobot,
        damping: float = 0.08,
        step_gain: float = 0.35,
        max_dq: float = 0.15,
        kp_torque: float = 120.0,
        kd_torque: float = 18.0,
    ) -> None:
        super().__init__(robot)
        self.damping = damping
        self.step_gain = step_gain
        self.max_dq = max_dq
        self.kp_torque = kp_torque
        self.kd_torque = kd_torque

    def compute_arm_ctrl(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray | None = None,
        stiffness_scale: float = 1.0,
    ) -> np.ndarray:
        q = self._qpos_arm()
        dq_cur = self._qvel_arm()
        jp, _ = self._ee_jac()

        pos_err = target_pos - self._ee_pos()
        # Damped least-squares: dq = J^T (J J^T + lambda^2 I)^-1 e
        jjt = jp @ jp.T + (self.damping**2) * np.eye(3)
        dq = jp.T @ np.linalg.solve(jjt, self.step_gain * pos_err)

        # Nullspace posture bias toward home configuration
        home_q = np.array([self.robot.home_qpos[int(self.model.jnt_qposadr[j])] for j in self.robot.arm_joint_ids])
        j_pinv = jp.T @ np.linalg.inv(jjt)
        nullspace = np.eye(len(q)) - j_pinv @ jp
        dq = dq + 0.05 * (nullspace @ (home_q - q))

        dq = np.clip(dq, -self.max_dq, self.max_dq)
        q_des = q + dq

        # Torque fallback for torque-actuated models
        tau_bias = self.data.qfrc_bias[self.robot.arm_dof_ids]
        tau_des = (
            self.kp_torque * stiffness_scale * (q_des - q)
            - self.kd_torque * dq_cur
            + tau_bias
        )
        return self._apply_torque_or_position(q_des, tau_des)
