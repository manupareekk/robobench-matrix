"""Operational Space Control (OSC) with gravity/Coriolis compensation."""

from __future__ import annotations

import mujoco
import numpy as np

from robobench.registry.loader import LoadedRobot

from .base import BaseController, ControllerSpec


class OperationalSpaceController(BaseController):
    spec = ControllerSpec(
        id="osc_pose",
        name="Operational Space Control (OSC)",
        family="analytical",
        action_space="ee_pose",
        notes="Task-space dynamics controller (Lambda-weighted) with gravity comp; strong on contact tasks.",
    )

    def __init__(
        self,
        robot: LoadedRobot,
        kp_pos: float = 180.0,
        kd_pos: float = 28.0,
        nullspace_kp: float = 12.0,
        nullspace_kd: float = 3.0,
        pos_equiv_step: float = 0.004,
    ) -> None:
        super().__init__(robot)
        self.kp_pos = kp_pos
        self.kd_pos = kd_pos
        self.nullspace_kp = nullspace_kp
        self.nullspace_kd = nullspace_kd
        self.pos_equiv_step = pos_equiv_step

    def compute_arm_ctrl(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray | None = None,
        stiffness_scale: float = 1.0,
    ) -> np.ndarray:
        q = self._qpos_arm()
        dq = self._qvel_arm()
        dofs = self.robot.arm_dof_ids
        jp, _ = self._ee_jac()

        # Full mass matrix M restricted to arm DoFs (handles MuJoCo 3.x and older signatures)
        m_full = np.zeros((self.model.nv, self.model.nv))
        if hasattr(self.data, "qM"):
            mujoco.mj_fullM(self.model, m_full, self.data.qM)
        else:
            mujoco.mj_fullM(self.model, self.data, m_full)
        m_arm = m_full[np.ix_(dofs, dofs)] + 1e-4 * np.eye(len(dofs))
        m_inv = np.linalg.inv(m_arm)

        # Task-space inertia matrix Lambda = (J M^-1 J^T)^-1
        mx_inv = jp @ m_inv @ jp.T + 1e-3 * np.eye(3)
        mx = np.linalg.inv(mx_inv)

        ee_pos = self._ee_pos()
        ee_vel = jp @ dq
        kp = self.kp_pos * stiffness_scale
        kd = self.kd_pos * np.sqrt(max(stiffness_scale, 0.1))

        # Desired task-space wrench
        f_task = mx @ (kp * (target_pos - ee_pos) - kd * ee_vel)
        tau_task = jp.T @ f_task

        # Dynamically consistent nullspace posture control
        j_bar = m_inv @ jp.T @ mx
        nullspace = np.eye(len(dofs)) - jp.T @ j_bar.T
        home_q = np.array([self.robot.home_qpos[int(self.model.jnt_qposadr[j])] for j in self.robot.arm_joint_ids])
        tau_null = nullspace @ (self.nullspace_kp * (home_q - q) - self.nullspace_kd * dq)

        tau_bias = self.data.qfrc_bias[dofs]
        tau_des = tau_task + tau_null + tau_bias

        # Equivalent compliant position setpoint for position-servo models
        ddq_des = m_inv @ (tau_task + tau_null)
        q_des = q + np.clip(self.pos_equiv_step * ddq_des, -0.18, 0.18)
        return self._apply_torque_or_position(q_des, tau_des)
