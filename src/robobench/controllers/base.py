"""Base controller interface and actuator-mode adaptation utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import mujoco
import numpy as np

from robobench.registry.loader import LoadedRobot


@dataclass(frozen=True)
class ControllerSpec:
    id: str
    name: str
    family: str  # "analytical" | "rl"
    action_space: str  # "ee_pose" | "ee_pos" | "joint_pos" | "joint_torque" | "variable_impedance"
    notes: str = ""


class BaseController(ABC):
    """Common interface for all arm + hand controllers in robobench."""

    spec: ControllerSpec

    def __init__(self, robot: LoadedRobot) -> None:
        self.robot = robot
        self.model = robot.model
        self.data = robot.data
        self._is_position_actuated = self._detect_position_actuators()

    def _detect_position_actuators(self) -> np.ndarray:
        """Detect which arm actuators are position-servo vs direct-torque."""
        flags = []
        for aid in self.robot.arm_actuator_ids:
            # Position/general servo actuators have affine bias (biastype == mjBIAS_AFFINE)
            biastype = int(self.model.actuator_biastype[aid])
            flags.append(biastype == int(mujoco.mjtBias.mjBIAS_AFFINE))
        return np.array(flags, dtype=bool)

    def reset(self) -> None:
        """Reset any internal controller state between episodes."""

    @abstractmethod
    def compute_arm_ctrl(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray | None = None,
        stiffness_scale: float = 1.0,
    ) -> np.ndarray:
        """Compute arm actuator control vector for the current MuJoCo state."""

    def _qpos_arm(self) -> np.ndarray:
        qadr = [int(self.model.jnt_qposadr[j]) for j in self.robot.arm_joint_ids]
        return self.data.qpos[qadr].copy()

    def _qvel_arm(self) -> np.ndarray:
        return self.data.qvel[self.robot.arm_dof_ids].copy()

    def _ee_pos(self) -> np.ndarray:
        return self.data.xpos[self.robot.ee_body_id].copy()

    def _ee_jac(self) -> tuple[np.ndarray, np.ndarray]:
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, jacp, jacr, self.robot.ee_body_id)
        dofs = self.robot.arm_dof_ids
        return jacp[:, dofs], jacr[:, dofs]

    def _clip_arm_ctrl(self, ctrl: np.ndarray) -> np.ndarray:
        out = ctrl.copy()
        for idx, aid in enumerate(self.robot.arm_actuator_ids):
            if self.model.actuator_ctrllimited[aid]:
                lo, hi = self.model.actuator_ctrlrange[aid]
                out[idx] = np.clip(out[idx], lo, hi)
        return out

    def _apply_torque_or_position(
        self, q_des: np.ndarray, tau_des: np.ndarray
    ) -> np.ndarray:
        """Map desired joint target/torque to each actuator's native control input."""
        n = len(self.robot.arm_actuator_ids)
        ctrl = np.zeros(n)
        for i in range(n):
            if i < len(self._is_position_actuated) and self._is_position_actuated[i]:
                ctrl[i] = q_des[i] if i < len(q_des) else 0.0
            else:
                ctrl[i] = tau_des[i] if i < len(tau_des) else 0.0
        return self._clip_arm_ctrl(ctrl)
