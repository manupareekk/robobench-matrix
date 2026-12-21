"""Variable Impedance Controller (VICES-style) in End-Effector Space."""

from __future__ import annotations

import numpy as np

from robobench.registry.loader import LoadedRobot

from .base import ControllerSpec
from .osc import OperationalSpaceController


class VariableImpedanceController(OperationalSpaceController):
    spec = ControllerSpec(
        id="var_impedance",
        name="Variable End-Effector Impedance",
        family="analytical",
        action_space="variable_impedance",
        notes="Adapts stiffness based on contact force / proximity; excels on peg-in-hole & contact tasks.",
    )

    def __init__(
        self,
        robot: LoadedRobot,
        kp_free: float = 220.0,
        kp_contact: float = 75.0,
        contact_force_thresh: float = 5.0,
    ) -> None:
        super().__init__(robot, kp_pos=kp_free, kd_pos=30.0)
        self.kp_free = kp_free
        self.kp_contact = kp_contact
        self.contact_force_thresh = contact_force_thresh

    def _estimate_contact_load(self) -> float:
        """Estimate external contact load on the robot from MuJoCo constraint forces."""
        if self.data.ncon == 0:
            return 0.0
        ext = self.data.cfrc_ext[self.robot.ee_body_id]
        return float(np.linalg.norm(ext[:3]))

    def compute_arm_ctrl(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray | None = None,
        stiffness_scale: float = 1.0,
    ) -> np.ndarray:
        contact_force = self._estimate_contact_load()
        # Smoothly soften stiffness under contact (compliant insertion / pushing)
        alpha = float(np.clip(contact_force / self.contact_force_thresh, 0.0, 1.0))
        effective_kp = (1.0 - alpha) * self.kp_free + alpha * self.kp_contact
        scale = (effective_kp / self.kp_free) * stiffness_scale
        return super().compute_arm_ctrl(target_pos, target_quat=target_quat, stiffness_scale=scale)
