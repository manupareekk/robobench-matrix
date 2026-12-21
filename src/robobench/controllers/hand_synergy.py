"""Unified hand/gripper synergy controller working across 1-DoF grippers to 24-DoF dexterous hands."""

from __future__ import annotations

import numpy as np

from robobench.registry.loader import LoadedRobot


class HandSynergyController:
    """Maps a scalar grasp command in [0 (open), 1 (closed)] to any hand's actuator range."""

    def __init__(self, robot: LoadedRobot) -> None:
        self.robot = robot
        self.model = robot.model
        self.act_ids = robot.hand_actuator_ids

    def compute_hand_ctrl(self, grasp_cmd: float, mode: str = "power") -> np.ndarray:
        """Return actuator targets for all hand actuators.

        grasp_cmd: 0.0 = fully open, 1.0 = fully closed.
        mode: "power" closes all actuators; "pinch" closes primarily first 2 finger groups.
        """
        g = float(np.clip(grasp_cmd, 0.0, 1.0))
        n = len(self.act_ids)
        if n == 0:
            return np.zeros(0)

        out = np.zeros(n)
        for i, aid in enumerate(self.act_ids):
            if self.model.actuator_ctrllimited[aid]:
                lo, hi = self.model.actuator_ctrlrange[aid]
            else:
                lo, hi = -1.0, 1.0

            # In pinch mode on multi-fingered hands, actuate first half stronger
            local_g = g
            if mode == "pinch" and n > 2 and i >= n // 2:
                local_g = 0.25 * g

            # Interpolate between open (lo) and closed (hi)
            # Note: Panda finger actuator uses 0=closed, 255=open; handle heuristically via range
            if hi > 10.0 and lo >= 0.0:
                # e.g. Panda [0, 255] or Robotiq [0, 255]
                # Robotiq 2F-85: 0=open, 255=closed; Panda: 255=open, 0=closed
                name = (self.model.names[self.model.name_actuatoradr[aid] :].split(b"\x00", 1)[0]).decode("utf-8", "ignore").lower()
                if "actuator8" in name or "panda" in name:
                    out[i] = hi - local_g * (hi - lo)
                else:
                    out[i] = lo + local_g * (hi - lo)
            else:
                out[i] = lo + local_g * (hi - lo)
        return out
