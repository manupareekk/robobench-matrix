"""Task specification and standardized episode metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import mujoco
import numpy as np


@dataclass(frozen=True)
class TaskSpec:
    id: str
    name: str
    category: str  # "kinematic" | "contact" | "grasping" | "articulated" | "dexterous_hand"
    horizon_steps: int
    requires_hand: bool
    hand_only: bool = False
    difficulty: str = "medium"  # "easy" | "medium" | "hard"
    rl_steps_millions: float = 20.0  # Typical state-based RL budget for GPU-hour estimation
    notes: str = ""
    scene_builder: Callable[[mujoco.MjSpec, object], None] | None = None


@dataclass
class EpisodeMetrics:
    arm_id: str
    hand_id: str
    controller_id: str
    task_id: str
    seed: int
    success: bool
    final_error_m: float
    mean_reward: float
    steps_to_success: int
    energy_proxy: float
    ctrl_smoothness: float
    peak_contact_force_n: float
    wall_time_s: float

    def to_dict(self) -> dict:
        return {
            "arm_id": self.arm_id,
            "hand_id": self.hand_id,
            "controller_id": self.controller_id,
            "task_id": self.task_id,
            "seed": self.seed,
            "success": bool(self.success),
            "final_error_m": round(float(self.final_error_m), 5),
            "mean_reward": round(float(self.mean_reward), 5),
            "steps_to_success": int(self.steps_to_success),
            "energy_proxy": round(float(self.energy_proxy), 4),
            "ctrl_smoothness": round(float(self.ctrl_smoothness), 5),
            "peak_contact_force_n": round(float(self.peak_contact_force_n), 4),
            "wall_time_s": round(float(self.wall_time_s), 4),
        }
