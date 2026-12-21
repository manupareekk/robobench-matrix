"""Offscreen MuJoCo RGB + Depth camera observation wrapper for vision-based RL / IL sweeps."""

from __future__ import annotations

import mujoco
import numpy as np


class VisionRenderer:
    """Renders RGB and Depth frames from a compiled MuJoCo model."""

    def __init__(
        self,
        model: mujoco.MjModel,
        width: int = 84,
        height: int = 84,
        camera: str | int = -1,
    ) -> None:
        self.model = model
        self.width = width
        self.height = height
        self.camera = camera
        self._renderer = mujoco.Renderer(model, height=height, width=width)

    def render_rgb(self, data: mujoco.MjData) -> np.ndarray:
        self._renderer.disable_depth_rendering()
        self._renderer.update_scene(data, camera=self.camera)
        return self._renderer.render().copy()

    def render_depth(self, data: mujoco.MjData) -> np.ndarray:
        self._renderer.enable_depth_rendering()
        self._renderer.update_scene(data, camera=self.camera)
        depth = self._renderer.render().copy()
        self._renderer.disable_depth_rendering()
        return depth

    def close(self) -> None:
        self._renderer.close()
