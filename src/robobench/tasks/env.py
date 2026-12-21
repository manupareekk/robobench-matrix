"""Unified MuJoCo evaluation environment for any (arm, hand, controller, task) tuple."""

from __future__ import annotations

import time

import mujoco
import numpy as np

from robobench.controllers import HandSynergyController, make_controller
from robobench.registry import ARMS, HANDS, compose_arm_task_scene, load_spec
from robobench.registry.loader import _extract_robot_handles

from .base import EpisodeMetrics
from .manipulation import TASKS


class BenchmarkEnv:
    """Runs standardized episodes and collects cross-embodiment metrics."""

    def __init__(
        self,
        arm_id: str,
        hand_id: str,
        controller_id: str,
        task_id: str,
        control_substeps: int = 5,
    ) -> None:
        self.arm_id = arm_id
        self.hand_id = hand_id
        self.controller_id = controller_id
        self.task_id = task_id
        self.task = TASKS[task_id]
        self.control_substeps = control_substeps

        if self.task.hand_only:
            hand_spec = HANDS[hand_id]
            mj_spec = load_spec(hand_spec.description_name)
            if self.task.scene_builder is not None:
                self.task.scene_builder(mj_spec, hand_spec)
            model = mj_spec.compile()
            self.robot = _extract_robot_handles(model, arm_dof=0, ee_hints=("palm", "base", "wrist"))
            self.controller = None
        else:
            self.robot = compose_arm_task_scene(
                arm_id=arm_id,
                task_objects_fn=self.task.scene_builder,
                hand_id=None if hand_id == "builtin" else hand_id,
            )
            self.controller = make_controller(controller_id, self.robot)

        self.hand_controller = HandSynergyController(self.robot)
        self.model = self.robot.model
        self.data = self.robot.data
        self._target_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "rb_target")
        self._obj_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rb_obj")

    def run_episode(self, seed: int = 0) -> EpisodeMetrics:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)

        self.data.qpos[:] = self.robot.home_qpos
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        if self.controller is not None:
            self.controller.reset()

        # Sample a reproducible target offset within the robot's reachable zone
        base_target = (
            self.data.site_xpos[self._target_site_id].copy()
            if self._target_site_id != -1
            else self.data.xpos[self.robot.ee_body_id].copy()
        )
        if not self.task.hand_only:
            jitter = rng.uniform([-0.04, -0.06, -0.03], [0.04, 0.06, 0.05])
            if self.task_id in ("reach", "track_circle"):
                target = base_target + jitter
            else:
                target = base_target.copy()
        else:
            target = base_target.copy()

        rewards: list[float] = []
        energy = 0.0
        smoothness = 0.0
        peak_force = 0.0
        prev_ctrl = self.data.ctrl.copy()
        steps_to_success = self.task.horizon_steps
        achieved = False
        final_err = float("inf")

        for step in range(self.task.horizon_steps):
            frac = step / max(1, self.task.horizon_steps - 1)
            step_target, grasp_cmd = self._scripted_waypoint(target, step, frac)

            if self.controller is not None and len(self.robot.arm_actuator_ids) > 0:
                arm_ctrl = self.controller.compute_arm_ctrl(step_target)
                self.data.ctrl[self.robot.arm_actuator_ids] = arm_ctrl

            if len(self.robot.hand_actuator_ids) > 0:
                hand_ctrl = self.hand_controller.compute_hand_ctrl(grasp_cmd)
                self.data.ctrl[self.robot.hand_actuator_ids] = hand_ctrl

            smoothness += float(np.linalg.norm(self.data.ctrl - prev_ctrl))
            prev_ctrl = self.data.ctrl.copy()

            for _ in range(self.control_substeps):
                mujoco.mj_step(self.model, self.data)

            # Collect standardized physics metrics
            energy += float(np.sum(np.square(self.data.ctrl))) * self.model.opt.timestep * self.control_substeps
            if self.data.ncon > 0:
                f_ext = float(np.linalg.norm(self.data.cfrc_ext[self.robot.ee_body_id][:3]))
                peak_force = max(peak_force, f_ext)

            err, step_success = self._measure_task_progress(step_target)
            final_err = err
            rewards.append(float(np.exp(-5.0 * err)))
            if step_success and not achieved:
                achieved = True
                steps_to_success = step + 1

        wall_time = time.perf_counter() - t0
        return EpisodeMetrics(
            arm_id=self.arm_id,
            hand_id=self.hand_id,
            controller_id=self.controller_id,
            task_id=self.task_id,
            seed=seed,
            success=achieved,
            final_error_m=final_err,
            mean_reward=float(np.mean(rewards)) if rewards else 0.0,
            steps_to_success=steps_to_success,
            energy_proxy=energy,
            ctrl_smoothness=smoothness / max(1, self.task.horizon_steps),
            peak_contact_force_n=peak_force,
            wall_time_s=wall_time,
        )

    def _scripted_waypoint(
        self, target: np.ndarray, step: int, frac: float
    ) -> tuple[np.ndarray, float]:
        """Task-level phase waypoints so analytical controllers can be compared fairly."""
        if self.task_id == "reach":
            return target, 0.0

        if self.task_id == "track_circle":
            angle = 2.0 * np.pi * frac
            offset = np.array([0.0, 0.07 * np.cos(angle), 0.07 * np.sin(angle)])
            return target + offset, 0.0

        if self.task_id == "in_hand_reorient":
            # Oscillate finger closure to test object retention & manipulation
            grasp = 0.55 + 0.35 * np.sin(4.0 * np.pi * frac)
            return target, float(grasp)

        obj_pos = (
            self.data.xpos[self._obj_body_id].copy()
            if self._obj_body_id != -1
            else target.copy()
        )

        if self.task_id == "push_cube":
            if frac < 0.35:
                return obj_pos + np.array([-0.06, -0.04, 0.03]), 1.0
            return target, 1.0

        if self.task_id in ("lift_cube", "pick_place", "stack_cubes", "peg_insert"):
            if frac < 0.30:
                return obj_pos + np.array([0.0, 0.0, 0.08]), 0.0
            if frac < 0.50:
                return obj_pos + np.array([0.0, 0.0, 0.01]), 0.0
            if frac < 0.65:
                return obj_pos + np.array([0.0, 0.0, 0.01]), 1.0
            if frac < 0.85:
                return target + np.array([0.0, 0.0, 0.05]), 1.0
            return target, 0.0 if self.task_id != "lift_cube" else 1.0

        if self.task_id in ("drawer_open", "door_open"):
            if frac < 0.35:
                return target + np.array([0.08, 0.0, 0.0]), 0.0
            if frac < 0.55:
                return target + np.array([0.08, 0.0, 0.0]), 1.0
            return target, 1.0

        return target, 0.0

    def _measure_task_progress(self, step_target: np.ndarray) -> tuple[float, bool]:
        if self.task_id in ("reach", "track_circle"):
            err = float(np.linalg.norm(self.data.xpos[self.robot.ee_body_id] - step_target))
            return err, err < 0.05

        if self.task_id == "in_hand_reorient" and self._obj_body_id != -1:
            err = float(np.linalg.norm(self.data.xpos[self._obj_body_id] - step_target))
            return err, err < 0.08

        if self._obj_body_id != -1 and self._target_site_id != -1:
            target_pos = self.data.site_xpos[self._target_site_id]
            err = float(np.linalg.norm(self.data.xpos[self._obj_body_id] - target_pos))
            return err, err < 0.06

        # Articulated tasks (drawer / door)
        if self.task_id == "drawer_open":
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "rb_drawer_slide")
            if jid != -1:
                disp = float(self.data.qpos[self.model.jnt_qposadr[jid]])
                err = max(0.0, 0.12 - disp)
                return err, disp >= 0.08
        if self.task_id == "door_open":
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "rb_door_hinge")
            if jid != -1:
                ang = float(self.data.qpos[self.model.jnt_qposadr[jid]])
                err = max(0.0, 0.8 - ang)
                return err, ang >= 0.5

        err = float(np.linalg.norm(self.data.xpos[self.robot.ee_body_id] - step_target))
        return err, err < 0.06
