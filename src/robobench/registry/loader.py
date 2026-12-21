"""Model loading and MuJoCo MjSpec scene composition utilities."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .arms import ARMS, ArmSpec
from .hands import HANDS, HandSpec
from .modules import MODULES, ModuleSpec


@dataclass
class LoadedRobot:
    model: mujoco.MjModel
    data: mujoco.MjData
    ee_body_id: int
    arm_joint_ids: np.ndarray
    arm_dof_ids: np.ndarray
    arm_actuator_ids: np.ndarray
    hand_actuator_ids: np.ndarray
    home_qpos: np.ndarray


def get_mjcf_path(description_name: str) -> Path:
    """Resolve and cache the MJCF XML path via robot_descriptions."""
    mod = importlib.import_module(f"robot_descriptions.{description_name}")
    return Path(mod.MJCF_PATH)


def load_spec(description_name: str) -> mujoco.MjSpec:
    """Load an editable MuJoCo MjSpec from robot_descriptions."""
    mjcf_path = get_mjcf_path(description_name)
    return mujoco.MjSpec.from_file(str(mjcf_path))


def _find_ee_body_id(model: mujoco.MjModel, hints: tuple[str, ...]) -> int:
    """Find the most likely end-effector body ID using hints or kinematic depth."""
    for hint in hints:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, hint)
        if bid != -1:
            return bid
        # Substring fallback
        for i in range(1, model.nbody):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or ""
            if hint.lower() in name.lower():
                return i

    # Fallback: pick the deepest actuated body in the kinematic tree
    best_body = max(1, model.nbody - 1)
    best_depth = -1
    for i in range(1, model.nbody):
        depth = 0
        cur = i
        while cur > 0:
            cur = int(model.body_parentid[cur])
            depth += 1
        if depth > best_depth:
            best_depth = depth
            best_body = i
    return best_body


def _classify_actuators(
    model: mujoco.MjModel, arm_dof: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split actuator IDs into arm actuators and hand/gripper actuators."""
    arm_acts: list[int] = []
    hand_acts: list[int] = []
    hand_keywords = ("finger", "gripper", "hand", "jaw", "thumb", "knuckle", "tendon", "ff", "mf", "rf", "lf", "th")
    for aid in range(model.nu):
        name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or "").lower()
        if any(kw in name for kw in hand_keywords):
            hand_acts.append(aid)
        elif len(arm_acts) < arm_dof:
            arm_acts.append(aid)
        else:
            hand_acts.append(aid)
    return np.array(arm_acts, dtype=int), np.array(hand_acts, dtype=int)


def _extract_robot_handles(
    model: mujoco.MjModel,
    arm_dof: int,
    ee_hints: tuple[str, ...] = (),
) -> LoadedRobot:
    """Inspect a compiled MuJoCo model and extract arm/hand handles + safe home pose."""
    data = mujoco.MjData(model)

    # Use "home" keyframe if provided by the MJCF
    home_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if home_key != -1:
        mujoco.mj_resetDataKeyframe(model, data, home_key)
    else:
        mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    ee_body_id = _find_ee_body_id(model, ee_hints)
    arm_acts, hand_acts = _classify_actuators(model, arm_dof)

    # Map arm actuators to their driven joints / velocity DoFs
    arm_jids: list[int] = []
    arm_dofs: list[int] = []
    for aid in arm_acts:
        trntype = model.actuator_trntype[aid]
        if trntype == mujoco.mjtTrn.mjTRN_JOINT:
            jid = int(model.actuator_trnid[aid, 0])
            if jid >= 0 and jid not in arm_jids:
                arm_jids.append(jid)
                arm_dofs.append(int(model.jnt_dofadr[jid]))

    # Fallback if actuators are tendon-driven or missing
    if not arm_jids:
        for jid in range(model.njnt):
            if model.jnt_type[jid] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                arm_jids.append(jid)
                arm_dofs.append(int(model.jnt_dofadr[jid]))
                if len(arm_jids) >= arm_dof:
                    break

    return LoadedRobot(
        model=model,
        data=data,
        ee_body_id=ee_body_id,
        arm_joint_ids=np.array(arm_jids, dtype=int),
        arm_dof_ids=np.array(arm_dofs, dtype=int),
        arm_actuator_ids=arm_acts,
        hand_actuator_ids=hand_acts,
        home_qpos=data.qpos.copy(),
    )


def load_arm(arm_id: str) -> LoadedRobot:
    """Load an open-source arm from the registry into MuJoCo."""
    spec: ArmSpec = ARMS[arm_id]
    mj_spec = load_spec(spec.description_name)
    model = mj_spec.compile()
    return _extract_robot_handles(model, arm_dof=spec.dof, ee_hints=spec.ee_body_hints)


def load_hand(hand_id: str) -> LoadedRobot:
    """Load a standalone open-source hand/gripper from the registry into MuJoCo."""
    spec: HandSpec = HANDS[hand_id]
    mj_spec = load_spec(spec.description_name)
    model = mj_spec.compile()
    return _extract_robot_handles(model, arm_dof=0, ee_hints=("palm", "base", "wrist"))


def load_module(module_id: str) -> LoadedRobot:
    """Load an integrated dual-arm, mobile-manipulator, or humanoid module."""
    spec: ModuleSpec = MODULES[module_id]
    mj_spec = load_spec(spec.description_name)
    model = mj_spec.compile()
    return _extract_robot_handles(model, arm_dof=min(14, model.nu))


def compose_arm_task_scene(
    arm_id: str,
    task_objects_fn=None,
    hand_id: str | None = None,
) -> LoadedRobot:
    """Compile an arm (+ optional attached hand + task props) into a single MuJoCo model.

    Uses MuJoCo 3.x MjSpec so task props (table, target sites, cubes, drawers, etc.)
    and optional external hands can be attached cleanly without fragile XML string hacking.
    """
    arm_spec = ARMS[arm_id]
    mj_spec = load_spec(arm_spec.description_name)

    # Optionally attach an external hand if requested and arm doesn't already have one built in
    if hand_id is not None and hand_id != "builtin":
        hand_spec = HANDS[hand_id]
        hand_mj_spec = load_spec(hand_spec.description_name)
        attach_body = _find_spec_body(mj_spec, arm_spec.ee_body_hints)
        if attach_body is not None:
            frame = attach_body.add_frame()
            frame.pos = [0.0, 0.0, 0.05]
            mj_spec.attach(hand_mj_spec, prefix=f"{hand_id}_", frame=frame)

    # Inject task objects (ground plane, table, manipulanda, target sites)
    if task_objects_fn is not None:
        task_objects_fn(mj_spec, arm_spec)

    model = mj_spec.compile()
    return _extract_robot_handles(model, arm_dof=arm_spec.dof, ee_hints=arm_spec.ee_body_hints)


def _find_spec_body(mj_spec: mujoco.MjSpec, hints: tuple[str, ...]):
    """Find a body inside an MjSpec matching ee_body_hints."""
    bodies = list(mj_spec.bodies)
    for hint in hints:
        for b in bodies:
            if b.name == hint:
                return b
        for b in bodies:
            if hint.lower() in (b.name or "").lower():
                return b
    return bodies[-1] if len(bodies) > 1 else None
