"""Extended 15-task suite (tool use, articulated, dexterous, bimanual, mobile) -> 25 tasks total."""

from __future__ import annotations

import mujoco

from .base import TaskSpec


def _table(mj_spec: mujoco.MjSpec, reach: float) -> float:
    dist = max(0.24, min(0.50, 0.55 * reach))
    body = mj_spec.worldbody.add_body()
    body.name = "rb_table"
    body.pos = [dist, 0.0, 0.15]
    geom = body.add_geom()
    geom.name = "rb_table_top"
    geom.type = mujoco.mjtGeom.mjGEOM_BOX
    geom.size = [0.24, 0.32, 0.15]
    geom.rgba = [0.72, 0.68, 0.62, 1.0]
    return dist


def _free_box(mj_spec: mujoco.MjSpec, name: str, pos: list[float], size: list[float], mass: float = 0.08, rgba=None) -> None:
    b = mj_spec.worldbody.add_body()
    b.name = name
    b.pos = pos
    j = b.add_joint()
    j.name = f"{name}_free"
    j.type = mujoco.mjtJoint.mjJNT_FREE
    g = b.add_geom()
    g.name = f"{name}_geom"
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = size
    g.mass = mass
    g.rgba = rgba or [0.85, 0.3, 0.2, 1.0]


def _target(mj_spec: mujoco.MjSpec, pos: list[float], radius: float = 0.03) -> None:
    s = mj_spec.worldbody.add_site()
    s.name = "rb_target"
    s.pos = pos
    s.size = [radius, radius, radius]
    s.rgba = [0.1, 0.85, 0.2, 0.6]


def build_turn_valve_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = _table(mj_spec, arm_spec.reach_m)
    v = mj_spec.worldbody.add_body()
    v.name = "rb_valve"
    v.pos = [dist, 0.0, 0.36]
    j = v.add_joint()
    j.name = "rb_valve_hinge"
    j.type = mujoco.mjtJoint.mjJNT_HINGE
    j.axis = [0.0, 0.0, 1.0]
    j.range = [0.0, 3.14]
    j.damping = 0.6
    for idx, size in enumerate(([0.07, 0.012, 0.012], [0.012, 0.07, 0.012])):
        g = v.add_geom()
        g.name = f"rb_valve_bar_{idx}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = size
        g.mass = 0.15
        g.rgba = [0.85, 0.2, 0.2, 1.0]
    _target(mj_spec, [dist, 0.06, 0.36])


def build_flip_switch_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = _table(mj_spec, arm_spec.reach_m)
    sw = mj_spec.worldbody.add_body()
    sw.name = "rb_switch"
    sw.pos = [dist, 0.0, 0.34]
    j = sw.add_joint()
    j.name = "rb_switch_hinge"
    j.type = mujoco.mjtJoint.mjJNT_HINGE
    j.axis = [0.0, 1.0, 0.0]
    j.range = [-0.8, 0.8]
    j.damping = 0.2
    g = sw.add_geom()
    g.name = "rb_switch_lever"
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.pos = [0.0, 0.0, 0.03]
    g.size = [0.01, 0.01, 0.035]
    g.mass = 0.05
    _target(mj_spec, [dist + 0.03, 0.0, 0.37])


def build_wipe_surface_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = _table(mj_spec, arm_spec.reach_m)
    _free_box(mj_spec, "rb_obj", [dist - 0.06, -0.08, 0.32], [0.04, 0.025, 0.015], rgba=[0.95, 0.85, 0.2, 1.0])
    _target(mj_spec, [dist + 0.06, 0.08, 0.32])


def build_pour_beads_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = _table(mj_spec, arm_spec.reach_m)
    _free_box(mj_spec, "rb_obj", [dist, -0.09, 0.35], [0.028, 0.028, 0.045], mass=0.12, rgba=[0.2, 0.65, 0.9, 1.0])
    _target(mj_spec, [dist, 0.09, 0.42])


def build_hammer_nail_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = _table(mj_spec, arm_spec.reach_m)
    _free_box(mj_spec, "rb_obj", [dist - 0.05, -0.07, 0.33], [0.08, 0.018, 0.018], mass=0.25, rgba=[0.4, 0.4, 0.45, 1.0])
    _target(mj_spec, [dist + 0.05, 0.06, 0.36])


def build_insert_key_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = _table(mj_spec, arm_spec.reach_m)
    _free_box(mj_spec, "rb_obj", [dist - 0.06, -0.06, 0.32], [0.035, 0.01, 0.008], mass=0.04, rgba=[0.85, 0.72, 0.2, 1.0])
    _target(mj_spec, [dist + 0.04, 0.04, 0.34], radius=0.015)


def build_unscrew_cap_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = _table(mj_spec, arm_spec.reach_m)
    cap = mj_spec.worldbody.add_body()
    cap.name = "rb_cap"
    cap.pos = [dist, 0.0, 0.38]
    j = cap.add_joint()
    j.name = "rb_cap_hinge"
    j.type = mujoco.mjtJoint.mjJNT_HINGE
    j.axis = [0.0, 0.0, 1.0]
    j.range = [0.0, 6.28]
    j.damping = 0.3
    g = cap.add_geom()
    g.name = "rb_cap_cyl"
    g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g.size = [0.025, 0.015, 0.0]
    g.mass = 0.04
    _target(mj_spec, [dist, 0.0, 0.41])


def build_cloth_fold_proxy_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = _table(mj_spec, arm_spec.reach_m)
    _free_box(mj_spec, "rb_obj", [dist - 0.06, 0.0, 0.31], [0.07, 0.07, 0.006], mass=0.05, rgba=[0.3, 0.7, 0.55, 1.0])
    _target(mj_spec, [dist + 0.06, 0.0, 0.32])


def build_sort_objects_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = _table(mj_spec, arm_spec.reach_m)
    _free_box(mj_spec, "rb_obj", [dist, -0.09, 0.33], [0.022, 0.022, 0.022], rgba=[0.9, 0.2, 0.2, 1.0])
    _free_box(mj_spec, "rb_obj_2", [dist, 0.0, 0.33], [0.022, 0.022, 0.022], rgba=[0.2, 0.3, 0.9, 1.0])
    _target(mj_spec, [dist, 0.11, 0.34])


def build_hang_mug_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = _table(mj_spec, arm_spec.reach_m)
    _free_box(mj_spec, "rb_obj", [dist - 0.06, -0.06, 0.34], [0.03, 0.03, 0.04], mass=0.12, rgba=[0.9, 0.9, 0.9, 1.0])
    _target(mj_spec, [dist + 0.04, 0.08, 0.48])


def build_bimanual_proxy_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = _table(mj_spec, arm_spec.reach_m)
    _free_box(mj_spec, "rb_obj", [dist, -0.10, 0.34], [0.09, 0.05, 0.02], mass=0.35, rgba=[0.5, 0.4, 0.8, 1.0])
    _target(mj_spec, [dist, 0.10, 0.46])


def build_in_hand_spin_scene(mj_spec: mujoco.MjSpec, _hand_spec) -> None:
    _free_box(mj_spec, "rb_obj", [0.0, 0.0, 0.14], [0.026, 0.026, 0.04], mass=0.06, rgba=[0.9, 0.5, 0.15, 1.0])
    _target(mj_spec, [0.0, 0.0, 0.14])


EXTENDED_TASKS: dict[str, TaskSpec] = {
    "turn_valve": TaskSpec(
        id="turn_valve",
        name="Rotary Valve Turning",
        category="articulated",
        horizon_steps=300,
        requires_hand=True,
        difficulty="medium",
        rl_steps_millions=35.0,
        notes="Continuous rotational torque application on a damped cross-valve.",
        scene_builder=build_turn_valve_scene,
    ),
    "flip_switch": TaskSpec(
        id="flip_switch",
        name="Toggle Switch Flip",
        category="articulated",
        horizon_steps=200,
        requires_hand=False,
        difficulty="easy",
        rl_steps_millions=12.0,
        notes="Fast precision contact impulse on a spring/damped lever.",
        scene_builder=build_flip_switch_scene,
    ),
    "wipe_surface": TaskSpec(
        id="wipe_surface",
        name="Compliant Surface Wiping",
        category="contact",
        horizon_steps=350,
        requires_hand=True,
        difficulty="medium",
        rl_steps_millions=30.0,
        notes="Sustained normal-force contact sliding across a tabletop.",
        scene_builder=build_wipe_surface_scene,
    ),
    "pour_beads": TaskSpec(
        id="pour_beads",
        name="Container Pouring",
        category="grasping",
        horizon_steps=350,
        requires_hand=True,
        difficulty="hard",
        rl_steps_millions=55.0,
        notes="Grasp, transport, and wrist-tilt pouring motion.",
        scene_builder=build_pour_beads_scene,
    ),
    "hammer_nail": TaskSpec(
        id="hammer_nail",
        name="Dynamic Tool Hammering",
        category="contact",
        horizon_steps=350,
        requires_hand=True,
        difficulty="hard",
        rl_steps_millions=65.0,
        notes="High-momentum tool swing and impact control (VICES / action-space classic).",
        scene_builder=build_hammer_nail_scene,
    ),
    "insert_key": TaskSpec(
        id="insert_key",
        name="Fine Key Insertion",
        category="contact",
        horizon_steps=350,
        requires_hand=True,
        difficulty="hard",
        rl_steps_millions=70.0,
        notes="Sub-centimeter alignment + compliant insertion; favors pinch grasps & impedance.",
        scene_builder=build_insert_key_scene,
    ),
    "unscrew_cap": TaskSpec(
        id="unscrew_cap",
        name="Bottle Cap Unscrewing",
        category="dexterous_hand",
        horizon_steps=350,
        requires_hand=True,
        difficulty="hard",
        rl_steps_millions=80.0,
        notes="Multi-finger twist & regrip; strongly favors dexterous hands over 2-jaw grippers.",
        scene_builder=build_unscrew_cap_scene,
    ),
    "cloth_fold_proxy": TaskSpec(
        id="cloth_fold_proxy",
        name="Flat Sheet Pick & Fold",
        category="grasping",
        horizon_steps=350,
        requires_hand=True,
        difficulty="hard",
        rl_steps_millions=60.0,
        notes="Thin-profile surface acquisition and flip/fold transport.",
        scene_builder=build_cloth_fold_proxy_scene,
    ),
    "sort_objects": TaskSpec(
        id="sort_objects",
        name="Multi-Object Sorting",
        category="grasping",
        horizon_steps=450,
        requires_hand=True,
        difficulty="hard",
        rl_steps_millions=75.0,
        notes="Multi-stage sequential pick-and-place across two tabletop objects.",
        scene_builder=build_sort_objects_scene,
    ),
    "hang_mug": TaskSpec(
        id="hang_mug",
        name="Mug Rack Hanging",
        category="grasping",
        horizon_steps=400,
        requires_hand=True,
        difficulty="hard",
        rl_steps_millions=65.0,
        notes="Constrained 6-DoF orientation placement (DexSuite Track 2 analog).",
        scene_builder=build_hang_mug_scene,
    ),
    "bimanual_handover": TaskSpec(
        id="bimanual_handover",
        name="Bimanual Object Handover",
        category="grasping",
        horizon_steps=400,
        requires_hand=True,
        difficulty="hard",
        rl_steps_millions=90.0,
        notes="Coordinated mid-air object transfer for dual-arm / humanoid modules.",
        scene_builder=build_bimanual_proxy_scene,
    ),
    "bimanual_lift_tray": TaskSpec(
        id="bimanual_lift_tray",
        name="Bimanual Tray Lift",
        category="grasping",
        horizon_steps=400,
        requires_hand=True,
        difficulty="hard",
        rl_steps_millions=85.0,
        notes="Synchronized heavy/wide object lift requiring level stabilization.",
        scene_builder=build_bimanual_proxy_scene,
    ),
    "mobile_fetch": TaskSpec(
        id="mobile_fetch",
        name="Mobile Base Fetch",
        category="grasping",
        horizon_steps=450,
        requires_hand=True,
        difficulty="hard",
        rl_steps_millions=95.0,
        notes="Whole-body reach + transport for mobile manipulators (Stretch 3, RBY1, TIAGo++).",
        scene_builder=build_bimanual_proxy_scene,
    ),
    "in_hand_spin": TaskSpec(
        id="in_hand_spin",
        name="In-Hand Cylinder Spin",
        category="dexterous_hand",
        horizon_steps=300,
        requires_hand=True,
        hand_only=True,
        difficulty="hard",
        rl_steps_millions=130.0,
        notes="Continuous finger gaiting to spin an elongated object without dropping.",
        scene_builder=build_in_hand_spin_scene,
    ),
    "in_hand_pinch_transfer": TaskSpec(
        id="in_hand_pinch_transfer",
        name="In-Hand Pinch Transfer",
        category="dexterous_hand",
        horizon_steps=300,
        requires_hand=True,
        hand_only=True,
        difficulty="hard",
        rl_steps_millions=140.0,
        notes="Precision fingertip transfer between thumb/index and middle/ring fingers.",
        scene_builder=build_in_hand_spin_scene,
    ),
}
