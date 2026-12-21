"""Canonical manipulation task suite built programmatically with MuJoCo MjSpec."""

from __future__ import annotations

import mujoco

from .base import TaskSpec


def _add_table(mj_spec: mujoco.MjSpec, reach: float) -> None:
    """Add a simple workspace table sized relative to the arm's reach."""
    dist = max(0.24, min(0.50, 0.55 * reach))
    body = mj_spec.worldbody.add_body()
    body.name = "rb_table"
    body.pos = [dist, 0.0, 0.15]
    geom = body.add_geom()
    geom.name = "rb_table_top"
    geom.type = mujoco.mjtGeom.mjGEOM_BOX
    geom.size = [0.22, 0.30, 0.15]
    geom.rgba = [0.72, 0.68, 0.62, 1.0]
    geom.friction = [0.8, 0.01, 0.001]


def _add_free_cube(
    mj_spec: mujoco.MjSpec,
    name: str,
    pos: list[float],
    half_size: float = 0.025,
    rgba: list[float] | None = None,
) -> None:
    body = mj_spec.worldbody.add_body()
    body.name = name
    body.pos = pos
    jnt = body.add_joint()
    jnt.name = f"{name}_free"
    jnt.type = mujoco.mjtJoint.mjJNT_FREE
    geom = body.add_geom()
    geom.name = f"{name}_geom"
    geom.type = mujoco.mjtGeom.mjGEOM_BOX
    geom.size = [half_size, half_size, half_size]
    geom.mass = 0.08
    geom.rgba = rgba or [0.85, 0.25, 0.2, 1.0]
    geom.friction = [1.0, 0.02, 0.002]


def _add_target_site(mj_spec: mujoco.MjSpec, pos: list[float], radius: float = 0.03) -> None:
    site = mj_spec.worldbody.add_site()
    site.name = "rb_target"
    site.pos = pos
    site.size = [radius, radius, radius]
    site.rgba = [0.1, 0.85, 0.2, 0.6]


def build_reach_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = max(0.22, min(0.48, 0.52 * arm_spec.reach_m))
    _add_target_site(mj_spec, [dist, 0.08, 0.42])


def build_track_circle_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = max(0.22, min(0.48, 0.52 * arm_spec.reach_m))
    _add_target_site(mj_spec, [dist, 0.0, 0.42])


def build_push_cube_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = max(0.24, min(0.50, 0.55 * arm_spec.reach_m))
    _add_table(mj_spec, arm_spec.reach_m)
    _add_free_cube(mj_spec, "rb_obj", [dist - 0.04, -0.05, 0.33])
    _add_target_site(mj_spec, [dist + 0.06, 0.07, 0.33])


def build_lift_cube_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = max(0.24, min(0.50, 0.55 * arm_spec.reach_m))
    _add_table(mj_spec, arm_spec.reach_m)
    _add_free_cube(mj_spec, "rb_obj", [dist, 0.0, 0.33])
    _add_target_site(mj_spec, [dist, 0.0, 0.48])


def build_pick_place_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = max(0.24, min(0.50, 0.55 * arm_spec.reach_m))
    _add_table(mj_spec, arm_spec.reach_m)
    _add_free_cube(mj_spec, "rb_obj", [dist, -0.08, 0.33])
    _add_target_site(mj_spec, [dist, 0.09, 0.35])


def build_stack_cubes_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = max(0.24, min(0.50, 0.55 * arm_spec.reach_m))
    _add_table(mj_spec, arm_spec.reach_m)
    _add_free_cube(mj_spec, "rb_obj", [dist, -0.08, 0.33], rgba=[0.85, 0.25, 0.2, 1.0])
    _add_free_cube(mj_spec, "rb_base_cube", [dist, 0.08, 0.33], rgba=[0.2, 0.45, 0.85, 1.0])
    _add_target_site(mj_spec, [dist, 0.08, 0.38])


def build_peg_insert_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = max(0.24, min(0.50, 0.55 * arm_spec.reach_m))
    _add_table(mj_spec, arm_spec.reach_m)
    # Socket walls around a 6cm target cavity
    socket = mj_spec.worldbody.add_body()
    socket.name = "rb_socket"
    socket.pos = [dist, 0.0, 0.33]
    for idx, (dx, dy, sx, sy) in enumerate(
        [
            (0.04, 0.0, 0.01, 0.05),
            (-0.04, 0.0, 0.01, 0.05),
            (0.0, 0.04, 0.05, 0.01),
            (0.0, -0.04, 0.05, 0.01),
        ]
    ):
        g = socket.add_geom()
        g.name = f"rb_socket_wall_{idx}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = [dx, dy, 0.0]
        g.size = [sx, sy, 0.03]
        g.rgba = [0.35, 0.35, 0.4, 1.0]
    _add_free_cube(mj_spec, "rb_obj", [dist - 0.08, -0.08, 0.33], half_size=0.022)
    _add_target_site(mj_spec, [dist, 0.0, 0.33])


def build_drawer_open_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = max(0.26, min(0.52, 0.58 * arm_spec.reach_m))
    _add_table(mj_spec, arm_spec.reach_m)
    drawer = mj_spec.worldbody.add_body()
    drawer.name = "rb_drawer"
    drawer.pos = [dist + 0.08, 0.0, 0.36]
    jnt = drawer.add_joint()
    jnt.name = "rb_drawer_slide"
    jnt.type = mujoco.mjtJoint.mjJNT_SLIDE
    jnt.axis = [-1.0, 0.0, 0.0]
    jnt.range = [0.0, 0.16]
    jnt.damping = 2.0
    g = drawer.add_geom()
    g.name = "rb_drawer_box"
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = [0.07, 0.08, 0.045]
    g.mass = 0.4
    g.rgba = [0.55, 0.38, 0.25, 1.0]
    _add_target_site(mj_spec, [dist - 0.04, 0.0, 0.36])


def build_door_open_scene(mj_spec: mujoco.MjSpec, arm_spec) -> None:
    dist = max(0.26, min(0.52, 0.58 * arm_spec.reach_m))
    _add_table(mj_spec, arm_spec.reach_m)
    door = mj_spec.worldbody.add_body()
    door.name = "rb_door"
    door.pos = [dist + 0.06, -0.09, 0.39]
    jnt = door.add_joint()
    jnt.name = "rb_door_hinge"
    jnt.type = mujoco.mjtJoint.mjJNT_HINGE
    jnt.axis = [0.0, 0.0, 1.0]
    jnt.range = [0.0, 1.57]
    jnt.damping = 1.0
    g = door.add_geom()
    g.name = "rb_door_panel"
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.pos = [0.0, 0.08, 0.0]
    g.size = [0.015, 0.08, 0.08]
    g.mass = 0.35
    g.rgba = [0.45, 0.55, 0.65, 1.0]
    _add_target_site(mj_spec, [dist - 0.02, 0.02, 0.39])


def build_in_hand_reorient_scene(mj_spec: mujoco.MjSpec, _hand_spec) -> None:
    _add_free_cube(mj_spec, "rb_obj", [0.0, 0.0, 0.14], half_size=0.028)
    _add_target_site(mj_spec, [0.0, 0.0, 0.14])


TASKS: dict[str, TaskSpec] = {
    "reach": TaskSpec(
        id="reach",
        name="3D Workspace Reach",
        category="kinematic",
        horizon_steps=200,
        requires_hand=False,
        difficulty="easy",
        rl_steps_millions=5.0,
        notes="Free-space end-effector positioning; isolates kinematics & controller tracking.",
        scene_builder=build_reach_scene,
    ),
    "track_circle": TaskSpec(
        id="track_circle",
        name="Dynamic Circle Tracking",
        category="kinematic",
        horizon_steps=250,
        requires_hand=False,
        difficulty="easy",
        rl_steps_millions=8.0,
        notes="Continuous moving-target tracking; highlights controller bandwidth & smoothness.",
        scene_builder=build_track_circle_scene,
    ),
    "push_cube": TaskSpec(
        id="push_cube",
        name="Tabletop Cube Push",
        category="contact",
        horizon_steps=300,
        requires_hand=False,
        difficulty="medium",
        rl_steps_millions=15.0,
        notes="Non-prehensile contact pushing; tests force compliance and surface sliding.",
        scene_builder=build_push_cube_scene,
    ),
    "lift_cube": TaskSpec(
        id="lift_cube",
        name="Cube Grasp & Lift",
        category="grasping",
        horizon_steps=300,
        requires_hand=True,
        difficulty="medium",
        rl_steps_millions=25.0,
        notes="Approach, grasp, and lift 5cm cube off tabletop.",
        scene_builder=build_lift_cube_scene,
    ),
    "pick_place": TaskSpec(
        id="pick_place",
        name="Pick and Place",
        category="grasping",
        horizon_steps=350,
        requires_hand=True,
        difficulty="medium",
        rl_steps_millions=35.0,
        notes="Grasp cube, transport across workspace, and release at target.",
        scene_builder=build_pick_place_scene,
    ),
    "stack_cubes": TaskSpec(
        id="stack_cubes",
        name="Two-Cube Stacking",
        category="grasping",
        horizon_steps=400,
        requires_hand=True,
        difficulty="hard",
        rl_steps_millions=50.0,
        notes="Precision grasp and stable vertical placement onto a second cube.",
        scene_builder=build_stack_cubes_scene,
    ),
    "peg_insert": TaskSpec(
        id="peg_insert",
        name="Compliant Peg-in-Hole",
        category="contact",
        horizon_steps=350,
        requires_hand=True,
        difficulty="hard",
        rl_steps_millions=60.0,
        notes="Tight-tolerance contact insertion; strongly separates variable impedance / OSC vs stiff IK.",
        scene_builder=build_peg_insert_scene,
    ),
    "drawer_open": TaskSpec(
        id="drawer_open",
        name="Prismatic Drawer Open",
        category="articulated",
        horizon_steps=300,
        requires_hand=True,
        difficulty="medium",
        rl_steps_millions=30.0,
        notes="Constrained linear pull on a damped sliding drawer.",
        scene_builder=build_drawer_open_scene,
    ),
    "door_open": TaskSpec(
        id="door_open",
        name="Revolute Door Open",
        category="articulated",
        horizon_steps=300,
        requires_hand=True,
        difficulty="medium",
        rl_steps_millions=35.0,
        notes="Constrained circular arc pull on a hinged cabinet door.",
        scene_builder=build_door_open_scene,
    ),
    "in_hand_reorient": TaskSpec(
        id="in_hand_reorient",
        name="In-Hand Cube Reorientation",
        category="dexterous_hand",
        horizon_steps=300,
        requires_hand=True,
        hand_only=True,
        difficulty="hard",
        rl_steps_millions=120.0,
        notes="Standalone hand benchmark comparing parallel-jaw vs underactuated vs 16-24 DoF dexterous hands.",
        scene_builder=build_in_hand_reorient_scene,
    ),
}

from .extended import EXTENDED_TASKS  # noqa: E402

TASKS.update(EXTENDED_TASKS)


def list_tasks(category: str | None = None) -> list[TaskSpec]:
    tasks = list(TASKS.values())
    if category is not None:
        tasks = [t for t in tasks if t.category == category]
    return tasks
