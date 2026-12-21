"""Registry of integrated multi-module platforms (bimanual, mobile manipulators, humanoids)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModuleSpec:
    id: str
    name: str
    description_name: str
    category: str  # "dual_arm" | "mobile_manipulator" | "humanoid"
    notes: str = ""


MODULES: dict[str, ModuleSpec] = {
    "aloha": ModuleSpec(
        id="aloha",
        name="ALOHA Bimanual",
        description_name="aloha_mj_description",
        category="dual_arm",
        notes="Standard bimanual ViperX imitation-learning station.",
    ),
    "openarm_v1": ModuleSpec(
        id="openarm_v1",
        name="OpenArm v1 (Bimanual)",
        description_name="openarm_v1_mj_description",
        category="dual_arm",
        notes="Open-source 7-DoF bimanual manipulator.",
    ),
    "openarm_v2": ModuleSpec(
        id="openarm_v2",
        name="OpenArm v2 (Bimanual)",
        description_name="openarm_v2_mj_description",
        category="dual_arm",
        notes="Updated OpenArm bimanual platform.",
    ),
    "stretch_3": ModuleSpec(
        id="stretch_3",
        name="Hello Robot Stretch 3",
        description_name="stretch_3_mj_description",
        category="mobile_manipulator",
        notes="Compact telescoping mobile manipulator for home tasks.",
    ),
    "rby1": ModuleSpec(
        id="rby1",
        name="Rainbow Robotics RBY1",
        description_name="rby1_mj_description",
        category="mobile_manipulator",
        notes="Wheeled dual-arm torso mobile manipulator.",
    ),
    "tiago_pp": ModuleSpec(
        id="tiago_pp",
        name="PAL Robotics TIAGo++",
        description_name="tiago++_mj_description",
        category="mobile_manipulator",
        notes="Dual-arm wheeled mobile manipulator.",
    ),
    "unitree_g1": ModuleSpec(
        id="unitree_g1",
        name="Unitree G1",
        description_name="g1_mj_description",
        category="humanoid",
        notes="Compact humanoid with dexterous hand mounting options.",
    ),
    "unitree_h1_2": ModuleSpec(
        id="unitree_h1_2",
        name="Unitree H1-2",
        description_name="h1_2_mj_description",
        category="humanoid",
        notes="Full-size humanoid with 7-DoF arms.",
    ),
    "apollo": ModuleSpec(
        id="apollo",
        name="Apptronik Apollo",
        description_name="apollo_mj_description",
        category="humanoid",
        notes="Industrial humanoid manipulator.",
    ),
}


def list_modules(category: str | None = None) -> list[ModuleSpec]:
    mods = list(MODULES.values())
    if category is not None:
        mods = [m for m in mods if m.category == category]
    return mods
