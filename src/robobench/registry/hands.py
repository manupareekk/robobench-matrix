"""Registry of open-source robot hands and grippers in MuJoCo MJCF format."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HandSpec:
    id: str
    name: str
    description_name: str  # robot_descriptions MJCF identifier
    actuated_dof: int
    fingers: int
    category: str  # "parallel_jaw" | "underactuated" | "dexterous"
    tier: str  # "canonical" | "extended"
    open_source_hardware: bool
    notes: str = ""


HANDS: dict[str, HandSpec] = {
    "robotiq_2f85": HandSpec(
        id="robotiq_2f85",
        name="Robotiq 2F-85 (v3)",
        description_name="robotiq_2f85_mj_description",
        actuated_dof=1,
        fingers=2,
        category="parallel_jaw",
        tier="canonical",
        open_source_hardware=False,
        notes="Industry-standard 85mm stroke parallel-jaw baseline.",
    ),
    "robotiq_2f85_v4": HandSpec(
        id="robotiq_2f85_v4",
        name="Robotiq 2F-85 (v4)",
        description_name="robotiq_2f85_v4_mj_description",
        actuated_dof=1,
        fingers=2,
        category="parallel_jaw",
        tier="extended",
        open_source_hardware=False,
        notes="Updated Menagerie v4 linkage model.",
    ),
    "allegro_hand": HandSpec(
        id="allegro_hand",
        name="Wonik Allegro Hand",
        description_name="allegro_hand_mj_description",
        actuated_dof=16,
        fingers=4,
        category="dexterous",
        tier="canonical",
        open_source_hardware=False,
        notes="Most widely benchmarked 4-finger 16-DoF dexterous hand.",
    ),
    "leap_hand": HandSpec(
        id="leap_hand",
        name="LEAP Hand (CMU)",
        description_name="leap_hand_mj_description",
        actuated_dof=16,
        fingers=4,
        category="dexterous",
        tier="canonical",
        open_source_hardware=True,
        notes="Open-source 3D-printed Dynamixel 16-DoF hand (~$2k BOM).",
    ),
    "shadow_hand": HandSpec(
        id="shadow_hand",
        name="Shadow Dexterous Hand E3M5",
        description_name="shadow_hand_mj_description",
        actuated_dof=20,
        fingers=5,
        category="dexterous",
        tier="canonical",
        open_source_hardware=False,
        notes="5-finger anthropomorphic 20-actuator (24-DoF) benchmark hand.",
    ),
    "shadow_dexee": HandSpec(
        id="shadow_dexee",
        name="Shadow DEX-EE",
        description_name="shadow_dexee_mj_description",
        actuated_dof=12,
        fingers=3,
        category="dexterous",
        tier="extended",
        open_source_hardware=False,
        notes="3-finger heavy-duty tendon-driven industrial dexterous hand.",
    ),
    "ability_hand": HandSpec(
        id="ability_hand",
        name="PSYONIC Ability Hand",
        description_name="ability_hand_mj_description",
        actuated_dof=6,
        fingers=5,
        category="underactuated",
        tier="canonical",
        open_source_hardware=False,
        notes="5-finger prosthetic/robotic hand with 6 actuators and touch sensors.",
    ),
    "aero_hand_open": HandSpec(
        id="aero_hand_open",
        name="Aero Hand Open",
        description_name="aero_hand_open_mj_description",
        actuated_dof=7,
        fingers=5,
        category="underactuated",
        tier="canonical",
        open_source_hardware=True,
        notes="Open-source tendon-driven 5-finger hand.",
    ),
}


def list_hands(category: str | None = None, tier: str | None = None) -> list[HandSpec]:
    hands = list(HANDS.values())
    if category is not None:
        hands = [h for h in hands if h.category == category]
    if tier is not None:
        hands = [h for h in hands if h.tier == tier]
    return hands
