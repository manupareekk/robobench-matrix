"""Open-source robot arm, hand, and multi-module platform registry."""

from .arms import ARMS, ArmSpec, list_arms
from .autodiscover import DiscoveredModel, audit_all_models, discover_all_models, load_and_sanitize_spec
from .hands import HANDS, HandSpec, list_hands
from .loader import (
    LoadedRobot,
    compose_arm_task_scene,
    get_mjcf_path,
    load_arm,
    load_hand,
    load_module,
    load_spec,
)
from .modules import MODULES, ModuleSpec, list_modules

__all__ = [
    "ARMS",
    "HANDS",
    "MODULES",
    "ArmSpec",
    "DiscoveredModel",
    "HandSpec",
    "LoadedRobot",
    "ModuleSpec",
    "audit_all_models",
    "compose_arm_task_scene",
    "discover_all_models",
    "get_mjcf_path",
    "list_arms",
    "list_hands",
    "list_modules",
    "load_and_sanitize_spec",
    "load_arm",
    "load_hand",
    "load_module",
    "load_spec",
]
