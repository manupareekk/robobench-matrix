"""Controller registry and factory."""

from __future__ import annotations

from robobench.registry.loader import LoadedRobot

from .base import BaseController, ControllerSpec
from .hand_synergy import HandSynergyController
from .ik import DampedIKController
from .joint_pd import JointPDController
from .osc import OperationalSpaceController
from .variable_impedance import VariableImpedanceController

CONTROLLER_CLASSES: dict[str, type[BaseController]] = {
    "ik_dls": DampedIKController,
    "osc_pose": OperationalSpaceController,
    "joint_pd": JointPDController,
    "var_impedance": VariableImpedanceController,
}

CONTROLLERS: dict[str, ControllerSpec] = {
    k: cls.spec for k, cls in CONTROLLER_CLASSES.items()
}


def make_controller(controller_id: str, robot: LoadedRobot) -> BaseController:
    if controller_id not in CONTROLLER_CLASSES:
        raise KeyError(f"Unknown controller '{controller_id}'. Available: {sorted(CONTROLLER_CLASSES)}")
    return CONTROLLER_CLASSES[controller_id](robot)


__all__ = [
    "CONTROLLERS",
    "CONTROLLER_CLASSES",
    "BaseController",
    "ControllerSpec",
    "DampedIKController",
    "HandSynergyController",
    "JointPDController",
    "OperationalSpaceController",
    "VariableImpedanceController",
    "make_controller",
]
