"""Auto-discovery and URDF->MJCF sanitization across all 209+ robot_descriptions models."""

from __future__ import annotations

import importlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
from robot_descriptions._descriptions import DESCRIPTIONS


@dataclass(frozen=True)
class DiscoveredModel:
    name: str
    format: str  # "mjcf" | "urdf"
    tags: tuple[str, ...]


def discover_all_models(
    tags: tuple[str, ...] | None = ("arm", "end_effector", "dual_arm", "mobile_manipulator", "humanoid"),
    include_urdf: bool = True,
) -> list[DiscoveredModel]:
    """Enumerate all open-source models available in robot_descriptions."""
    found: list[DiscoveredModel] = []
    for name, desc in sorted(DESCRIPTIONS.items()):
        if tags is not None and not any(t in desc.tags for t in tags):
            continue
        if desc.has_mjcf:
            found.append(DiscoveredModel(name=name, format="mjcf", tags=tuple(sorted(desc.tags))))
        elif include_urdf and desc.has_urdf:
            found.append(DiscoveredModel(name=name, format="urdf", tags=tuple(sorted(desc.tags))))
    return found


def load_and_sanitize_spec(description_name: str) -> mujoco.MjSpec:
    """Load an MJCF or URDF model and sanitize missing actuators/damping for MuJoCo contact sim."""
    desc = DESCRIPTIONS[description_name]
    mod = importlib.import_module(f"robot_descriptions.{description_name}")

    if desc.has_mjcf:
        spec = mujoco.MjSpec.from_file(str(mod.MJCF_PATH))
    elif desc.has_urdf:
        spec = mujoco.MjSpec.from_file(str(mod.URDF_PATH))
    else:
        raise ValueError(f"{description_name} has neither MJCF nor URDF")

    # Sanitize raw URDFs: add default position actuators if none are defined
    if len(list(spec.actuators)) == 0:
        for jnt in spec.joints:
            if jnt.type in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                if jnt.damping <= 0.0:
                    jnt.damping = 0.5
                act = spec.add_actuator()
                act.name = f"pos_{jnt.name}"
                act.target = jnt.name
                act.trntype = mujoco.mjtTrn.mjTRN_JOINT
                act.dyntype = mujoco.mjtDyn.mjDYN_NONE
                act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
                act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
                act.gainprm[0] = 80.0
                act.biasprm[1] = -80.0
                act.biasprm[2] = -8.0

    return spec


def audit_all_models(
    tags: tuple[str, ...] | None = ("arm", "end_effector"),
    include_urdf: bool = True,
    limit: int = 0,
    output_json: str | Path | None = None,
) -> list[dict]:
    """Audit open-source models for MuJoCo compilation readiness and actuator counts."""
    models = discover_all_models(tags=tags, include_urdf=include_urdf)
    if limit > 0:
        models = models[:limit]

    report: list[dict] = []
    for m in models:
        entry = asdict(m)
        try:
            spec = load_and_sanitize_spec(m.name)
            compiled = spec.compile()
            entry.update(
                {
                    "status": "ok",
                    "nq": int(compiled.nq),
                    "nv": int(compiled.nv),
                    "nu": int(compiled.nu),
                    "nbody": int(compiled.nbody),
                }
            )
        except Exception as exc:
            entry.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        report.append(entry)

    if output_json is not None:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
