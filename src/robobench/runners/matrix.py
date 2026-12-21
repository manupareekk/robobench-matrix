"""Experiment matrix planner (factored vs Cartesian), GPU-hour estimator, and JSONL resume store."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import yaml

from robobench.controllers import CONTROLLERS
from robobench.registry import ARMS, HANDS, discover_all_models
from robobench.tasks import TASKS


@dataclass(frozen=True)
class MatrixCell:
    arm_id: str
    hand_id: str
    controller_id: str
    task_id: str
    mode: str = "analytical"  # "analytical" | "rl_mjx"
    obs_mode: str = "state"  # "state" | "vision"
    seeds: int = 3

    @property
    def key(self) -> str:
        return f"{self.mode}|{self.obs_mode}|{self.arm_id}|{self.hand_id}|{self.controller_id}|{self.task_id}"


def shard_cells(cells: list[MatrixCell], shard_index: int = 0, num_shards: int = 1) -> list[MatrixCell]:
    """Deterministically partition a large sweep across N Spot VMs or TPU workers."""
    if num_shards <= 1:
        return cells
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index={shard_index} out of range for num_shards={num_shards}")
    return [c for i, c in enumerate(cells) if i % num_shards == shard_index]


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_axis(val, curated_keys: list[str], auto_tags: tuple[str, ...], include_builtin: bool = False) -> list[str]:
    if val == "all":
        return (["builtin"] if include_builtin else []) + curated_keys
    if val == "all_autodiscovered":
        discovered = [m.name for m in discover_all_models(tags=auto_tags, include_urdf=True)]
        return (["builtin"] if include_builtin else []) + discovered
    return list(val)


def build_matrix(config: dict) -> list[MatrixCell]:
    """Expand a YAML sweep config into concrete MatrixCell jobs.

    Supports two strategies:
      - `cartesian`: full cross-product of arms x hands x controllers x tasks
      - `factored`: 10x cheaper factorial design:
          1) arms x tasks on canonical hand + canonical controller
          2) hands x tasks on canonical arm + canonical controller
          3) controllers x tasks on canonical arm + canonical hand
    """
    strategy = config.get("strategy", "factored")
    mode = config.get("mode", "analytical")
    obs_mode = config.get("obs_mode", "state")
    seeds = int(config.get("seeds", 3))

    arms = _resolve_axis(config.get("arms", ["panda", "ur5e", "iiwa14"]), list(ARMS.keys()), ("arm",))
    hands = _resolve_axis(
        config.get("hands", ["builtin", "robotiq_2f85", "allegro_hand", "leap_hand"]),
        list(HANDS.keys()),
        ("end_effector",),
        include_builtin=True,
    )
    controllers = (
        list(CONTROLLERS.keys())
        if config.get("controllers") == "all"
        else list(config.get("controllers", list(CONTROLLERS.keys())))
    )
    tasks = list(TASKS.keys()) if config.get("tasks") == "all" else list(config.get("tasks", list(TASKS.keys())))

    canonical_arm = config.get("canonical_arm", arms[0])
    canonical_hand = config.get("canonical_hand", hands[0])
    canonical_ctrl = config.get("canonical_controller", controllers[0])

    cells: dict[str, MatrixCell] = {}

    def _add(a: str, h: str, c: str, t: str) -> None:
        task_spec = TASKS[t]
        if task_spec.hand_only:
            if h == "builtin":
                return
            cell = MatrixCell(
                arm_id="none",
                hand_id=h,
                controller_id="hand_synergy" if mode == "analytical" else c,
                task_id=t,
                mode=mode,
                obs_mode=obs_mode,
                seeds=seeds,
            )
        else:
            cell = MatrixCell(
                arm_id=a,
                hand_id=h,
                controller_id=c,
                task_id=t,
                mode=mode,
                obs_mode=obs_mode,
                seeds=seeds,
            )
        cells[cell.key] = cell

    if strategy == "cartesian":
        for t in tasks:
            task_spec = TASKS[t]
            if task_spec.hand_only:
                for h in hands:
                    for c in controllers:
                        _add("none", h, c, t)
            else:
                for a in arms:
                    for h in hands:
                        for c in controllers:
                            _add(a, h, c, t)
    elif strategy == "factored":
        for t in tasks:
            task_spec = TASKS[t]
            if task_spec.hand_only:
                for h in hands:
                    _add("none", h, canonical_ctrl, t)
                continue
            # Slice 1: arms x tasks
            for a in arms:
                _add(a, canonical_hand, canonical_ctrl, t)
            # Slice 2: hands x tasks
            for h in hands:
                _add(canonical_arm, h, canonical_ctrl, t)
            # Slice 3: controllers x tasks
            for c in controllers:
                _add(canonical_arm, canonical_hand, c, t)
    else:
        raise ValueError(f"Unknown matrix strategy: {strategy}")

    return list(cells.values())


def estimate_compute(cells: Iterable[MatrixCell]) -> dict:
    """Estimate A100/4090-eq GPU-hours and AWS/GCP/commodity cloud cost."""
    cell_list = list(cells)
    total_gpu_hours = 0.0
    for cell in cell_list:
        task = TASKS[cell.task_id]
        if cell.mode == "analytical":
            # ~1.5 sec per seed on CPU/GPU
            total_gpu_hours += (1.5 * cell.seeds) / 3600.0
        else:
            # Vectorized MJX/IsaacLab throughput: ~100M steps/hr on A100/4090 for arms, ~35M/hr for dexterous hands
            is_dex = cell.hand_id in HANDS and HANDS[cell.hand_id].category == "dexterous"
            steps_per_hr = 35.0 if is_dex else 100.0
            vision_mult = 4.0 if cell.obs_mode == "vision" else 1.0
            hrs_per_seed = (task.rl_steps_millions / steps_per_hr) * vision_mult
            total_gpu_hours += hrs_per_seed * cell.seeds

    # Cost projections (Dec 2026 rates)
    l4_hours = total_gpu_hours * 1.6  # L4 ~0.6x A100 throughput
    return {
        "num_cells": len(cell_list),
        "total_runs": sum(c.seeds for c in cell_list),
        "gpu_hours_a100_eq": round(total_gpu_hours, 2),
        "gpu_hours_l4_eq": round(l4_hours, 2),
        "est_aws_l4_ondemand_usd": round(l4_hours * 0.80, 2),
        "est_aws_l4_spot_usd": round(l4_hours * 0.32, 2),
        "est_gcp_l4_spot_usd": round(l4_hours * 0.30, 2),
        "est_commodity_4090_usd": round(total_gpu_hours * 0.40, 2),
    }


class ResultStore:
    """Append-only JSONL store for Spot-safe, resumable benchmark sweeps."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def completed_keys(self) -> set[tuple[str, str, str, str, int]]:
        done: set[tuple[str, str, str, str, int]] = set()
        if not self.path.exists():
            return done
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "error" not in rec:
                    done.add((rec["arm_id"], rec["hand_id"], rec["controller_id"], rec["task_id"], int(rec["seed"])))
        return done

    def append(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()

    def load_all(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
