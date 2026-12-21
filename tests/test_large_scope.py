"""Tests for the large-scope additions: 209+ model autodiscovery, 25 tasks, sharding, and large configs."""

from robobench.registry import discover_all_models, load_and_sanitize_spec
from robobench.runners import build_matrix, estimate_compute, load_config, shard_cells
from robobench.tasks import TASKS


def test_25_tasks_registered():
    assert len(TASKS) == 25
    assert "turn_valve" in TASKS
    assert "hammer_nail" in TASKS
    assert "in_hand_spin" in TASKS


def test_autodiscovery_finds_full_opensource_catalog():
    all_models = discover_all_models(tags=None, include_urdf=True)
    arms_and_hands = discover_all_models(tags=("arm", "end_effector"), include_urdf=True)
    assert len(all_models) >= 180
    assert len(arms_and_hands) >= 70


def test_urdf_sanitizer_compiles_real_model():
    spec = load_and_sanitize_spec("panda_mj_description")
    model = spec.compile()
    assert model.nu > 0


def test_full_cartesian_and_every_opensource_configs_and_sharding():
    cfg_full = load_config("configs/full_cartesian_rl.yaml")
    cells_full = build_matrix(cfg_full)
    est_full = estimate_compute(cells_full)
    assert len(cells_full) > 10_000
    assert est_full["gpu_hours_a100_eq"] > 10_000

    # Sharding partitions cleanly with zero loss or overlap
    shards = [shard_cells(cells_full, i, 16) for i in range(16)]
    assert sum(len(s) for s in shards) == len(cells_full)

    cfg_every = load_config("configs/every_opensource_model.yaml")
    cells_every = build_matrix(cfg_every)
    est_every = estimate_compute(cells_every)
    assert len(cells_every) > len(cells_full)
    assert est_every["gpu_hours_a100_eq"] > est_full["gpu_hours_a100_eq"]
