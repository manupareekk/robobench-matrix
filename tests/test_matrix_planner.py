"""Matrix planner, compute estimator, and JSONL resume store tests."""

from pathlib import Path

from robobench.runners import ResultStore, build_matrix, estimate_compute, load_config


def test_factored_vs_cartesian_matrix_sizing():
    cfg_factored = load_config("configs/factored_rl.yaml")
    cells_f = build_matrix(cfg_factored)
    est_f = estimate_compute(cells_f)

    cfg_cart = dict(cfg_factored, strategy="cartesian")
    cells_c = build_matrix(cfg_cart)
    est_c = estimate_compute(cells_c)

    assert len(cells_f) > 50
    assert len(cells_c) > len(cells_f) * 3
    assert est_f["gpu_hours_a100_eq"] < est_c["gpu_hours_a100_eq"]


def test_result_store_resume(tmp_path: Path):
    store = ResultStore(tmp_path / "out.jsonl")
    store.append(
        {
            "arm_id": "panda",
            "hand_id": "builtin",
            "controller_id": "osc_pose",
            "task_id": "reach",
            "seed": 0,
            "success": True,
        }
    )
    done = store.completed_keys()
    assert ("panda", "builtin", "osc_pose", "reach", 0) in done
