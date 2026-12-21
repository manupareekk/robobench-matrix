"""End-to-end MuJoCo benchmark episode + analytical sweep + leaderboard tests."""

from pathlib import Path

from robobench.reporting import write_report
from robobench.runners import MatrixCell, run_analytical_sweep
from robobench.tasks import BenchmarkEnv


def test_reach_and_push_episodes_run():
    env_reach = BenchmarkEnv("panda", "builtin", "ik_dls", "reach")
    m_reach = env_reach.run_episode(seed=0)
    assert m_reach.final_error_m < 0.25

    env_push = BenchmarkEnv("ur5e", "builtin", "osc_pose", "push_cube")
    m_push = env_push.run_episode(seed=0)
    assert m_push.wall_time_s > 0.0


def test_hand_only_in_hand_task_runs():
    env = BenchmarkEnv("none", "allegro_hand", "hand_synergy", "in_hand_reorient")
    m = env.run_episode(seed=0)
    assert m.hand_id == "allegro_hand"
    assert m.wall_time_s > 0.0


def test_end_to_end_sweep_and_leaderboard(tmp_path: Path):
    cells = [
        MatrixCell("panda", "builtin", "ik_dls", "reach", mode="analytical", seeds=1),
        MatrixCell("panda", "builtin", "osc_pose", "reach", mode="analytical", seeds=1),
    ]
    out = tmp_path / "sweep.jsonl"
    run_analytical_sweep(cells, output_path=out, workers=1)
    md = write_report(out, md_out=tmp_path / "board.md", csv_out=tmp_path / "board.csv")
    assert "RoboBench Matrix Leaderboard" in md
    assert (tmp_path / "board.csv").exists()
