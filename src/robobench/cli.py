"""Command-line interface for robobench-matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tabulate import tabulate

from robobench.controllers import CONTROLLERS
from robobench.registry import ARMS, HANDS, MODULES, audit_all_models, discover_all_models
from robobench.reporting import write_report
from robobench.runners import (
    build_matrix,
    estimate_compute,
    load_config,
    run_analytical_sweep,
    run_rl_sweep,
    shard_cells,
)
from robobench.tasks import TASKS


def _cmd_list(_args) -> None:
    print("\n=== Open-Source Arms (MuJoCo MJCF) ===")
    print(
        tabulate(
            [[a.id, a.name, a.dof, f"{a.reach_m}m", a.tier, a.has_built_in_gripper] for a in ARMS.values()],
            headers=["id", "name", "dof", "reach", "tier", "builtin_gripper"],
            tablefmt="github",
        )
    )
    print("\n=== Open-Source Hands & Grippers (MuJoCo MJCF) ===")
    print(
        tabulate(
            [[h.id, h.name, h.actuated_dof, h.fingers, h.category, h.open_source_hardware] for h in HANDS.values()],
            headers=["id", "name", "act_dof", "fingers", "category", "open_hw"],
            tablefmt="github",
        )
    )
    print("\n=== Multi-Module Platforms ===")
    print(
        tabulate(
            [[m.id, m.name, m.category] for m in MODULES.values()],
            headers=["id", "name", "category"],
            tablefmt="github",
        )
    )
    print("\n=== Controllers ===")
    print(
        tabulate(
            [[c.id, c.name, c.action_space, c.notes] for c in CONTROLLERS.values()],
            headers=["id", "name", "action_space", "notes"],
            tablefmt="github",
        )
    )
    print("\n=== Tasks ===")
    print(
        tabulate(
            [[t.id, t.name, t.category, t.difficulty, f"{t.rl_steps_millions}M"] for t in TASKS.values()],
            headers=["id", "name", "category", "difficulty", "rl_budget"],
            tablefmt="github",
        )
    )


def _cmd_estimate(args) -> None:
    cfg = load_config(args.config)
    cells = shard_cells(build_matrix(cfg), args.shard_index, args.num_shards)
    est = estimate_compute(cells)
    print(json.dumps(est, indent=2))


def _cmd_run(args) -> None:
    cfg = load_config(args.config)
    cells = shard_cells(build_matrix(cfg), args.shard_index, args.num_shards)
    out = Path(args.output)
    run_analytical_sweep(cells, output_path=out, workers=args.workers, resume=not args.no_resume)
    md_out = out.with_suffix(".md")
    csv_out = out.with_suffix(".csv")
    write_report(out, md_out=md_out, csv_out=csv_out)
    print(f"Report written to {md_out} and {csv_out}")


def _cmd_rl(args) -> None:
    cfg = load_config(args.config)
    cfg["mode"] = "rl_mjx"
    cells = shard_cells(build_matrix(cfg), args.shard_index, args.num_shards)
    out = Path(args.output)
    run_rl_sweep(
        cells,
        output_path=out,
        num_envs=args.num_envs,
        total_steps=args.total_steps,
        checkpoint_dir=args.checkpoint_dir,
        resume=not args.no_resume,
    )
    md_out = out.with_suffix(".md")
    csv_out = out.with_suffix(".csv")
    write_report(out, md_out=md_out, csv_out=csv_out)
    print(f"RL report written to {md_out} and {csv_out}")


def _cmd_audit(args) -> None:
    tags = tuple(args.tags.split(",")) if args.tags else None
    models = discover_all_models(tags=tags, include_urdf=not args.mjcf_only)
    print(f"Discovered {len(models)} open-source models (mjcf_only={args.mjcf_only}). Auditing...")
    report = audit_all_models(
        tags=tags,
        include_urdf=not args.mjcf_only,
        limit=args.limit,
        output_json=args.output,
    )
    ok = sum(1 for r in report if r["status"] == "ok")
    print(f"Audit complete: {ok}/{len(report)} compiled cleanly -> saved to {args.output}")


def _cmd_report(args) -> None:
    md = write_report(args.input, md_out=args.md_out, csv_out=args.csv_out)
    print(md)


def main() -> None:
    parser = argparse.ArgumentParser(prog="robobench", description="Cross-embodiment robotics benchmark matrix.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List all registered open-source arms, hands, modules, controllers, and tasks.")
    p_list.set_defaults(func=_cmd_list)

    p_est = sub.add_parser("estimate", help="Estimate cells, GPU-hours, and AWS/GCP cost for a sweep config.")
    p_est.add_argument("--config", required=True)
    p_est.add_argument("--shard-index", type=int, default=0)
    p_est.add_argument("--num-shards", type=int, default=1)
    p_est.set_defaults(func=_cmd_estimate)

    p_run = sub.add_parser("run", help="Run an analytical controller benchmark sweep (CPU/GPU, resumable).")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--output", default="results/analytical.jsonl")
    p_run.add_argument("--workers", type=int, default=1)
    p_run.add_argument("--shard-index", type=int, default=0)
    p_run.add_argument("--num-shards", type=int, default=1)
    p_run.add_argument("--no-resume", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_rl = sub.add_parser("rl", help="Run a GPU-vectorized JAX/MJX RL benchmark sweep (Spot-safe).")
    p_rl.add_argument("--config", required=True)
    p_rl.add_argument("--output", default="results/rl_mjx.jsonl")
    p_rl.add_argument("--num-envs", type=int, default=1024)
    p_rl.add_argument("--total-steps", type=int, default=2_000_000)
    p_rl.add_argument("--checkpoint-dir", default="checkpoints")
    p_rl.add_argument("--shard-index", type=int, default=0)
    p_rl.add_argument("--num-shards", type=int, default=1)
    p_rl.add_argument("--no-resume", action="store_true")
    p_rl.set_defaults(func=_cmd_rl)

    p_audit = sub.add_parser("audit-models", help="Audit all 209+ open-source robot_descriptions models (MJCF + URDF).")
    p_audit.add_argument("--tags", default="arm,end_effector")
    p_audit.add_argument("--mjcf-only", action="store_true")
    p_audit.add_argument("--limit", type=int, default=0)
    p_audit.add_argument("--output", default="results/model_audit.json")
    p_audit.set_defaults(func=_cmd_audit)

    p_rep = sub.add_parser("report", help="Generate Markdown leaderboard and CSV from a JSONL results file.")
    p_rep.add_argument("--input", required=True)
    p_rep.add_argument("--md-out", default="results/leaderboard.md")
    p_rep.add_argument("--csv-out", default="results/leaderboard.csv")
    p_rep.set_defaults(func=_cmd_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
