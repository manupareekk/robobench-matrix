"""Single-file Kaggle T4x2 / P100 runner ($0, 30 GPU-hrs/wk per account).

Paste into a Kaggle Notebook cell (GPU accelerator enabled, Internet ON) or run via Kaggle CLI:
    python scripts/kaggle_run.py --config configs/smoke.yaml --mode analytical
    python scripts/kaggle_run.py --config configs/factored_rl.yaml --mode rl_mjx --max-cells 15
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run robobench-matrix on Kaggle.")
    parser.add_argument("--config", default="configs/smoke.yaml")
    parser.add_argument("--mode", choices=["analytical", "rl_mjx"], default="analytical")
    parser.add_argument("--output", default="/kaggle/working/robobench_results.jsonl")
    parser.add_argument("--max-cells", type=int, default=0, help="Limit cells per 9h Kaggle session (0 = all).")
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    args = parser.parse_args()

    # Auto-install package if running fresh inside Kaggle
    try:
        import robobench  # noqa: F401
    except ImportError:
        extras = ".[rl]" if args.mode == "rl_mjx" else "."
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", extras])

    from robobench.reporting import write_report
    from robobench.runners import build_matrix, load_config, run_analytical_sweep, run_rl_sweep

    cfg = load_config(args.config)
    cfg["mode"] = args.mode
    cells = build_matrix(cfg)
    if args.max_cells > 0:
        cells = cells[: args.max_cells]

    out = Path(args.output)
    if args.mode == "analytical":
        run_analytical_sweep(cells, output_path=out, workers=2, resume=True)
    else:
        run_rl_sweep(
            cells,
            output_path=out,
            num_envs=args.num_envs,
            total_steps=args.total_steps,
            checkpoint_dir=out.parent / "checkpoints",
            resume=True,
        )

    md_out = out.with_suffix(".md")
    csv_out = out.with_suffix(".csv")
    write_report(out, md_out=md_out, csv_out=csv_out)
    print(f"Done! Outputs saved to {out}, {md_out}, {csv_out}")


if __name__ == "__main__":
    main()
