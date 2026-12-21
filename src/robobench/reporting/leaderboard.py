"""Leaderboard and summary report generator from JSONL benchmark outputs."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from tabulate import tabulate

from robobench.runners.matrix import ResultStore


def summarize_results(jsonl_path: str | Path) -> dict:
    """Aggregate raw episode rows into per-cell, per-task, per-arm, per-hand, and per-controller stats."""
    rows = [r for r in ResultStore(jsonl_path).load_all() if "error" not in r]
    if not rows:
        return {"cells": [], "best_by_task": [], "by_controller": [], "by_arm": [], "by_hand": []}

    grouped: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["arm_id"], r["hand_id"], r["controller_id"], r["task_id"])].append(r)

    cells = []
    for (arm, hand, ctrl, task), grp in sorted(grouped.items()):
        succ = float(np.mean([1.0 if g["success"] else 0.0 for g in grp]))
        rew = float(np.mean([g["mean_reward"] for g in grp]))
        err = float(np.mean([g["final_error_m"] for g in grp]))
        energy = float(np.mean([g["energy_proxy"] for g in grp]))
        cells.append(
            {
                "task": task,
                "arm": arm,
                "hand": hand,
                "controller": ctrl,
                "seeds": len(grp),
                "success_rate": round(succ * 100.0, 1),
                "mean_reward": round(rew, 3),
                "final_err_cm": round(err * 100.0, 2),
                "energy": round(energy, 2),
            }
        )

    # Best combination per task
    by_task: dict[str, list[dict]] = defaultdict(list)
    for c in cells:
        by_task[c["task"]].append(c)

    best_by_task = []
    for task, c_list in sorted(by_task.items()):
        winner = max(c_list, key=lambda x: (x["success_rate"], x["mean_reward"], -x["final_err_cm"]))
        best_by_task.append(
            {
                "task": task,
                "best_arm": winner["arm"],
                "best_hand": winner["hand"],
                "best_controller": winner["controller"],
                "success_%": winner["success_rate"],
                "mean_reward": winner["mean_reward"],
                "err_cm": winner["final_err_cm"],
            }
        )

    def _agg_axis(axis: str) -> list[dict]:
        buckets: dict[str, list[dict]] = defaultdict(list)
        for c in cells:
            buckets[c[axis]].append(c)
        out = []
        for k, vals in sorted(buckets.items()):
            out.append(
                {
                    axis: k,
                    "cells": len(vals),
                    "avg_success_%": round(float(np.mean([v["success_rate"] for v in vals])), 1),
                    "avg_reward": round(float(np.mean([v["mean_reward"] for v in vals])), 3),
                    "avg_err_cm": round(float(np.mean([v["final_err_cm"] for v in vals])), 2),
                }
            )
        return sorted(out, key=lambda x: (-x["avg_success_%"], -x["avg_reward"]))

    return {
        "cells": cells,
        "best_by_task": best_by_task,
        "by_arm": _agg_axis("arm"),
        "by_hand": _agg_axis("hand"),
        "by_controller": _agg_axis("controller"),
    }


def write_report(
    jsonl_path: str | Path,
    md_out: str | Path,
    csv_out: str | Path | None = None,
) -> str:
    """Write Markdown leaderboard and optional CSV export."""
    summary = summarize_results(jsonl_path)
    sections = [
        "# RoboBench Matrix Leaderboard\n",
        "## Best Arm / Hand / Controller per Task\n",
        tabulate(summary["best_by_task"], headers="keys", tablefmt="github") if summary["best_by_task"] else "_No results._",
        "\n\n## Controller Ranking (Averaged Across Tasks & Embodiments)\n",
        tabulate(summary["by_controller"], headers="keys", tablefmt="github") if summary["by_controller"] else "_No results._",
        "\n\n## Arm Ranking\n",
        tabulate(summary["by_arm"], headers="keys", tablefmt="github") if summary["by_arm"] else "_No results._",
        "\n\n## Hand / Gripper Ranking\n",
        tabulate(summary["by_hand"], headers="keys", tablefmt="github") if summary["by_hand"] else "_No results._",
        "\n\n## Full Matrix\n",
        tabulate(summary["cells"], headers="keys", tablefmt="github") if summary["cells"] else "_No results._",
        "\n",
    ]
    md_text = "\n".join(sections)

    md_path = Path(md_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_text, encoding="utf-8")

    if csv_out is not None and summary["cells"]:
        cpath = Path(csv_out)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        with open(cpath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary["cells"][0].keys()))
            writer.writeheader()
            writer.writerows(summary["cells"])

    return md_text
