"""Resumable analytical controller sweep runner across (arm, hand, controller, task)."""

from __future__ import annotations

import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from robobench.tasks import BenchmarkEnv

from .matrix import MatrixCell, ResultStore


def _run_cell_worker(cell: MatrixCell, seeds_to_run: list[int]) -> list[dict]:
    """Worker process that compiles a cell once and evaluates all requested seeds."""
    results: list[dict] = []
    try:
        env = BenchmarkEnv(
            arm_id=cell.arm_id,
            hand_id=cell.hand_id,
            controller_id=cell.controller_id,
            task_id=cell.task_id,
        )
        for seed in seeds_to_run:
            metrics = env.run_episode(seed=seed)
            rec = metrics.to_dict()
            rec["mode"] = cell.mode
            results.append(rec)
    except Exception as exc:
        for seed in seeds_to_run:
            results.append(
                {
                    "arm_id": cell.arm_id,
                    "hand_id": cell.hand_id,
                    "controller_id": cell.controller_id,
                    "task_id": cell.task_id,
                    "seed": seed,
                    "mode": cell.mode,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=4),
                }
            )
    return results


def run_analytical_sweep(
    cells: list[MatrixCell],
    output_path: str | Path,
    workers: int = 1,
    resume: bool = True,
) -> Path:
    """Execute analytical benchmark cells and stream results to JSONL."""
    store = ResultStore(output_path)
    done = store.completed_keys() if resume else set()

    pending: list[tuple[MatrixCell, list[int]]] = []
    for cell in cells:
        seeds = [
            s
            for s in range(cell.seeds)
            if (cell.arm_id, cell.hand_id, cell.controller_id, cell.task_id, s) not in done
        ]
        if seeds:
            pending.append((cell, seeds))

    if not pending:
        print(f"All {len(cells)} cells already completed in {output_path}.")
        return Path(output_path)

    print(f"Running {len(pending)} cells ({sum(len(s) for _, s in pending)} episodes) with workers={workers}...")

    if workers <= 1:
        for idx, (cell, seeds) in enumerate(pending, start=1):
            recs = _run_cell_worker(cell, seeds)
            for r in recs:
                store.append(r)
            ok = sum(1 for r in recs if r.get("success"))
            err = sum(1 for r in recs if "error" in r)
            print(
                f"[{idx}/{len(pending)}] {cell.arm_id} + {cell.hand_id} | {cell.controller_id} | {cell.task_id} "
                f"-> success={ok}/{len(recs)} errors={err}"
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run_cell_worker, cell, seeds): cell for cell, seeds in pending}
            for idx, fut in enumerate(as_completed(futs), start=1):
                cell = futs[fut]
                recs = fut.result()
                for r in recs:
                    store.append(r)
                ok = sum(1 for r in recs if r.get("success"))
                err = sum(1 for r in recs if "error" in r)
                print(
                    f"[{idx}/{len(pending)}] {cell.arm_id} + {cell.hand_id} | {cell.controller_id} | {cell.task_id} "
                    f"-> success={ok}/{len(recs)} errors={err}"
                )

    return Path(output_path)
