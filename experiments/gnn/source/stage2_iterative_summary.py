"""Aggregate per-step metrics for Stage 2.5 iterative runs."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

GROUPS = ["unseen_class", "unseen_seed", "both_unseen"]
GROUP_INDEX = {
    "unseen_class": [0, 1],
    "unseen_seed": [2, 3],
    "both_unseen": [4, 5],
}


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("experiments/convolutional/stage2_iterative")
    for mode in ("iter_rec", "iter_nonrec"):
        files = sorted(root.glob(f"{mode}_s*/results.json"))
        if not files:
            continue
        runs = [json.loads(path.read_text()) for path in files]
        print(f"\n=== {mode} ({len(runs)} seeds) ===")
        print("step group          forget       retain       kl           probe_f")
        for t in range(1, 4):
            for group in GROUPS:
                vals = {m: [] for m in ("forget", "retain", "kl", "probe_f")}
                for run in runs:
                    for i in GROUP_INDEX[group]:
                        metrics = run["test"][i]["steps"][t - 1]
                        for m in vals:
                            vals[m].append(metrics[m])
                line = f"t{t}   {group:13s}"
                for m in ("forget", "retain", "kl", "probe_f"):
                    mean, std = mean_std(vals[m])
                    line += f"  {mean:.3f}±{std:.3f}"
                print(line)
        print("\nfinal t3 per pair:")
        for run in runs:
            print(f"seed {run['seed']} best_step {run['best_step']}")
            for i, row in enumerate(run["test"]):
                e = row["steps"][-1]
                b = row["base"]
                o = row["oracle"]
                print(
                    f"  c{row['class']} {row['run']:22s} "
                    f"kl {e['kl']:.3f} probe_f {e['probe_f']:.3f} "
                    f"(base {b['probe_f']:.3f}, oracle {o['probe_f']:.3f}) "
                    f"retain {e['retain']:.3f}"
                )


if __name__ == "__main__":
    main()
