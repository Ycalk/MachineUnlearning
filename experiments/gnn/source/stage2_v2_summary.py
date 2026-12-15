"""Aggregate Stage 2 v2 results across seeds and modes."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

GROUPS = ["unseen_class", "unseen_seed", "both_unseen"]
INDEX_GROUP = {0: "unseen_class", 1: "unseen_class", 2: "unseen_seed", 3: "unseen_seed", 4: "both_unseen", 5: "both_unseen"}


def load_results(root: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for path in sorted(root.glob("*/results.json")):
        data = json.loads(path.read_text())
        key = f"{data['mode']}_s{data['seed']}"
        out[key] = data["test"]
    return out


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("experiments/convolutional/stage2_v2")
    all_results = load_results(root)
    if not all_results:
        print("no results in", root)
        return
    for mode in ("rec", "nonrec", "iter_rec", "iter_nonrec"):
        keys = sorted(k for k in all_results if k.startswith(mode))
        if not keys:
            continue
        print(f"\n=== {mode} ===")
        print("model  group          forget        retain       kl           probe_f      probe_r")
        for model in ("editor", "base", "oracle"):
            for group in GROUPS:
                vals = {m: [] for m in ("forget", "retain", "kl", "probe_f", "probe_r")}
                for key in keys:
                    for i, row in enumerate(all_results[key]):
                        if INDEX_GROUP[i] != group:
                            continue
                        for m in vals:
                            vals[m].append(row[model][m])
                if not vals["forget"]:
                    continue
                mean, std = mean_std(vals["forget"])
                line = f"{model:6s} {group:14s} {mean:.3f}±{std:.3f}"
                for m in ("retain", "kl", "probe_f", "probe_r"):
                    mean, std = mean_std(vals[m])
                    line += f"  {mean:.3f}±{std:.3f}"
                print(line)
        print("\nper pair:")
        for key in keys:
            print(key)
            for i, row in enumerate(all_results[key]):
                e = row["editor"]
                b = row["base"]
                o = row["oracle"]
                print(
                    f"  {INDEX_GROUP[i]:13s} c{row['class']} {row['run']:22s} "
                    f"forget {e['forget']:.3f} (base {b['forget']:.3f}) "
                    f"retain {e['retain']:.3f} "
                    f"kl {e['kl']:.3f} probe_f {e['probe_f']:.3f} "
                    f"(base {b['probe_f']:.3f}, oracle {o['probe_f']:.3f}) "
                    f"probe_r {e['probe_r']:.3f}"
                )


if __name__ == "__main__":
    main()
