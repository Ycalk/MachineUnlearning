r"""Convergence check for the v3.1 sweep."""

from __future__ import annotations

import json
from pathlib import Path

V31 = Path("experiments/convolutional/stage0_v31")


def main() -> None:
    summary = json.loads((V31 / "summary.json").read_text())
    print(
        "rank seed | best | gap@100 200 300 400 | head2_f@400 head2_r@400 | "
        "kl@400 retain@400"
    )
    for run in summary["runs"]:
        history = {entry["step"]: entry for entry in run["history"]}
        gaps = []
        for step in (100, 200, 300, 400):
            entry = history.get(step)
            gaps.append(entry["feature_gap"] if entry else float("nan"))
        final = history.get(400) or max(history.values(), key=lambda e: e["step"])
        per_stage = final.get("per_stage", {})
        head2 = per_stage.get("head.2", {})
        print(
            f"{run['rank']:>4} {run['seed']:>4} | {run['best_step']:>4} | "
            + " ".join(f"{g:.4f}" for g in gaps)
            + f" | {head2.get('forget', float('nan')):.3f} "
            f"{head2.get('retain', float('nan')):.3f} | "
            f"{final['metrics']['kl_s_o']:.4f} "
            f"{final['metrics']['acc_retain_macro']:.4f}"
        )

    print("\nplateau delta (400 - 300):")
    for run in summary["runs"]:
        history = {entry["step"]: entry for entry in run["history"]}
        if 400 in history and 300 in history:
            delta = history[400]["feature_gap"] - history[300]["feature_gap"]
            print(f"r{run['rank']} s{run['seed']}: {delta:+.4f}")


if __name__ == "__main__":
    main()
