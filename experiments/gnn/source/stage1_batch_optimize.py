r"""Stage 1 batch: direct operator optimisation for several classes/seeds.

For each (class, run) pair, optimise the rank-2 operator from Stage 0 and save
the resulting state dict, so Stage 1 can compare L/R/U/V structure across
classes and seeds.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_operator_optimization as s0  # noqa: E402

ROOT = Path.home() / (
    ".cache/kagglehub/datasets/pankrzysiu/cifar10-python/versions/1/"
    "cifar-10-batches-py"
)
CLOUD = Path("experiments/convolutional/kaggle_export_cloud")
OUT_DIR = Path("experiments/convolutional/stage1_operators")
RUNS = [
    (cls, run)
    for cls in (0, 1, 2, 3)
    for run in ("init_7_train_7", "init_42_train_42")
]
RANK = 2
STEPS = 400


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_images, test_labels = s0.load_cifar_test(ROOT)
    calibration_idx, heldout_idx = s0.balanced_indices(test_labels, 400, 0)
    calibration_images = test_images[calibration_idx]
    heldout_images = test_images[heldout_idx]
    heldout_labels = test_labels[heldout_idx]

    args = SimpleNamespace(
        seed=0,
        lr=0.01,
        bn_lr=0.001,
        steps=STEPS,
        batch_size=256,
        temperature=2.0,
        eval_every=100,
        forget_class=0,
    )

    summary: list[dict[str, object]] = []
    for cls, run in RUNS:
        tag = f"c{cls}_{run}"
        state_path = OUT_DIR / f"{tag}_r{RANK}.pt"
        metrics_path = OUT_DIR / f"{tag}_r{RANK}.json"
        if state_path.is_file() and metrics_path.is_file():
            print(f"skip {tag}", flush=True)
            summary.append(json.loads(metrics_path.read_text()))
            continue

        base_path = CLOUD / f"pseudo-base-c{cls}" / run / "weights.pt"
        oracle_path = (
            CLOUD / f"retain-oracle-c{cls}" / run / "weights_epoch_30.pt"
        )
        base_model = s0.load_model(base_path)
        oracle_model = s0.load_model(oracle_path)
        base_state = {
            key: value.detach().clone()
            for key, value in base_model.state_dict().items()
        }
        oracle_logits_all = s0.infer(oracle_model, test_images)
        oracle_calibration = oracle_logits_all[calibration_idx]
        oracle_heldout = oracle_logits_all[heldout_idx]

        args.forget_class = cls
        started = time.perf_counter()
        result = s0.optimise_rank(
            RANK,
            base_model,
            base_state,
            calibration_images,
            oracle_calibration,
            heldout_images,
            oracle_heldout,
            heldout_labels,
            args,
        )
        elapsed = time.perf_counter() - started
        torch.save(result["best_state"], state_path)
        metrics = {
            "class": cls,
            "run": run,
            "rank": RANK,
            "best_step": result["best_step"],
            "elapsed_seconds": elapsed,
            "metrics": result["best_metrics"],
        }
        if hasattr(metrics["metrics"], "__dict__"):
            metrics["metrics"] = metrics["metrics"].__dict__
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        summary.append(metrics)
        print(
            f"done {tag}: kl={metrics['metrics']['kl_s_o']:.4f} "
            f"forget={metrics['metrics']['acc_forget']:.4f} "
            f"retain={metrics['metrics']['acc_retain_macro']:.4f}",
            flush=True,
        )

    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("saved summary", flush=True)


if __name__ == "__main__":
    main()
