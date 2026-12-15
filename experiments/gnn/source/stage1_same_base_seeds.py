r"""Stage 1b: same base/class, different Adam seeds.

Stage 1 changed the data seed (base/oracle pair). This script holds the pair
fixed and changes only the optimizer seed, to separate *base-dependent*
structure from *underdetermination*: if head.1 directions vary here too, Adam
is picking arbitrary behaviourally-equivalent solutions.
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
OUT = Path("experiments/convolutional/stage1_same_base")
CLASS = 0
RUN = "init_7_train_7"
RANK = 2
STEPS = 400
SEEDS = (1, 2, 3)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    test_images, test_labels = s0.load_cifar_test(ROOT)
    calibration_idx, heldout_idx = s0.balanced_indices(test_labels, 400, 0)
    calibration_images = test_images[calibration_idx]
    heldout_images = test_images[heldout_idx]
    heldout_labels = test_labels[heldout_idx]

    base_path = CLOUD / f"pseudo-base-c{CLASS}" / RUN / "weights.pt"
    oracle_path = CLOUD / f"retain-oracle-c{CLASS}" / RUN / "weights_epoch_30.pt"
    base_model = s0.load_model(base_path)
    oracle_model = s0.load_model(oracle_path)
    base_state = {
        key: value.detach().clone()
        for key, value in base_model.state_dict().items()
    }
    oracle_logits_all = s0.infer(oracle_model, test_images)
    oracle_calibration = oracle_logits_all[calibration_idx]
    oracle_heldout = oracle_logits_all[heldout_idx]

    summary: list[dict[str, object]] = []
    for seed in SEEDS:
        state_path = OUT / f"c{CLASS}_{RUN}_seed{seed}_r{RANK}.pt"
        metrics_path = OUT / f"c{CLASS}_{RUN}_seed{seed}_r{RANK}.json"
        if state_path.is_file() and metrics_path.is_file():
            print(f"skip seed {seed}", flush=True)
            summary.append(json.loads(metrics_path.read_text()))
            continue
        args = SimpleNamespace(
            seed=seed,
            lr=0.01,
            bn_lr=0.001,
            steps=STEPS,
            batch_size=256,
            temperature=2.0,
            eval_every=100,
            forget_class=CLASS,
        )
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
        metrics = result["best_metrics"]
        payload = {
            "class": CLASS,
            "run": RUN,
            "seed": seed,
            "rank": RANK,
            "best_step": result["best_step"],
            "elapsed_seconds": elapsed,
            "metrics": metrics,
        }
        metrics_path.write_text(json.dumps(payload, indent=2))
        summary.append(payload)
        print(
            f"seed {seed}: kl={metrics['kl_s_o']:.4f} "
            f"forget={metrics['acc_forget']:.4f} retain={metrics['acc_retain_macro']:.4f}",
            flush=True,
        )

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("saved summary", flush=True)


if __name__ == "__main__":
    main()
