r"""Stage 1b analysis: same base/class, different Adam seeds.

Compares top subspaces and class alignment across optimizer seeds for one
fixed (base, oracle) pair.  High overlap => identifiable target; low overlap
with decent class alignment => common class component plus seed-specific
residual (underdetermination).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_operator_optimization as s0  # noqa: E402
import stage1_structure_analysis as s1a  # noqa: E402

ROOT = Path.home() / (
    ".cache/kagglehub/datasets/pankrzysiu/cifar10-python/versions/1/"
    "cifar-10-batches-py"
)
CLOUD = Path("experiments/convolutional/kaggle_export_cloud")
BASE = CLOUD / "pseudo-base-c0" / "init_7_train_7" / "weights.pt"
RANK = 2
SEEDS = [0, 1, 2, 3]
PATHS = {
    0: Path("experiments/convolutional/stage1_operators/c0_init_7_train_7_r2.pt"),
    1: Path("experiments/convolutional/stage1_same_base/c0_init_7_train_7_seed1_r2.pt"),
    2: Path("experiments/convolutional/stage1_same_base/c0_init_7_train_7_seed2_r2.pt"),
    3: Path("experiments/convolutional/stage1_same_base/c0_init_7_train_7_seed3_r2.pt"),
}
METRICS = {
    0: Path("experiments/convolutional/stage1_operators/c0_init_7_train_7_r2.json"),
    1: Path("experiments/convolutional/stage1_same_base/c0_init_7_train_7_seed1_r2.json"),
    2: Path("experiments/convolutional/stage1_same_base/c0_init_7_train_7_seed2_r2.json"),
    3: Path("experiments/convolutional/stage1_same_base/c0_init_7_train_7_seed3_r2.json"),
}
COMPONENTS = [
    ("head.1", "L", "left"),
    ("head.1", "R", "right"),
    ("head.1", "UV", "left"),
    ("head.4", "L", "left"),
    ("head.4", "UV", "left"),
    ("head.4", "R", "right"),
]


def main() -> None:
    base_model = s0.load_model(BASE)
    images, labels = s0.load_cifar_test(ROOT)
    directions = {
        "head.1_L": s1a.class_direction(base_model, images, labels, 0, "head1_L"),
        "head.1_R": s1a.class_direction(base_model, images, labels, 0, "head1_R"),
        "head.4_L": s1a.class_direction(base_model, images, labels, 0, "head4_L"),
        "head.4_R": s1a.class_direction(base_model, images, labels, 0, "head4_R"),
    }

    operators: dict[int, s0.Operator] = {}
    metrics: dict[int, dict[str, object]] = {}
    for seed in SEEDS:
        op = s0.Operator(RANK)
        op.load_state_dict(torch.load(PATHS[seed], map_location="cpu", weights_only=True))
        operators[seed] = op
        metrics[seed] = json.loads(METRICS[seed].read_text())

    print("seed | acc_forget | acc_retain | kl")
    for seed in SEEDS:
        m = metrics[seed]["metrics"]
        print(
            f"{seed} | {m['acc_forget']:.4f} | {m['acc_retain_macro']:.4f} | {m['kl_s_o']:.4f}"
        )

    parts: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    for seed, op in operators.items():
        parts[seed] = {
            f"{name}_{kind}": s1a.svd_parts(s1a.edits(op, name)[kind])
            for name in ("head.1", "head.4")
            for kind in ("L", "R", "UV")
        }

    print("\ncomponent | mean_pair_overlap | min | max | alignment per seed | mean_alignment")
    for name, kind, side in COMPONENTS:
        vectors = {}
        for seed in SEEDS:
            u, _, vh = parts[seed][f"{name}_{kind}"]
            vectors[seed] = u[:, 0] if side == "left" else vh[0, :]
        overlaps: list[float] = []
        for i, a in enumerate(SEEDS):
            for b in SEEDS[i + 1 :]:
                overlaps.append(abs(float(vectors[a] @ vectors[b])) ** 2)
        target_key = (
            f"{name}_L" if side == "left" else f"{name}_R"
        )
        target = directions[target_key]
        cosines = [abs(float(vectors[seed] @ target)) for seed in SEEDS]
        print(
            f"{name:7s} {kind:2s} {side:5s} | "
            f"{np.mean(overlaps):.3f} | {min(overlaps):.3f} | {max(overlaps):.3f} | "
            f"{', '.join(f'{c:.3f}' for c in cosines)} | {np.mean(cosines):.3f}"
        )


if __name__ == "__main__":
    main()
