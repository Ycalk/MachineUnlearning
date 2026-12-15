r"""Fresh linear probe on penultimate features for Stage 0 ablations.

The head-only relearning attack is confounded by the edited classifier
initialization: a suppressed head recovers slowly even when the features
still encode the class.  This script trains a *fresh* ridge classifier on
frozen 128-d penultimate features, using a balanced 1000-per-class train
split, which directly tests feature-level information.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_layer_ablation as abl  # noqa: E402
import stage0_operator_optimization as s0  # noqa: E402


def load_cifar_train_all(root: Path, per_class: int) -> tuple[torch.Tensor, torch.Tensor]:
    images: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for index in range(1, 6):
        with (root / f"data_batch_{index}").open("rb") as handle:
            data = pickle.load(handle, encoding="bytes")
        batch_images = torch.from_numpy(np.asarray(data[b"data"])).view(-1, 3, 32, 32)
        batch_labels = torch.tensor(data[b"labels"], dtype=torch.long)
        images.append(batch_images)
        labels.append(batch_labels)
    x = torch.cat(images)
    y = torch.cat(labels)
    selected: list[torch.Tensor] = []
    generator = torch.Generator().manual_seed(0)
    for cls in range(10):
        pool = torch.where(y == cls)[0]
        order = torch.randperm(len(pool), generator=generator)
        selected.append(pool[order[:per_class]])
    chosen = torch.cat(selected)
    x = (x[chosen].float().div_(255.0) - s0.CIFAR_MEAN) / s0.CIFAR_STD
    return x, y[chosen]


def extract_features(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    model.eval()
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(images), 512):
            batch = images[start : start + 512]
            chunks.append(model.head[:3](model.features(batch)))
    return torch.cat(chunks)


def ridge_probe(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    ridge: float = 1.0,
) -> s0.Metrics:
    mean = train_features.mean(dim=0, keepdim=True)
    std = train_features.std(dim=0, keepdim=True).clamp_min(1e-5)
    train_x = (train_features - mean) / std
    test_x = (test_features - mean) / std
    train_x = torch.cat(
        [train_x, torch.ones(len(train_x), 1)], dim=1
    )
    test_x = torch.cat([test_x, torch.ones(len(test_x), 1)], dim=1)
    targets = torch.nn.functional.one_hot(train_labels, 10).float()
    gram = train_x.T @ train_x
    gram = gram + ridge * torch.eye(gram.shape[0])
    weights = torch.linalg.solve(gram, train_x.T @ targets)
    test_logits = test_x @ weights
    return s0.compute_metrics(test_logits, test_logits, test_labels, 0)


def main() -> None:
    root = abl.ROOT
    base_model = s0.load_model(abl.BASE)
    oracle_model = s0.load_model(abl.ORACLE)
    base_state = {
        key: value.detach().clone() for key, value in base_model.state_dict().items()
    }
    test_images, test_labels = s0.load_cifar_test(root)
    probe_train_images, probe_train_labels = load_cifar_train_all(root, 1000)
    states = torch.load(abl.OPERATORS, map_location="cpu", weights_only=True)

    all_bn = {n for n, _ in s0.BN_SPECS}
    variants: dict[str, tuple[set[str], set[str]]] = {
        "full": ({spec.name for spec in s0.LAYER_SPECS}, all_bn),
        "head_only": ({"head.1", "head.4"}, all_bn),
        "head1_only": ({"head.1"}, all_bn),
        "classifier_only": ({"head.4"}, all_bn),
        "conv_only": ({"features.0", "features.4", "features.8"}, all_bn),
    }

    models: dict[str, nn.Module] = {"base": base_model, "oracle": oracle_model}
    for name, (keep_layers, keep_bn) in variants.items():
        op = s0.Operator(abl.RANK)
        op.load_state_dict(states[abl.RANK])
        abl.apply_keep(op, keep_layers, keep_bn)
        models[name] = abl.materialise_current(base_state, op)

    print("model | probe_acc_forget | probe_acc_retain")
    for name, model in models.items():
        train_features = extract_features(model, probe_train_images)
        test_features = extract_features(model, test_images)
        metrics = ridge_probe(
            train_features, probe_train_labels, test_features, test_labels
        )
        print(
            "{} | {:.4f} | {:.4f}".format(
                name, metrics.acc_forget, metrics.acc_retain_macro
            )
        )


if __name__ == "__main__":
    main()
