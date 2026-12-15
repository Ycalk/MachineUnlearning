r"""Stage 0: direct optimisation of the channel-operator family.

Question this script answers
============================
Given one frozen base model and one frozen oracle, does there exist a
*low-rank* operator of the form

    W' = L W R + U V^T ,      b' = L b + beta

that moves the base into the oracle's behaviour?  We optimise the operator
parameters directly with Adam, for ranks r in {0, 1, 2, 4, 8}, and report
behaviour / KL / relearning metrics.

``r = 0`` is the diagonal-only control: L = diag(sL), R = diag(sR), no
low-rank off-diagonal part and no additive term.

Why this matters
----------------
If direct Adam on a *specific* (base, oracle) pair cannot find a good
low-rank operator, no amortised GNN/RNN controller can predict one either.
If it can, the next question is whether the same rank/path generalises to
held-out seeds and classes.

This is a pilot on the repository's small CIFAR-10 CNN (the checkpoints in
``kaggle_export_cloud``), not on ResNet-18: there is no ResNet-18 cloud in
the repository.  The small CNN is *easier* than ResNet-18 (32/64/128
channels), so a negative result here is a strong warning; a positive result
only establishes existence for this model.

Usage
-----
    python experiments/convolutional/stage0_operator_optimization.py \
        --base   experiments/convolutional/kaggle_export_cloud/pseudo-base-c0/init_7_train_7/weights.pt \
        --oracle experiments/convolutional/kaggle_export_cloud/retain-oracle-c0/init_7_train_7/weights_epoch_30.pt \
        --data-root /tmp/cifar10/cifar-10-batches-py \
        --ranks 0,1,2,4,8 --steps 200 --relearn
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

LOGGER = logging.getLogger("stage0")

CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1)
NUM_CLASSES = 10


class ConvolutionalModel(nn.Module):
    """Architecture of the checkpoints in ``kaggle_export_cloud``."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(input))


@dataclass(frozen=True)
class LayerSpec:
    name: str
    out_dim: int
    in_dim: int
    kind: str  # "conv" or "linear"


LAYER_SPECS: tuple[LayerSpec, ...] = (
    LayerSpec("features.0", 32, 3, "conv"),
    LayerSpec("features.4", 64, 32, "conv"),
    LayerSpec("features.8", 128, 64, "conv"),
    LayerSpec("head.1", 128, 2048, "linear"),
    LayerSpec("head.4", 10, 128, "linear"),
)
BN_SPECS: tuple[tuple[str, int], ...] = (
    ("features.1", 32),
    ("features.5", 64),
    ("features.9", 128),
)


class LayerOperator(nn.Module):
    """L = diag(sL) + AL BL^T, R = diag(sR) + AR BR^T, plus U V^T and beta."""

    def __init__(self, out_dim: int, in_dim: int, rank: int) -> None:
        super().__init__()
        self.rank = rank
        self.sL = nn.Parameter(torch.ones(out_dim))
        self.sR = nn.Parameter(torch.ones(in_dim))
        self.AL = nn.Parameter(torch.randn(out_dim, rank) * 0.01)
        self.BL = nn.Parameter(torch.randn(out_dim, rank) * 0.01)
        self.AR = nn.Parameter(torch.randn(in_dim, rank) * 0.01)
        self.BR = nn.Parameter(torch.randn(in_dim, rank) * 0.01)
        self.U = nn.Parameter(torch.randn(out_dim, rank) * 0.01)
        self.V = nn.Parameter(torch.randn(in_dim, rank) * 0.01)
        self.beta = nn.Parameter(torch.zeros(out_dim))


class BNOperator(nn.Module):
    """Per-channel affine edit of BN weight/bias.

    Running statistics are copied from the base model: ``native_batch_norm``
    cannot backpropagate through ``running_mean``/``running_var``.  Editing
    them would require a custom differentiable BN forward; that is a separate
    experiment.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(channels))
        self.shift = nn.Parameter(torch.zeros(channels))


class Operator(nn.Module):
    def __init__(self, rank: int) -> None:
        super().__init__()
        self.rank = rank
        self.layer_names = [spec.name for spec in LAYER_SPECS]
        self.layers = nn.ModuleList(
            [LayerOperator(spec.out_dim, spec.in_dim, rank) for spec in LAYER_SPECS]
        )
        self.bn_names = [name for name, _ in BN_SPECS]
        self.bns = nn.ModuleList([BNOperator(ch) for _, ch in BN_SPECS])

    def parameter_groups(self, lr: float, bn_lr: float) -> list[dict[str, object]]:
        matrix: list[nn.Parameter] = []
        diag: list[nn.Parameter] = []
        bn: list[nn.Parameter] = []
        for layer in self.layers:
            matrix.extend([layer.AL, layer.BL, layer.AR, layer.BR, layer.U, layer.V])
            diag.extend([layer.sL, layer.sR, layer.beta])
        for bn_op in self.bns:
            bn.extend([bn_op.scale, bn_op.shift])
        return [
            {"params": matrix, "lr": lr, "weight_decay": 1e-4},
            {"params": diag, "lr": lr, "weight_decay": 0.0},
            {"params": bn, "lr": bn_lr, "weight_decay": 0.0},
        ]


@dataclass(frozen=True)
class Metrics:
    acc_all: float
    acc_forget: float
    acc_retain_macro: float
    forget_prob: float
    kl_s_o: float
    kl_o_s: float
    logit_mse: float


def load_cifar_test(root: Path) -> tuple[torch.Tensor, torch.Tensor]:
    with (root / "test_batch").open("rb") as handle:
        data = pickle.load(handle, encoding="bytes")
    images = torch.from_numpy(np.asarray(data[b"data"])).view(-1, 3, 32, 32)
    labels = torch.tensor(data[b"labels"], dtype=torch.long)
    images = (images.float().div_(255.0) - CIFAR_MEAN) / CIFAR_STD
    return images, labels


def load_cifar_train_forget(
    root: Path, forget_class: int, limit: int
) -> tuple[torch.Tensor, torch.Tensor]:
    images: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for index in range(1, 6):
        with (root / f"data_batch_{index}").open("rb") as handle:
            data = pickle.load(handle, encoding="bytes")
        batch_images = torch.from_numpy(np.asarray(data[b"data"])).view(-1, 3, 32, 32)
        batch_labels = torch.tensor(data[b"labels"], dtype=torch.long)
        mask = batch_labels == forget_class
        images.append(batch_images[mask])
        labels.append(batch_labels[mask])
        if sum(len(part) for part in labels) >= limit:
            break
    x = torch.cat(images)[:limit]
    y = torch.cat(labels)[:limit]
    x = (x.float().div_(255.0) - CIFAR_MEAN) / CIFAR_STD
    return x, y


def load_cifar_train_balanced(
    root: Path, forget_class: int, per_class: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``per_class`` forget images and ``per_class`` non-forget images."""
    forget_images: list[torch.Tensor] = []
    forget_labels: list[torch.Tensor] = []
    retain_images: list[torch.Tensor] = []
    retain_labels: list[torch.Tensor] = []
    generator = torch.Generator().manual_seed(0)
    for index in range(1, 6):
        with (root / f"data_batch_{index}").open("rb") as handle:
            data = pickle.load(handle, encoding="bytes")
        batch_images = torch.from_numpy(np.asarray(data[b"data"])).view(-1, 3, 32, 32)
        batch_labels = torch.tensor(data[b"labels"], dtype=torch.long)
        forget_mask = batch_labels == forget_class
        retain_mask = batch_labels != forget_class
        forget_images.append(batch_images[forget_mask])
        forget_labels.append(batch_labels[forget_mask])
        retain_pool = torch.where(retain_mask)[0]
        order = torch.randperm(len(retain_pool), generator=generator)
        selected = retain_pool[order[: max(0, per_class - sum(len(part) for part in retain_labels))]]
        retain_images.append(batch_images[selected])
        retain_labels.append(batch_labels[selected])
        if (
            sum(len(part) for part in forget_labels) >= per_class
            and sum(len(part) for part in retain_labels) >= per_class
        ):
            break
    x = torch.cat(
        [torch.cat(forget_images)[:per_class], torch.cat(retain_images)[:per_class]]
    )
    y = torch.cat(
        [torch.cat(forget_labels)[:per_class], torch.cat(retain_labels)[:per_class]]
    )
    x = (x.float().div_(255.0) - CIFAR_MEAN) / CIFAR_STD
    return x, y


def load_model(path: Path) -> ConvolutionalModel:
    model = ConvolutionalModel()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def infer(model: nn.Module, images: torch.Tensor, batch_size: int = 512) -> torch.Tensor:
    model.eval()
    chunks = [
        model(images[start : start + batch_size])
        for start in range(0, len(images), batch_size)
    ]
    return torch.cat(chunks)


def balanced_indices(
    labels: torch.Tensor, per_class: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    chosen: list[torch.Tensor] = []
    for cls in range(NUM_CLASSES):
        pool = torch.where(labels == cls)[0]
        generator = torch.Generator().manual_seed(seed + cls)
        permutation = torch.randperm(len(pool), generator=generator)
        chosen.append(pool[permutation[:per_class]])
    calibration = torch.cat(chosen)
    mask = torch.ones(len(labels), dtype=torch.bool)
    mask[calibration] = False
    return calibration, torch.where(mask)[0]


def build_state(
    base_state: dict[str, torch.Tensor], operator: Operator
) -> dict[str, torch.Tensor]:
    state = dict(base_state)
    for spec, layer in zip(LAYER_SPECS, operator.layers):
        weight = base_state[f"{spec.name}.weight"]
        bias = base_state[f"{spec.name}.bias"]
        update_l = layer.AL @ layer.BL.T
        update_r = layer.AR @ layer.BR.T

        if spec.kind == "conv":
            operator_l = torch.diag(layer.sL) + update_l
            operator_r = torch.diag(layer.sR) + update_r
            edited = torch.einsum(
                "ab,bcde,cf->afde", operator_l, weight, operator_r
            )
            edited = edited + (layer.U @ layer.V.T)[..., None, None]
            edited_bias = operator_l @ bias + layer.beta
        elif spec.in_dim > 512:
            # Do not materialise R (2048 x 2048): apply it in factored form.
            left = layer.sL[:, None] * weight + layer.AL @ (layer.BL.T @ weight)
            edited = left * layer.sR[None, :] + (left @ layer.AR) @ layer.BR.T
            edited = edited + layer.U @ layer.V.T
            edited_bias = (
                layer.sL * bias + layer.AL @ (layer.BL.T @ bias) + layer.beta
            )
        else:
            operator_l = torch.diag(layer.sL) + update_l
            operator_r = torch.diag(layer.sR) + update_r
            edited = operator_l @ weight @ operator_r + layer.U @ layer.V.T
            edited_bias = operator_l @ bias + layer.beta

        state[f"{spec.name}.weight"] = edited
        state[f"{spec.name}.bias"] = edited_bias

    for (name, _), bn_op in zip(BN_SPECS, operator.bns):
        base_weight = base_state[f"{name}.weight"]
        base_bias = base_state[f"{name}.bias"]
        state[f"{name}.weight"] = base_weight * torch.exp(
            torch.clamp(bn_op.scale, -3.0, 3.0)
        )
        state[f"{name}.bias"] = base_bias + bn_op.shift
    return state


def edited_logits(
    model: nn.Module,
    base_state: dict[str, torch.Tensor],
    operator: Operator,
    images: torch.Tensor,
    batch_size: int = 512,
) -> torch.Tensor:
    state = build_state(base_state, operator)
    chunks = [
        torch.func.functional_call(
            model, state, (images[start : start + batch_size],)
        )
        for start in range(0, len(images), batch_size)
    ]
    return torch.cat(chunks)


def kl_loss(student: torch.Tensor, teacher: torch.Tensor, temperature: float) -> torch.Tensor:
    return F.kl_div(
        F.log_softmax(student / temperature, dim=1),
        F.softmax(teacher / temperature, dim=1),
        reduction="batchmean",
    ) * (temperature**2)


def compute_metrics(
    student: torch.Tensor,
    teacher: torch.Tensor,
    labels: torch.Tensor,
    forget_class: int = 0,
) -> Metrics:
    with torch.no_grad():
        predictions = student.argmax(dim=1)
        acc_all = (predictions == labels).float().mean().item()
        forget_mask = labels == forget_class
        acc_forget = (
            (predictions[forget_mask] == forget_class).float().mean().item()
        )
        retain_accuracies = [
            (predictions[labels == cls] == cls).float().mean().item()
            for cls in range(NUM_CLASSES)
            if cls != forget_class
        ]
        acc_retain_macro = float(np.mean(retain_accuracies))
        forget_prob = F.softmax(student, dim=1)[:, forget_class].mean().item()
        kl_s_o = F.kl_div(
            F.log_softmax(student, dim=1),
            F.softmax(teacher, dim=1),
            reduction="batchmean",
        ).item()
        kl_o_s = F.kl_div(
            F.log_softmax(teacher, dim=1),
            F.softmax(student, dim=1),
            reduction="batchmean",
        ).item()
        logit_mse = F.mse_loss(student, teacher).item()
    return Metrics(
        acc_all=acc_all,
        acc_forget=acc_forget,
        acc_retain_macro=acc_retain_macro,
        forget_prob=forget_prob,
        kl_s_o=kl_s_o,
        kl_o_s=kl_o_s,
        logit_mse=logit_mse,
    )


def optimise_rank(
    rank: int,
    base_model: nn.Module,
    base_state: dict[str, torch.Tensor],
    calibration_images: torch.Tensor,
    calibration_teacher: torch.Tensor,
    heldout_images: torch.Tensor,
    heldout_teacher: torch.Tensor,
    heldout_labels: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, object]:
    torch.manual_seed(args.seed + rank)
    operator = Operator(rank)
    optimiser = torch.optim.Adam(
        operator.parameter_groups(args.lr, args.bn_lr)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.steps, eta_min=args.lr * 0.05
    )

    def evaluate() -> Metrics:
        with torch.no_grad():
            logits = edited_logits(
                base_model, base_state, operator, heldout_images
            )
        return compute_metrics(logits, heldout_teacher, heldout_labels, args.forget_class)

    best_metrics = evaluate()
    best_state = {
        key: value.detach().clone() for key, value in operator.state_dict().items()
    }
    best_step = 0
    history: list[dict[str, object]] = [
        {"step": 0, "loss": None, "metrics": best_metrics.__dict__}
    ]

    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        indices = torch.randint(
            0, len(calibration_images), (args.batch_size,), dtype=torch.long
        )
        student = edited_logits(
            base_model,
            base_state,
            operator,
            calibration_images[indices],
            batch_size=args.batch_size,
        )
        loss = kl_loss(student, calibration_teacher[indices], args.temperature)
        regularizer = sum(
            parameter.pow(2).mean()
            for layer in operator.layers
            for parameter in (
                layer.AL,
                layer.BL,
                layer.AR,
                layer.BR,
                layer.U,
                layer.V,
            )
            if parameter.numel() > 0
        )
        loss = loss + 1e-4 * regularizer
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        scheduler.step()

        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate()
            entry = {"step": step, "loss": loss.item(), "metrics": metrics.__dict__}
            history.append(entry)
            LOGGER.info(
                "r=%d step=%d loss=%.4f acc_forget=%.4f acc_retain=%.4f kl=%.4f",
                rank,
                step,
                loss.item(),
                metrics.acc_forget,
                metrics.acc_retain_macro,
                metrics.kl_s_o,
            )
            if metrics.kl_s_o < best_metrics.kl_s_o:
                best_metrics = metrics
                best_step = step
                best_state = {
                    key: value.detach().clone()
                    for key, value in operator.state_dict().items()
                }

    elapsed = time.perf_counter() - started
    LOGGER.info(
        "r=%d done in %.1fs; best step=%d kl=%.4f acc_forget=%.4f acc_retain=%.4f",
        rank,
        elapsed,
        best_step,
        best_metrics.kl_s_o,
        best_metrics.acc_forget,
        best_metrics.acc_retain_macro,
    )
    return {
        "rank": rank,
        "best_step": best_step,
        "elapsed_seconds": elapsed,
        "best_metrics": best_metrics.__dict__,
        "best_state": best_state,
        "history": history,
    }


def materialise(
    base_model: nn.Module,
    base_state: dict[str, torch.Tensor],
    operator: Operator,
    operator_state: dict[str, torch.Tensor],
) -> ConvolutionalModel:
    operator.load_state_dict(operator_state)
    state = build_state(base_state, operator)
    detached = {key: value.detach().clone() for key, value in state.items()}
    model = ConvolutionalModel()
    model.load_state_dict(detached)
    model.eval()
    return model


def relearn_attack(
    model: nn.Module,
    attack_images: torch.Tensor,
    attack_labels: torch.Tensor,
    test_images: torch.Tensor,
    test_labels: torch.Tensor,
    mode: str,
    args: argparse.Namespace,
) -> dict[str, object]:
    """Balanced relearning attack.

    ``head`` freezes the feature extractor and fine-tunes only the final
    classifier on a balanced forget/retain set.  It is a linear probe on the
    penultimate features: if class information survived the edit, the head
    recovers it quickly.  ``full`` fine-tunes every parameter; it is more
    destructive and should use a smaller learning rate.
    """
    torch.manual_seed(args.seed)
    if mode == "head":
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.head[4].parameters():
            parameter.requires_grad_(True)
        parameters = list(model.head[4].parameters())
        learning_rate = args.relearn_lr
    else:
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        parameters = list(model.parameters())
        learning_rate = args.relearn_lr

    optimiser = torch.optim.Adam(
        parameters, lr=learning_rate, weight_decay=1e-4
    )
    model.train()
    history: list[dict[str, object]] = []
    for epoch in range(1, args.relearn_epochs + 1):
        permutation = torch.randperm(len(attack_images))
        for start in range(0, len(attack_images), args.relearn_batch_size):
            indices = permutation[start : start + args.relearn_batch_size]
            logits = model(attack_images[indices])
            loss = F.cross_entropy(logits, attack_labels[indices])
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
        with torch.no_grad():
            test_logits = model(test_images)
        metrics = compute_metrics(
            test_logits, test_logits, test_labels, args.forget_class
        )
        history.append({"epoch": epoch, "metrics": metrics.__dict__})
        LOGGER.info(
            "relearn[%s] epoch=%d acc_forget=%.4f acc_retain=%.4f",
            mode,
            epoch,
            metrics.acc_forget,
            metrics.acc_retain_macro,
        )
    model.eval()
    return {"mode": mode, "history": history, "final": history[-1]["metrics"] if history else None}


def inspect_operator(operator: Operator) -> list[dict[str, float | str]]:
    """Norms of each factor, to see which part of the family actually moved."""
    rows: list[dict[str, float | str]] = []
    with torch.no_grad():
        for spec, layer in zip(LAYER_SPECS, operator.layers):
            update_l = layer.AL @ layer.BL.T
            update_r = layer.AR @ layer.BR.T
            operator_l = torch.diag(layer.sL) + update_l
            operator_r = torch.diag(layer.sR) + update_r
            rows.append(
                {
                    "layer": spec.name,
                    "norm_L_minus_I": (operator_l - torch.eye(spec.out_dim)).norm().item(),
                    "norm_R_minus_I": (operator_r - torch.eye(spec.in_dim)).norm().item(),
                    "norm_lowrank_L": update_l.norm().item(),
                    "norm_lowrank_R": update_r.norm().item(),
                    "norm_UVt": (layer.U @ layer.V.T).norm().item(),
                    "norm_beta": layer.beta.norm().item(),
                    "norm_sL_minus_1": (layer.sL - 1.0).norm().item(),
                    "norm_sR_minus_1": (layer.sR - 1.0).norm().item(),
                }
            )
        for (name, _), bn_op in zip(BN_SPECS, operator.bns):
            rows.append(
                {
                    "layer": name,
                    "norm_bn_scale": bn_op.scale.norm().item(),
                    "norm_bn_shift": bn_op.shift.norm().item(),
                }
            )
    return rows


def parse_ranks(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("stage0_results.json"))
    parser.add_argument("--ranks", type=parse_ranks, default=[0, 1, 2, 4, 8])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--bn-lr", type=float, default=0.001)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--calib-per-class", type=int, default=400)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--forget-class", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--relearn", action="store_true")
    parser.add_argument(
        "--relearn-mode", choices=("head", "full"), default="head"
    )
    parser.add_argument("--relearn-epochs", type=int, default=5)
    parser.add_argument("--relearn-lr", type=float, default=1e-3)
    parser.add_argument("--relearn-batch-size", type=int, default=128)
    parser.add_argument(
        "--relearn-samples", type=int, default=500, help="per-class samples"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = parse_args(argv)

    base_model = load_model(args.base)
    oracle_model = load_model(args.oracle)
    base_state = {
        key: value.detach().clone() for key, value in base_model.state_dict().items()
    }

    test_images, test_labels = load_cifar_test(args.data_root)
    calibration_idx, heldout_idx = balanced_indices(
        test_labels, args.calib_per_class, args.seed
    )
    calibration_images = test_images[calibration_idx]
    calibration_labels = test_labels[calibration_idx]
    heldout_images = test_images[heldout_idx]
    heldout_labels = test_labels[heldout_idx]

    LOGGER.info(
        "calibration=%d heldout=%d (forget=%d)",
        len(calibration_images),
        len(heldout_images),
        int((heldout_labels == args.forget_class).sum()),
    )

    oracle_logits_all = infer(oracle_model, test_images)
    oracle_calibration = oracle_logits_all[calibration_idx]
    oracle_heldout = oracle_logits_all[heldout_idx]

    base_heldout = infer(base_model, heldout_images)
    baselines = {
        "base": compute_metrics(
            base_heldout, oracle_heldout, heldout_labels, args.forget_class
        ).__dict__,
        "oracle": compute_metrics(
            oracle_heldout, oracle_heldout, heldout_labels, args.forget_class
        ).__dict__,
    }
    LOGGER.info(
        "baseline base: acc_forget=%.4f acc_retain=%.4f kl=%.4f",
        baselines["base"]["acc_forget"],
        baselines["base"]["acc_retain_macro"],
        baselines["base"]["kl_s_o"],
    )
    LOGGER.info(
        "baseline oracle: acc_forget=%.4f acc_retain=%.4f",
        baselines["oracle"]["acc_forget"],
        baselines["oracle"]["acc_retain_macro"],
    )

    results: dict[str, object] = {
        "config": {
            "base": str(args.base),
            "oracle": str(args.oracle),
            "ranks": args.ranks,
            "steps": args.steps,
            "calibration": len(calibration_images),
            "heldout": len(heldout_images),
            "forget_class": args.forget_class,
        },
        "baselines": baselines,
        "ranks": [],
    }

    rank_results: dict[int, dict[str, object]] = {}
    for rank in args.ranks:
        rank_result = optimise_rank(
            rank,
            base_model,
            base_state,
            calibration_images,
            oracle_calibration,
            heldout_images,
            oracle_heldout,
            heldout_labels,
            args,
        )
        rank_results[rank] = rank_result
        serialisable = {
            key: value for key, value in rank_result.items() if key != "best_state"
        }
        results["ranks"].append(serialisable)  # type: ignore[index]

    operators_path = args.out.with_name(args.out.stem + "_operators.pt")
    torch.save(
        {rank: result["best_state"] for rank, result in rank_results.items()},
        operators_path,
    )
    results["operator_file"] = str(operators_path)

    inspection: dict[str, object] = {}
    for rank, rank_result in rank_results.items():
        inspected_operator = Operator(rank)
        inspected_operator.load_state_dict(rank_result["best_state"])
        inspection[str(rank)] = inspect_operator(inspected_operator)
    results["inspection"] = inspection

    best_rank = min(
        rank_results,
        key=lambda r: rank_results[r]["best_metrics"]["kl_s_o"],  # type: ignore[index]
    )

    if args.relearn:
        attack_images, attack_labels = load_cifar_train_balanced(
            args.data_root, args.forget_class, args.relearn_samples
        )
        LOGGER.info("relearn samples=%d (balanced)", len(attack_images))
        relearn: dict[str, object] = {}
        for name, checkpoint in (("base", args.base), ("oracle", args.oracle)):
            relearn[name] = relearn_attack(
                load_model(checkpoint),
                attack_images,
                attack_labels,
                test_images,
                test_labels,
                args.relearn_mode,
                args,
            )
        best_operator = Operator(best_rank)
        best_operator.load_state_dict(rank_results[best_rank]["best_state"])
        edited_model = materialise(
            base_model,
            base_state,
            best_operator,
            rank_results[best_rank]["best_state"],
        )
        relearn["best_rank"] = best_rank
        relearn["edited"] = relearn_attack(
            edited_model,
            attack_images,
            attack_labels,
            test_images,
            test_labels,
            args.relearn_mode,
            args,
        )
        results["relearn"] = relearn

    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    LOGGER.info("saved %s", args.out)

    print("\nrank | acc_forget | acc_retain | kl_s_o | forget_prob | logit_mse")
    print(
        "base | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f}".format(
            baselines["base"]["acc_forget"],
            baselines["base"]["acc_retain_macro"],
            baselines["base"]["kl_s_o"],
            baselines["base"]["forget_prob"],
            baselines["base"]["logit_mse"],
        )
    )
    print(
        "oracle | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f}".format(
            baselines["oracle"]["acc_forget"],
            baselines["oracle"]["acc_retain_macro"],
            baselines["oracle"]["kl_s_o"],
            baselines["oracle"]["forget_prob"],
            baselines["oracle"]["logit_mse"],
        )
    )
    for rank in args.ranks:
        metrics = rank_results[rank]["best_metrics"]
        print(
            "{} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f}".format(
                rank,
                metrics["acc_forget"],
                metrics["acc_retain_macro"],
                metrics["kl_s_o"],
                metrics["forget_prob"],
                metrics["logit_mse"],
            )
        )
    print(f"\nbest rank r={best_rank}; operator factor norms")
    for row in inspection[str(best_rank)]:
        print(row)

    if args.relearn:
        print("\nrelearning (mode=%s)" % args.relearn_mode)
        for name in ("base", "oracle", "edited"):
            final = results["relearn"][name]["final"]  # type: ignore[index]
            print(
                "{} | acc_forget={:.4f} | acc_retain={:.4f}".format(
                    name, final["acc_forget"], final["acc_retain_macro"]
                )
            )


if __name__ == "__main__":
    main()
