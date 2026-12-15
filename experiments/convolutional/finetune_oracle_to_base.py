r"""Дообучение retain-оракула в псевдо-базу через дистилляцию знаний (KD).

Зачем
=====
Оракул ``A(D \ D_f)`` не знает забытый класс, но его ствол уже лежит в своём basin.
База ``A(D)`` знает класс, но её каналы переставлены относительно оракула. Нужна
модель-мост: функционально как база (знает класс), но в gauge оракула (ствол не
переставлен). Такая псевдо-база даёт причинную пару ``(псевдо-база, оракул)`` для
обучения редактора весов: разница пары — это в основном забытый класс, а не шум сида.

Рецепт
======
Учитель — база, студент — оракул. Студент учится по мягким выходам учителя:

    L = ce_weight * CE(y, p_student)
        + kd_weight * T^2 * KL(p_base^T || p_student^T)

Дополнительно можно включить ``retain_kl_weight``: KL к оракулу на сохранённых
классах. Это удерживает retain-поведение оракула, пока класс учится у базы.

Критично: учитель всегда в ``eval()`` и под ``torch.no_grad()``. Иначе BatchNorm
обновляет running-статистики базы, и «учитель» меняется по ходу обучения. Пайплайн
проверяет это отпечатком state_dict учителя до и после и падает, если они разошлись.

Метрики
=======
Поведенческие: accuracy по классам, macro-accuracy на retain, KL в обе стороны между
псевдо-базой, базой и оракулом (all / forget / retain).

Gauge: линейная CKA и Procrustes-невязка на эмбеддинге, плюс ``p_match`` — доля
каналов, у которых лучшая корреляция приходится на тот же индекс. ``p_match`` здесь
считается по средним по пространству активациям каналов (дешёвый proxy, не точная
метрика из ``layer_alignment_and_transplant.ipynb``).

Запуск
======
    poetry run python finetune_oracle_to_base.py \
        --base-checkpoint kaggle_export_cloud/full-baseline/init_7_train_7/weights_epoch_30.pt \
        --oracle-checkpoint kaggle_export_cloud/retain-oracle-c0/init_7_train_7/weights_epoch_30.pt \
        --forget-class 0 \
        --output-dir pseudo_bases/c0_init_7_train_7 \
        --epochs 5 --learning-rate 1e-3 --kd-temperature 2.0 \
        --ce-weight 0.5 --kd-weight 1.0

Выгрузка в Kaggle Models:

    poetry run python finetune_oracle_to_base.py ... \
        --upload --kaggle-handle ycalkk/convolutional-unlearning-cloud

По умолчанию вариация называется ``pseudo-base-c{N}``; для targeted-режима
(``--kd-scope forget`` или ``--retain-kl-weight > 0``) —
``pseudo-base-kd-targeted-c{N}``. Имя можно переопределить ``--variant-name``.
Нужны Kaggle credentials: ``~/.kaggle/kaggle.json`` или ``kagglehub.login()``.
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from collections.abc import Sized
from pathlib import Path
from typing import Literal, cast

import kagglehub
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.hooks import RemovableHandle
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_all_models import ConvolutionalModel, state_fingerprint  # noqa: E402

LOGGER = logging.getLogger("finetune_oracle_to_base")

CIFAR10_MEAN: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: tuple[float, float, float] = (0.2023, 0.1994, 0.2010)
NUM_CLASSES: int = 10
STAGE_NAMES: tuple[str, ...] = ("S5_block1", "S4_block2", "S3_block3", "S2_embedding")
CKA_MAX_SAMPLES: int = 512
KAGGLE_MODEL_HANDLE: str = "ycalkk/convolutional-unlearning-cloud"
CifarSample = tuple[torch.Tensor, int]


class FineTuneConfig(BaseModel):
    """Полная конфигурация запуска; сохраняется в ``experiment_metadata.json``."""

    base_checkpoint: str
    oracle_checkpoint: str
    forget_class: int
    output_dir: str
    data_root: str | None
    download: bool
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    kd_temperature: float
    ce_weight: float
    kd_weight: float
    retain_kl_weight: float
    kd_scope: Literal["all", "forget"]
    optimizer: Literal["adam", "adamw"]
    seed: int
    device: str
    limit_train_samples: int | None
    limit_eval_samples: int | None
    save_epoch_checkpoints: bool
    upload: bool = False
    kaggle_handle: str = KAGGLE_MODEL_HANDLE
    variant_name: str = ""
    version_notes: str | None = None
    license_name: str | None = None


class EpochMetrics(BaseModel):
    epoch: int
    duration_seconds: float
    learning_rate: float
    train_loss: float
    train_ce: float
    train_kd: float
    train_retain_kd: float
    train_accuracy: float
    train_forget_accuracy: float
    train_retain_macro_accuracy: float


class BehaviorMetrics(BaseModel):
    accuracy_per_class: dict[int, float]
    accuracy_forget: float
    accuracy_retain_macro: float
    accuracy_all: float
    kl_base_to_model: dict[str, float]
    kl_model_to_base: dict[str, float]
    kl_oracle_to_model: dict[str, float]
    kl_model_to_oracle: dict[str, float]


class GaugeMetrics(BaseModel):
    cka_to_base: dict[str, float]
    cka_to_oracle: dict[str, float]
    p_match_to_base: dict[str, float]
    p_match_to_oracle: dict[str, float]
    procrustes_s2_to_base: float
    procrustes_s2_to_oracle: float


class FineTuneRecord(BaseModel):
    config: FineTuneConfig
    base_checkpoint_fingerprint: str
    oracle_checkpoint_fingerprint: str
    student_checkpoint_fingerprint: str
    teacher_fingerprint_before: str
    teacher_fingerprint_after: str
    elapsed_seconds: float
    epoch_metrics: list[EpochMetrics]
    behavior: BehaviorMetrics
    gauge: GaugeMetrics
    kaggle_target: str | None = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Запрошен CUDA, но CUDA недоступна.")
    return torch.device(requested)


def resolve_data_root(data_root: str | None) -> Path:
    """Возвращает root, в котором torchvision ищет ``cifar-10-batches-py``."""
    if data_root is not None:
        root = Path(data_root)
        if root.name == "cifar-10-batches-py":
            return root.parent
        return root

    versions = (
        Path.home()
        / ".cache"
        / "kagglehub"
        / "datasets"
        / "pankrzysiu"
        / "cifar10-python"
        / "versions"
    )
    candidates = sorted(versions.glob("*/cifar-10-batches-py"))
    if candidates:
        return candidates[-1].parent
    return Path("./data")


def load_model(path: Path, device: torch.device) -> ConvolutionalModel:
    if not path.is_file():
        raise FileNotFoundError(f"Чекпоинт не найден: {path}")
    model = ConvolutionalModel()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device)


def build_datasets(
    root: Path, download: bool
) -> tuple[Dataset[CifarSample], Dataset[CifarSample]]:
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    if not (root / "cifar-10-batches-py").is_dir() and not download:
        raise FileNotFoundError(
            f"CIFAR-10 не найден в {root}. Передайте --data-root или --download."
        )
    train_dataset = datasets.CIFAR10(
        root=str(root), train=True, transform=train_transform, download=download
    )
    eval_dataset = datasets.CIFAR10(
        root=str(root), train=False, transform=eval_transform, download=download
    )
    return train_dataset, eval_dataset


def maybe_subset(
    dataset: Dataset[CifarSample], limit: int | None, seed: int
) -> Dataset[CifarSample]:
    dataset_length = len(cast(Sized, dataset))
    if limit is None or limit >= dataset_length:
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(dataset_length, generator=generator)[:limit].tolist()
    return Subset(dataset, indices)


def build_loader(
    dataset: Dataset[CifarSample], batch_size: int, shuffle: bool, seed: int
) -> DataLoader[CifarSample]:
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
    )


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """KL(teacher^T || student^T), умноженная на T^2, опционально по маске."""
    if mask is not None:
        student_logits = student_logits[mask]
        teacher_logits = teacher_logits[mask]
    if student_logits.numel() == 0:
        return student_logits.new_zeros(())
    log_student = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    return F.kl_div(log_student, teacher_probs, reduction="batchmean") * (
        temperature**2
    )


@torch.no_grad()
def collect_logits(
    model: nn.Module, loader: DataLoader[CifarSample], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits_chunks: list[torch.Tensor] = []
    target_chunks: list[torch.Tensor] = []
    for images, targets in loader:
        logits_chunks.append(model(images.to(device)).cpu())
        target_chunks.append(targets)
    return torch.cat(logits_chunks), torch.cat(target_chunks)


@torch.no_grad()
def capture_activations(
    model: nn.Module,
    loader: DataLoader[CifarSample],
    device: torch.device,
    max_samples: int = CKA_MAX_SAMPLES,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Возвращает для каждой стадии (flat, channel_mean) на первых max_samples."""
    flat_chunks: dict[str, list[torch.Tensor]] = {name: [] for name in STAGE_NAMES}
    mean_chunks: dict[str, list[torch.Tensor]] = {name: [] for name in STAGE_NAMES}
    handles: list[RemovableHandle] = []

    def register(name: str, module: nn.Module) -> None:
        def hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
            detached = output.detach()
            flat_chunks[name].append(detached.flatten(1).cpu())
            if detached.ndim == 4:
                mean_chunks[name].append(detached.mean(dim=(2, 3)).cpu())
            else:
                mean_chunks[name].append(detached.cpu())

        handles.append(module.register_forward_hook(hook))

    model.eval()
    features = cast(nn.Sequential, model.features)
    head = cast(nn.Sequential, model.head)
    register("S5_block1", features[3])
    register("S4_block2", features[7])
    register("S3_block3", features[11])
    register("S2_embedding", head[1])

    seen = 0
    try:
        for images, _ in loader:
            model(images.to(device))
            seen += images.size(0)
            if seen >= max_samples:
                break
    finally:
        for handle in handles:
            handle.remove()

    return {
        name: (
            torch.cat(flat_chunks[name])[:max_samples],
            torch.cat(mean_chunks[name])[:max_samples],
        )
        for name in STAGE_NAMES
    }


def linear_cka(first: torch.Tensor, second: torch.Tensor) -> float:
    first = first - first.mean(dim=0, keepdim=True)
    second = second - second.mean(dim=0, keepdim=True)
    gram_first = first @ first.T
    gram_second = second @ second.T
    numerator = (gram_first * gram_second).sum()
    denominator = torch.sqrt(
        (gram_first * gram_first).sum() * (gram_second * gram_second).sum()
    ).clamp_min(1e-12)
    return float(numerator / denominator)


def procrustes_residual(first: torch.Tensor, second: torch.Tensor) -> float:
    first = first - first.mean(dim=0, keepdim=True)
    second = second - second.mean(dim=0, keepdim=True)
    left, _, right_t = torch.linalg.svd(first.T @ second, full_matrices=False)
    rotation = left @ right_t
    return float(
        torch.linalg.norm(first @ rotation - second)
        / torch.linalg.norm(second).clamp_min(1e-12)
    )


def channel_match(first: torch.Tensor, second: torch.Tensor) -> float:
    """Доля каналов, у которых argmax корреляции совпал с тем же индексом."""
    first = first - first.mean(dim=0, keepdim=True)
    second = second - second.mean(dim=0, keepdim=True)
    first = first / first.norm(dim=0, keepdim=True).clamp_min(1e-8)
    second = second / second.norm(dim=0, keepdim=True).clamp_min(1e-8)
    correlation = first.T @ second
    diagonal = torch.arange(correlation.shape[0])
    return float((correlation.argmax(dim=1) == diagonal).float().mean())


def kl_divergence(first: torch.Tensor, second: torch.Tensor) -> float:
    log_first = F.log_softmax(first, dim=-1)
    probs_first = log_first.exp()
    log_second = F.log_softmax(second, dim=-1)
    return float((probs_first * (log_first - log_second)).sum(dim=-1).mean())


def split_kl(
    first: torch.Tensor,
    second: torch.Tensor,
    targets: torch.Tensor,
    forget_class: int,
) -> dict[str, float]:
    forget_mask = targets == forget_class
    retain_mask = ~forget_mask

    def safe(first_part: torch.Tensor, second_part: torch.Tensor) -> float:
        if first_part.numel() == 0 or second_part.numel() == 0:
            return float("nan")
        return kl_divergence(first_part, second_part)

    return {
        "all": safe(first, second),
        "forget": safe(first[forget_mask], second[forget_mask]),
        "retain": safe(first[retain_mask], second[retain_mask]),
    }


def accuracy_metrics(
    logits: torch.Tensor, targets: torch.Tensor, forget_class: int
) -> tuple[dict[int, float], float, float, float]:
    predictions = logits.argmax(dim=-1)
    per_class: dict[int, float] = {}
    for class_index in range(NUM_CLASSES):
        mask = targets == class_index
        if bool(mask.any()):
            per_class[class_index] = float(
                (predictions[mask] == class_index).float().mean()
            )
    forget_accuracy = per_class.get(forget_class, float("nan"))
    retain_values = [
        value for class_index, value in per_class.items() if class_index != forget_class
    ]
    retain_macro = float(np.mean(retain_values)) if retain_values else float("nan")
    overall = float((predictions == targets).float().mean())
    return per_class, forget_accuracy, retain_macro, overall


def evaluate(
    student: nn.Module,
    base: nn.Module,
    oracle: nn.Module,
    loader: DataLoader[CifarSample],
    device: torch.device,
    forget_class: int,
) -> tuple[BehaviorMetrics, GaugeMetrics]:
    student_logits, targets = collect_logits(student, loader, device)
    base_logits, _ = collect_logits(base, loader, device)
    oracle_logits, _ = collect_logits(oracle, loader, device)

    per_class, forget_accuracy, retain_macro, overall = accuracy_metrics(
        student_logits, targets, forget_class
    )
    behavior = BehaviorMetrics(
        accuracy_per_class=per_class,
        accuracy_forget=forget_accuracy,
        accuracy_retain_macro=retain_macro,
        accuracy_all=overall,
        kl_base_to_model=split_kl(base_logits, student_logits, targets, forget_class),
        kl_model_to_base=split_kl(student_logits, base_logits, targets, forget_class),
        kl_oracle_to_model=split_kl(
            oracle_logits, student_logits, targets, forget_class
        ),
        kl_model_to_oracle=split_kl(
            student_logits, oracle_logits, targets, forget_class
        ),
    )

    student_activations = capture_activations(student, loader, device)
    base_activations = capture_activations(base, loader, device)
    oracle_activations = capture_activations(oracle, loader, device)

    gauge = GaugeMetrics(
        cka_to_base={
            stage: linear_cka(student_activations[stage][0], base_activations[stage][0])
            for stage in STAGE_NAMES
        },
        cka_to_oracle={
            stage: linear_cka(
                student_activations[stage][0], oracle_activations[stage][0]
            )
            for stage in STAGE_NAMES
        },
        p_match_to_base={
            stage: channel_match(
                student_activations[stage][1], base_activations[stage][1]
            )
            for stage in STAGE_NAMES
        },
        p_match_to_oracle={
            stage: channel_match(
                student_activations[stage][1], oracle_activations[stage][1]
            )
            for stage in STAGE_NAMES
        },
        procrustes_s2_to_base=procrustes_residual(
            student_activations["S2_embedding"][0],
            base_activations["S2_embedding"][0],
        ),
        procrustes_s2_to_oracle=procrustes_residual(
            student_activations["S2_embedding"][0],
            oracle_activations["S2_embedding"][0],
        ),
    )
    return behavior, gauge


def default_variant_name(
    forget_class: int, kd_scope: str, retain_kl_weight: float
) -> str:
    """Каноническое имя вариации для Kaggle Models."""
    if kd_scope == "forget" or retain_kl_weight > 0.0:
        return f"pseudo-base-kd-targeted-c{forget_class}"
    return f"pseudo-base-c{forget_class}"


def kaggle_model_handle(model_handle: str, variant_name: str) -> str:
    return f"{model_handle.rstrip('/')}/pyTorch/{variant_name}"


def checkpoint_label(path: str) -> str:
    parts = Path(path).parts
    return "/".join(parts[-3:]) if len(parts) >= 3 else str(Path(path))


def build_version_notes(record: FineTuneRecord) -> str:
    config = record.config
    return (
        f"KD pseudo-base c{config.forget_class}: "
        f"teacher={checkpoint_label(config.base_checkpoint)}, "
        f"student={checkpoint_label(config.oracle_checkpoint)}; "
        f"T={config.kd_temperature}, lr={config.learning_rate}, "
        f"epochs={config.epochs}, ce={config.ce_weight}, kd={config.kd_weight}, "
        f"retain_kl={config.retain_kl_weight}, scope={config.kd_scope}; "
        f"acc_forget={record.behavior.accuracy_forget:.4f}, "
        f"acc_retain_macro={record.behavior.accuracy_retain_macro:.4f}, "
        f"p_match_oracle_S3="
        f"{record.gauge.p_match_to_oracle['S3_block3']:.4f}, "
        f"procrustes_s2_oracle={record.gauge.procrustes_s2_to_oracle:.4f}"
    )


def upload_to_kaggle(record: FineTuneRecord, output_dir: Path, target: str) -> None:
    notes = record.config.version_notes or build_version_notes(record)
    kagglehub.model_upload(
        handle=target,
        local_model_dir=str(output_dir),
        license_name=record.config.license_name,
        version_notes=notes,
    )


def run(config: FineTuneConfig) -> FineTuneRecord:
    started = time.perf_counter()
    set_seed(config.seed)
    device = resolve_device(config.device)

    base = load_model(Path(config.base_checkpoint), device).eval()
    oracle = load_model(Path(config.oracle_checkpoint), device).eval()
    student = load_model(Path(config.oracle_checkpoint), device)

    teacher_before = state_fingerprint(base.state_dict())
    oracle_fingerprint = state_fingerprint(oracle.state_dict())

    root = resolve_data_root(config.data_root)
    train_dataset, eval_dataset = build_datasets(root, config.download)
    train_dataset = maybe_subset(train_dataset, config.limit_train_samples, config.seed)
    eval_dataset = maybe_subset(
        eval_dataset, config.limit_eval_samples, config.seed + 1
    )
    train_loader = build_loader(
        train_dataset, config.batch_size, shuffle=True, seed=config.seed
    )
    eval_loader = build_loader(
        eval_dataset, config.batch_size, shuffle=False, seed=config.seed
    )
    LOGGER.info(
        "train=%d eval=%d device=%s",
        len(cast(Sized, train_dataset)),
        len(cast(Sized, eval_dataset)),
        device,
    )

    optimizer_class = (
        torch.optim.Adam if config.optimizer == "adam" else torch.optim.AdamW
    )
    optimizer = optimizer_class(
        student.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    epoch_metrics: list[EpochMetrics] = []
    for epoch in range(1, config.epochs + 1):
        epoch_started = time.perf_counter()
        student.train()
        base.eval()
        oracle.eval()

        total_samples = 0
        loss_sum = 0.0
        ce_sum = 0.0
        kd_sum = 0.0
        kd_count = 0
        retain_kd_sum = 0.0
        retain_kd_count = 0
        correct = 0
        class_totals = torch.zeros(NUM_CLASSES, dtype=torch.int64)
        class_correct = torch.zeros(NUM_CLASSES, dtype=torch.int64)

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            batch_size = targets.size(0)

            student_logits = student(images)
            ce = F.cross_entropy(student_logits, targets)

            if config.kd_weight > 0.0:
                with torch.no_grad():
                    base_logits = base(images)
                if config.kd_scope == "forget":
                    kd_mask = targets == config.forget_class
                    kd = distillation_loss(
                        student_logits,
                        base_logits,
                        config.kd_temperature,
                        kd_mask,
                    )
                    kd_batch_count = int(kd_mask.sum())
                else:
                    kd = distillation_loss(
                        student_logits,
                        base_logits,
                        config.kd_temperature,
                    )
                    kd_batch_count = batch_size
            else:
                kd = student_logits.new_zeros(())
                kd_batch_count = 0

            if config.retain_kl_weight > 0.0:
                with torch.no_grad():
                    oracle_logits = oracle(images)
                retain_mask = targets != config.forget_class
                retain_kd = distillation_loss(
                    student_logits,
                    oracle_logits,
                    config.kd_temperature,
                    retain_mask,
                )
                retain_kd_batch_count = int(retain_mask.sum())
            else:
                retain_kd = student_logits.new_zeros(())
                retain_kd_batch_count = 0

            loss = (
                config.ce_weight * ce
                + config.kd_weight * kd
                + config.retain_kl_weight * retain_kd
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_samples += batch_size
            loss_sum += float(loss.detach()) * batch_size
            ce_sum += float(ce.detach()) * batch_size
            kd_sum += float(kd.detach()) * kd_batch_count
            kd_count += kd_batch_count
            retain_kd_sum += float(retain_kd.detach()) * retain_kd_batch_count
            retain_kd_count += retain_kd_batch_count

            predictions = student_logits.detach().argmax(dim=-1)
            correct += int((predictions == targets).sum())
            class_totals += torch.bincount(targets, minlength=NUM_CLASSES).cpu()
            class_correct += torch.bincount(
                targets[predictions == targets], minlength=NUM_CLASSES
            ).cpu()

        denominator = max(total_samples, 1)
        forget_total = int(class_totals[config.forget_class])
        forget_correct = int(class_correct[config.forget_class])
        retain_totals = class_totals.clone()
        retain_correct = class_correct.clone()
        retain_totals[config.forget_class] = 0
        retain_correct[config.forget_class] = 0
        retain_macro = float(
            (
                retain_correct[retain_totals > 0] / retain_totals[retain_totals > 0]
            ).mean()
        )

        metrics = EpochMetrics(
            epoch=epoch,
            duration_seconds=round(time.perf_counter() - epoch_started, 3),
            learning_rate=float(optimizer.param_groups[0]["lr"]),
            train_loss=round(loss_sum / denominator, 6),
            train_ce=round(ce_sum / denominator, 6),
            train_kd=round(kd_sum / max(kd_count, 1), 6),
            train_retain_kd=round(retain_kd_sum / max(retain_kd_count, 1), 6),
            train_accuracy=round(correct / denominator, 6),
            train_forget_accuracy=round(forget_correct / max(forget_total, 1), 6),
            train_retain_macro_accuracy=round(retain_macro, 6),
        )
        epoch_metrics.append(metrics)
        LOGGER.info(
            "epoch %d: loss=%.4f ce=%.4f kd=%.4f acc=%.4f forget=%.4f "
            "retain_macro=%.4f (%.1fs)",
            epoch,
            metrics.train_loss,
            metrics.train_ce,
            metrics.train_kd,
            metrics.train_accuracy,
            metrics.train_forget_accuracy,
            metrics.train_retain_macro_accuracy,
            metrics.duration_seconds,
        )

        if config.save_epoch_checkpoints:
            torch.save(
                {
                    key: value.detach().cpu().contiguous()
                    for key, value in student.state_dict().items()
                },
                output_dir / f"weights_epoch_{epoch:02d}.pt",
            )

    teacher_after = state_fingerprint(base.state_dict())
    if teacher_before != teacher_after:
        raise RuntimeError(
            "Состояние учителя изменилось во время обучения: "
            f"{teacher_before} -> {teacher_after}. "
            "Учитель должен быть в eval() и под torch.no_grad()."
        )
    if oracle_fingerprint != state_fingerprint(oracle.state_dict()):
        raise RuntimeError("Состояние оракула изменилось во время обучения.")

    behavior, gauge = evaluate(
        student, base, oracle, eval_loader, device, config.forget_class
    )

    student_state = {
        key: value.detach().cpu().contiguous()
        for key, value in student.state_dict().items()
    }
    student_sha256 = state_fingerprint(student_state)
    torch.save(student_state, output_dir / "weights.pt")

    kaggle_target = (
        kaggle_model_handle(config.kaggle_handle, config.variant_name)
        if config.upload
        else None
    )
    record = FineTuneRecord(
        config=config,
        base_checkpoint_fingerprint=teacher_before,
        oracle_checkpoint_fingerprint=oracle_fingerprint,
        student_checkpoint_fingerprint=student_sha256,
        teacher_fingerprint_before=teacher_before,
        teacher_fingerprint_after=teacher_after,
        elapsed_seconds=round(time.perf_counter() - started, 3),
        epoch_metrics=epoch_metrics,
        behavior=behavior,
        gauge=gauge,
        kaggle_target=kaggle_target,
    )
    (output_dir / "experiment_metadata.json").write_text(
        record.model_dump_json(indent=2), encoding="utf-8"
    )
    LOGGER.info("saved %s", output_dir / "weights.pt")
    LOGGER.info(
        "behavior: acc_forget=%.4f acc_retain_macro=%.4f kl_base=%.4f "
        "kl_oracle_retain=%.4f",
        behavior.accuracy_forget,
        behavior.accuracy_retain_macro,
        behavior.kl_base_to_model["all"],
        behavior.kl_oracle_to_model["retain"],
    )
    LOGGER.info(
        "gauge: p_match_oracle S4=%.4f S3=%.4f; procrustes S2 oracle=%.4f",
        gauge.p_match_to_oracle["S4_block2"],
        gauge.p_match_to_oracle["S3_block3"],
        gauge.procrustes_s2_to_oracle,
    )
    if kaggle_target is not None:
        LOGGER.info("uploading %s to %s", output_dir, kaggle_target)
        upload_to_kaggle(record, output_dir, kaggle_target)
        LOGGER.info("uploaded %s", kaggle_target)
    return record


def parse_args(argv: list[str] | None = None) -> FineTuneConfig:
    parser = argparse.ArgumentParser(
        description="Дообучение retain-оракула в псевдо-базу через KD."
    )
    parser.add_argument("--base-checkpoint", required=True, type=Path)
    parser.add_argument("--oracle-checkpoint", required=True, type=Path)
    parser.add_argument("--forget-class", required=True, type=int)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--kd-temperature", type=float, default=2.0)
    parser.add_argument("--ce-weight", type=float, default=0.5)
    parser.add_argument("--kd-weight", type=float, default=1.0)
    parser.add_argument("--retain-kl-weight", type=float, default=0.0)
    parser.add_argument("--kd-scope", choices=("all", "forget"), default="all")
    parser.add_argument("--optimizer", choices=("adam", "adamw"), default="adam")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit-train-samples", type=int, default=None)
    parser.add_argument("--limit-eval-samples", type=int, default=None)
    parser.add_argument("--save-epoch-checkpoints", action="store_true")
    parser.add_argument(
        "--upload",
        action="store_true",
        help=(
            "Выгрузить output-dir в Kaggle Models. Требуются Kaggle credentials "
            "(~/.kaggle/kaggle.json или kagglehub.login())."
        ),
    )
    parser.add_argument(
        "--kaggle-handle",
        default=KAGGLE_MODEL_HANDLE,
        help=f"Корень модели Kaggle (по умолчанию {KAGGLE_MODEL_HANDLE}).",
    )
    parser.add_argument(
        "--variant-name",
        default=None,
        help=(
            "Имя вариации в Kaggle. По умолчанию pseudo-base-c{N} "
            "или pseudo-base-kd-targeted-c{N}."
        ),
    )
    parser.add_argument("--version-notes", default=None)
    parser.add_argument("--license-name", default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    if not 0 <= args.forget_class < NUM_CLASSES:
        parser.error(f"--forget-class должен быть в [0, {NUM_CLASSES - 1}]")
    if args.epochs < 1:
        parser.error("--epochs должен быть >= 1")
    if args.batch_size < 1:
        parser.error("--batch-size должен быть >= 1")
    if args.kd_temperature <= 0.0:
        parser.error("--kd-temperature должен быть > 0")
    for name in ("ce_weight", "kd_weight", "retain_kl_weight"):
        if getattr(args, name) < 0.0:
            parser.error(f"--{name.replace('_', '-')} должен быть >= 0")
    if args.ce_weight == 0.0 and args.kd_weight == 0.0:
        parser.error("Нужен хотя бы один из --ce-weight / --kd-weight > 0")
    for name in ("limit_train_samples", "limit_eval_samples"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} должен быть >= 1")
    if args.upload and not args.kaggle_handle.strip():
        parser.error("--kaggle-handle не может быть пустым при --upload")

    variant_name = args.variant_name or default_variant_name(
        args.forget_class, args.kd_scope, args.retain_kl_weight
    )

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    return FineTuneConfig(
        base_checkpoint=str(args.base_checkpoint),
        oracle_checkpoint=str(args.oracle_checkpoint),
        forget_class=args.forget_class,
        output_dir=str(args.output_dir),
        data_root=str(args.data_root) if args.data_root is not None else None,
        download=args.download,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        kd_temperature=args.kd_temperature,
        ce_weight=args.ce_weight,
        kd_weight=args.kd_weight,
        retain_kl_weight=args.retain_kl_weight,
        kd_scope=args.kd_scope,
        optimizer=args.optimizer,
        seed=args.seed,
        device=args.device,
        limit_train_samples=args.limit_train_samples,
        limit_eval_samples=args.limit_eval_samples,
        save_epoch_checkpoints=args.save_epoch_checkpoints,
        upload=args.upload,
        kaggle_handle=args.kaggle_handle.strip(),
        variant_name=variant_name,
        version_notes=args.version_notes,
        license_name=args.license_name,
    )


def main(argv: list[str] | None = None) -> int:
    config = parse_args(argv)
    run(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
