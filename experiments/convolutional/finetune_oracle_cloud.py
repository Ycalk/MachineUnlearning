r"""Дообучение всех 16 вариаций одного класса в облако псевдо-баз.

Для класса ``c`` скрипт проходит по всем комбинациям
``init_{init_seed}_train_{train_seed}`` (4 × 4 = 16), берёт соответствующую пару

    full-baseline/{run}/weights_epoch_30.pt
    retain-oracle-c{c}/{run}/weights_epoch_30.pt

и запускает ``finetune_oracle_to_base.run`` с ``upload=False``. Результат
складывается в

    {output_root}/pseudo-base-c{c}/{run}/weights.pt
    {output_root}/pseudo-base-c{c}/{run}/experiment_metadata.json

После всех ранов вариация ``pseudo-base-c{c}`` целиком выгружается в Kaggle
Models одной версией — так же, как устроены ``full-baseline`` и
``retain-oracle-c{c}``.

Пример:

    cd experiments
    poetry run python -u convolutional/finetune_oracle_cloud.py \
        --forget-class 0 \
        --upload --kaggle-handle ycalkk/convolutional-unlearning-cloud

Тест на двух ранах без выгрузки:

    poetry run python -u convolutional/finetune_oracle_cloud.py \
        --forget-class 0 --runs init_7_train_7 init_42_train_42 \
        --epochs 1 --limit-train-samples 128 --limit-eval-samples 64 \
        --output-root /tmp/pseudo_cloud_test
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

import kagglehub

sys.path.insert(0, str(Path(__file__).resolve().parent))

from finetune_oracle_to_base import (  # noqa: E402
    FineTuneConfig,
    FineTuneRecord,
    run,
)

LOGGER = logging.getLogger("finetune_oracle_cloud")

INIT_SEEDS: tuple[int, ...] = (7, 42, 101, 2026)
TRAIN_SEEDS: tuple[int, ...] = (7, 42, 101, 2026)
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CLOUD_ROOT = SCRIPT_DIR / "kaggle_export_cloud"
DEFAULT_KAGGLE_HANDLE = "ycalkk/convolutional-unlearning-cloud"
DEFAULT_CHECKPOINT_NAME = "weights_epoch_30.pt"
NUM_CLASSES = 10


def all_run_names() -> list[str]:
    return [
        f"init_{init_seed}_train_{train_seed}"
        for init_seed in INIT_SEEDS
        for train_seed in TRAIN_SEEDS
    ]


def parse_train_seed(run_name: str) -> int:
    match = re.fullmatch(r"init_(\d+)_train_(\d+)", run_name)
    if match is None:
        return 0
    return int(match.group(2))


def is_completed(run_dir: Path) -> bool:
    return (run_dir / "weights.pt").is_file() and (
        run_dir / "experiment_metadata.json"
    ).is_file()


def build_variation_notes(
    records: list[FineTuneRecord], forget_class: int, args: argparse.Namespace
) -> str:
    acc_forget = [record.behavior.accuracy_forget for record in records]
    p_match = [record.gauge.p_match_to_oracle["S3_block3"] for record in records]
    return (
        f"KD pseudo-bases c{forget_class}: {len(records)} runs; "
        f"init_seeds={list(INIT_SEEDS)}, train_seeds={list(TRAIN_SEEDS)}; "
        f"T={args.kd_temperature}, lr={args.learning_rate}, epochs={args.epochs}, "
        f"ce={args.ce_weight}, kd={args.kd_weight}, "
        f"retain_kl={args.retain_kl_weight}, scope={args.kd_scope}; "
        f"acc_forget={min(acc_forget):.4f}..{max(acc_forget):.4f}, "
        f"p_match_oracle_S3={min(p_match):.4f}..{max(p_match):.4f}"
    )


def write_variation_metadata(
    variation_dir: Path,
    variant_name: str,
    forget_class: int,
    records: list[FineTuneRecord],
    kaggle_target: str | None,
) -> None:
    payload = {
        "variant_name": variant_name,
        "forget_class": forget_class,
        "kaggle_target": kaggle_target,
        "run_count": len(records),
        "runs": [
            {
                "run_name": Path(record.config.output_dir).name,
                "acc_forget": record.behavior.accuracy_forget,
                "acc_retain_macro": record.behavior.accuracy_retain_macro,
                "p_match_oracle_S3": record.gauge.p_match_to_oracle["S3_block3"],
                "procrustes_s2_oracle": record.gauge.procrustes_s2_to_oracle,
                "student_checkpoint_fingerprint": (
                    record.student_checkpoint_fingerprint
                ),
            }
            for record in records
        ],
    }
    (variation_dir / "variation_metadata.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def run_all(args: argparse.Namespace) -> list[FineTuneRecord]:
    variant_name: str = args.variant_name
    variation_dir = args.output_root / variant_name
    run_names = args.runs or all_run_names()

    records: list[FineTuneRecord] = []
    started = time.perf_counter()
    for index, run_name in enumerate(run_names, start=1):
        base_path = args.cloud_root / "full-baseline" / run_name / args.checkpoint_name
        oracle_path = (
            args.cloud_root
            / f"retain-oracle-c{args.forget_class}"
            / run_name
            / args.checkpoint_name
        )
        for path in (base_path, oracle_path):
            if not path.is_file():
                raise FileNotFoundError(f"Чекпоинт не найден: {path}")

        run_dir = variation_dir / run_name
        if not args.force and is_completed(run_dir):
            record = FineTuneRecord.model_validate_json(
                (run_dir / "experiment_metadata.json").read_text(encoding="utf-8")
            )
            LOGGER.info("[%d/%d] skip %s", index, len(run_names), run_name)
        else:
            seed = args.seed if args.seed is not None else parse_train_seed(run_name)
            config = FineTuneConfig(
                base_checkpoint=str(base_path),
                oracle_checkpoint=str(oracle_path),
                forget_class=args.forget_class,
                output_dir=str(run_dir),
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
                seed=seed,
                device=args.device,
                limit_train_samples=args.limit_train_samples,
                limit_eval_samples=args.limit_eval_samples,
                save_epoch_checkpoints=args.save_epoch_checkpoints,
                upload=False,
                kaggle_handle=args.kaggle_handle,
                variant_name=variant_name,
                version_notes=None,
                license_name=args.license_name,
            )
            LOGGER.info(
                "[%d/%d] train %s (seed=%d)", index, len(run_names), run_name, seed
            )
            record = run(config)

        records.append(record)
        LOGGER.info(
            "[%d/%d] done %s: acc_forget=%.4f acc_retain=%.4f p_match_oracle_S3=%.4f",
            index,
            len(run_names),
            run_name,
            record.behavior.accuracy_forget,
            record.behavior.accuracy_retain_macro,
            record.gauge.p_match_to_oracle["S3_block3"],
        )

    kaggle_target = (
        f"{args.kaggle_handle.rstrip('/')}/pyTorch/{variant_name}"
        if args.upload
        else None
    )
    write_variation_metadata(
        variation_dir, variant_name, args.forget_class, records, kaggle_target
    )
    LOGGER.info(
        "variation saved to %s (%d runs, %.1fs)",
        variation_dir,
        len(records),
        time.perf_counter() - started,
    )

    if kaggle_target is not None:
        notes = build_variation_notes(records, args.forget_class, args)
        LOGGER.info("uploading %s to %s", variation_dir, kaggle_target)
        kagglehub.model_upload(
            handle=kaggle_target,
            local_model_dir=str(variation_dir),
            license_name=args.license_name,
            version_notes=notes,
        )
        LOGGER.info("uploaded %s", kaggle_target)
    return records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Дообучение всех 16 вариаций одного класса в облако псевдо-баз "
            "и опциональная выгрузка в Kaggle Models."
        )
    )
    parser.add_argument("--forget-class", required=True, type=int)
    parser.add_argument("--cloud-root", type=Path, default=DEFAULT_CLOUD_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_CLOUD_ROOT)
    parser.add_argument("--checkpoint-name", default=DEFAULT_CHECKPOINT_NAME)
    parser.add_argument("--variant-name", default=None)
    parser.add_argument(
        "--runs",
        nargs="*",
        default=None,
        help="Подмножество ранов (по умолчанию все 16).",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--kaggle-handle", default=DEFAULT_KAGGLE_HANDLE)
    parser.add_argument("--license-name", default=None)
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
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit-train-samples", type=int, default=None)
    parser.add_argument("--limit-eval-samples", type=int, default=None)
    parser.add_argument("--save-epoch-checkpoints", action="store_true")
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

    args.variant_name = args.variant_name or f"pseudo-base-c{args.forget_class}"
    available_runs = set(all_run_names())
    if args.runs is not None:
        if not args.runs:
            parser.error("--runs: нужен хотя бы один ран или не указывайте --runs")
        unknown = sorted(set(args.runs) - available_runs)
        if unknown:
            parser.error(
                f"Неизвестные раны: {unknown}. Доступны: {sorted(available_runs)}"
            )
        args.runs = list(dict.fromkeys(args.runs))

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_all(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
