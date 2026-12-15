r"""Stage 0 v3: operator optimisation with direct oracle feature matching.

Loss:

    L = KL(oracle || edited)
        + lambda_feat * sum_l w_l * relL2(F_l(edited), F_l(oracle))

on a 50/50 forget/retain batch.  Stages: features.8 (0.5), head.1 (1.0),
features.4 (0.1), features.0 (0.0).  No adversarial probe: the oracle is on
disk, so feature matching is a stable ordinary minimisation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_operator_optimization as s0  # noqa: E402

ROOT = Path.home() / (
    ".cache/kagglehub/datasets/pankrzysiu/cifar10-python/versions/1/"
    "cifar-10-batches-py"
)
CLOUD = Path("experiments/convolutional/kaggle_export_cloud")
OUT = Path("experiments/convolutional/stage0_v3")
STAGE_MODULES = {
    "features.0": 2,
    "features.4": 6,
    "features.8": 10,
}
FEATURE_WEIGHTS = {
    "features.0": 0.0,
    "features.4": 0.1,
    "features.8": 0.5,
    "head.1": 1.0,
}


class FeatureExtractor:
    def __init__(self, model: s0.ConvolutionalModel) -> None:
        self.model = model
        self.features: dict[str, torch.Tensor] = {}
        self.handles = []
        for name, index in STAGE_MODULES.items():
            self.handles.append(
                model.features[index].register_forward_hook(self._hook(name))
            )
        self.handles.append(model.head[1].register_forward_hook(self._hook("head.1")))

    def _hook(self, name: str):
        def hook(module, inputs, output):
            if name in STAGE_MODULES:
                output = F.adaptive_avg_pool2d(output, 1).flatten(1)
            self.features[name] = output

        return hook

    def clear(self) -> None:
        self.features = {}

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def extract(
    model: s0.ConvolutionalModel,
    state: dict[str, torch.Tensor],
    images: torch.Tensor,
    extractor: FeatureExtractor,
    batch_size: int = 512,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    logits: list[torch.Tensor] = []
    features: dict[str, list[torch.Tensor]] = {name: [] for name in FEATURE_WEIGHTS}
    for start in range(0, len(images), batch_size):
        extractor.clear()
        batch = images[start : start + batch_size]
        logits.append(torch.func.functional_call(model, state, (batch,)))
        for name in FEATURE_WEIGHTS:
            features[name].append(extractor.features[name])
    return torch.cat(logits), {name: torch.cat(parts) for name, parts in features.items()}


def cache_oracle(
    model: s0.ConvolutionalModel, images: torch.Tensor
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.eval()
    extractor = FeatureExtractor(model)
    with torch.no_grad():
        logits, features = extract(
            model, model.state_dict(), images, extractor
        )
    extractor.close()
    return logits.detach(), {name: value.detach() for name, value in features.items()}


def feature_gap(
    edited: dict[str, torch.Tensor],
    oracle: dict[str, torch.Tensor],
    indices: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    total = torch.zeros(())
    per_stage: dict[str, float] = {}
    for name, weight in FEATURE_WEIGHTS.items():
        if weight == 0:
            continue
        e = edited[name]
        o = oracle[name][indices]
        value = (e - o).norm(dim=1).mean() / (o.norm(dim=1).mean() + 1e-8)
        total = total + weight * value
        per_stage[name] = float(value.item())
    return total, per_stage


def balanced_batch(
    labels: torch.Tensor, forget_class: int, batch_size: int
) -> torch.Tensor:
    half = batch_size // 2
    forget = torch.where(labels == forget_class)[0]
    retain = torch.where(labels != forget_class)[0]
    f = forget[torch.randint(0, len(forget), (half,))]
    r = retain[torch.randint(0, len(retain), (half,))]
    return torch.cat([f, r])


def optimise(
    rank: int,
    base_model: s0.ConvolutionalModel,
    base_state: dict[str, torch.Tensor],
    calibration_images: torch.Tensor,
    calibration_labels: torch.Tensor,
    oracle_calibration_logits: torch.Tensor,
    oracle_calibration_features: dict[str, torch.Tensor],
    heldout_images: torch.Tensor,
    heldout_labels: torch.Tensor,
    oracle_heldout_logits: torch.Tensor,
    oracle_heldout_features: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> dict[str, object]:
    torch.manual_seed(args.seed + rank)
    operator = s0.Operator(rank)
    optimiser = torch.optim.Adam(operator.parameter_groups(args.lr, args.bn_lr))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.steps, eta_min=args.lr * 0.05
    )
    extractor = FeatureExtractor(base_model)

    def evaluate() -> tuple[s0.Metrics, float, dict[str, float]]:
        with torch.no_grad():
            state = s0.build_state(base_state, operator)
            logits, features = extract(
                base_model, state, heldout_images, extractor
            )
        metrics = s0.compute_metrics(
            logits, oracle_heldout_logits, heldout_labels, args.forget_class
        )
        gap, per_stage = feature_gap(
            features,
            oracle_heldout_features,
            torch.arange(len(heldout_images)),
        )
        return metrics, float(gap.item()), per_stage

    best_metrics, best_gap, best_stages = evaluate()
    best_state = {
        key: value.detach().clone() for key, value in operator.state_dict().items()
    }
    best_step = 0
    history: list[dict[str, object]] = [
        {
            "step": 0,
            "metrics": best_metrics.__dict__,
            "feature_gap": best_gap,
            "per_stage": best_stages,
        }
    ]

    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        indices = balanced_batch(calibration_labels, args.forget_class, args.batch_size)
        state = s0.build_state(base_state, operator)
        logits, features = extract(
            base_model, state, calibration_images[indices], extractor
        )
        loss = s0.kl_loss(logits, oracle_calibration_logits[indices], args.temperature)
        gap, _ = feature_gap(features, oracle_calibration_features, indices)
        loss = loss + args.lambda_feat * gap
        loss = loss + 1e-4 * sum(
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
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        scheduler.step()

        if step % args.eval_every == 0 or step == args.steps:
            metrics, gap_value, per_stage = evaluate()
            entry = {
                "step": step,
                "loss": float(loss.item()),
                "metrics": metrics.__dict__,
                "feature_gap": gap_value,
                "per_stage": per_stage,
            }
            history.append(entry)
            print(
                f"r={rank} step={step} loss={loss.item():.4f} "
                f"kl={metrics.kl_s_o:.4f} forget={metrics.acc_forget:.4f} "
                f"retain={metrics.acc_retain_macro:.4f} gap={gap_value:.4f}",
                flush=True,
            )
            score = metrics.kl_s_o + args.eval_feat_weight * gap_value
            best_score = best_metrics.kl_s_o + args.eval_feat_weight * best_gap
            if score < best_score:
                best_metrics, best_gap, best_stages = metrics, gap_value, per_stage
                best_step = step
                best_state = {
                    key: value.detach().clone()
                    for key, value in operator.state_dict().items()
                }

    extractor.close()
    elapsed = time.perf_counter() - started
    print(
        f"r={rank} done in {elapsed:.1f}s best_step={best_step} "
        f"kl={best_metrics.kl_s_o:.4f} forget={best_metrics.acc_forget:.4f} "
        f"retain={best_metrics.acc_retain_macro:.4f} gap={best_gap:.4f}",
        flush=True,
    )
    return {
        "rank": rank,
        "best_step": best_step,
        "elapsed_seconds": elapsed,
        "best_metrics": best_metrics.__dict__,
        "best_feature_gap": best_gap,
        "best_per_stage": best_stages,
        "best_state": best_state,
        "history": history,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        type=Path,
        default=CLOUD / "pseudo-base-c0" / "init_7_train_7" / "weights.pt",
    )
    parser.add_argument(
        "--oracle",
        type=Path,
        default=CLOUD / "retain-oracle-c0" / "init_7_train_7" / "weights_epoch_30.pt",
    )
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--ranks", type=s0.parse_ranks, default=[0, 1, 2, 4])
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--bn-lr", type=float, default=0.001)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--lambda-feat", type=float, default=1.0)
    parser.add_argument("--eval-feat-weight", type=float, default=0.5)
    parser.add_argument("--calib-per-class", type=int, default=400)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--forget-class", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--relearn", action="store_true")
    parser.add_argument("--relearn-mode", choices=("head", "full"), default="head")
    parser.add_argument("--relearn-epochs", type=int, default=5)
    parser.add_argument("--relearn-lr", type=float, default=1e-3)
    parser.add_argument("--relearn-batch-size", type=int, default=128)
    parser.add_argument("--relearn-samples", type=int, default=500)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    import logging

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    base_model = s0.load_model(args.base)
    oracle_model = s0.load_model(args.oracle)
    base_state = {
        key: value.detach().clone() for key, value in base_model.state_dict().items()
    }
    images, labels = s0.load_cifar_test(args.data_root)
    calibration_idx, heldout_idx = s0.balanced_indices(
        labels, args.calib_per_class, args.seed
    )
    calibration_images = images[calibration_idx]
    calibration_labels = labels[calibration_idx]
    heldout_images = images[heldout_idx]
    heldout_labels = labels[heldout_idx]

    oracle_calibration_logits, oracle_calibration_features = cache_oracle(
        oracle_model, calibration_images
    )
    oracle_heldout_logits, oracle_heldout_features = cache_oracle(
        oracle_model, heldout_images
    )

    results: dict[str, object] = {
        "config": {
            "base": str(args.base),
            "oracle": str(args.oracle),
            "ranks": args.ranks,
            "steps": args.steps,
            "lambda_feat": args.lambda_feat,
            "feature_weights": FEATURE_WEIGHTS,
        },
        "ranks": [],
    }
    rank_results: dict[int, dict[str, object]] = {}
    for rank in args.ranks:
        result = optimise(
            rank,
            base_model,
            base_state,
            calibration_images,
            calibration_labels,
            oracle_calibration_logits,
            oracle_calibration_features,
            heldout_images,
            heldout_labels,
            oracle_heldout_logits,
            oracle_heldout_features,
            args,
        )
        rank_results[rank] = result
        results["ranks"].append(
            {key: value for key, value in result.items() if key != "best_state"}
        )
        torch.save(
            result["best_state"], args.out / f"c{args.forget_class}_r{rank}.pt"
        )

    (args.out / "summary.json").write_text(json.dumps(results, indent=2))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
