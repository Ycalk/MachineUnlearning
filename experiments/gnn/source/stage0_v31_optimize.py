r"""Stage 0 v3.1: feature matching with explicit stage/group logging.

Changes vs v3:
* train_opt / train_probe / test split;
* head loss on head[2] (post-ReLU, weight 1.0), head.1 pre-ReLU (0.1);
* separate lambda_f / lambda_r;
* per-(stage, forget/retain) relL2 logging;
* 3 optimizer seeds per rank.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_operator_optimization as s0  # noqa: E402

ROOT = Path.home() / (
    ".cache/kagglehub/datasets/pankrzysiu/cifar10-python/versions/1/"
    "cifar-10-batches-py"
)
CLOUD = Path("experiments/convolutional/kaggle_export_cloud")
OUT = Path("experiments/convolutional/stage0_v31")
STAGE_MODULES = {
    "features.0": 2,
    "features.4": 6,
    "features.8": 10,
}
FEATURE_WEIGHTS = {
    "features.0": 0.0,
    "features.4": 0.1,
    "features.8": 0.5,
    "head.1": 0.1,
    "head.2": 1.0,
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
        self.handles.append(model.head[2].register_forward_hook(self._hook("head.2")))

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
        logits, features = extract(model, model.state_dict(), images, extractor)
    extractor.close()
    return logits.detach(), {name: value.detach() for name, value in features.items()}


def feature_gaps(
    edited: dict[str, torch.Tensor],
    oracle: dict[str, torch.Tensor],
    indices: torch.Tensor,
    forget_mask: torch.Tensor,
    lambda_f: float,
    lambda_r: float,
) -> tuple[torch.Tensor, dict[str, dict[str, float]]]:
    total = torch.zeros(())
    per_stage: dict[str, dict[str, float]] = {}
    for name, weight in FEATURE_WEIGHTS.items():
        if weight == 0:
            continue
        e = edited[name]
        o = oracle[name][indices]
        mu = o.mean(dim=0, keepdim=True)
        std = o.std(dim=0, keepdim=True).clamp_min(0.1)
        e = (e - mu) / std
        o = (o - mu) / std
        f = e[forget_mask]
        of = o[forget_mask]
        r = e[~forget_mask]
        orr = o[~forget_mask]
        f_gap = (f - of).norm(dim=1).mean() / (of.norm(dim=1).mean() + 1e-8)
        r_gap = (r - orr).norm(dim=1).mean() / (orr.norm(dim=1).mean() + 1e-8)
        total = total + weight * (lambda_f * f_gap + lambda_r * r_gap)
        per_stage[name] = {
            "forget": float(f_gap.item()),
            "retain": float(r_gap.item()),
        }
    return total, per_stage


def moment_loss(
    edited: dict[str, torch.Tensor],
    oracle: dict[str, torch.Tensor],
    indices: torch.Tensor,
    forget_mask: torch.Tensor,
    w8: float,
    w2: float,
) -> tuple[torch.Tensor, dict[str, dict[str, float]]]:
    total = torch.zeros(())
    per_stage: dict[str, dict[str, float]] = {}
    for name, weight in (("features.8", w8), ("head.2", w2)):
        e = edited[name]
        o = oracle[name][indices]
        mu = o.mean(dim=0, keepdim=True)
        std = o.std(dim=0, keepdim=True).clamp_min(0.1)
        e = (e - mu) / std
        o = (o - mu) / std
        ef = e[forget_mask]
        of = o[forget_mask]
        er = e[~forget_mask]
        orr = o[~forget_mask]
        mf_e = ef.mean(dim=0)
        mf_o = of.mean(dim=0)
        mr_e = er.mean(dim=0)
        mr_o = orr.mean(dim=0)
        cf_e = (ef - mf_e).T @ (ef - mf_e) / len(ef)
        cf_o = (of - mf_o).T @ (of - mf_o) / len(of)
        cr_e = (er - mr_e).T @ (er - mr_e) / len(er)
        cr_o = (orr - mr_o).T @ (orr - mr_o) / len(orr)
        mean_f = (mf_e - mf_o).norm() / (mf_o.norm() + 1e-8)
        mean_r = (mr_e - mr_o).norm() / (mr_o.norm() + 1e-8)
        cov_f = (cf_e - cf_o).norm() / (cf_o.norm() + 1e-8)
        cov_r = (cr_e - cr_o).norm() / (cr_o.norm() + 1e-8)
        per_stage[name] = {
            "mean_f": float(mean_f.item()),
            "mean_r": float(mean_r.item()),
            "cov_f": float(cov_f.item()),
            "cov_r": float(cov_r.item()),
        }
        total = total + weight * (mean_f + mean_r + cov_f + cov_r)
    return total, per_stage


def balanced_batch(
    labels: torch.Tensor, forget_class: int, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    half = batch_size // 2
    forget = torch.where(labels == forget_class)[0]
    retain = torch.where(labels != forget_class)[0]
    f = forget[torch.randint(0, len(forget), (half,))]
    r = retain[torch.randint(0, len(retain), (half,))]
    indices = torch.cat([f, r])
    mask = torch.zeros(len(indices), dtype=torch.bool)
    mask[:half] = True
    return indices, mask


def load_train_split(
    root: Path, per_class: int = 2500, probe_per_class: int = 1000
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    images: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for index in range(1, 6):
        with (root / f"data_batch_{index}").open("rb") as handle:
            data = pickle.load(handle, encoding="bytes")
        images.append(
            torch.from_numpy(np.asarray(data[b"data"])).view(-1, 3, 32, 32)
        )
        labels.append(torch.tensor(data[b"labels"], dtype=torch.long))
    x = torch.cat(images)
    y = torch.cat(labels)
    opt_idx: list[torch.Tensor] = []
    probe_idx: list[torch.Tensor] = []
    for cls in range(10):
        pool = torch.where(y == cls)[0]
        generator = torch.Generator().manual_seed(0)
        order = torch.randperm(len(pool), generator=generator)[:per_class]
        chosen = pool[order]
        probe_idx.append(chosen[:probe_per_class])
        opt_idx.append(chosen[probe_per_class:])
    probe = torch.cat(probe_idx)
    opt = torch.cat(opt_idx)
    x = (x.float().div_(255.0) - s0.CIFAR_MEAN) / s0.CIFAR_STD
    return x[opt], y[opt], x[probe], y[probe]


def optimise(
    rank: int,
    seed: int,
    base_model: s0.ConvolutionalModel,
    base_state: dict[str, torch.Tensor],
    opt_images: torch.Tensor,
    opt_labels: torch.Tensor,
    oracle_opt_logits: torch.Tensor,
    oracle_opt_features: dict[str, torch.Tensor],
    test_images: torch.Tensor,
    test_labels: torch.Tensor,
    oracle_test_logits: torch.Tensor,
    oracle_test_features: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> dict[str, object]:
    torch.manual_seed(seed * 1000 + rank)
    operator = s0.Operator(rank)
    optimiser = torch.optim.Adam(operator.parameter_groups(args.lr, args.bn_lr))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.steps, eta_min=args.lr * 0.05
    )
    extractor = FeatureExtractor(base_model)

    def evaluate() -> tuple[
        s0.Metrics,
        float,
        dict[str, dict[str, float]],
        float,
        dict[str, dict[str, float]],
    ]:
        with torch.no_grad():
            state = s0.build_state(base_state, operator)
            logits, features = extract(base_model, state, test_images, extractor)
        metrics = s0.compute_metrics(
            logits, oracle_test_logits, test_labels, args.forget_class
        )
        indices = torch.arange(len(test_images))
        mask = test_labels == args.forget_class
        gap, per_stage = feature_gaps(
            features,
            oracle_test_features,
            indices,
            mask,
            args.lambda_f,
            args.lambda_r,
        )
        moments, moment_per = moment_loss(
            features,
            oracle_test_features,
            indices,
            mask,
            args.w8,
            args.w2,
        )
        return (
            metrics,
            float(gap.item()),
            per_stage,
            float(moments.item()),
            moment_per,
        )

    best_metrics, best_gap, best_stages, best_moment, best_moment_per = evaluate()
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
            "moment": best_moment,
            "moment_per": best_moment_per,
        }
    ]

    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        indices, mask = balanced_batch(
            opt_labels, args.forget_class, args.batch_size
        )
        state = s0.build_state(base_state, operator)
        logits, features = extract(
            base_model, state, opt_images[indices], extractor
        )
        loss = s0.kl_loss(logits, oracle_opt_logits[indices], args.temperature)
        gap, _ = feature_gaps(
            features,
            oracle_opt_features,
            indices,
            mask,
            args.lambda_f,
            args.lambda_r,
        )
        moments, moment_per = moment_loss(
            features,
            oracle_opt_features,
            indices,
            mask,
            args.w8,
            args.w2,
        )
        loss = loss + gap + args.lambda_mom * moments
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
        torch.nn.utils.clip_grad_norm_(operator.parameters(), 1.0)
        optimiser.step()
        scheduler.step()

        if step % args.eval_every == 0 or step == args.steps:
            metrics, gap_value, per_stage, moment_value, moment_per = evaluate()
            entry = {
                "step": step,
                "loss": float(loss.item()),
                "metrics": metrics.__dict__,
                "feature_gap": gap_value,
                "per_stage": per_stage,
                "moment": moment_value,
                "moment_per": moment_per,
            }
            history.append(entry)
            head2 = per_stage.get("head.2", {})
            print(
                f"r={rank} s={seed} step={step} loss={loss.item():.4f} "
                f"kl={metrics.kl_s_o:.4f} forget={metrics.acc_forget:.4f} "
                f"retain={metrics.acc_retain_macro:.4f} gap={gap_value:.4f} "
                f"mom={moment_value:.4f} "
                f"head2_f={head2.get('forget', float('nan')):.3f} "
                f"head2_r={head2.get('retain', float('nan')):.3f}",
                flush=True,
            )
            score = metrics.kl_s_o + args.eval_feat_weight * gap_value
            best_score = best_metrics.kl_s_o + args.eval_feat_weight * best_gap
            if score < best_score:
                best_metrics, best_gap, best_stages = metrics, gap_value, per_stage
                best_moment, best_moment_per = moment_value, moment_per
                best_step = step
                best_state = {
                    key: value.detach().clone()
                    for key, value in operator.state_dict().items()
                }

    extractor.close()
    elapsed = time.perf_counter() - started
    print(
        f"r={rank} s={seed} done in {elapsed:.1f}s best_step={best_step} "
        f"kl={best_metrics.kl_s_o:.4f} forget={best_metrics.acc_forget:.4f} "
        f"retain={best_metrics.acc_retain_macro:.4f} gap={best_gap:.4f}",
        flush=True,
    )
    return {
        "rank": rank,
        "seed": seed,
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
    parser.add_argument("--seeds", type=s0.parse_ranks, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--bn-lr", type=float, default=0.001)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--lambda-f", type=float, default=1.0)
    parser.add_argument("--lambda-r", type=float, default=1.0)
    parser.add_argument("--lambda-mom", type=float, default=0.0)
    parser.add_argument("--w8", type=float, default=1.0)
    parser.add_argument("--w2", type=float, default=1.0)
    parser.add_argument("--feature8-weight", type=float, default=0.5)
    parser.add_argument("--eval-feat-weight", type=float, default=0.5)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--forget-class", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    FEATURE_WEIGHTS["features.8"] = args.feature8_weight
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
    opt_images, opt_labels, probe_images, probe_labels = load_train_split(
        args.data_root
    )
    torch.save(
        {"probe_images": probe_images, "probe_labels": probe_labels},
        args.out / "probe_split.pt",
    )
    test_images, test_labels = s0.load_cifar_test(args.data_root)
    oracle_opt_logits, oracle_opt_features = cache_oracle(oracle_model, opt_images)
    oracle_test_logits, oracle_test_features = cache_oracle(oracle_model, test_images)

    results: dict[str, object] = {
        "config": {
            "base": str(args.base),
            "oracle": str(args.oracle),
            "ranks": args.ranks,
            "seeds": args.seeds,
            "steps": args.steps,
            "lambda_f": args.lambda_f,
            "lambda_r": args.lambda_r,
            "feature_weights": FEATURE_WEIGHTS,
        },
        "runs": [],
    }
    for rank in args.ranks:
        for seed in args.seeds:
            result = optimise(
                rank,
                seed,
                base_model,
                base_state,
                opt_images,
                opt_labels,
                oracle_opt_logits,
                oracle_opt_features,
                test_images,
                test_labels,
                oracle_test_logits,
                oracle_test_features,
                args,
            )
            torch.save(
                result["best_state"],
                args.out / f"c{args.forget_class}_r{rank}_s{seed}.pt",
            )
            results["runs"].append(
                {key: value for key, value in result.items() if key != "best_state"}
            )
            (args.out / "summary.json").write_text(json.dumps(results, indent=2))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
