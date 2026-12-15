r"""Stage 0 closing runs: unconstrained ΔW vs spatial UV^T.

Both use the v3.2 loss: KL + relL2 (features.8 weight 1.0, head.2 1.0) +
lambda_mom * moment matching on features.8/head[2]; 800 steps, T_max=800,
train_opt 1500/class.

Modes
-----
full:    W' = W + ΔW for features.4, features.8, head.1, head.4 (+ BN).
spatial: channel-only L,R everywhere; conv UV^T is low-rank over
         (C_out, C_in*k*k) and reshaped to (C_out, C_in, k, k).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_operator_optimization as s0  # noqa: E402
import stage0_v31_optimize as v31  # noqa: E402

ROOT = v31.ROOT
CLOUD = v31.CLOUD
FULL_NAMES = ("features.4", "features.8", "head.1", "head.4")


class FullDeltaOperator(nn.Module):
    def __init__(self, base_state: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.names = FULL_NAMES
        self.deltas = nn.ParameterDict()
        for name in self.names:
            key = name.replace(".", "_")
            self.deltas[f"{key}_w"] = nn.Parameter(
                torch.zeros_like(base_state[f"{name}.weight"])
            )
            self.deltas[f"{key}_b"] = nn.Parameter(
                torch.zeros_like(base_state[f"{name}.bias"])
            )
        self.bn_names = [name for name, _ in s0.BN_SPECS]
        self.bns = nn.ModuleList([s0.BNOperator(ch) for _, ch in s0.BN_SPECS])

    def build_state(self, base_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        state = dict(base_state)
        for name in self.names:
            key = name.replace(".", "_")
            state[f"{name}.weight"] = (
                base_state[f"{name}.weight"] + self.deltas[f"{key}_w"]
            )
            state[f"{name}.bias"] = base_state[f"{name}.bias"] + self.deltas[f"{key}_b"]
        for (name, _), bn in zip(s0.BN_SPECS, self.bns):
            state[f"{name}.weight"] = base_state[f"{name}.weight"] * torch.exp(
                torch.clamp(bn.scale, -3.0, 3.0)
            )
            state[f"{name}.bias"] = base_state[f"{name}.bias"] + bn.shift
        return state

    def parameter_groups(self, lr: float, bn_lr: float) -> list[dict[str, object]]:
        return [
            {
                "params": list(self.deltas.parameters()),
                "lr": lr,
                "weight_decay": 1e-4,
            },
            {"params": list(self.bns.parameters()), "lr": bn_lr, "weight_decay": 0.0},
        ]

    def regularizer(self) -> torch.Tensor:
        return torch.zeros(())


class SpatialConvOperator(nn.Module):
    def __init__(self, out_dim: int, in_dim: int, kernel: int, rank: int) -> None:
        super().__init__()
        self.rank = rank
        self.sL = nn.Parameter(torch.ones(out_dim))
        self.sR = nn.Parameter(torch.ones(in_dim))
        self.AL = nn.Parameter(torch.randn(out_dim, rank) * 0.01)
        self.BL = nn.Parameter(torch.randn(out_dim, rank) * 0.01)
        self.AR = nn.Parameter(torch.randn(in_dim, rank) * 0.01)
        self.BR = nn.Parameter(torch.randn(in_dim, rank) * 0.01)
        self.U = nn.Parameter(torch.randn(out_dim, rank) * 0.01)
        self.V = nn.Parameter(torch.randn(in_dim * kernel * kernel, rank) * 0.01)
        self.beta = nn.Parameter(torch.zeros(out_dim))


class SpatialOperator(nn.Module):
    def __init__(self, rank: int) -> None:
        super().__init__()
        self.rank = rank
        self.layer_names = [spec.name for spec in s0.LAYER_SPECS]
        self.layers = nn.ModuleList()
        for spec in s0.LAYER_SPECS:
            if spec.kind == "conv":
                self.layers.append(
                    SpatialConvOperator(spec.out_dim, spec.in_dim, 3, rank)
                )
            else:
                self.layers.append(s0.LayerOperator(spec.out_dim, spec.in_dim, rank))
        self.bn_names = [name for name, _ in s0.BN_SPECS]
        self.bns = nn.ModuleList([s0.BNOperator(ch) for _, ch in s0.BN_SPECS])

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

    def build_state(self, base_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        state = dict(base_state)
        for spec, layer in zip(s0.LAYER_SPECS, self.layers):
            weight = base_state[f"{spec.name}.weight"]
            bias = base_state[f"{spec.name}.bias"]
            operator_l = torch.diag(layer.sL) + layer.AL @ layer.BL.T
            operator_r = torch.diag(layer.sR) + layer.AR @ layer.BR.T
            if spec.kind == "conv":
                edited = torch.einsum("ab,bcde,cf->afde", operator_l, weight, operator_r)
                residual = (layer.U @ layer.V.T).view(
                    spec.out_dim, spec.in_dim, 3, 3
                )
                edited = edited + residual
            elif spec.in_dim > 512:
                left = layer.sL[:, None] * weight + layer.AL @ (layer.BL.T @ weight)
                edited = left * layer.sR[None, :] + (left @ layer.AR) @ layer.BR.T
                edited = edited + layer.U @ layer.V.T
            else:
                edited = (
                    operator_l @ weight @ operator_r + layer.U @ layer.V.T
                )
            state[f"{spec.name}.weight"] = edited
            state[f"{spec.name}.bias"] = operator_l @ bias + layer.beta
        for (name, _), bn in zip(s0.BN_SPECS, self.bns):
            state[f"{name}.weight"] = base_state[f"{name}.weight"] * torch.exp(
                torch.clamp(bn.scale, -3.0, 3.0)
            )
            state[f"{name}.bias"] = base_state[f"{name}.bias"] + bn.shift
        return state

    def regularizer(self) -> torch.Tensor:
        values = [
            parameter.pow(2).mean()
            for layer in self.layers
            for parameter in (
                layer.AL,
                layer.BL,
                layer.AR,
                layer.BR,
                layer.U,
                layer.V,
            )
            if parameter.numel() > 0
        ]
        return sum(values) if values else torch.zeros(())


def optimise(
    operator: nn.Module,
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
    optimiser = torch.optim.Adam(operator.parameter_groups(args.lr, args.bn_lr))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.steps, eta_min=args.lr * 0.05
    )
    extractor = v31.FeatureExtractor(base_model)

    def evaluate():
        with torch.no_grad():
            state = operator.build_state(base_state)
            logits, features = v31.extract(base_model, state, test_images, extractor)
        metrics = s0.compute_metrics(
            logits, oracle_test_logits, test_labels, args.forget_class
        )
        indices = torch.arange(len(test_images))
        mask = test_labels == args.forget_class
        gap, per_stage = v31.feature_gaps(
            features,
            oracle_test_features,
            indices,
            mask,
            args.lambda_f,
            args.lambda_r,
        )
        moments, moment_per = v31.moment_loss(
            features, oracle_test_features, indices, mask, args.w8, args.w2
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
        key: value.detach().clone()
        for key, value in operator.build_state(base_state).items()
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
        indices, mask = v31.balanced_batch(
            opt_labels, args.forget_class, args.batch_size
        )
        state = operator.build_state(base_state)
        logits, features = v31.extract(
            base_model, state, opt_images[indices], extractor
        )
        loss = s0.kl_loss(logits, oracle_opt_logits[indices], args.temperature)
        gap, _ = v31.feature_gaps(
            features,
            oracle_opt_features,
            indices,
            mask,
            args.lambda_f,
            args.lambda_r,
        )
        moments, moment_per = v31.moment_loss(
            features,
            oracle_opt_features,
            indices,
            mask,
            args.w8,
            args.w2,
        )
        loss = loss + gap + args.lambda_mom * moments
        loss = loss + 1e-4 * operator.regularizer()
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
            f8 = per_stage.get("features.8", {})
            print(
                f"{args.mode} step={step} loss={loss.item():.4f} "
                f"kl={metrics.kl_s_o:.4f} forget={metrics.acc_forget:.4f} "
                f"retain={metrics.acc_retain_macro:.4f} gap={gap_value:.4f} "
                f"mom={moment_value:.4f} "
                f"f8_f={f8.get('forget', float('nan')):.3f} "
                f"head2_f={head2.get('forget', float('nan')):.3f}",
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
                    for key, value in operator.build_state(base_state).items()
                }

    extractor.close()
    elapsed = time.perf_counter() - started
    print(
        f"{args.mode} done in {elapsed:.1f}s best_step={best_step} "
        f"kl={best_metrics.kl_s_o:.4f} forget={best_metrics.acc_forget:.4f} "
        f"retain={best_metrics.acc_retain_macro:.4f} gap={best_gap:.4f}",
        flush=True,
    )
    return {
        "mode": args.mode,
        "best_step": best_step,
        "elapsed_seconds": elapsed,
        "best_metrics": best_metrics.__dict__,
        "best_feature_gap": best_gap,
        "best_per_stage": best_stages,
        "best_moment": best_moment,
        "best_moment_per": best_moment_per,
        "best_state": best_state,
        "history": history,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("full", "spatial"), required=True)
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
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--bn-lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--lambda-f", type=float, default=1.0)
    parser.add_argument("--lambda-r", type=float, default=1.0)
    parser.add_argument("--lambda-mom", type=float, default=0.5)
    parser.add_argument("--w8", type=float, default=1.0)
    parser.add_argument("--w2", type=float, default=1.0)
    parser.add_argument("--feature8-weight", type=float, default=1.0)
    parser.add_argument("--eval-feat-weight", type=float, default=0.5)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--forget-class", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    v31.FEATURE_WEIGHTS["features.8"] = args.feature8_weight
    args.out.mkdir(parents=True, exist_ok=True)
    base_model = s0.load_model(args.base)
    oracle_model = s0.load_model(args.oracle)
    base_state = {
        key: value.detach().clone() for key, value in base_model.state_dict().items()
    }
    opt_images, opt_labels, probe_images, probe_labels = v31.load_train_split(
        args.data_root
    )
    torch.save(
        {"probe_images": probe_images, "probe_labels": probe_labels},
        args.out / "probe_split.pt",
    )
    test_images, test_labels = s0.load_cifar_test(args.data_root)
    oracle_opt_logits, oracle_opt_features = v31.cache_oracle(oracle_model, opt_images)
    oracle_test_logits, oracle_test_features = v31.cache_oracle(oracle_model, test_images)

    if args.mode == "full":
        operator = FullDeltaOperator(base_state)
        if args.lr is None:
            args.lr = 2e-3
    else:
        operator = SpatialOperator(args.rank)
        if args.lr is None:
            args.lr = 0.01

    result = optimise(
        operator,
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
    torch.save(result["best_state"], args.out / "best_model.pt")
    summary = {key: value for key, value in result.items() if key != "best_state"}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
