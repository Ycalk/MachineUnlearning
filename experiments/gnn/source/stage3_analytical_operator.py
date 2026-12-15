"""Closed-form analytical head.1 operators vs the learned GNN editor."""

from __future__ import annotations

import itertools
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_operator_optimization as s0  # noqa: E402
import stage2_editor_v2 as v2  # noqa: E402
import stage3_baselines as b  # noqa: E402

ROOT = v2.ROOT
GROUPS = ["unseen_class", "unseen_seed", "both_unseen"]
GROUP_INDEX = {"unseen_class": [0, 1], "unseen_seed": [2, 3], "both_unseen": [4, 5]}


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def cov_matrix(features: torch.Tensor) -> torch.Tensor:
    centered = features - features.mean(dim=0, keepdim=True)
    return centered.T @ centered / max(1, len(features) - 1)


def context(pair: dict) -> dict[str, torch.Tensor]:
    flat = pair["cal_flat"]
    mask = pair["cal_mask"]
    base = pair["base_state"]
    w1 = base["head.1.weight"]
    b1 = base["head.1.bias"]
    h1 = flat @ w1.T + b1
    dmu0 = flat[mask].mean(0) - flat[~mask].mean(0)
    dmu1 = h1[mask].mean(0) - h1[~mask].mean(0)
    d0 = dmu0 / (dmu0.norm() + 1e-8)
    d1 = dmu1 / (dmu1.norm() + 1e-8)
    _, out1 = v2.head1_stats(flat, base, mask)
    out1 = v2.LayerEditor._standardize(out1)
    return {
        "flat": flat,
        "mask": mask,
        "base": base,
        "w1": w1,
        "b1": b1,
        "h1": h1,
        "dmu0": dmu0,
        "dmu1": dmu1,
        "d0": d0,
        "d1": d1,
        "mu_f": out1[:, 0],
        "sig_f": out1[:, 1],
        "nu_w": out1[:, 5],
        "scale": dmu1.norm() / (dmu0.norm() + 1e-8),
    }


def gate_values(ctx: dict[str, torch.Tensor], gamma: float) -> torch.Tensor:
    return 1.0 + torch.tanh(
        gamma * (0.24 * ctx["nu_w"] - 0.17 * ctx["mu_f"] - 0.13 * ctx["sig_f"])
    )


def build_gnn(
    ctx: dict[str, torch.Tensor],
    alpha_r: float,
    alpha_l: float,
    alpha_uv: float,
    gamma: float,
) -> dict[str, torch.Tensor]:
    s_l = gate_values(ctx, gamma)
    d0, d1 = ctx["d0"], ctx["d1"]
    left = torch.diag(s_l) - alpha_l * d1[:, None] @ d1[None, :]
    right = torch.eye(d0.numel()) - alpha_r * d0[:, None] @ d0[None, :]
    weight = (
        left @ ctx["w1"] @ right
        - alpha_uv * ctx["scale"] * d1[:, None] @ d0[None, :]
    )
    bias = left @ ctx["b1"]
    state = dict(ctx["base"])
    state["head.1.weight"] = weight
    state["head.1.bias"] = bias
    return state


def leace_projector(
    features: torch.Tensor,
    dmu: torch.Tensor,
    alpha: float,
    ridge: float,
) -> torch.Tensor:
    cov = cov_matrix(features) + ridge * torch.eye(features.shape[1])
    inv_mu = torch.linalg.solve(cov, dmu)
    denom = torch.dot(dmu, inv_mu) + 1e-8
    return torch.eye(features.shape[1]) - alpha * (
        dmu[:, None] @ inv_mu[None, :]
    ) / denom


def build_leace(
    ctx: dict[str, torch.Tensor],
    alpha_r: float,
    alpha_l: float,
    lambda_: float,
    alpha_uv: float,
    gamma: float,
) -> dict[str, torch.Tensor]:
    s_l = gate_values(ctx, gamma)
    p0 = leace_projector(ctx["flat"], ctx["dmu0"], alpha_r, lambda_)
    p1 = leace_projector(ctx["h1"], ctx["dmu1"], alpha_l, lambda_)
    left = torch.diag(s_l) @ p1
    d0, d1 = ctx["d0"], ctx["d1"]
    weight = (
        left @ ctx["w1"] @ p0
        - alpha_uv * ctx["scale"] * d1[:, None] @ d0[None, :]
    )
    bias = left @ ctx["b1"]
    state = dict(ctx["base"])
    state["head.1.weight"] = weight
    state["head.1.bias"] = bias
    return state


def val_score(state: dict[str, torch.Tensor], pair: dict) -> float:
    logits, h1, h2 = v2.forward_head(state, pair["flat_val"])
    mask = pair["val_labels"] == pair["cls"]
    kl = s0.kl_loss(logits, pair["oracle_logits_val"], 2.0)
    rel, moment = v2.head2_loss(h2, pair["oracle_h2_val"], mask)
    h1_rel = v2.h1_rel_loss(h1, pair["oracle_h1_val"], mask)
    return float((kl + rel + 0.5 * moment + 0.1 * h1_rel).item())


def eval_state(
    state: dict[str, torch.Tensor],
    flat_test: torch.Tensor,
    flat_probe: torch.Tensor,
    pair: dict,
) -> dict[str, float]:
    logits, _, h2 = v2.forward_head(state, flat_test)
    metrics = s0.compute_metrics(
        logits, pair["oracle_logits_test"], pair["test_labels"], pair["cls"]
    )
    _, _, probe_h2 = v2.forward_head(state, flat_probe)
    probe_f, probe_r = b.probe_metrics(
        probe_h2, pair["probe_labels"], h2, pair["test_labels"], pair["cls"]
    )
    return {
        "forget": metrics.acc_forget,
        "retain": metrics.acc_retain_macro,
        "kl": metrics.kl_s_o,
        "probe_f": probe_f,
        "probe_r": probe_r,
    }


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(1234)
    with torch.no_grad():
        raw_opt_images, raw_opt_labels, probe_images, probe_labels = (
            v2.v31.load_train_split(ROOT)
        )
        opt_sel = torch.cat(
            [torch.where(raw_opt_labels == c)[0][:500] for c in range(10)]
        )
        val_sel = torch.cat(
            [torch.where(raw_opt_labels == c)[0][500:600] for c in range(10)]
        )
        opt_images, opt_labels = raw_opt_images[opt_sel], raw_opt_labels[opt_sel]
        val_images, val_labels = raw_opt_images[val_sel], raw_opt_labels[val_sel]
        test_images, test_labels = s0.load_cifar_test(ROOT)

        test_pairs = [
            v2.load_pair(c, run, opt_images, opt_labels, cache_opt=False)
            for group in v2.TEST_GROUPS.values()
            for c, run in group
        ]
        val_pairs = [
            v2.load_pair(
                c, run, opt_images, opt_labels, cache_opt=False, val_images=val_images
            )
            for c, run in v2.VAL_PAIRS
        ]

        for pair in test_pairs:
            pair["flat_test"] = v2.flat_features(pair["base"], test_images)
            pair["flat_probe"] = v2.flat_features(pair["base"], probe_images)
            pair["oracle_flat_test"] = v2.flat_features(pair["oracle"], test_images)
            pair["oracle_flat_probe"] = v2.flat_features(pair["oracle"], probe_images)
            pair["test_labels"] = test_labels
            pair["probe_labels"] = probe_labels
            pair["oracle_logits_test"], _, _ = v2.forward_head(
                pair["oracle"].state_dict(), pair["oracle_flat_test"]
            )

        for pair in val_pairs:
            pair["val_labels"] = val_labels
            oracle_flat_val = v2.flat_features(pair["oracle"], val_images)
            (
                pair["oracle_logits_val"],
                pair["oracle_h1_val"],
                pair["oracle_h2_val"],
            ) = v2.forward_head(pair["oracle"].state_dict(), oracle_flat_val)

        editors = []
        for seed in (0, 1, 2):
            path = (
                Path("experiments/convolutional/stage2_v2_final")
                / f"nonrec_s{seed}"
                / "editor.pt"
            )
            editor = v2.RecurrentEditor(recurrent=False)
            editor.load_state_dict(torch.load(path, map_location="cpu"))
            editor.eval()
            editors.append(editor)

        val_ctx = [context(pair) for pair in val_pairs]
        best_gnn = None
        for params in itertools.product(
            (0.5, 1.0, 1.5), (0.0, 0.5, 1.0), (0.0, 0.25, 0.5, 1.0), (0.5, 1.0, 2.0)
        ):
            alpha_r, alpha_l, alpha_uv, gamma = params
            scores = [
                val_score(build_gnn(ctx, alpha_r, alpha_l, alpha_uv, gamma), pair)
                for ctx, pair in zip(val_ctx, val_pairs)
            ]
            score = sum(scores) / len(scores)
            if best_gnn is None or score < best_gnn[0]:
                best_gnn = (score, params)
        print(f"best analytical_gnn val={best_gnn[0]:.4f} params={best_gnn[1]}", flush=True)

        best_leace = None
        for params in itertools.product(
            (0.5, 1.0, 1.5), (0.0, 0.5, 1.0), (0.01, 0.1, 1.0)
        ):
            alpha_r, alpha_l, lambda_ = params
            alpha_uv = best_gnn[1][2]
            gamma = best_gnn[1][3]
            scores = []
            for ctx, pair in zip(val_ctx, val_pairs):
                state = build_leace(ctx, alpha_r, alpha_l, lambda_, alpha_uv, gamma)
                scores.append(val_score(state, pair))
            score = sum(scores) / len(scores)
            if best_leace is None or score < best_leace[0]:
                best_leace = (score, params)
        print(f"best analytical_leace val={best_leace[0]:.4f} params={best_leace[1]}", flush=True)

        results: dict[str, list[dict]] = {
            "base": [],
            "oracle": [],
            "stage2_editor": [],
            "analytical_gnn": [],
            "analytical_leace": [],
        }
        for pair_idx, pair in enumerate(test_pairs):
            base_metrics = eval_state(
                pair["base_state"], pair["flat_test"], pair["flat_probe"], pair
            )
            results["base"].append({"pair": pair_idx, "metrics": base_metrics, "time": 0.0})
            oracle_metrics = eval_state(
                pair["oracle"].state_dict(),
                pair["oracle_flat_test"],
                pair["oracle_flat_probe"],
                pair,
            )
            results["oracle"].append(
                {"pair": pair_idx, "metrics": oracle_metrics, "time": None}
            )

            ctx = context(pair)
            started = time.perf_counter()
            gnn_state = build_gnn(ctx, *best_gnn[1])
            gnn_time = time.perf_counter() - started
            gnn_metrics = eval_state(
                gnn_state, pair["flat_test"], pair["flat_probe"], pair
            )
            results["analytical_gnn"].append(
                {"pair": pair_idx, "metrics": gnn_metrics, "time": gnn_time}
            )

            started = time.perf_counter()
            leace_state = build_leace(
                ctx, best_leace[1][0], best_leace[1][1], best_leace[1][2],
                best_gnn[1][2], best_gnn[1][3]
            )
            leace_time = time.perf_counter() - started
            leace_metrics = eval_state(
                leace_state, pair["flat_test"], pair["flat_probe"], pair
            )
            results["analytical_leace"].append(
                {"pair": pair_idx, "metrics": leace_metrics, "time": leace_time}
            )

            for seed, editor in enumerate(editors):
                started = time.perf_counter()
                state = editor.edit_state(pair, pair["cal_flat"], pair["cal_mask"])
                elapsed = time.perf_counter() - started
                metrics = eval_state(
                    state, pair["flat_test"], pair["flat_probe"], pair
                )
                results["stage2_editor"].append(
                    {"pair": pair_idx, "seed": seed, "metrics": metrics, "time": elapsed}
                )
            print(f"pair {pair_idx} c{pair['cls']} done", flush=True)

        print(
            "\nmethod             group          forget       retain       kl           "
            "probe_f      probe_r      time_s"
        )
        for name, rows in results.items():
            times = [r["time"] for r in rows if r["time"] is not None]
            mean_time = sum(times) / len(times) if times else None
            for group in GROUPS:
                vals = {m: [] for m in ("forget", "retain", "kl", "probe_f", "probe_r")}
                for row in rows:
                    if row["pair"] not in GROUP_INDEX[group]:
                        continue
                    for m in vals:
                        vals[m].append(row["metrics"][m])
                line = f"{name:18s} {group:13s}"
                for m in ("forget", "retain", "kl", "probe_f", "probe_r"):
                    mean, std = mean_std(vals[m])
                    line += f" {mean:.3f}±{std:.3f}"
                line += " —" if mean_time is None else f" {mean_time:.3f}"
                print(line)

        payload = {
            "best_gnn": {"val": best_gnn[0], "params": list(best_gnn[1])},
            "best_leace": {
                "val": best_leace[0],
                "params": list(best_leace[1]),
                "alpha_uv": best_gnn[1][2],
                "gamma": best_gnn[1][3],
            },
            "results": results,
        }
        Path("experiments/convolutional/stage3_analytical_operator.json").write_text(
            json.dumps(payload, indent=2)
        )


if __name__ == "__main__":
    main()
