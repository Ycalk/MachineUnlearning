"""Stage 3 baselines on the six held-out pairs.

All train-time methods see only train_opt and labels. Test/probe features are
used only after the final state has been produced.
"""

from __future__ import annotations

import copy
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_operator_optimization as s0  # noqa: E402
import stage2_editor_v2 as v2  # noqa: E402

ROOT = v2.ROOT
GROUPS = ["unseen_class", "unseen_seed", "both_unseen"]
GROUP_INDEX = {
    "unseen_class": [0, 1],
    "unseen_seed": [2, 3],
    "both_unseen": [4, 5],
}


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def head_forward(
    state: dict[str, torch.Tensor],
    flat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return v2.forward_head(state, flat)


def ridge_logits(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    ridge: float = 1.0,
) -> torch.Tensor:
    mean = train_features.mean(dim=0, keepdim=True)
    std = train_features.std(dim=0, keepdim=True).clamp_min(1e-5)
    train_x = (train_features - mean) / std
    test_x = (test_features - mean) / std
    train_x = torch.cat([train_x, torch.ones(len(train_x), 1)], dim=1)
    test_x = torch.cat([test_x, torch.ones(len(test_x), 1)], dim=1)
    targets = F.one_hot(train_labels, 10).float()
    gram = train_x.T @ train_x
    gram = gram + ridge * torch.eye(gram.shape[0])
    weights = torch.linalg.solve(gram, train_x.T @ targets)
    return test_x @ weights


def probe_metrics(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    cls: int,
) -> tuple[float, float]:
    logits = ridge_logits(train_features, train_labels, test_features)
    pred = logits.argmax(dim=1)
    forget = float((pred[test_labels == cls] == cls).float().mean())
    retain = []
    for c in range(10):
        if c == cls:
            continue
        mask = test_labels == c
        retain.append(float((pred[mask] == c).float().mean()))
    return forget, sum(retain) / len(retain)


def make_head_params(
    state: dict[str, torch.Tensor],
) -> tuple[nn.Parameter, nn.Parameter, nn.Parameter, nn.Parameter]:
    return (
        nn.Parameter(state["head.1.weight"].clone()),
        nn.Parameter(state["head.1.bias"].clone()),
        nn.Parameter(state["head.4.weight"].clone()),
        nn.Parameter(state["head.4.bias"].clone()),
    )


def state_from_heads(
    base_state: dict[str, torch.Tensor],
    w1: torch.Tensor,
    b1: torch.Tensor,
    w4: torch.Tensor,
    b4: torch.Tensor,
) -> dict[str, torch.Tensor]:
    state = dict(base_state)
    state["head.1.weight"] = w1.detach().clone()
    state["head.1.bias"] = b1.detach().clone()
    state["head.4.weight"] = w4.detach().clone()
    state["head.4.bias"] = b4.detach().clone()
    return state


def ce_from_heads(
    flat: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w4: torch.Tensor,
    b4: torch.Tensor,
) -> torch.Tensor:
    h1 = flat @ w1.T + b1
    h2 = torch.relu(h1)
    logits = h2 @ w4.T + b4
    return logits


def fine_tune(
    base_state: dict[str, torch.Tensor],
    flat: torch.Tensor,
    labels: torch.Tensor,
    cls: int,
    mode: str,
    steps: int,
    lr: float,
    alpha: float = 0.0,
) -> tuple[dict[str, torch.Tensor], float]:
    w1, b1, w4, b4 = make_head_params(base_state)
    optimizer = torch.optim.Adam([w1, b1, w4, b4], lr=lr)
    forget = torch.where(labels == cls)[0]
    retain = torch.where(labels != cls)[0]
    started = time.perf_counter()
    for _ in range(steps):
        if mode == "ft_retain":
            idx = retain[torch.randint(0, len(retain), (min(512, len(retain)),))]
            loss = F.cross_entropy(
                ce_from_heads(flat[idx], w1, b1, w4, b4), labels[idx]
            )
        elif mode == "random_label":
            fi = forget[torch.randint(0, len(forget), (min(128, len(forget)),))]
            ri = retain[torch.randint(0, len(retain), (min(128, len(retain)),))]
            idx = torch.cat([fi, ri])
            targets = labels[idx].clone()
            random_retain = torch.randint(0, 9, (len(fi),))
            random_retain = random_retain + (random_retain >= cls).long()
            targets[: len(fi)] = random_retain
            loss = F.cross_entropy(
                ce_from_heads(flat[idx], w1, b1, w4, b4), targets
            )
        elif mode == "neggrad":
            fi = forget[torch.randint(0, len(forget), (128,))]
            ri = retain[torch.randint(0, len(retain), (128,))]
            idx = torch.cat([fi, ri])
            logits = ce_from_heads(flat[idx], w1, b1, w4, b4)
            loss = F.cross_entropy(logits[128:], labels[ri]) - alpha * F.cross_entropy(
                logits[:128], labels[fi]
            )
        else:
            raise ValueError(mode)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w1, b1, w4, b4], 1.0)
        optimizer.step()
    elapsed = time.perf_counter() - started
    return state_from_heads(base_state, w1, b1, w4, b4), elapsed


def val_accuracy(
    state: dict[str, torch.Tensor],
    flat: torch.Tensor,
    labels: torch.Tensor,
    cls: int,
) -> tuple[float, float]:
    logits, _, _ = head_forward(state, flat)
    pred = logits.argmax(dim=1)
    forget = float((pred[labels == cls] == cls).float().mean())
    retain = float((pred[labels != cls] == labels[labels != cls]).float().mean())
    return forget, retain


def choose_alpha(
    val_pairs: list[dict],
    candidates: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0),
) -> float:
    base_retain = []
    for pair in val_pairs:
        _, retain = val_accuracy(
            pair["base_state"], pair["flat_val"], pair["flat_val_labels"], pair["cls"]
        )
        base_retain.append(retain)
    target_retain = sum(base_retain) / len(base_retain) - 0.01
    best = (float("inf"), candidates[0])
    for alpha in candidates:
        forgets, retains = [], []
        for pair in val_pairs:
            state, _ = fine_tune(
                pair["base_state"],
                pair["flat_opt"].float(),
                pair["opt_labels"],
                pair["cls"],
                "neggrad",
                steps=100,
                lr=1e-3,
                alpha=alpha,
            )
            forget, retain = val_accuracy(
                state, pair["flat_val"], pair["flat_val_labels"], pair["cls"]
            )
            forgets.append(forget)
            retains.append(retain)
        mean_retain = sum(retains) / len(retains)
        mean_forget = sum(forgets) / len(forgets)
        if mean_retain >= target_retain and mean_forget < best[0]:
            best = (mean_forget, alpha)
    return best[1]


def eval_state(
    state: dict[str, torch.Tensor],
    feature_model: nn.Module,
    test_images: torch.Tensor,
    test_labels: torch.Tensor,
    probe_images: torch.Tensor,
    probe_labels: torch.Tensor,
    oracle_logits: torch.Tensor,
    cls: int,
) -> dict[str, float]:
    flat_test = v2.flat_features(feature_model, test_images)
    logits, _, h2 = v2.forward_head(state, flat_test)
    metrics = s0.compute_metrics(logits, oracle_logits, test_labels, cls)
    flat_probe = v2.flat_features(feature_model, probe_images)
    _, _, probe_h2 = v2.forward_head(state, flat_probe)
    probe_f, probe_r = probe_metrics(
        probe_h2, probe_labels, h2, test_labels, cls
    )
    return {
        "forget": metrics.acc_forget,
        "retain": metrics.acc_retain_macro,
        "kl": metrics.kl_s_o,
        "probe_f": probe_f,
        "probe_r": probe_r,
    }


class DirectHeadOperator(nn.Module):
    def __init__(self, rank: int) -> None:
        super().__init__()
        self.l1 = s0.LayerOperator(128, 2048, rank)
        self.l4 = s0.LayerOperator(10, 128, rank)

    def params(self, name: str) -> dict[str, torch.Tensor]:
        layer = self.l1 if name == "head.1" else self.l4
        return {
            "sL": layer.sL,
            "sR": layer.sR,
            "AL": layer.AL,
            "BL": layer.BL,
            "AR": layer.AR,
            "BR": layer.BR,
            "U": layer.U,
            "V": layer.V,
            "beta": layer.beta,
        }


def init_direct_operator(operator: DirectHeadOperator) -> None:
    for layer in (operator.l1, operator.l4):
        with torch.no_grad():
            layer.sL.fill_(1.0)
            layer.sR.fill_(1.0)
            layer.AL.normal_(0.0, 0.01)
            layer.AR.normal_(0.0, 0.01)
            layer.U.normal_(0.0, 0.01)
            layer.BL.zero_()
            layer.BR.zero_()
            layer.V.zero_()
            layer.beta.zero_()


def direct_stage0(
    pair: dict,
    opt_labels: torch.Tensor,
    steps: int = 400,
) -> tuple[dict[str, torch.Tensor], float]:
    operator = DirectHeadOperator(rank=4)
    init_direct_operator(operator)
    optimizer = torch.optim.Adam(operator.parameters(), lr=1e-3)
    flat = pair["flat_opt"].float()
    cls = pair["cls"]
    started = time.perf_counter()
    for _ in range(steps):
        idx, mask = v2.balanced_indices(opt_labels, cls, 512)
        state = v2.apply_head(
            pair["base_state"], "head.1", operator.params("head.1")
        )
        state = v2.apply_head(state, "head.4", operator.params("head.4"))
        logits, h1, h2 = v2.forward_head(state, flat[idx])
        oracle_logits = pair["oracle_logits_opt"][idx]
        oracle_h1 = pair["oracle_h1_opt"][idx]
        oracle_h2 = pair["oracle_h2_opt"][idx]
        kl = s0.kl_loss(logits, oracle_logits, 2.0)
        rel, moment = v2.head2_loss(h2, oracle_h2, mask)
        h1_rel = v2.h1_rel_loss(h1, oracle_h1, mask)
        loss = kl + rel + 0.5 * moment + 0.1 * h1_rel
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(operator.parameters(), 1.0)
        optimizer.step()
    elapsed = time.perf_counter() - started
    state = v2.apply_head(
        pair["base_state"], "head.1", operator.params("head.1")
    )
    state = v2.apply_head(state, "head.4", operator.params("head.4"))
    return state, elapsed


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(1234)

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
        v2.load_pair(c, run, opt_images, opt_labels, cache_opt=True)
        for group in v2.TEST_GROUPS.values()
        for c, run in group
    ]
    val_pairs = [
        v2.load_pair(
            c, run, opt_images, opt_labels, cache_opt=True, val_images=val_images
        )
        for c, run in v2.VAL_PAIRS
    ]
    for pair in val_pairs:
        pair["opt_labels"] = opt_labels
        pair["flat_val_labels"] = val_labels

    for pair in test_pairs:
        pair["base_flat_test"] = v2.flat_features(pair["base"], test_images)
        pair["base_flat_probe"] = v2.flat_features(pair["base"], probe_images)
        pair["oracle_flat_test"] = v2.flat_features(pair["oracle"], test_images)
        pair["oracle_flat_probe"] = v2.flat_features(pair["oracle"], probe_images)
        pair["oracle_logits_test"], pair["oracle_h1_test"], pair["oracle_h2_test"] = (
            v2.forward_head(pair["oracle"].state_dict(), pair["oracle_flat_test"])
        )

    alpha = choose_alpha(val_pairs)
    print(f"neggrad alpha={alpha}", flush=True)

    editors = []
    for seed in (0, 1, 2):
        path = Path("experiments/convolutional/stage2_v2_final") / f"nonrec_s{seed}" / "editor.pt"
        editor = v2.RecurrentEditor(recurrent=False)
        editor.load_state_dict(torch.load(path, map_location="cpu"))
        editor.eval()
        editors.append(editor)

    results: dict[str, list[dict]] = {
        name: []
        for name in (
            "base",
            "oracle",
            "ft_retain",
            "neggrad_plus",
            "random_label",
            "stage0_adam",
            "stage2_editor",
        )
    }

    for pair_idx, pair in enumerate(test_pairs):
        base_state = pair["base_state"]
        oracle_state = pair["oracle"].state_dict()
        base_flat = pair["base_flat_test"]
        probe_flat = pair["base_flat_probe"]

        base_metrics = eval_state(
            base_state,
            pair["base"],
            test_images,
            test_labels,
            probe_images,
            probe_labels,
            pair["oracle_logits_test"],
            pair["cls"],
        )
        results["base"].append({"pair": pair_idx, "metrics": base_metrics, "time": 0.0})

        oracle_metrics = eval_state(
            oracle_state,
            pair["oracle"],
            test_images,
            test_labels,
            probe_images,
            probe_labels,
            pair["oracle_logits_test"],
            pair["cls"],
        )
        results["oracle"].append(
            {"pair": pair_idx, "metrics": oracle_metrics, "time": None}
        )

        for name, kwargs in (
            ("ft_retain", {"mode": "ft_retain", "steps": 100, "lr": 1e-3}),
            ("neggrad_plus", {"mode": "neggrad", "steps": 100, "lr": 1e-3, "alpha": alpha}),
            ("random_label", {"mode": "random_label", "steps": 100, "lr": 1e-3}),
        ):
            state, elapsed = fine_tune(
                base_state,
                pair["flat_opt"].float(),
                opt_labels,
                pair["cls"],
                **kwargs,
            )
            metrics = eval_state(
                state,
                pair["base"],
                test_images,
                test_labels,
                probe_images,
                probe_labels,
                pair["oracle_logits_test"],
                pair["cls"],
            )
            results[name].append(
                {"pair": pair_idx, "metrics": metrics, "time": elapsed}
            )

        state, elapsed = direct_stage0(pair, opt_labels, steps=400)
        metrics = eval_state(
            state,
            pair["base"],
            test_images,
            test_labels,
            probe_images,
            probe_labels,
            pair["oracle_logits_test"],
            pair["cls"],
        )
        results["stage0_adam"].append(
            {"pair": pair_idx, "metrics": metrics, "time": elapsed}
        )

        for seed, editor in enumerate(editors):
            started = time.perf_counter()
            state = editor.edit_state(
                pair, pair["cal_flat"], pair["cal_mask"]
            )
            elapsed = time.perf_counter() - started
            metrics = eval_state(
                state,
                pair["base"],
                test_images,
                test_labels,
                probe_images,
                probe_labels,
                pair["oracle_logits_test"],
                pair["cls"],
            )
            results["stage2_editor"].append(
                {"pair": pair_idx, "seed": seed, "metrics": metrics, "time": elapsed}
            )
        print(f"pair {pair_idx} c{pair['cls']} done", flush=True)

    print("\nmethod          group          forget       retain       kl           probe_f      probe_r      time_s")
    for name, rows in results.items():
        times = [row["time"] for row in rows if row["time"] is not None]
        mean_time = sum(times) / len(times) if times else None
        for group in GROUPS:
            values = {m: [] for m in ("forget", "retain", "kl", "probe_f", "probe_r")}
            for row in rows:
                if row["pair"] not in GROUP_INDEX[group]:
                    continue
                for m in values:
                    values[m].append(row["metrics"][m])
            if not values["forget"]:
                continue
            line = f"{name:15s} {group:13s}"
            for m in ("forget", "retain", "kl", "probe_f", "probe_r"):
                mean, std = mean_std(values[m])
                line += f" {mean:.3f}±{std:.3f}"
            line += " —" if mean_time is None else f" {mean_time:.3f}"
            print(line)

    Path("experiments/convolutional/stage3_baselines.json").write_text(
        json.dumps({"alpha": alpha, "results": results}, indent=2)
    )


if __name__ == "__main__":
    main()
