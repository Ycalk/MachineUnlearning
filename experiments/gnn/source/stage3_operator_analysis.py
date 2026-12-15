"""Mechanistic analysis of the trained Stage 2 nonrec editor."""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_operator_optimization as s0  # noqa: E402
import stage2_editor_v2 as v2  # noqa: E402
import stage3_baselines as b  # noqa: E402

ROOT = v2.ROOT
FEATURE_NAMES = ["mean_f", "std_f", "mean_r", "std_r", "diff", "norm_w", "bias"]
VARIANTS = [
    "full",
    "head1_only",
    "head4_only",
    "diag_only",
    "lr_only",
    "uv_only",
    "beta_only",
    "full_no_beta",
]


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def operator_mats(
    base_state: dict[str, torch.Tensor],
    name: str,
    params: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    weight = base_state[f"{name}.weight"]
    out_dim, in_dim = weight.shape
    left = torch.diag(params["sL"]) + (params["AL"] @ params["BL"].T) / out_dim
    right = torch.diag(params["sR"]) + (params["AR"] @ params["BR"].T) / in_dim
    uv = (params["U"] @ params["V"].T) / in_dim
    return left, right, uv


def editor_params(
    editor: v2.RecurrentEditor,
    pair: dict,
    base_state: dict[str, torch.Tensor],
    base_head4: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    flat = pair["cal_flat"]
    mask = pair["cal_mask"]
    in1, out1 = v2.head1_stats(flat, base_state, mask)
    p1, _ = editor.editor1(in1, out1, base_state["head.1.weight"], None)
    state1 = v2.apply_head(base_state, "head.1", p1)
    h4_state = base_state if base_head4 else state1
    in4, out4 = v2.head4_stats(flat, h4_state, mask)
    p4, _ = editor.editor4(in4, out4, base_state["head.4.weight"], None)
    return p1, p4


def zero_like(params: dict[str, torch.Tensor], key: str) -> torch.Tensor:
    return torch.zeros_like(params[key])


def ablated(
    p1: dict[str, torch.Tensor],
    p4: dict[str, torch.Tensor],
    name: str,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    def diag(p):
        return {
            "sL": p["sL"],
            "sR": p["sR"],
            "AL": zero_like(p, "AL"),
            "BL": zero_like(p, "BL"),
            "AR": zero_like(p, "AR"),
            "BR": zero_like(p, "BR"),
            "U": zero_like(p, "U"),
            "V": zero_like(p, "V"),
            "beta": zero_like(p, "beta"),
        }

    def lr(p):
        return {
            "sL": torch.ones_like(p["sL"]),
            "sR": torch.ones_like(p["sR"]),
            "AL": p["AL"],
            "BL": p["BL"],
            "AR": p["AR"],
            "BR": p["BR"],
            "U": zero_like(p, "U"),
            "V": zero_like(p, "V"),
            "beta": zero_like(p, "beta"),
        }

    def uv(p):
        return {
            "sL": torch.ones_like(p["sL"]),
            "sR": torch.ones_like(p["sR"]),
            "AL": zero_like(p, "AL"),
            "BL": zero_like(p, "BL"),
            "AR": zero_like(p, "AR"),
            "BR": zero_like(p, "BR"),
            "U": p["U"],
            "V": p["V"],
            "beta": zero_like(p, "beta"),
        }

    def beta(p):
        return {
            "sL": torch.ones_like(p["sL"]),
            "sR": torch.ones_like(p["sR"]),
            "AL": zero_like(p, "AL"),
            "BL": zero_like(p, "BL"),
            "AR": zero_like(p, "AR"),
            "BR": zero_like(p, "BR"),
            "U": zero_like(p, "U"),
            "V": zero_like(p, "V"),
            "beta": p["beta"],
        }

    if name == "diag_only":
        return diag(p1), diag(p4)
    if name == "lr_only":
        return lr(p1), lr(p4)
    if name == "uv_only":
        return uv(p1), uv(p4)
    if name == "beta_only":
        return beta(p1), beta(p4)
    if name == "full_no_beta":
        p1 = dict(p1)
        p4 = dict(p4)
        p1["beta"] = zero_like(p1, "beta")
        p4["beta"] = zero_like(p4, "beta")
        return p1, p4
    return p1, p4


def apply_variant(
    base_state: dict[str, torch.Tensor],
    p1: dict[str, torch.Tensor] | None,
    p4: dict[str, torch.Tensor] | None,
) -> dict[str, torch.Tensor]:
    state = base_state
    if p1 is not None:
        state = v2.apply_head(state, "head.1", p1)
    if p4 is not None:
        state = v2.apply_head(state, "head.4", p4)
    return state


def eval_cached(state: dict[str, torch.Tensor], pair: dict) -> dict[str, float]:
    logits, _, h2 = v2.forward_head(state, pair["flat_test"])
    metrics = s0.compute_metrics(
        logits, pair["oracle_logits_test"], pair["test_labels"], pair["cls"]
    )
    _, _, probe_h2 = v2.forward_head(state, pair["flat_probe"])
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


def top_energy(matrix: torch.Tensor) -> float:
    sv = torch.linalg.svdvals(matrix)
    denom = (sv**2).sum()
    return float(sv[0] ** 2 / denom) if denom > 0 else 0.0


def top_right(matrix: torch.Tensor) -> torch.Tensor:
    _, _, vh = torch.linalg.svd(matrix, full_matrices=False)
    return vh[0]


def top_left(matrix: torch.Tensor) -> torch.Tensor:
    u, _, _ = torch.linalg.svd(matrix, full_matrices=False)
    return u[:, 0]


def cosine(a: torch.Tensor, bvec: torch.Tensor) -> float:
    return float(torch.abs(torch.dot(a, bvec)) / (a.norm() * bvec.norm() + 1e-8))


def leace_direction(
    features: torch.Tensor, diff: torch.Tensor, ridge: float = 1e-2
) -> torch.Tensor:
    centered = features - features.mean(dim=0, keepdim=True)
    cov = centered.T @ centered / max(1, len(features) - 1)
    cov = cov + ridge * torch.eye(cov.shape[0])
    return torch.linalg.solve(cov, diff)


def ridge_r2(
    features: torch.Tensor, target: torch.Tensor, alpha: float = 1.0
) -> tuple[float, torch.Tensor]:
    x = torch.cat([features, torch.ones(len(features), 1)], dim=1)
    gram = x.T @ x + alpha * torch.eye(x.shape[1])
    coef = torch.linalg.solve(gram, x.T @ target)
    pred = x @ coef
    ss_res = ((target - pred) ** 2).sum()
    ss_tot = ((target - target.mean()) ** 2).sum()
    return float(1.0 - ss_res / ss_tot), coef[:-1]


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
        opt_images, opt_labels = raw_opt_images[opt_sel], raw_opt_labels[opt_sel]
        test_images, test_labels = s0.load_cifar_test(ROOT)

        test_pairs = [
            v2.load_pair(c, run, opt_images, opt_labels, cache_opt=False)
            for group in v2.TEST_GROUPS.values()
            for c, run in group
        ]
        train_pairs = [
            v2.load_pair(c, run, opt_images, opt_labels, cache_opt=False)
            for c, run in v2.TRAIN_PAIRS
        ]

        for pair in test_pairs:
            pair["flat_test"] = v2.flat_features(pair["base"], test_images)
            pair["flat_probe"] = v2.flat_features(pair["base"], probe_images)
            pair["test_labels"] = test_labels
            pair["probe_labels"] = probe_labels
            oracle_flat = v2.flat_features(pair["oracle"], test_images)
            pair["oracle_logits_test"], _, _ = v2.forward_head(
                pair["oracle"].state_dict(), oracle_flat
            )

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

        ablation_rows = {name: [] for name in VARIANTS}
        spectral_rows: dict[str, list[float]] = {}
        geometry_rows: dict[str, list[float]] = {}

        for pair in test_pairs:
            base_state = pair["base_state"]
            for editor in editors:
                p1, p4 = editor_params(editor, pair, base_state, base_head4=True)
                p1b, p4b = editor_params(editor, pair, base_state, base_head4=True)
                variants = {
                    "full": (p1, p4),
                    "head1_only": (p1, None),
                    "head4_only": (None, p4b),
                    "diag_only": ablated(p1, p4, "diag_only"),
                    "lr_only": ablated(p1, p4, "lr_only"),
                    "uv_only": ablated(p1, p4, "uv_only"),
                    "beta_only": ablated(p1, p4, "beta_only"),
                    "full_no_beta": ablated(p1, p4, "full_no_beta"),
                }
                for name, (vp1, vp4) in variants.items():
                    state = apply_variant(base_state, vp1, vp4)
                    ablation_rows[name].append(eval_cached(state, pair))

                state = apply_variant(base_state, p1, p4)
                L1, R1, UV1 = operator_mats(base_state, "head.1", p1)
                L4, R4, UV4 = operator_mats(base_state, "head.4", p4)
                W1 = base_state["head.1.weight"]
                W4 = base_state["head.4.weight"]
                eye1 = torch.eye(L1.shape[0])
                eye_r1 = torch.eye(R1.shape[0])
                eye4 = torch.eye(L4.shape[0])
                u_l1, s_l1, vh_l1 = torch.linalg.svd(L1 - eye1, full_matrices=False)
                u_r1, s_r1, vh_r1 = torch.linalg.svd(R1 - eye_r1, full_matrices=False)
                u_uv1, s_uv1, vh_uv1 = torch.linalg.svd(UV1, full_matrices=False)
                u_l4, s_l4, vh_l4 = torch.linalg.svd(L4 - eye4, full_matrices=False)
                u_uv4, s_uv4, vh_uv4 = torch.linalg.svd(UV4, full_matrices=False)
                rel = {
                    "relW1": float((state["head.1.weight"] - W1).norm() / (W1.norm() + 1e-8)),
                    "relL1": float((L1 - eye1).norm()),
                    "relR1": float((R1 - eye_r1).norm()),
                    "relUV1": float(UV1.norm()),
                    "beta1": float(p1["beta"].norm()),
                    "relW4": float((state["head.4.weight"] - W4).norm() / (W4.norm() + 1e-8)),
                    "relL4": float((L4 - eye4).norm()),
                    "relUV4": float(UV4.norm()),
                    "beta4": float(p4["beta"].norm()),
                    "ER_L1": float(s_l1[0] ** 2 / (s_l1**2).sum()),
                    "ER_R1": float(s_r1[0] ** 2 / (s_r1**2).sum()),
                    "ER_UV1": float(s_uv1[0] ** 2 / (s_uv1**2).sum()),
                    "ER_ALBL1": top_energy(p1["AL"] @ p1["BL"].T),
                    "ER_ARBR1": top_energy(p1["AR"] @ p1["BR"].T),
                    "ER_L4": float(s_l4[0] ** 2 / (s_l4**2).sum()),
                    "ER_UV4": float(s_uv4[0] ** 2 / (s_uv4**2).sum()),
                }
                ev1 = torch.linalg.eigvals(L1).real
                ev4 = torch.linalg.eigvals(L4).real
                rel.update(
                    {
                        "eigmin1": float(ev1.min()),
                        "eigmax1": float(ev1.max()),
                        "eigsmall1": float((ev1.abs() < 0.5).sum()),
                        "eigmin4": float(ev4.min()),
                        "eigmax4": float(ev4.max()),
                        "eigsmall4": float((ev4.abs() < 0.5).sum()),
                    }
                )
                cls = pair["cls"]
                retain = [c for c in range(10) if c != cls]
                w4p = state["head.4.weight"]
                rel.update(
                    {
                        "L4_cls": float(L4[cls, cls]),
                        "L4_retain": float(L4[retain, retain].mean()),
                        "W4_cls_ratio": float(w4p[cls].norm() / (W4[cls].norm() + 1e-8)),
                        "W4_retain_ratio": float(
                            torch.stack(
                                [w4p[r].norm() / (W4[r].norm() + 1e-8) for r in retain]
                            ).mean()
                        ),
                        "beta4_cls": float(p4["beta"][cls]),
                        "beta4_retain": float(p4["beta"][retain].mean()),
                    }
                )
                for key, value in rel.items():
                    spectral_rows.setdefault(key, []).append(value)

                # Geometric comparison in the calibration frame.
                flat = pair["cal_flat"]
                mask = pair["cal_mask"]
                h1 = flat @ W1.T + base_state["head.1.bias"]
                h2 = torch.relu(h1)
                dmu0 = flat[mask].mean(0) - flat[~mask].mean(0)
                dmu1 = h1[mask].mean(0) - h1[~mask].mean(0)
                dmu2 = h2[mask].mean(0) - h2[~mask].mean(0)
                dleace0 = leace_direction(flat, dmu0)
                dleace2 = leace_direction(h2, dmu2)
                g1 = W4[cls]
                g0 = W1.T @ g1
                rt_l1 = vh_l1[0]
                rt_r1 = vh_r1[0]
                rt_uv1 = vh_uv1[0]
                lf_uv1 = u_uv1[:, 0]
                for axis_name, axis in (
                    ("dmu1", dmu1),
                    ("dmu2", dmu2),
                    ("dleace2", dleace2),
                    ("g1", g1),
                ):
                    geometry_rows.setdefault(f"L1:{axis_name}", []).append(
                        cosine(rt_l1, axis)
                    )
                for axis_name, axis in (
                    ("dmu0", dmu0),
                    ("dleace0", dleace0),
                    ("g0", g0),
                ):
                    geometry_rows.setdefault(f"R1:{axis_name}", []).append(
                        cosine(rt_r1, axis)
                    )
                for axis_name, axis in (
                    ("dmu0", dmu0),
                    ("dleace0", dleace0),
                    ("g0", g0),
                ):
                    geometry_rows.setdefault(f"UV1right:{axis_name}", []).append(
                        cosine(rt_uv1, axis)
                    )
                for axis_name, axis in (("dmu1", dmu1), ("g1", g1)):
                    geometry_rows.setdefault(f"UV1left:{axis_name}", []).append(
                        cosine(lf_uv1, axis)
                    )

        # Formula check on all 54 train pairs.
        formula_obs: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        for editor in editors:
            for pair in train_pairs:
                p1, p4 = editor_params(editor, pair, pair["base_state"], base_head4=True)
                flat = pair["cal_flat"]
                mask = pair["cal_mask"]
                in1, out1 = v2.head1_stats(flat, pair["base_state"], mask)
                in4, out4 = v2.head4_stats(flat, pair["base_state"], mask)
                in1 = v2.LayerEditor._standardize(in1)
                out1 = v2.LayerEditor._standardize(out1)
                in4 = v2.LayerEditor._standardize(in4)
                out4 = v2.LayerEditor._standardize(out4)
                for name, features, target in (
                    ("sL1", out1, p1["sL"] - 1.0),
                    ("sR1", in1, p1["sR"] - 1.0),
                    ("beta1", out1, p1["beta"]),
                    ("sL4", out4, p4["sL"] - 1.0),
                    ("sR4", in4, p4["sR"] - 1.0),
                    ("beta4", out4, p4["beta"]),
                ):
                    formula_obs.setdefault(name, []).append((features, target))

        formula_rows = {}
        for name, obs in formula_obs.items():
            features = torch.cat([x for x, _ in obs], dim=0)
            target = torch.cat([y for _, y in obs], dim=0)
            r2, coef = ridge_r2(features, target)
            formula_rows[name] = {
                "r2": r2,
                "weights": {f: float(w) for f, w in zip(FEATURE_NAMES, coef)},
            }

        print("\n=== 1. Operator ablations ===")
        print("variant        forget       retain       kl           probe_f      probe_r")
        for name in VARIANTS:
            rows = ablation_rows[name]
            line = f"{name:14s}"
            for metric in ("forget", "retain", "kl", "probe_f", "probe_r"):
                mean, std = mean_std([r[metric] for r in rows])
                line += f" {mean:.3f}±{std:.3f}"
            print(line)

        print("\n=== 2. Spectral / anatomy ===")
        print("metric             mean        std")
        for key, values in spectral_rows.items():
            mean, std = mean_std(values)
            print(f"{key:18s} {mean:10.4f} {std:10.4f}")

        print("\n=== 3. Geometric alignment ===")
        print("pair               mean|cos|    std")
        for key, values in geometry_rows.items():
            mean, std = mean_std(values)
            print(f"{key:18s} {mean:10.4f} {std:10.4f}")

        print("\n=== 4. Formula R^2 / weights ===")
        for name, row in formula_rows.items():
            print(f"{name:5s} R2={row['r2']:.4f}  " + " ".join(
                f"{k}={v:+.3f}" for k, v in row["weights"].items()
            ))

        payload = {
            "ablation": {
                name: {
                    metric: list(mean_std([r[metric] for r in rows]))
                    for metric in ("forget", "retain", "kl", "probe_f", "probe_r")
                }
                for name, rows in ablation_rows.items()
            },
            "spectral": {
                key: list(mean_std(values)) for key, values in spectral_rows.items()
            },
            "geometry": {
                key: list(mean_std(values)) for key, values in geometry_rows.items()
            },
            "formula": formula_rows,
        }
        Path("experiments/convolutional/stage3_operator_analysis.json").write_text(
            json.dumps(payload, indent=2)
        )


if __name__ == "__main__":
    main()
