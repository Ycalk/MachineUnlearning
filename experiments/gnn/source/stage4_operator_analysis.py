"""Mechanistic analysis of the successful 3-layer covariance GNN."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_operator_optimization as s0  # noqa: E402
import stage2_editor_v2 as v2  # noqa: E402
import stage3_baselines as b  # noqa: E402
import stage3_operator_analysis as s3a  # noqa: E402
import stage4_cov_gnn as s4  # noqa: E402

ROOT = v2.ROOT
VARIANTS = [
    "full",
    "head1_only",
    "head4_only",
    "diag_only",
    "lr_only",
    "uv_only",
    "beta_only",
    "full_no_beta",
    "no_cov_msg",
]
FEATURE_NAMES = ["mean_f", "std_f", "mean_r", "std_r", "diff", "norm_w", "bias"]


def s4_params(editor: s4.CovEditor, pair: dict):
    flat = pair["cal_flat"]
    mask = pair["cal_mask"]
    base = pair["base_state"]
    w1 = base["head.1.weight"]
    w4 = base["head.4.weight"]
    h1 = flat @ w1.T + base["head.1.bias"]
    h2 = torch.relu(h1)
    logits = h2 @ w4.T + base["head.4.bias"]
    in1, out1 = v2.head1_stats(flat, base, mask)
    p1 = editor.editor1(in1, out1, w1, flat, h1, mask)
    in4, out4 = v2.head4_stats(flat, base, mask)
    p4 = editor.editor4(in4, out4, w4, h2, logits, mask)
    return p1, p4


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


def cov_features(x: torch.Tensor) -> torch.Tensor:
    xc = x - x.mean(0, keepdim=True)
    return xc.T @ xc / max(1, len(x) - 1)


def top_eig(matrix: torch.Tensor) -> torch.Tensor:
    vals, vecs = torch.linalg.eigh(matrix)
    return vecs[:, int(vals.abs().argmax())]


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
            pair["oracle_logits_test"] = v2.forward_head(
                pair["oracle"].state_dict(),
                v2.flat_features(pair["oracle"], test_images),
            )[0]

        editors = []
        for seed in (0, 1, 2):
            editor = s4.CovEditor(rank=4, hidden=64, num_layers=3)
            editor.load_state_dict(
                torch.load(
                    Path("experiments/convolutional/stage4_cov_gnn")
                    / f"s{seed}_editor.pt",
                    map_location="cpu",
                )
            )
            editor.eval()
            editors.append(editor)

        ablation_rows = {name: [] for name in VARIANTS}
        spectral_rows: dict[str, list[float]] = {}
        geometry_rows: dict[str, list[float]] = {}

        for pair in test_pairs:
            for editor in editors:
                p1, p4 = s4_params(editor, pair)
                variants = {
                    "full": (p1, p4),
                    "head1_only": (p1, None),
                    "head4_only": (None, p4),
                    "diag_only": s3a.ablated(p1, p4, "diag_only"),
                    "lr_only": s3a.ablated(p1, p4, "lr_only"),
                    "uv_only": s3a.ablated(p1, p4, "uv_only"),
                    "beta_only": s3a.ablated(p1, p4, "beta_only"),
                    "full_no_beta": s3a.ablated(p1, p4, "full_no_beta"),
                }
                for name, (vp1, vp4) in variants.items():
                    state = s3a.apply_variant(pair["base_state"], vp1, vp4)
                    ablation_rows[name].append(eval_cached(state, pair))

                editor.editor1.no_cov_msg = True
                editor.editor4.no_cov_msg = True
                state = editor.edit_state(
                    pair, pair["cal_flat"], pair["cal_mask"]
                )
                editor.editor1.no_cov_msg = False
                editor.editor4.no_cov_msg = False
                ablation_rows["no_cov_msg"].append(eval_cached(state, pair))

                state = s3a.apply_variant(pair["base_state"], p1, p4)
                L1, R1, UV1 = s3a.operator_mats(pair["base_state"], "head.1", p1)
                L4, _, UV4 = s3a.operator_mats(pair["base_state"], "head.4", p4)
                W1 = pair["base_state"]["head.1.weight"]
                W4 = pair["base_state"]["head.4.weight"]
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
                    "ER_ALBL1": s3a.top_energy(p1["AL"] @ p1["BL"].T),
                    "ER_ARBR1": s3a.top_energy(p1["AR"] @ p1["BR"].T),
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

                flat = pair["cal_flat"]
                mask = pair["cal_mask"]
                h1 = flat @ W1.T + pair["base_state"]["head.1.bias"]
                h2 = torch.relu(h1)
                dmu0 = flat[mask].mean(0) - flat[~mask].mean(0)
                dmu1 = h1[mask].mean(0) - h1[~mask].mean(0)
                dmu2 = h2[mask].mean(0) - h2[~mask].mean(0)
                dleace0 = s3a.leace_direction(flat, dmu0)
                dleace2 = s3a.leace_direction(h2, dmu2)
                g1 = W4[cls]
                g0 = W1.T @ g1
                v_diff0 = top_eig(cov_features(flat[mask]) - cov_features(flat[~mask]))
                v_diff1 = top_eig(cov_features(h1[mask]) - cov_features(h1[~mask]))
                v_f0 = top_eig(cov_features(flat[mask]))
                v_f1 = top_eig(cov_features(h1[mask]))
                rt_l1 = vh_l1[0]
                rt_albl = s3a.top_right(p1["AL"] @ p1["BL"].T)
                rt_r1 = vh_r1[0]
                rt_arbr = s3a.top_right(p1["AR"] @ p1["BR"].T)
                rt_uv1 = vh_uv1[0]
                lf_uv1 = u_uv1[:, 0]
                for axis_name, axis in (
                    ("dmu1", dmu1),
                    ("dmu2", dmu2),
                    ("dleace2", dleace2),
                    ("g1", g1),
                    ("v_diff1", v_diff1),
                    ("v_f1", v_f1),
                ):
                    geometry_rows.setdefault(f"L1:{axis_name}", []).append(
                        s3a.cosine(rt_l1, axis)
                    )
                    geometry_rows.setdefault(f"ALBL1:{axis_name}", []).append(
                        s3a.cosine(rt_albl, axis)
                    )
                for axis_name, axis in (
                    ("dmu0", dmu0),
                    ("dleace0", dleace0),
                    ("g0", g0),
                    ("v_diff0", v_diff0),
                    ("v_f0", v_f0),
                ):
                    geometry_rows.setdefault(f"R1:{axis_name}", []).append(
                        s3a.cosine(rt_r1, axis)
                    )
                    geometry_rows.setdefault(f"ARBR1:{axis_name}", []).append(
                        s3a.cosine(rt_arbr, axis)
                    )
                for axis_name, axis in (
                    ("dmu0", dmu0),
                    ("dleace0", dleace0),
                    ("v_diff0", v_diff0),
                ):
                    geometry_rows.setdefault(f"UV1right:{axis_name}", []).append(
                        s3a.cosine(rt_uv1, axis)
                    )
                for axis_name, axis in (
                    ("dmu1", dmu1),
                    ("g1", g1),
                    ("v_diff1", v_diff1),
                ):
                    geometry_rows.setdefault(f"UV1left:{axis_name}", []).append(
                        s3a.cosine(lf_uv1, axis)
                    )

        formula_obs: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        for editor in editors:
            for pair in train_pairs:
                p1, p4 = s4_params(editor, pair)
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
            r2, coef = s3a.ridge_r2(features, target)
            formula_rows[name] = {
                "r2": r2,
                "weights": {f: float(w) for f, w in zip(FEATURE_NAMES, coef)},
            }

        print("\n=== 1. Stage 4 ablations ===")
        print("variant        forget       retain       kl           probe_f      probe_r")
        for name in VARIANTS:
            rows = ablation_rows[name]
            line = f"{name:14s}"
            for metric in ("forget", "retain", "kl", "probe_f", "probe_r"):
                mean, std = s3a.mean_std([r[metric] for r in rows])
                line += f" {mean:.3f}±{std:.3f}"
            print(line)

        print("\n=== 2. Stage 4 spectral / anatomy ===")
        for key, values in spectral_rows.items():
            mean, std = s3a.mean_std(values)
            print(f"{key:18s} {mean:10.4f} {std:10.4f}")

        print("\n=== 3. Stage 4 geometry ===")
        for key, values in geometry_rows.items():
            mean, std = s3a.mean_std(values)
            print(f"{key:20s} {mean:10.4f} {std:10.4f}")

        print("\n=== 4. Stage 4 formula ===")
        for name, row in formula_rows.items():
            print(
                f"{name:5s} R2={row['r2']:.4f}  "
                + " ".join(f"{k}={v:+.3f}" for k, v in row["weights"].items())
            )

        stage2 = json.loads(
            Path("experiments/convolutional/stage3_operator_analysis.json").read_text()
        )
        print("\n=== 5. Stage 2 nonrec vs Stage 4 cov GNN ===")
        print("key                    stage2              stage4")
        for variant in ("full", "head1_only", "lr_only"):
            for metric in ("kl", "probe_f"):
                s2 = stage2["ablation"][variant][metric]
                s4m = s3a.mean_std([r[metric] for r in ablation_rows[variant]])
                print(f"{variant}.{metric:12s} {s2[0]:.4f}±{s2[1]:.4f}      {s4m[0]:.4f}±{s4m[1]:.4f}")
        for key in ("relW1", "ER_ALBL1", "ER_ARBR1", "eigsmall1"):
            s2 = stage2["spectral"][key]
            s4m = s3a.mean_std(spectral_rows[key])
            print(f"{key:20s} {s2[0]:.4f}±{s2[1]:.4f}      {s4m[0]:.4f}±{s4m[1]:.4f}")
        for key in ("L1:dmu2", "L1:dleace2", "R1:dmu0", "R1:dleace0"):
            s2 = stage2["geometry"][key]
            s4m = s3a.mean_std(geometry_rows[key])
            print(f"{key:20s} {s2[0]:.4f}±{s2[1]:.4f}      {s4m[0]:.4f}±{s4m[1]:.4f}")
        for key in ("sL1", "sR1", "beta1"):
            s2 = stage2["formula"][key]["r2"]
            s4m = formula_rows[key]["r2"]
            print(f"R2:{key:18s} {s2:.4f}            {s4m:.4f}")

        payload = {
            "ablation": {
                name: {
                    metric: list(s3a.mean_std([r[metric] for r in rows]))
                    for metric in ("forget", "retain", "kl", "probe_f", "probe_r")
                }
                for name, rows in ablation_rows.items()
            },
            "spectral": {
                key: list(s3a.mean_std(values)) for key, values in spectral_rows.items()
            },
            "geometry": {
                key: list(s3a.mean_std(values)) for key, values in geometry_rows.items()
            },
            "formula": formula_rows,
            "stage2_comparison": {
                "source": "stage3_operator_analysis.json",
            },
        }
        Path("experiments/convolutional/stage4_operator_analysis.json").write_text(
            json.dumps(payload, indent=2)
        )


if __name__ == "__main__":
    main()
