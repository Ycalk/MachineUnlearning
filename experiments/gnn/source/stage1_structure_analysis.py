r"""Stage 1: structure of the learned operator matrices.

Loads rank-2 operators for classes 0-3 and two seeds, decomposes
``L-I``, ``R-I`` and ``U V^T`` per layer, and asks:

* does the singular-value spectrum repeat across runs?
* do the top subspaces overlap more within a class than across classes?
* do the top directions align with the class mean direction?

The answer separates *structural* regularity (which layers, rank, spectrum)
from *directional* regularity (class-specific directions).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_operator_optimization as s0  # noqa: E402

ROOT = Path.home() / (
    ".cache/kagglehub/datasets/pankrzysiu/cifar10-python/versions/1/"
    "cifar-10-batches-py"
)
CLOUD = Path("experiments/convolutional/kaggle_export_cloud")
OPS = Path("experiments/convolutional/stage1_operators")
OUT = Path("experiments/convolutional/stage1_analysis")
LAYERS = ("head.1", "head.4")
TYPES = ("L", "R", "UV")


def parse_tag(path: Path) -> tuple[int, str, int]:
    match = re.fullmatch(r"c(\d+)_(init_\d+_train_\d+)_r(\d+)\.pt", path.name)
    if match is None:
        raise ValueError(path.name)
    return int(match.group(1)), match.group(2), int(match.group(3))


def get_layer(op: s0.Operator, name: str) -> s0.LayerOperator:
    for spec, layer in zip(s0.LAYER_SPECS, op.layers):
        if spec.name == name:
            return layer
    raise KeyError(name)


def edits(op: s0.Operator, name: str) -> dict[str, torch.Tensor]:
    spec = next(spec for spec in s0.LAYER_SPECS if spec.name == name)
    layer = get_layer(op, name)
    with torch.no_grad():
        left = torch.diag(layer.sL) + layer.AL @ layer.BL.T
        right = torch.diag(layer.sR) + layer.AR @ layer.BR.T
        identity_left = torch.eye(spec.out_dim)
        identity_right = torch.eye(spec.in_dim)
        return {
            "L": left - identity_left,
            "R": right - identity_right,
            "UV": layer.U @ layer.V.T,
        }


def svd_parts(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    return u, s, vh


def overlap(u1: torch.Tensor, u2: torch.Tensor, k: int) -> float:
    a = u1[:, :k]
    b = u2[:, :k]
    return float((a.T @ b).pow(2).sum().item() / k)


def group_means(
    tags: list[str], classes: list[int], runs: list[str], values: dict[tuple[str, str], float]
) -> tuple[float, float, float, int]:
    within_class: list[float] = []
    within_seed: list[float] = []
    cross: list[float] = []
    for i, a in enumerate(tags):
        for b in tags[i + 1 :]:
            value = values[(a, b)]
            if classes[i] == classes[tags.index(b)]:
                within_class.append(value)
            elif runs[i] == runs[tags.index(b)]:
                within_seed.append(value)
            else:
                cross.append(value)
    return (
        float(np.mean(within_class)) if within_class else float("nan"),
        float(np.mean(within_seed)) if within_seed else float("nan"),
        float(np.mean(cross)) if cross else float("nan"),
        len(within_class) + len(within_seed) + len(cross),
    )


def class_direction(
    model: s0.ConvolutionalModel,
    images: torch.Tensor,
    labels: torch.Tensor,
    cls: int,
    kind: str,
) -> torch.Tensor:
    if kind == "head4_L":
        direction = torch.eye(10)[cls] - 1.0 / 10
        return direction / direction.norm().clamp_min(1e-8)
    model.eval()
    with torch.no_grad():
        flat = model.features(images).flatten(1)
        if kind == "head1_R":
            vector = flat
        elif kind == "head1_L":
            vector = model.head[1](flat)
        elif kind == "head4_R":
            vector = model.head[:3](model.features(images))
        else:
            raise ValueError(kind)
    mask = labels == cls
    direction = vector[mask].mean(dim=0) - vector[~mask].mean(dim=0)
    return direction / direction.norm().clamp_min(1e-8)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(OPS.glob("*_r2.pt"))
    if not paths:
        raise SystemExit(f"no operators in {OPS}")

    runs = []
    for path in paths:
        cls, run, rank = parse_tag(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        op = s0.Operator(rank)
        op.load_state_dict(state)
        runs.append({"tag": path.stem, "cls": cls, "run": run, "op": op})

    tags = [item["tag"] for item in runs]
    classes = [item["cls"] for item in runs]
    run_names = [item["run"] for item in runs]

    parts: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    for item in runs:
        parts[item["tag"]] = {
            f"{name}_{kind}": svd_parts(edits(item["op"], name)[kind])
            for name in LAYERS
            for kind in TYPES
        }

    print("=== subspace overlap (top-1 / top-2) ===")
    print("layer type side k | within_class within_seed cross random")
    overlap_table = []
    for name in LAYERS:
        for kind in TYPES:
            for side in ("left", "right"):
                for k in (1, 2):
                    pair_values: dict[tuple[str, str], float] = {}
                    for i, a in enumerate(tags):
                        for b in tags[i + 1 :]:
                            ua, _, vha = parts[a][f"{name}_{kind}"]
                            ub, _, vhb = parts[b][f"{name}_{kind}"]
                            left_a, left_b = ua, ub
                            right_a, right_b = vha.T, vhb.T
                            u1 = left_a if side == "left" else right_a
                            u2 = left_b if side == "left" else right_b
                            pair_values[(a, b)] = overlap(u1, u2, k)
                    wc, ws, cross, count = group_means(
                        tags, classes, run_names, pair_values
                    )
                    dim = (
                        parts[tags[0]][f"{name}_{kind}"][0].shape[0]
                        if side == "left"
                        else parts[tags[0]][f"{name}_{kind}"][2].shape[0]
                    )
                    random = k / dim
                    row = {
                        "layer": name,
                        "type": kind,
                        "side": side,
                        "k": k,
                        "within_class": wc,
                        "within_seed": ws,
                        "cross": cross,
                        "random": random,
                    }
                    overlap_table.append(row)
                    print(
                        f"{name:8s} {kind:2s} {side:5s} {k} | "
                        f"{wc:.3f} {ws:.3f} {cross:.3f} {random:.4f}"
                    )

    print("\n=== top-1 alignment with class direction (|cos|) ===")
    alignment_rows = []
    images, labels = s0.load_cifar_test(ROOT)
    for item in runs:
        cls, run = item["cls"], item["run"]
        model = s0.load_model(
            CLOUD / f"pseudo-base-c{cls}" / run / "weights.pt"
        )
        directions = {
            "head1_R": class_direction(model, images, labels, cls, "head1_R"),
            "head1_L": class_direction(model, images, labels, cls, "head1_L"),
            "head4_R": class_direction(model, images, labels, cls, "head4_R"),
            "head4_L": class_direction(model, images, labels, cls, "head4_L"),
        }
        for name in LAYERS:
            for kind in TYPES:
                u, _, vh = parts[item["tag"]][f"{name}_{kind}"]
                left = u[:, 0]
                right = vh[0, :]
                if kind == "L":
                    left_target = directions.get(f"{name.replace('.', '')}_L")
                    right_target = None
                elif kind == "R":
                    left_target = None
                    right_target = directions.get(f"{name.replace('.', '')}_R")
                else:
                    left_target = directions.get(f"{name.replace('.', '')}_L")
                    right_target = directions.get(f"{name.replace('.', '')}_R")
                left_cos = (
                    abs(float(left @ left_target))
                    if left_target is not None
                    else float("nan")
                )
                right_cos = (
                    abs(float(right @ right_target))
                    if right_target is not None
                    else float("nan")
                )
                alignment_rows.append(
                    {
                        "class": cls,
                        "run": run,
                        "layer": name,
                        "type": kind,
                        "left_cos": left_cos,
                        "right_cos": right_cos,
                    }
                )
        print(f"c{cls} {run}: " + ", ".join(
            f"{row['layer']}/{row['type']}=L{row['left_cos']:.3f}/R{row['right_cos']:.3f}"
            for row in alignment_rows[-len(LAYERS) * len(TYPES):]
        ))

    # spectra plot
    fig, axes = plt.subplots(len(LAYERS), len(TYPES), figsize=(12, 6), sharex=True)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for row, name in enumerate(LAYERS):
        for col, kind in enumerate(TYPES):
            ax = axes[row, col]
            for item in runs:
                _, s, _ = parts[item["tag"]][f"{name}_{kind}"]
                spectrum = s[:10].numpy()
                spectrum = spectrum / max(spectrum[0], 1e-12)
                ax.plot(
                    range(1, len(spectrum) + 1),
                    spectrum,
                    color=colors[item["cls"]],
                    linestyle="--" if "42" in item["run"] else "-",
                    alpha=0.8,
                )
            ax.set_title(f"{name} {kind}")
            ax.set_yscale("log")
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel("normalized singular value")
            if row == len(LAYERS) - 1:
                ax.set_xlabel("index")
    fig.tight_layout()
    fig.savefig(OUT / "spectra.png", dpi=140)

    # head.4 L heatmaps
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for ax, item in zip(axes.ravel(), runs):
        layer = get_layer(item["op"], "head.4")
        with torch.no_grad():
            left = torch.diag(layer.sL) + layer.AL @ layer.BL.T
        image = (left - torch.eye(10)).numpy()
        limit = np.abs(image).max()
        handle = ax.imshow(image, cmap="coolwarm", vmin=-limit, vmax=limit)
        ax.set_title(f"c{item['cls']} {item['run']}", fontsize=9)
        fig.colorbar(handle, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT / "head4_L_heatmaps.png", dpi=140)

    # overlap bar chart for the most informative cases
    selected = [
        ("head.4", "L", "left"),
        ("head.4", "R", "right"),
        ("head.1", "R", "right"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.25
    for index, (name, kind, side) in enumerate(selected):
        rows = [
            row
            for row in overlap_table
            if row["layer"] == name and row["type"] == kind and row["side"] == side and row["k"] == 1
        ]
        row = rows[0]
        bar_values = [row["within_class"], row["within_seed"], row["cross"], row["random"]]
        ax.bar(
            np.arange(4) + (index - 1) * width,
            bar_values,
            width,
            label=f"{name} {kind} {side}",
        )
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(["within class", "within seed", "cross", "random"])
    ax.set_ylabel("subspace overlap (top-1)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "overlap.png", dpi=140)

    (OUT / "analysis.json").write_text(
        json.dumps(
            {
                "runs": [
                    {"class": item["cls"], "run": item["run"]} for item in runs
                ],
                "overlap": overlap_table,
                "alignment": alignment_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nsaved {OUT}/spectra.png, head4_L_heatmaps.png, overlap.png, analysis.json")


if __name__ == "__main__":
    main()
