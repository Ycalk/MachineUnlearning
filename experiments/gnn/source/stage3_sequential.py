"""Stage 3: sequential forgetting with the trained Stage 2 nonrec editor."""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_operator_optimization as s0  # noqa: E402
import stage2_editor_v2 as v2  # noqa: E402
import stage3_baselines as b  # noqa: E402

ROOT = v2.ROOT
BASE_CLASS = 0
BASE_RUN = "init_2026_train_2026"
CHAINS = ((0, 1), (1, 8), (0, 1, 8))


def class_accuracy(logits: torch.Tensor, labels: torch.Tensor, cls: int) -> float:
    mask = labels == cls
    if not mask.any():
        return 0.0
    return float((logits[mask].argmax(1) == cls).float().mean())


def evaluate_sequential(
    state: dict[str, torch.Tensor],
    forgotten: list[int],
    flat_test: torch.Tensor,
    test_labels: torch.Tensor,
    flat_probe: torch.Tensor,
    probe_labels: torch.Tensor,
) -> dict[str, float]:
    logits, _, h2 = v2.forward_head(state, flat_test)
    _, _, h2_probe = v2.forward_head(state, flat_probe)
    forgotten_set = set(forgotten)
    remaining = [c for c in range(10) if c not in forgotten_set]

    forget_acc = sum(class_accuracy(logits, test_labels, c) for c in forgotten) / len(forgotten)
    retain_acc = sum(class_accuracy(logits, test_labels, c) for c in remaining) / len(remaining)

    probe_forget = [
        b.probe_metrics(h2_probe, probe_labels, h2, test_labels, c)[0]
        for c in forgotten
    ]
    probe_retain = [
        b.probe_metrics(h2_probe, probe_labels, h2, test_labels, c)[0]
        for c in remaining
    ]
    return {
        "forget_acc": forget_acc,
        "retain_acc": retain_acc,
        "probe_f": sum(probe_forget) / len(probe_forget),
        "probe_r": sum(probe_retain) / len(probe_retain),
    }


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(1234)

    base_path = (
        Path("experiments/convolutional/kaggle_export_cloud")
        / f"pseudo-base-c{BASE_CLASS}"
        / BASE_RUN
        / "weights.pt"
    )
    base = s0.load_model(base_path)
    base_state = {k: v.detach().clone() for k, v in base.state_dict().items()}

    raw_opt_images, raw_opt_labels, probe_images, probe_labels = (
        v2.v31.load_train_split(ROOT)
    )
    opt_sel = torch.cat(
        [torch.where(raw_opt_labels == c)[0][:500] for c in range(10)]
    )
    opt_images, opt_labels = raw_opt_images[opt_sel], raw_opt_labels[opt_sel]
    test_images, test_labels = s0.load_cifar_test(ROOT)

    flat_opt = v2.flat_features(base, opt_images)
    flat_test = v2.flat_features(base, test_images)
    flat_probe = v2.flat_features(base, probe_images)

    cal: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for c in range(10):
        idx, mask = v2.balanced_indices(opt_labels, c, 256)
        cal[c] = (flat_opt[idx], mask)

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

    for chain in CHAINS:
        print(f"\n=== chain {' -> '.join(map(str, chain))} ===")
        per_step: list[list[dict[str, float]]] = [[] for _ in chain]
        for seed, editor in enumerate(editors):
            cur = base_state
            forgotten: list[int] = []
            for t, cls in enumerate(chain):
                cur_state = dict(cur)
                pair = {"base_state": cur_state, "cls": cls}
                cal_flat, cal_mask = cal[cls]
                cur = editor.edit_state(pair, cal_flat, cal_mask)
                forgotten.append(cls)
                metrics = evaluate_sequential(
                    cur,
                    forgotten,
                    flat_test,
                    test_labels,
                    flat_probe,
                    probe_labels,
                )
                per_step[t].append(metrics)
                print(
                    f"seed{seed} t{t + 1} forget={metrics['forget_acc']:.3f} "
                    f"retain={metrics['retain_acc']:.3f} "
                    f"probe_f={metrics['probe_f']:.3f} "
                    f"probe_r={metrics['probe_r']:.3f}",
                    flush=True,
                )
        for t, rows in enumerate(per_step, start=1):
            forget = mean_std([r["forget_acc"] for r in rows])
            retain = mean_std([r["retain_acc"] for r in rows])
            probe_f = mean_std([r["probe_f"] for r in rows])
            probe_r = mean_std([r["probe_r"] for r in rows])
            print(
                f"t{t} mean forget={forget[0]:.3f}±{forget[1]:.3f} "
                f"retain={retain[0]:.3f}±{retain[1]:.3f} "
                f"probe_f={probe_f[0]:.3f}±{probe_f[1]:.3f} "
                f"probe_r={probe_r[0]:.3f}±{probe_r[1]:.3f}"
            )


if __name__ == "__main__":
    main()
