r"""Fresh ridge probe for the v3.1 sweep (3 seeds per rank)."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_feature_probe as probe  # noqa: E402
import stage0_operator_optimization as s0  # noqa: E402

ROOT = probe.abl.ROOT
CLOUD = Path("experiments/convolutional/kaggle_export_cloud")
V31 = Path("experiments/convolutional/stage0_v31")


def main() -> None:
    base = s0.load_model(probe.abl.BASE)
    oracle = s0.load_model(probe.abl.ORACLE)
    base_state = {
        key: value.detach().clone() for key, value in base.state_dict().items()
    }
    test_images, test_labels = s0.load_cifar_test(ROOT)
    split = torch.load(V31 / "probe_split.pt", map_location="cpu", weights_only=True)
    probe_images = split["probe_images"]
    probe_labels = split["probe_labels"]

    def evaluate(model: torch.nn.Module) -> tuple[float, float]:
        train_features = probe.extract_features(model, probe_images)
        test_features = probe.extract_features(model, test_images)
        metrics = probe.ridge_probe(
            train_features, probe_labels, test_features, test_labels
        )
        return metrics.acc_forget, metrics.acc_retain_macro

    results: dict[str, object] = {
        "base": evaluate(base),
        "oracle": evaluate(oracle),
        "ranks": {},
    }
    print("model | probe_forget | probe_retain")
    print(f"base | {results['base'][0]:.4f} | {results['base'][1]:.4f}")
    print(f"oracle | {results['oracle'][0]:.4f} | {results['oracle'][1]:.4f}")

    per_rank: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for rank in (0, 1, 2, 4):
        for seed in (0, 1, 2):
            path = V31 / f"c0_r{rank}_s{seed}.pt"
            if not path.is_file():
                continue
            op = s0.Operator(rank)
            op.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            state = s0.build_state(base_state, op)
            model = s0.ConvolutionalModel()
            model.load_state_dict({key: value.detach() for key, value in state.items()})
            model.eval()
            forget, retain = evaluate(model)
            per_rank[rank].append((forget, retain))
            print(f"r{rank}_s{seed} | {forget:.4f} | {retain:.4f}")

    summary: dict[str, object] = {}
    for rank, values in sorted(per_rank.items()):
        forgets = np.array([v[0] for v in values])
        retains = np.array([v[1] for v in values])
        summary[str(rank)] = {
            "forget_mean": float(forgets.mean()),
            "forget_std": float(forgets.std()),
            "retain_mean": float(retains.mean()),
            "retain_std": float(retains.std()),
            "n": len(values),
        }
        print(
            f"rank {rank}: probe_forget={forgets.mean():.4f}±{forgets.std():.4f} "
            f"retain={retains.mean():.4f}±{retains.std():.4f}"
        )
    results["ranks"] = summary
    (V31 / "probe_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
