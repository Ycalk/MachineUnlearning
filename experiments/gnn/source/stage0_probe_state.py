r"""Fresh ridge probe for one saved operator state."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_feature_probe as probe  # noqa: E402
import stage0_operator_optimization as s0  # noqa: E402

ROOT = probe.abl.ROOT
CLOUD = Path("experiments/convolutional/kaggle_export_cloud")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--probe-split", type=Path, default=None)
    parser.add_argument("--base", type=Path, default=probe.abl.BASE)
    parser.add_argument("--oracle", type=Path, default=probe.abl.ORACLE)
    args = parser.parse_args()
    probe_split = args.probe_split or (args.state.parent / "probe_split.pt")

    base = s0.load_model(args.base)
    oracle = s0.load_model(args.oracle)
    base_state = {
        key: value.detach().clone() for key, value in base.state_dict().items()
    }
    test_images, test_labels = s0.load_cifar_test(ROOT)
    split = torch.load(probe_split, map_location="cpu", weights_only=True)
    train_images = split["probe_images"]
    train_labels = split["probe_labels"]

    def evaluate(model: torch.nn.Module) -> tuple[float, float]:
        train_features = probe.extract_features(model, train_images)
        test_features = probe.extract_features(model, test_images)
        metrics = probe.ridge_probe(
            train_features, train_labels, test_features, test_labels
        )
        return metrics.acc_forget, metrics.acc_retain_macro

    op = s0.Operator(args.rank)
    op.load_state_dict(torch.load(args.state, map_location="cpu", weights_only=True))
    state = s0.build_state(base_state, op)
    model = s0.ConvolutionalModel()
    model.load_state_dict({key: value.detach() for key, value in state.items()})
    model.eval()

    print("model | probe_forget | probe_retain")
    for name, candidate in (
        ("base", base),
        ("oracle", oracle),
        (args.state.stem, model),
    ):
        forget, retain = evaluate(candidate)
        print(f"{name} | {forget:.4f} | {retain:.4f}")


if __name__ == "__main__":
    main()
