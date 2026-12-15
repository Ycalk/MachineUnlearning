r"""Fresh ridge probe on head.1 features for Stage 0 v3 operators."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_feature_probe as probe  # noqa: E402
import stage0_operator_optimization as s0  # noqa: E402

ROOT = probe.abl.ROOT
CLOUD = Path("experiments/convolutional/kaggle_export_cloud")
V3 = Path("experiments/convolutional/stage0_v3")


def main() -> None:
    base = s0.load_model(probe.abl.BASE)
    oracle = s0.load_model(probe.abl.ORACLE)
    base_state = {
        key: value.detach().clone() for key, value in base.state_dict().items()
    }
    test_images, test_labels = s0.load_cifar_test(ROOT)
    train_images, train_labels = probe.load_cifar_train_all(ROOT, 1000)

    models: dict[str, torch.nn.Module] = {"base": base, "oracle": oracle}
    for rank in (0, 1, 2, 4):
        path = V3 / f"c0_r{rank}.pt"
        if not path.is_file():
            continue
        op = s0.Operator(rank)
        op.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        state = s0.build_state(base_state, op)
        model = s0.ConvolutionalModel()
        model.load_state_dict({key: value.detach() for key, value in state.items()})
        model.eval()
        models[f"v3_r{rank}"] = model

    print("model | probe_acc_forget | probe_acc_retain")
    for name, model in models.items():
        train_features = probe.extract_features(model, train_images)
        test_features = probe.extract_features(model, test_images)
        metrics = probe.ridge_probe(
            train_features, train_labels, test_features, test_labels
        )
        print(f"{name} | {metrics.acc_forget:.4f} | {metrics.acc_retain_macro:.4f}")


if __name__ == "__main__":
    main()
