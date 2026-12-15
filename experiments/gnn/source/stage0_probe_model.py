r"""Probe one saved model state on head[2] and features.8."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_feature_probe as probe  # noqa: E402
import stage0_operator_optimization as s0  # noqa: E402
import stage0_v31_optimize as v31  # noqa: E402

ROOT = probe.abl.ROOT


def head2(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(images), 512):
            chunks.append(model.head[:3](model.features(images[start : start + 512])))
    return torch.cat(chunks)


def features8(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    model.eval()
    chunks = []
    handle = model.features[10].register_forward_hook(
        lambda m, i, o: chunks.append(F.adaptive_avg_pool2d(o, 1).flatten(1))
    )
    with torch.no_grad():
        for start in range(0, len(images), 512):
            model(images[start : start + 512])
    handle.remove()
    return torch.cat(chunks)


def rel_l2(edited: torch.Tensor, oracle: torch.Tensor, mask: torch.Tensor) -> float:
    e = edited[mask]
    o = oracle[mask]
    return float((e - o).norm(dim=1).mean() / (o.norm(dim=1).mean() + 1e-8))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--probe-split", type=Path, required=True)
    args = parser.parse_args()

    base = s0.load_model(probe.abl.BASE)
    oracle = s0.load_model(probe.abl.ORACLE)
    model = s0.ConvolutionalModel()
    model.load_state_dict(
        torch.load(args.model, map_location="cpu", weights_only=True)
    )
    model.eval()

    opt_images, opt_labels, probe_images, probe_labels = v31.load_train_split(ROOT)
    test_images, test_labels = s0.load_cifar_test(ROOT)
    for stage, extractor in (("features.8", features8), ("head2", head2)):
        oracle_opt = extractor(oracle, opt_images)
        oracle_test = extractor(oracle, test_images)
        edited_opt = extractor(model, opt_images)
        edited_test = extractor(model, test_images)
        opt_mask = opt_labels == 0
        test_mask = test_labels == 0
        train_features = extractor(model, probe_images)
        test_features = extractor(model, test_images)
        metrics = probe.ridge_probe(
            train_features, probe_labels, test_features, test_labels
        )
        print(
            f"{args.model.parent.name} | {stage} | "
            f"relL2_opt_f={rel_l2(edited_opt, oracle_opt, opt_mask):.4f} | "
            f"relL2_test_f={rel_l2(edited_test, oracle_test, test_mask):.4f} | "
            f"probe_f={metrics.acc_forget:.4f} | "
            f"probe_r={metrics.acc_retain_macro:.4f}"
        )


if __name__ == "__main__":
    main()
