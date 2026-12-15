r"""Checks for the v3.2 moment-matching run."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_feature_probe as probe  # noqa: E402
import stage0_operator_optimization as s0  # noqa: E402
import stage0_v31_optimize as v31  # noqa: E402

ROOT = probe.abl.ROOT
V32 = Path("experiments/convolutional/stage0_v32_mom")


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
    base = s0.load_model(probe.abl.BASE)
    oracle = s0.load_model(probe.abl.ORACLE)
    base_state = {
        key: value.detach().clone() for key, value in base.state_dict().items()
    }
    op = s0.Operator(4)
    op.load_state_dict(
        torch.load(V32 / "c0_r4_s0.pt", map_location="cpu", weights_only=True)
    )
    state = s0.build_state(base_state, op)
    edited = s0.ConvolutionalModel()
    edited.load_state_dict({key: value.detach() for key, value in state.items()})
    edited.eval()

    opt_images, opt_labels, probe_images, probe_labels = v31.load_train_split(ROOT)
    test_images, test_labels = s0.load_cifar_test(ROOT)

    print("=== head[2] relL2 opt vs test ===")
    for name, labels, images in (
        ("opt", opt_labels, opt_images),
        ("test", test_labels, test_images),
    ):
        e = head2(edited, images)
        o = head2(oracle, images)
        mask = labels == 0
        print(f"{name}: forget={rel_l2(e, o, mask):.4f} retain={rel_l2(e, o, ~mask):.4f}")

    print("\n=== fresh probes ===")
    print("stage | model | probe_forget | probe_retain")
    for stage, extractor in (("features.8", features8), ("head2", head2)):
        for name, model in (("base", base), ("oracle", oracle), ("r4_mom", edited)):
            train = extractor(model, probe_images)
            test = extractor(model, test_images)
            metrics = probe.ridge_probe(train, probe_labels, test, test_labels)
            print(
                f"{stage} | {name} | {metrics.acc_forget:.4f} | "
                f"{metrics.acc_retain_macro:.4f}"
            )


if __name__ == "__main__":
    main()
