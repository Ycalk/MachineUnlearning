r"""Layer ablation for the Stage 0 operator.

Loads the best rank-2 operator from ``stage0_results_v2_operators.pt`` and
keeps only selected parameter groups, to see where the forgetting actually
lives.  Reports behavior on the held-out test split and a short head-only
relearning probe.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_operator_optimization as s0  # noqa: E402

ROOT = Path.home() / (
    ".cache/kagglehub/datasets/pankrzysiu/cifar10-python/versions/1/"
    "cifar-10-batches-py"
)
BASE = Path(
    "experiments/convolutional/kaggle_export_cloud/pseudo-base-c0/"
    "init_7_train_7/weights.pt"
)
ORACLE = Path(
    "experiments/convolutional/kaggle_export_cloud/retain-oracle-c0/"
    "init_7_train_7/weights_epoch_30.pt"
)
OPERATORS = Path("experiments/convolutional/stage0_results_v2_operators.pt")
RANK = 2


def zero_layer(layer: s0.LayerOperator) -> None:
    with torch.no_grad():
        layer.sL.fill_(1.0)
        layer.sR.fill_(1.0)
        for parameter in (layer.AL, layer.BL, layer.AR, layer.BR, layer.U, layer.V):
            parameter.zero_()
        layer.beta.zero_()


def zero_bn(bn_op: s0.BNOperator) -> None:
    with torch.no_grad():
        bn_op.scale.zero_()
        bn_op.shift.zero_()


def apply_keep(op: s0.Operator, keep_layers: set[str], keep_bn: set[str]) -> None:
    for name, layer in zip(s0.LAYER_SPECS, op.layers):
        if name.name not in keep_layers:
            zero_layer(layer)
    for name, bn_op in zip(s0.BN_SPECS, op.bns):
        if name[0] not in keep_bn:
            zero_bn(bn_op)


def materialise_current(
    base_state: dict[str, torch.Tensor], op: s0.Operator
) -> s0.ConvolutionalModel:
    state = s0.build_state(base_state, op)
    detached = {key: value.detach().clone() for key, value in state.items()}
    model = s0.ConvolutionalModel()
    model.load_state_dict(detached)
    model.eval()
    return model


def main() -> None:
    base_model = s0.load_model(BASE)
    oracle_model = s0.load_model(ORACLE)
    base_state = {
        key: value.detach().clone() for key, value in base_model.state_dict().items()
    }
    test_images, test_labels = s0.load_cifar_test(ROOT)
    _, heldout_idx = s0.balanced_indices(test_labels, 400, 0)
    heldout_images = test_images[heldout_idx]
    heldout_labels = test_labels[heldout_idx]
    oracle_heldout = s0.infer(oracle_model, heldout_images)
    attack_images, attack_labels = s0.load_cifar_train_balanced(ROOT, 0, 500)

    states = torch.load(OPERATORS, map_location="cpu", weights_only=True)
    all_layers = {spec.name for spec in s0.LAYER_SPECS}
    all_bn = {name for name, _ in s0.BN_SPECS}
    variants: dict[str, tuple[set[str], set[str]]] = {
        "full": (all_layers, all_bn),
        "head_only": ({"head.1", "head.4"}, all_bn),
        "head1_only": ({"head.1"}, all_bn),
        "classifier_only": ({"head.4"}, all_bn),
        "conv_only": ({"features.0", "features.4", "features.8"}, all_bn),
        "conv_no_bn": ({"features.0", "features.4", "features.8"}, set()),
        "bn_only": (set(), all_bn),
    }
    args = SimpleNamespace(
        seed=0,
        relearn_lr=1e-3,
        relearn_epochs=3,
        relearn_batch_size=128,
        forget_class=0,
    )

    print("variant | acc_forget | acc_retain | kl_s_o | relearn_forget_after_3")
    for name, (keep_layers, keep_bn) in variants.items():
        op = s0.Operator(RANK)
        op.load_state_dict(states[RANK])
        apply_keep(op, keep_layers, keep_bn)
        with torch.no_grad():
            logits = s0.edited_logits(base_model, base_state, op, heldout_images)
        metrics = s0.compute_metrics(logits, oracle_heldout, heldout_labels, 0)
        model = materialise_current(base_state, op)
        relearn = s0.relearn_attack(
            model,
            attack_images,
            attack_labels,
            test_images,
            test_labels,
            "head",
            args,
        )
        final = relearn["final"]
        print(
            "{} | {:.4f} | {:.4f} | {:.4f} | {:.4f}".format(
                name,
                metrics.acc_forget,
                metrics.acc_retain_macro,
                metrics.kl_s_o,
                final["acc_forget"],
            )
        )


if __name__ == "__main__":
    main()
