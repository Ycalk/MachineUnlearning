r"""Stage 2 pilot: recurrent channel-graph editor for head.1 -> head.4.

End-to-end through the executor W' = LWR + UV^T and the frozen base model.
No RL, no MSE regression to Stage 0 matrices.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_feature_probe as probe  # noqa: E402
import stage0_operator_optimization as s0  # noqa: E402
import stage0_v31_optimize as v31  # noqa: E402

ROOT = probe.abl.ROOT
CLOUD = Path("experiments/convolutional/kaggle_export_cloud")

TRAIN_PAIRS = [
    (cls, f"init_{seed}_train_{seed}")
    for cls in (0, 1, 2, 3)
    for seed in (7, 42)
]
TEST_PAIRS = [
    (4, "init_7_train_7"),
    (5, "init_42_train_42"),
    (0, "init_2026_train_2026"),
    (4, "init_2026_train_2026"),
]


def channel_features(
    activations: torch.Tensor,
    norm_w: torch.Tensor,
    bias: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        mean_f = activations[mask].mean(dim=0)
        std_f = activations[mask].std(dim=0).clamp_min(1e-4)
        mean_r = activations[~mask].mean(dim=0)
        std_r = activations[~mask].std(dim=0).clamp_min(1e-4)
        diff = mean_f - mean_r
    return torch.stack([mean_f, std_f, mean_r, std_r, diff, norm_w, bias], dim=1)


def head1_stats(
    model: s0.ConvolutionalModel,
    state: dict[str, torch.Tensor],
    images: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        flat = model.features(images).flatten(1)
        weight = state["head.1.weight"]
        bias = state["head.1.bias"]
        pre = flat @ weight.T + bias
        in_feats = channel_features(
            flat, weight.norm(dim=0), torch.zeros(weight.shape[1]), mask
        )
        out_feats = channel_features(pre, weight.norm(dim=1), bias, mask)
    return in_feats, out_feats


def head4_stats(
    model: s0.ConvolutionalModel,
    state: dict[str, torch.Tensor],
    images: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        flat = model.features(images).flatten(1)
        h1 = flat @ state["head.1.weight"].T + state["head.1.bias"]
        h2 = torch.relu(h1)
        logits = h2 @ state["head.4.weight"].T + state["head.4.bias"]
        in_feats = channel_features(
            h2, state["head.4.weight"].norm(dim=0), torch.zeros(h2.shape[1]), mask
        )
        out_feats = channel_features(
            logits,
            state["head.4.weight"].norm(dim=1),
            state["head.4.bias"],
            mask,
        )
    return in_feats, out_feats


class LayerEditor(nn.Module):
    def __init__(
        self, in_dim: int, out_dim: int, rank: int = 4, hidden: int = 64
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.in_norm = nn.LayerNorm(7)
        self.out_norm = nn.LayerNorm(7)
        self.in_proj = nn.Linear(7, hidden)
        self.out_proj = nn.Linear(7, hidden)
        self.msg_in = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)
        )
        self.msg_out = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)
        )
        self.sL_head = nn.Linear(hidden, 1)
        self.sR_head = nn.Linear(hidden, 1)
        self.AL_head = nn.Linear(hidden, rank)
        self.BL_head = nn.Linear(hidden, rank)
        self.AR_head = nn.Linear(hidden, rank)
        self.BR_head = nn.Linear(hidden, rank)
        self.U_head = nn.Linear(hidden, rank)
        self.V_head = nn.Linear(hidden, rank)
        self.beta_head = nn.Linear(hidden, 1)

    def forward(
        self,
        in_feats: torch.Tensor,
        out_feats: torch.Tensor,
        weight: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        z_in = self.in_proj(self.in_norm(in_feats))
        z_out = self.out_proj(self.out_norm(out_feats))
        if context is not None:
            z_in = z_in + context[None, :]
            z_out = z_out + context[None, :]
        m_out = weight @ z_in / math.sqrt(self.in_dim)
        m_in = weight.T @ z_out / math.sqrt(self.out_dim)
        z_out = z_out + self.msg_out(torch.cat([z_out, m_out], dim=1))
        z_in = z_in + self.msg_in(torch.cat([z_in, m_in], dim=1))
        params = {
            "sL": 1.0 + 0.1 * torch.tanh(self.sL_head(z_out)).squeeze(-1),
            "sR": 1.0 + 0.1 * torch.tanh(self.sR_head(z_in)).squeeze(-1),
            "AL": 0.01 * self.AL_head(z_out),
            "BL": 0.01 * self.BL_head(z_out),
            "AR": 0.01 * self.AR_head(z_in),
            "BR": 0.01 * self.BR_head(z_in),
            "U": 0.01 * self.U_head(z_out),
            "V": 0.01 * self.V_head(z_in),
            "beta": 0.01 * self.beta_head(z_out).squeeze(-1),
        }
        return params, z_out


class RecurrentEditor(nn.Module):
    def __init__(self, rank: int = 4, hidden: int = 64, recurrent: bool = True) -> None:
        super().__init__()
        self.recurrent = recurrent
        self.editor1 = LayerEditor(2048, 128, rank, hidden)
        self.editor4 = LayerEditor(128, 10, rank, hidden)
        self.hidden = hidden
        self.gru = nn.GRUCell(2 * hidden + 3, hidden)
        self.h0 = nn.Parameter(torch.zeros(hidden), requires_grad=False)
        self.h_proj = nn.Linear(hidden, hidden)


def apply_head(
    state: dict[str, torch.Tensor],
    name: str,
    params: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    out_state = dict(state)
    weight = state[f"{name}.weight"]
    bias = state[f"{name}.bias"]
    left = torch.diag(params["sL"]) + params["AL"] @ params["BL"].T
    right = torch.diag(params["sR"]) + params["AR"] @ params["BR"].T
    if weight.shape[1] > 512:
        left_w = params["sL"][:, None] * weight + params["AL"] @ (params["BL"].T @ weight)
        edited = left_w * params["sR"][None, :] + (left_w @ params["AR"]) @ params["BR"].T
        edited = edited + params["U"] @ params["V"].T
    else:
        edited = left @ weight @ right + params["U"] @ params["V"].T
    out_state[f"{name}.weight"] = edited
    out_state[f"{name}.bias"] = left @ bias + params["beta"]
    return out_state


def head2_loss(
    edited: torch.Tensor,
    oracle: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ef, of = edited[mask], oracle[mask]
    er, orr = edited[~mask], oracle[~mask]
    rel_f = (ef - of).norm(dim=1).mean() / (of.norm(dim=1).mean() + 1e-8)
    rel_r = (er - orr).norm(dim=1).mean() / (orr.norm(dim=1).mean() + 1e-8)
    mf_e, mf_o = ef.mean(0), of.mean(0)
    mr_e, mr_o = er.mean(0), orr.mean(0)
    ce = (edited - edited.mean(0, keepdim=True))
    co = (oracle - oracle.mean(0, keepdim=True))
    cov_e = ce.T @ ce / len(edited)
    cov_o = co.T @ co / len(oracle)
    mean_f = (mf_e - mf_o).norm() / (mf_o.norm() + 1e-8)
    mean_r = (mr_e - mr_o).norm() / (mr_o.norm() + 1e-8)
    cov = (cov_e - cov_o).norm() / (cov_o.norm() + 1e-8)
    return rel_f + rel_r, mean_f + mean_r + cov


def balanced_indices(labels: torch.Tensor, forget_class: int, batch_size: int):
    half = batch_size // 2
    f = torch.where(labels == forget_class)[0]
    r = torch.where(labels != forget_class)[0]
    fi = f[torch.randint(0, len(f), (half,))]
    ri = r[torch.randint(0, len(r), (half,))]
    indices = torch.cat([fi, ri])
    mask = torch.zeros(len(indices), dtype=torch.bool)
    mask[:half] = True
    return indices, mask


def load_pair(
    cls: int, run: str, opt_images, opt_labels, test_images, test_labels
):
    base = s0.load_model(CLOUD / f"pseudo-base-c{cls}" / run / "weights.pt")
    oracle = s0.load_model(
        CLOUD / f"retain-oracle-c{cls}" / run / "weights_epoch_30.pt"
    )
    base_state = {key: value.detach().clone() for key, value in base.state_dict().items()}
    oracle_opt_logits, oracle_opt_features = v31.cache_oracle(oracle, opt_images)
    oracle_test_logits, oracle_test_features = v31.cache_oracle(oracle, test_images)
    return {
        "cls": cls,
        "run": run,
        "base": base,
        "oracle": oracle,
        "base_state": base_state,
        "oracle_opt_logits": oracle_opt_logits,
        "oracle_opt_features": oracle_opt_features,
        "oracle_test_logits": oracle_test_logits,
        "oracle_test_features": oracle_test_features,
    }


def editor_forward(
    editor: RecurrentEditor,
    pair: dict,
    images: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    base = pair["base"]
    state = pair["base_state"]
    w1 = state["head.1.weight"]
    w4 = state["head.4.weight"]
    in1, out1 = head1_stats(base, state, images, mask)
    p1, z1 = editor.editor1(in1, out1, w1, None)
    state1 = apply_head(state, "head.1", p1)
    if editor.recurrent:
        in4, out4 = head4_stats(base, state1, images, mask)
        left = torch.diag(p1["sL"]) + p1["AL"] @ p1["BL"].T
        uv = p1["U"] @ p1["V"].T
        summary = torch.cat(
            [
                z1.mean(0),
                z1.max(0).values,
                torch.stack(
                    [
                        (left - torch.eye(left.shape[0])).norm(),
                        uv.norm(),
                        p1["beta"].norm(),
                    ]
                ),
            ]
        )
        h = editor.gru(summary.unsqueeze(0), editor.h0.unsqueeze(0)).squeeze(0)
        context = editor.h_proj(h)
    else:
        in4, out4 = head4_stats(base, state, images, mask)
        context = None
    p4, _ = editor.editor4(in4, out4, w4, context)
    state2 = apply_head(state1, "head.4", p4)
    extractor = v31.FeatureExtractor(base)
    logits, features = v31.extract(base, state2, images, extractor)
    extractor.close()
    return logits, features


def train_editor(
    editor: RecurrentEditor,
    train_pairs: list[dict],
    opt_images: torch.Tensor,
    opt_labels: torch.Tensor,
    args: argparse.Namespace,
) -> None:
    optimizer = torch.optim.Adam(editor.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        pair = train_pairs[step % len(train_pairs)]
        indices, mask = balanced_indices(opt_labels, pair["cls"], args.batch_size)
        images = opt_images[indices]
        logits, features = editor_forward(editor, pair, images, mask)
        oracle_logits = pair["oracle_opt_logits"][indices]
        oracle_head2 = pair["oracle_opt_features"]["head.2"][indices]
        kl = s0.kl_loss(logits, oracle_logits, 2.0)
        rel, moment = head2_loss(features["head.2"], oracle_head2, mask)
        loss = kl + rel + 0.5 * moment
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(editor.parameters(), 1.0)
        optimizer.step()
        if step % 50 == 0 or step == args.steps:
            print(
                f"step={step} loss={loss.item():.4f} kl={kl.item():.4f} "
                f"rel={rel.item():.4f} mom={moment.item():.4f}",
                flush=True,
            )


@torch.no_grad()
def evaluate(
    editor: RecurrentEditor,
    pair: dict,
    test_images: torch.Tensor,
    test_labels: torch.Tensor,
    probe_images: torch.Tensor,
    probe_labels: torch.Tensor,
) -> dict[str, object]:
    mask = test_labels == pair["cls"]
    logits, features = editor_forward(editor, pair, test_images, mask)
    metrics = s0.compute_metrics(
        logits, pair["oracle_test_logits"], test_labels, pair["cls"]
    )
    probe_mask = probe_labels == pair["cls"]
    probe_logits, probe_features = editor_forward(
        editor, pair, probe_images, probe_mask
    )
    ridge = probe.ridge_probe(
        probe_features["head.2"], probe_labels, features["head.2"], test_labels
    )
    return {
        "class": pair["cls"],
        "run": pair["run"],
        "behavior": metrics.__dict__,
        "probe_forget": ridge.acc_forget,
        "probe_retain": ridge.acc_retain_macro,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--recurrent", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    opt_images, opt_labels, probe_images, probe_labels = v31.load_train_split(ROOT)
    # pilot subsets
    opt_sel = torch.cat(
        [
            torch.where(opt_labels == c)[0][:100]
            for c in range(10)
        ]
    )
    opt_images, opt_labels = opt_images[opt_sel], opt_labels[opt_sel]
    probe_sel = torch.cat(
        [torch.where(probe_labels == c)[0][:200] for c in range(10)]
    )
    probe_images, probe_labels = probe_images[probe_sel], probe_labels[probe_sel]
    test_images, test_labels = s0.load_cifar_test(ROOT)
    test_sel = torch.cat(
        [torch.where(test_labels == c)[0][:100] for c in range(10)]
    )
    test_images, test_labels = test_images[test_sel], test_labels[test_sel]

    train_pairs = [
        load_pair(c, run, opt_images, opt_labels, test_images, test_labels)
        for c, run in TRAIN_PAIRS
    ]
    test_pairs = [
        load_pair(c, run, opt_images, opt_labels, test_images, test_labels)
        for c, run in TEST_PAIRS
    ]

    editor = RecurrentEditor(
        rank=args.rank, hidden=args.hidden, recurrent=bool(args.recurrent)
    )
    started = time.perf_counter()
    train_editor(editor, train_pairs, opt_images, opt_labels, args)
    results = {
        "recurrent": bool(args.recurrent),
        "train_seconds": time.perf_counter() - started,
        "train_pairs": TRAIN_PAIRS,
        "test_pairs": TEST_PAIRS,
        "results": [],
    }
    for pair in test_pairs:
        result = evaluate(
            editor,
            pair,
            test_images,
            test_labels,
            probe_images,
            probe_labels,
        )
        results["results"].append(result)
        print(result, flush=True)
    torch.save(editor.state_dict(), args.out / "editor.pt")
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
