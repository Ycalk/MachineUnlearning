r"""Stage 2 v2: leak-free, cached-flat recurrent editor.

Fixes:
* editor state is generated from a fixed calibration batch from train_opt;
* probe and test flat features go through the SAME edited state;
* conv features are cached per pair; head.1 -> head.4 only;
* 18 train pairs, 4 val pairs, 6 zero-shot test pairs;
* 2000 steps + cosine decay + best checkpoint by val KL + head2 gap.
"""

from __future__ import annotations

import argparse
import copy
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
    (cls, f"init_{seed}_train_{train_seed}")
    for cls in range(2, 8)
    for seed in (7, 42, 101)
    for train_seed in (7, 42, 101)
]
VAL_PAIRS = [
    (cls, f"init_{seed}_train_{train_seed}")
    for cls in (8, 9)
    for seed, train_seed in ((7, 7), (42, 42))
]
TEST_GROUPS = {
    "unseen_class": [(0, "init_7_train_7"), (1, "init_42_train_42")],
    "unseen_seed": [(2, "init_2026_train_2026"), (3, "init_2026_train_2026")],
    "both_unseen": [(0, "init_2026_train_2026"), (1, "init_2026_train_2026")],
}


def flat_features(model: s0.ConvolutionalModel, images: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model.features(images).flatten(1)


def forward_head(
    state: dict[str, torch.Tensor], flat: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h1 = flat @ state["head.1.weight"].T + state["head.1.bias"]
    h2 = torch.relu(h1)
    logits = h2 @ state["head.4.weight"].T + state["head.4.bias"]
    return logits, h1, h2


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
    flat: torch.Tensor, state: dict[str, torch.Tensor], mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    weight = state["head.1.weight"]
    bias = state["head.1.bias"]
    pre = flat @ weight.T + bias
    return (
        channel_features(flat, weight.norm(dim=0), torch.zeros(weight.shape[1]), mask),
        channel_features(pre, weight.norm(dim=1), bias, mask),
    )


def head4_stats(
    flat: torch.Tensor, state: dict[str, torch.Tensor], mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    h1 = flat @ state["head.1.weight"].T + state["head.1.bias"]
    h2 = torch.relu(h1)
    logits = h2 @ state["head.4.weight"].T + state["head.4.bias"]
    return (
        channel_features(
            h2, state["head.4.weight"].norm(dim=0), torch.zeros(h2.shape[1]), mask
        ),
        channel_features(
            logits,
            state["head.4.weight"].norm(dim=1),
            state["head.4.bias"],
            mask,
        ),
    )


class LayerEditor(nn.Module):
    def __init__(
        self, in_dim: int, out_dim: int, rank: int = 4, hidden: int = 64
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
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
        for head in (self.AL_head, self.AR_head, self.U_head):
            nn.init.normal_(head.weight, std=0.1)
            nn.init.zeros_(head.bias)
        for head in (
            self.BL_head,
            self.BR_head,
            self.V_head,
            self.sL_head,
            self.sR_head,
            self.beta_head,
        ):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    @staticmethod
    def _standardize(x: torch.Tensor) -> torch.Tensor:
        return (x - x.mean(dim=0, keepdim=True)) / (
            x.std(dim=0, keepdim=True) + 1e-5
        )

    def forward(
        self,
        in_feats: torch.Tensor,
        out_feats: torch.Tensor,
        weight: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        z_in = self.in_proj(self._standardize(in_feats))
        z_out = self.out_proj(self._standardize(out_feats))
        if context is not None:
            z_in = z_in + context[None, :]
            z_out = z_out + context[None, :]
        m_out = weight @ z_in / math.sqrt(self.in_dim)
        m_in = weight.T @ z_out / math.sqrt(self.out_dim)
        z_out = z_out + self.msg_out(torch.cat([z_out, m_out], dim=1))
        z_in = z_in + self.msg_in(torch.cat([z_in, m_in], dim=1))
        params = {
            "sL": 1.0 + torch.tanh(self.sL_head(z_out)).squeeze(-1),
            "sR": 1.0 + torch.tanh(self.sR_head(z_in)).squeeze(-1),
            "AL": self.AL_head(z_out),
            "BL": self.BL_head(z_out),
            "AR": self.AR_head(z_in),
            "BR": self.BR_head(z_in),
            "U": self.U_head(z_out),
            "V": self.V_head(z_in),
            "beta": self.beta_head(z_out).squeeze(-1),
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

    def edit_state(
        self,
        pair: dict,
        flat: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        state = pair["base_state"]
        w1 = state["head.1.weight"]
        w4 = state["head.4.weight"]
        in1, out1 = head1_stats(flat, state, mask)
        p1, z1 = self.editor1(in1, out1, w1, None)
        state1 = apply_head(state, "head.1", p1)
        out_dim, in_dim = w1.shape
        left1 = torch.diag(p1["sL"]) + (p1["AL"] @ p1["BL"].T) / out_dim
        uv1 = (p1["U"] @ p1["V"].T) / in_dim
        self.last_diag = {
            "L1": float(
                (left1 - torch.eye(left1.shape[0], device=left1.device)).detach().norm()
            ),
            "UV1": float(uv1.detach().norm()),
        }
        if self.recurrent:
            in4, out4 = head4_stats(flat, state1, mask)
            summary = torch.cat(
                [
                    z1.mean(0),
                    z1.max(0).values,
                    torch.stack(
                        [
                            (left1 - torch.eye(left1.shape[0])).norm(),
                            uv1.norm(),
                            p1["beta"].norm(),
                        ]
                    ),
                ]
            )
            h = self.gru(summary.unsqueeze(0), self.h0.unsqueeze(0)).squeeze(0)
            context = self.h_proj(h)
        else:
            in4, out4 = head4_stats(flat, state, mask)
            context = None
        p4, _ = self.editor4(in4, out4, w4, context)
        return apply_head(state1, "head.4", p4)


def apply_head(
    state: dict[str, torch.Tensor],
    name: str,
    params: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    out_state = dict(state)
    weight = state[f"{name}.weight"]
    bias = state[f"{name}.bias"]
    out_dim, in_dim = weight.shape
    left = torch.diag(params["sL"]) + (params["AL"] @ params["BL"].T) / out_dim
    right = torch.diag(params["sR"]) + (params["AR"] @ params["BR"].T) / in_dim
    uv = (params["U"] @ params["V"].T) / in_dim
    if weight.shape[1] > 512:
        left_w = params["sL"][:, None] * weight + (
            params["AL"] @ (params["BL"].T @ weight)
        ) / out_dim
        edited = (
            left_w * params["sR"]
            + ((left_w @ params["AR"]) @ params["BR"].T) / in_dim
            + uv
        )
    else:
        edited = left @ weight @ right + uv
    out_state[f"{name}.weight"] = edited
    out_state[f"{name}.bias"] = left @ bias + params["beta"]
    return out_state


def head2_loss(
    edited: torch.Tensor, oracle: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    ef, of = edited[mask], oracle[mask]
    er, orr = edited[~mask], oracle[~mask]
    rel_f = (ef - of).norm(dim=1).mean() / (of.norm(dim=1).mean() + 1e-8)
    rel_r = (er - orr).norm(dim=1).mean() / (orr.norm(dim=1).mean() + 1e-8)
    mf_e, mf_o = ef.mean(0), of.mean(0)
    mr_e, mr_o = er.mean(0), orr.mean(0)
    ce = edited - edited.mean(0, keepdim=True)
    co = oracle - oracle.mean(0, keepdim=True)
    cov_e = ce.T @ ce / len(edited)
    cov_o = co.T @ co / len(oracle)
    mean_f = (mf_e - mf_o).norm() / (mf_o.norm() + 1e-8)
    mean_r = (mr_e - mr_o).norm() / (mr_o.norm() + 1e-8)
    cov = (cov_e - cov_o).norm() / (cov_o.norm() + 1e-8)
    return rel_f + rel_r, mean_f + mean_r + cov


def h1_rel_loss(
    edited: torch.Tensor, oracle: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    ef, of = edited[mask], oracle[mask]
    er, orr = edited[~mask], oracle[~mask]
    rel_f = (ef - of).norm(dim=1).mean() / (of.norm(dim=1).mean() + 1e-8)
    rel_r = (er - orr).norm(dim=1).mean() / (orr.norm(dim=1).mean() + 1e-8)
    return 0.5 * (rel_f + rel_r)


def balanced_indices(labels: torch.Tensor, cls: int, batch_size: int):
    half = batch_size // 2
    f = torch.where(labels == cls)[0]
    r = torch.where(labels != cls)[0]
    fi = f[torch.randint(0, len(f), (half,))]
    ri = r[torch.randint(0, len(r), (half,))]
    indices = torch.cat([fi, ri])
    mask = torch.zeros(len(indices), dtype=torch.bool)
    mask[:half] = True
    return indices, mask


def load_pair(
    cls: int,
    run: str,
    opt_images: torch.Tensor,
    opt_labels: torch.Tensor,
    cache_opt: bool,
    val_images: torch.Tensor | None = None,
) -> dict:
    base = s0.load_model(CLOUD / f"pseudo-base-c{cls}" / run / "weights.pt")
    oracle = s0.load_model(CLOUD / f"retain-oracle-c{cls}" / run / "weights_epoch_30.pt")
    base_state = {key: value.detach().clone() for key, value in base.state_dict().items()}
    cal_idx, cal_mask = balanced_indices(opt_labels, cls, 256)
    pair = {
        "cls": cls,
        "run": run,
        "base": base,
        "oracle": oracle,
        "base_state": base_state,
        "cal_mask": cal_mask,
    }
    if cache_opt:
        flat_opt = flat_features(base, opt_images).half()
        cal_flat = flat_opt[cal_idx].float().detach()
        oracle_flat = flat_features(oracle, opt_images)
        oracle_logits, oracle_h1, oracle_h2 = forward_head(
            oracle.state_dict(), oracle_flat
        )
        pair["flat_opt"] = flat_opt
        pair["oracle_logits_opt"] = oracle_logits.detach()
        pair["oracle_h1_opt"] = oracle_h1.detach()
        pair["oracle_h2_opt"] = oracle_h2.detach()
    else:
        cal_flat = flat_features(base, opt_images[cal_idx]).detach()
    pair["cal_flat"] = cal_flat
    if val_images is not None:
        flat_val = flat_features(base, val_images)
        oracle_flat_val = flat_features(oracle, val_images)
        oracle_logits_val, oracle_h1_val, oracle_h2_val = forward_head(
            oracle.state_dict(), oracle_flat_val
        )
        pair["flat_val"] = flat_val.detach()
        pair["oracle_logits_val"] = oracle_logits_val.detach()
        pair["oracle_h1_val"] = oracle_h1_val.detach()
        pair["oracle_h2_val"] = oracle_h2_val.detach()
    return pair


def val_score(
    editor: RecurrentEditor,
    val_pairs: list[dict],
    val_labels: torch.Tensor,
) -> float:
    total = 0.0
    with torch.no_grad():
        for pair in val_pairs:
            mask = val_labels == pair["cls"]
            state2 = editor.edit_state(pair, pair["cal_flat"], pair["cal_mask"])
            logits, h1, h2 = forward_head(state2, pair["flat_val"])
            kl = s0.kl_loss(logits, pair["oracle_logits_val"], 2.0)
            rel, moment = head2_loss(h2, pair["oracle_h2_val"], mask)
            h1_rel = h1_rel_loss(h1, pair["oracle_h1_val"], mask)
            total += float((kl + rel + 0.5 * moment + 0.1 * h1_rel).item())
    return total / len(val_pairs)


def train_editor(
    editor: RecurrentEditor,
    train_pairs: list[dict],
    val_pairs: list[dict],
    opt_images: torch.Tensor,
    opt_labels: torch.Tensor,
    val_labels: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[dict[str, torch.Tensor], float, int]:
    optimizer = torch.optim.Adam(
        editor.parameters(), lr=args.lr, weight_decay=1e-4
    )
    warmup = 50
    total = args.steps

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    for group in optimizer.param_groups:
        group["lr"] = args.lr * lr_lambda(0)
    best_state = copy.deepcopy(editor.state_dict())
    best_score = val_score(editor, val_pairs, val_labels)
    best_step = 0
    print(f"step=0 val={best_score:.4f}", flush=True)
    for step in range(1, args.steps + 1):
        pair = train_pairs[torch.randint(0, len(train_pairs), (1,)).item()]
        indices, mask = balanced_indices(pair_opt_labels(pair, opt_labels), pair["cls"], args.batch_size)
        cal_idx, cal_mask = balanced_indices(opt_labels, pair["cls"], args.batch_size)
        cal_flat = pair["flat_opt"][cal_idx].float()
        state2 = editor.edit_state(pair, cal_flat, cal_mask)
        diag = getattr(editor, "last_diag", {})
        logits, h1, h2 = forward_head(
            state2, pair["flat_opt"][indices].float()
        )
        oracle_logits = pair["oracle_logits_opt"][indices]
        oracle_h1 = pair["oracle_h1_opt"][indices]
        oracle_h2 = pair["oracle_h2_opt"][indices]
        kl = s0.kl_loss(logits, oracle_logits, 2.0)
        rel, moment = head2_loss(h2, oracle_h2, mask)
        h1_rel = h1_rel_loss(h1, oracle_h1, mask)
        loss = kl + rel + 0.5 * moment + 0.1 * h1_rel
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(editor.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step % args.val_every == 0 or step == args.steps:
            score = val_score(editor, val_pairs, val_labels)
            print(
                f"step={step} loss={loss.item():.4f} "
                f"kl={kl.item():.4f} rel={rel.item():.4f} mom={moment.item():.4f} "
                f"h1={h1_rel.item():.4f} "
                f"L1={diag.get('L1', 0.0):.4f} UV1={diag.get('UV1', 0.0):.4f} "
                f"val={score:.4f}",
                flush=True,
            )
            if score < best_score:
                best_score = score
                best_step = step
                best_state = copy.deepcopy(editor.state_dict())
    return best_state, best_score, best_step


def pair_opt_labels(pair: dict, opt_labels: torch.Tensor) -> torch.Tensor:
    return opt_labels


@torch.no_grad()
def evaluate_pair(
    editor: RecurrentEditor,
    pair: dict,
    test_images: torch.Tensor,
    test_labels: torch.Tensor,
    probe_images: torch.Tensor,
    probe_labels: torch.Tensor,
) -> dict:
    mask = test_labels == pair["cls"]
    state2 = editor.edit_state(pair, pair["cal_flat"], pair["cal_mask"])
    flat_test = flat_features(pair["base"], test_images)
    logits, _, h2 = forward_head(state2, flat_test)
    oracle_flat = flat_features(pair["oracle"], test_images)
    oracle_logits, _, _ = forward_head(pair["oracle"].state_dict(), oracle_flat)
    metrics = s0.compute_metrics(logits, oracle_logits, test_labels, pair["cls"])

    flat_probe = flat_features(pair["base"], probe_images)
    _, _, h2_probe = forward_head(state2, flat_probe)
    ridge = probe.ridge_probe(h2_probe, probe_labels, h2, test_labels)

    # baselines
    base_logits, _, base_h2 = forward_head(pair["base_state"], flat_test)
    base_metrics = s0.compute_metrics(base_logits, oracle_logits, test_labels, pair["cls"])
    _, _, base_probe_h2 = forward_head(pair["base_state"], flat_probe)
    base_ridge = probe.ridge_probe(base_probe_h2, probe_labels, base_h2, test_labels)
    oracle_h2_test = forward_head(pair["oracle"].state_dict(), oracle_flat)[2]
    _, _, oracle_probe_h2 = forward_head(
        pair["oracle"].state_dict(), flat_features(pair["oracle"], probe_images)
    )
    oracle_ridge = probe.ridge_probe(oracle_probe_h2, probe_labels, oracle_h2_test, test_labels)
    oracle_metrics = s0.compute_metrics(oracle_logits, oracle_logits, test_labels, pair["cls"])
    return {
        "class": pair["cls"],
        "run": pair["run"],
        "editor": {
            "forget": metrics.acc_forget,
            "retain": metrics.acc_retain_macro,
            "kl": metrics.kl_s_o,
            "probe_f": ridge.acc_forget,
            "probe_r": ridge.acc_retain_macro,
        },
        "base": {
            "forget": base_metrics.acc_forget,
            "retain": base_metrics.acc_retain_macro,
            "kl": base_metrics.kl_s_o,
            "probe_f": base_ridge.acc_forget,
            "probe_r": base_ridge.acc_retain_macro,
        },
        "oracle": {
            "forget": oracle_metrics.acc_forget,
            "retain": oracle_metrics.acc_retain_macro,
            "kl": oracle_metrics.kl_s_o,
            "probe_f": oracle_ridge.acc_forget,
            "probe_r": oracle_ridge.acc_retain_macro,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("rec", "nonrec"), required=True)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    seeds = [int(token) for token in args.seeds.split(",") if token]
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(1234)

    raw_opt_images, raw_opt_labels, probe_images, probe_labels = v31.load_train_split(ROOT)
    opt_sel = torch.cat([torch.where(raw_opt_labels == c)[0][:500] for c in range(10)])
    val_sel = torch.cat(
        [torch.where(raw_opt_labels == c)[0][500:600] for c in range(10)]
    )
    opt_images, opt_labels = raw_opt_images[opt_sel], raw_opt_labels[opt_sel]
    val_images, val_labels = raw_opt_images[val_sel], raw_opt_labels[val_sel]
    test_images, test_labels = s0.load_cifar_test(ROOT)

    train_pairs = [
        load_pair(c, run, opt_images, opt_labels, cache_opt=True)
        for c, run in TRAIN_PAIRS
    ]
    val_pairs = [
        load_pair(
            c, run, opt_images, opt_labels, cache_opt=False, val_images=val_images
        )
        for c, run in VAL_PAIRS
    ]
    test_pairs = [
        load_pair(c, run, opt_images, opt_labels, cache_opt=False)
        for group in TEST_GROUPS.values()
        for c, run in group
    ]

    for seed in seeds:
        torch.manual_seed(seed * 1000 + (1 if args.mode == "rec" else 0))
        editor = RecurrentEditor(
            rank=args.rank, hidden=args.hidden, recurrent=(args.mode == "rec")
        )
        started = time.perf_counter()
        best_state, best_val, best_step = train_editor(
            editor,
            train_pairs,
            val_pairs,
            opt_images,
            opt_labels,
            val_labels,
            args,
        )
        editor.load_state_dict(best_state)
        results = {
            "mode": args.mode,
            "seed": seed,
            "best_step": best_step,
            "best_val": best_val,
            "train_seconds": time.perf_counter() - started,
            "test": [],
        }
        for pair in test_pairs:
            result = evaluate_pair(
                editor, pair, test_images, test_labels, probe_images, probe_labels
            )
            results["test"].append(result)
            print(result, flush=True)
        seed_out = args.out / f"{args.mode}_s{seed}"
        seed_out.mkdir(parents=True, exist_ok=True)
        torch.save(editor.state_dict(), seed_out / "editor.pt")
        (seed_out / "results.json").write_text(json.dumps(results, indent=2))
        print("saved", seed_out, flush=True)


if __name__ == "__main__":
    main()
