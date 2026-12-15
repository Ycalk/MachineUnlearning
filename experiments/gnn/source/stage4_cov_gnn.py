"""Stage 4: three-layer covariance GNN head editor."""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage0_operator_optimization as s0  # noqa: E402
import stage2_editor_v2 as v2  # noqa: E402
import stage3_baselines as b  # noqa: E402

ROOT = v2.ROOT
GROUPS = ["unseen_class", "unseen_seed", "both_unseen"]
GROUP_INDEX = {"unseen_class": [0, 1], "unseen_seed": [2, 3], "both_unseen": [4, 5]}


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def cov_msg(x_centered: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    m = x_centered.T @ (x_centered @ z)
    return m / (m.pow(2).mean().sqrt() + 1e-5)


class CovLayerEditor(nn.Module):
    def __init__(
        self, in_dim: int, out_dim: int, rank: int = 4, hidden: int = 64, num_layers: int = 3
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden = hidden
        self.num_layers = num_layers
        self.no_cov_msg = False
        self.in_proj = nn.Linear(7, hidden)
        self.out_proj = nn.Linear(7, hidden)
        self.msg_in = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)
        )
        self.msg_out = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)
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

    def forward(
        self,
        in_feats: torch.Tensor,
        out_feats: torch.Tensor,
        weight: torch.Tensor,
        x_in: torch.Tensor,
        x_out: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            x_in_f = x_in[mask] - x_in[mask].mean(0, keepdim=True)
            x_in_r = x_in[~mask] - x_in[~mask].mean(0, keepdim=True)
            x_out_f = x_out[mask] - x_out[mask].mean(0, keepdim=True)
            x_out_r = x_out[~mask] - x_out[~mask].mean(0, keepdim=True)
        z_in = self.in_proj(v2.LayerEditor._standardize(in_feats))
        z_out = self.out_proj(v2.LayerEditor._standardize(out_feats))
        for _ in range(self.num_layers):
            w_in = weight.T @ z_out / math.sqrt(self.out_dim)
            w_out = weight @ z_in / math.sqrt(self.in_dim)
            m_in = cov_msg(x_in_f, w_in) - cov_msg(x_in_r, w_in)
            m_out = cov_msg(x_out_f, w_out) - cov_msg(x_out_r, w_out)
            if getattr(self, "no_cov_msg", False):
                m_in = torch.zeros_like(m_in)
                m_out = torch.zeros_like(m_out)
            z_out = z_out + self.msg_out(torch.cat([z_out, w_out, m_out], dim=1))
            z_in = z_in + self.msg_in(torch.cat([z_in, w_in, m_in], dim=1))
        return {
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


class CovEditor(nn.Module):
    def __init__(self, rank: int = 4, hidden: int = 64, num_layers: int = 3) -> None:
        super().__init__()
        self.editor1 = CovLayerEditor(2048, 128, rank, hidden, num_layers)
        self.editor4 = CovLayerEditor(128, 10, rank, hidden, num_layers)

    def edit_state(
        self, pair: dict, flat: torch.Tensor, mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        state = pair["base_state"]
        w1 = state["head.1.weight"]
        w4 = state["head.4.weight"]
        h1 = flat @ w1.T + state["head.1.bias"]
        h2 = torch.relu(h1)
        logits = h2 @ w4.T + state["head.4.bias"]
        in1, out1 = v2.head1_stats(flat, state, mask)
        p1 = self.editor1(in1, out1, w1, flat, h1, mask)
        state1 = v2.apply_head(state, "head.1", p1)
        in4, out4 = v2.head4_stats(flat, state, mask)
        p4 = self.editor4(in4, out4, w4, h2, logits, mask)
        return v2.apply_head(state1, "head.4", p4)


def val_score(editor: CovEditor, val_pairs: list[dict], val_labels: torch.Tensor) -> float:
    total = 0.0
    with torch.no_grad():
        for pair in val_pairs:
            mask = val_labels == pair["cls"]
            state = editor.edit_state(pair, pair["cal_flat"], pair["cal_mask"])
            logits, h1, h2 = v2.forward_head(state, pair["flat_val"])
            kl = s0.kl_loss(logits, pair["oracle_logits_val"], 2.0)
            rel, moment = v2.head2_loss(h2, pair["oracle_h2_val"], mask)
            h1_rel = v2.h1_rel_loss(h1, pair["oracle_h1_val"], mask)
            total += float((kl + rel + 0.5 * moment + 0.1 * h1_rel).item())
    return total / len(val_pairs)


def train_editor(
    editor: CovEditor,
    train_pairs: list[dict],
    val_pairs: list[dict],
    opt_labels: torch.Tensor,
    val_labels: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[dict[str, torch.Tensor], float, int]:
    optimizer = torch.optim.Adam(editor.parameters(), lr=args.lr, weight_decay=1e-4)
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
        indices, mask = v2.balanced_indices(opt_labels, pair["cls"], args.batch_size)
        cal_idx, cal_mask = v2.balanced_indices(opt_labels, pair["cls"], args.batch_size)
        cal_flat = pair["flat_opt"][cal_idx].float()
        state = editor.edit_state(pair, cal_flat, cal_mask)
        logits, h1, h2 = v2.forward_head(state, pair["flat_opt"][indices].float())
        oracle_logits = pair["oracle_logits_opt"][indices]
        oracle_h1 = pair["oracle_h1_opt"][indices]
        oracle_h2 = pair["oracle_h2_opt"][indices]
        kl = s0.kl_loss(logits, oracle_logits, 2.0)
        rel, moment = v2.head2_loss(h2, oracle_h2, mask)
        h1_rel = v2.h1_rel_loss(h1, oracle_h1, mask)
        loss = kl + rel + 0.5 * moment + 0.1 * h1_rel
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(editor.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step % args.val_every == 0 or step == args.steps:
            score = val_score(editor, val_pairs, val_labels)
            print(
                f"step={step} loss={loss.item():.4f} kl={kl.item():.4f} "
                f"rel={rel.item():.4f} mom={moment.item():.4f} "
                f"h1={h1_rel.item():.4f} val={score:.4f}",
                flush=True,
            )
            if score < best_score:
                best_score = score
                best_step = step
                best_state = copy.deepcopy(editor.state_dict())
    return best_state, best_score, best_step


@torch.no_grad()
def evaluate_pair(editor: CovEditor, pair: dict) -> dict[str, float]:
    state = editor.edit_state(pair, pair["cal_flat"], pair["cal_mask"])
    logits, _, h2 = v2.forward_head(state, pair["flat_test"])
    metrics = s0.compute_metrics(
        logits, pair["oracle_logits_test"], pair["test_labels"], pair["cls"]
    )
    _, _, probe_h2 = v2.forward_head(state, pair["flat_probe"])
    probe_f, probe_r = b.probe_metrics(
        probe_h2, pair["probe_labels"], h2, pair["test_labels"], pair["cls"]
    )
    return {
        "forget": metrics.acc_forget,
        "retain": metrics.acc_retain_macro,
        "kl": metrics.kl_s_o,
        "probe_f": probe_f,
        "probe_r": probe_r,
    }


@torch.no_grad()
def eval_state(state: dict[str, torch.Tensor], flat_test, flat_probe, pair) -> dict[str, float]:
    logits, _, h2 = v2.forward_head(state, flat_test)
    metrics = s0.compute_metrics(
        logits, pair["oracle_logits_test"], pair["test_labels"], pair["cls"]
    )
    _, _, probe_h2 = v2.forward_head(state, flat_probe)
    probe_f, probe_r = b.probe_metrics(
        probe_h2, pair["probe_labels"], h2, pair["test_labels"], pair["cls"]
    )
    return {
        "forget": metrics.acc_forget,
        "retain": metrics.acc_retain_macro,
        "kl": metrics.kl_s_o,
        "probe_f": probe_f,
        "probe_r": probe_r,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="0")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x]
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(1234)

    raw_opt_images, raw_opt_labels, probe_images, probe_labels = (
        v2.v31.load_train_split(ROOT)
    )
    opt_sel = torch.cat(
        [torch.where(raw_opt_labels == c)[0][:500] for c in range(10)]
    )
    val_sel = torch.cat(
        [torch.where(raw_opt_labels == c)[0][500:600] for c in range(10)]
    )
    opt_images, opt_labels = raw_opt_images[opt_sel], raw_opt_labels[opt_sel]
    val_images, val_labels = raw_opt_images[val_sel], raw_opt_labels[val_sel]
    test_images, test_labels = s0.load_cifar_test(ROOT)

    train_pairs = [
        v2.load_pair(c, run, opt_images, opt_labels, cache_opt=True)
        for c, run in v2.TRAIN_PAIRS
    ]
    val_pairs = [
        v2.load_pair(
            c, run, opt_images, opt_labels, cache_opt=False, val_images=val_images
        )
        for c, run in v2.VAL_PAIRS
    ]
    test_pairs = [
        v2.load_pair(c, run, opt_images, opt_labels, cache_opt=False)
        for group in v2.TEST_GROUPS.values()
        for c, run in group
    ]
    for pair in val_pairs:
        pair["val_labels"] = val_labels
        oracle_flat_val = v2.flat_features(pair["oracle"], val_images)
        (
            pair["oracle_logits_val"],
            pair["oracle_h1_val"],
            pair["oracle_h2_val"],
        ) = v2.forward_head(pair["oracle"].state_dict(), oracle_flat_val)
    for pair in test_pairs:
        pair["flat_test"] = v2.flat_features(pair["base"], test_images)
        pair["flat_probe"] = v2.flat_features(pair["base"], probe_images)
        pair["test_labels"] = test_labels
        pair["probe_labels"] = probe_labels
        pair["oracle_logits_test"] = v2.forward_head(
            pair["oracle"].state_dict(),
            v2.flat_features(pair["oracle"], test_images),
        )[0]

    results: dict[str, list[dict]] = {
        "base": [],
        "oracle": [],
        "cov_gnn": [],
    }
    for pair_idx, pair in enumerate(test_pairs):
        results["base"].append(
            {
                "pair": pair_idx,
                "metrics": eval_state(
                    pair["base_state"], pair["flat_test"], pair["flat_probe"], pair
                ),
                "time": 0.0,
            }
        )
        results["oracle"].append(
            {
                "pair": pair_idx,
                "metrics": eval_state(
                    pair["oracle"].state_dict(),
                    v2.flat_features(pair["oracle"], test_images),
                    v2.flat_features(pair["oracle"], probe_images),
                    pair,
                ),
                "time": None,
            }
        )

    for seed in seeds:
        torch.manual_seed(seed * 1000)
        editor = CovEditor(
            rank=args.rank, hidden=args.hidden, num_layers=args.layers
        )
        started = time.perf_counter()
        best_state, best_val, best_step = train_editor(
            editor,
            train_pairs,
            val_pairs,
            opt_labels,
            val_labels,
            args,
        )
        editor.load_state_dict(best_state)
        editor.eval()
        torch.save(editor.state_dict(), args.out / f"s{seed}_editor.pt")
        train_seconds = time.perf_counter() - started
        for pair_idx, pair in enumerate(test_pairs):
            with torch.no_grad():
                t0 = time.perf_counter()
                state = editor.edit_state(pair, pair["cal_flat"], pair["cal_mask"])
                elapsed = time.perf_counter() - t0
            metrics = eval_state(
                state, pair["flat_test"], pair["flat_probe"], pair
            )
            results["cov_gnn"].append(
                {"pair": pair_idx, "seed": seed, "metrics": metrics, "time": elapsed}
            )
        print(f"seed{seed} best_step={best_step} best_val={best_val:.4f} train_s={train_seconds:.1f}", flush=True)

    print("\nmethod    group          forget       retain       kl           probe_f      probe_r      time_s")
    for name, rows in results.items():
        times = [r["time"] for r in rows if r["time"] is not None]
        mean_time = sum(times) / len(times) if times else None
        for group in GROUPS:
            vals = {m: [] for m in ("forget", "retain", "kl", "probe_f", "probe_r")}
            for row in rows:
                if row["pair"] not in GROUP_INDEX[group]:
                    continue
                for m in vals:
                    vals[m].append(row["metrics"][m])
            line = f"{name:9s} {group:13s}"
            for m in ("forget", "retain", "kl", "probe_f", "probe_r"):
                mean, std = mean_std(vals[m])
                line += f" {mean:.3f}±{std:.3f}"
            line += " —" if mean_time is None else f" {mean_time:.3f}"
            print(line)
    (args.out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
