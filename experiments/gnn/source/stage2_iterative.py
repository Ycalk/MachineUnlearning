"""Stage 2.5: iterative head-only editing with deep supervision.

Reuses the Stage 2 v2 data protocol and operator math:
54 train pairs, 4 val pairs, 6 zero-shot test pairs, cached float16 flats,
per-column nodewise standardization, normalized LWR + UV^T, h1 protection.

Modes:
  iter_nonrec : K shared editor calls, no GRU memory
  iter_rec    : K shared editor calls with GRU state and context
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
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage2_editor_v2 as v2  # noqa: E402

ROOT = v2.ROOT


class IterativeEditor(nn.Module):
    def __init__(self, rank: int = 4, hidden: int = 64, recurrent: bool = True) -> None:
        super().__init__()
        self.recurrent = recurrent
        self.editor1 = v2.LayerEditor(2048, 128, rank, hidden)
        self.editor4 = v2.LayerEditor(128, 10, rank, hidden)
        self.hidden = hidden
        self.gru = nn.GRUCell(4 * hidden + 4, hidden)
        self.h0 = nn.Parameter(torch.zeros(hidden), requires_grad=False)
        self.h_proj = nn.Linear(hidden, hidden)
        self.last_diag: dict[str, float] = {}

    def edit_state(
        self,
        pair: dict,
        flat: torch.Tensor,
        mask: torch.Tensor,
        num_steps: int = 3,
    ) -> list[dict[str, torch.Tensor]]:
        cur = pair["base_state"]
        h = self.h0
        context = None
        states: list[dict[str, torch.Tensor]] = []
        last_diag: dict[str, float] = {}
        for _ in range(num_steps):
            in1, out1 = v2.head1_stats(flat, cur, mask)
            p1, z1 = self.editor1(in1, out1, cur["head.1.weight"], context)
            cur = v2.apply_head(cur, "head.1", p1)

            in4, out4 = v2.head4_stats(flat, cur, mask)
            p4, z4 = self.editor4(in4, out4, cur["head.4.weight"], context)
            cur = v2.apply_head(cur, "head.4", p4)
            states.append(cur)

            out1d, in1d = states[-1]["head.1.weight"].shape
            left1 = torch.diag(p1["sL"]) + (p1["AL"] @ p1["BL"].T) / out1d
            uv1 = (p1["U"] @ p1["V"].T) / in1d
            out4d, in4d = states[-1]["head.4.weight"].shape
            left4 = torch.diag(p4["sL"]) + (p4["AL"] @ p4["BL"].T) / out4d
            uv4 = (p4["U"] @ p4["V"].T) / in4d
            last_diag = {
                "L1": float(
                    (left1 - torch.eye(out1d, device=left1.device)).detach().norm()
                ),
                "UV1": float(uv1.detach().norm()),
                "L4": float(
                    (left4 - torch.eye(out4d, device=left4.device)).detach().norm()
                ),
                "UV4": float(uv4.detach().norm()),
            }

            if self.recurrent:
                summary = torch.cat(
                    [
                        z1.mean(0),
                        z1.max(0).values,
                        z4.mean(0),
                        z4.max(0).values,
                        torch.stack(
                            [
                                (left1 - torch.eye(out1d, device=left1.device)).norm(),
                                uv1.norm(),
                                (left4 - torch.eye(out4d, device=left4.device)).norm(),
                                uv4.norm(),
                            ]
                        ),
                    ]
                )
                h = self.gru(summary.unsqueeze(0), h.unsqueeze(0)).squeeze(0)
                context = self.h_proj(h)
            else:
                context = None
        self.last_diag = last_diag
        return states


def val_score(
    editor: IterativeEditor,
    val_pairs: list[dict],
    val_labels: torch.Tensor,
    num_steps: int,
) -> float:
    total = 0.0
    with torch.no_grad():
        for pair in val_pairs:
            mask = val_labels == pair["cls"]
            states = editor.edit_state(
                pair, pair["cal_flat"], pair["cal_mask"], num_steps
            )
            state = states[-1]
            logits, h1, h2 = v2.forward_head(state, pair["flat_val"])
            kl = v2.s0.kl_loss(logits, pair["oracle_logits_val"], 2.0)
            rel, moment = v2.head2_loss(h2, pair["oracle_h2_val"], mask)
            h1_rel = v2.h1_rel_loss(h1, pair["oracle_h1_val"], mask)
            total += float((kl + rel + 0.5 * moment + 0.1 * h1_rel).item())
    return total / len(val_pairs)


def train_editor(
    editor: IterativeEditor,
    train_pairs: list[dict],
    val_pairs: list[dict],
    opt_labels: torch.Tensor,
    val_labels: torch.Tensor,
    num_steps: int,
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
    best_score = val_score(editor, val_pairs, val_labels, num_steps)
    best_step = 0
    print(f"step=0 val={best_score:.4f}", flush=True)
    denom = num_steps * (num_steps + 1) / 2

    for step in range(1, args.steps + 1):
        pair = train_pairs[torch.randint(0, len(train_pairs), (1,)).item()]
        indices, mask = v2.balanced_indices(
            v2.pair_opt_labels(pair, opt_labels), pair["cls"], args.batch_size
        )
        cal_idx, cal_mask = v2.balanced_indices(
            opt_labels, pair["cls"], args.batch_size
        )
        cal_flat = pair["flat_opt"][cal_idx].float()
        states = editor.edit_state(pair, cal_flat, cal_mask, num_steps)
        diag = getattr(editor, "last_diag", {})
        flat_batch = pair["flat_opt"][indices].float()
        oracle_logits = pair["oracle_logits_opt"][indices]
        oracle_h1 = pair["oracle_h1_opt"][indices]
        oracle_h2 = pair["oracle_h2_opt"][indices]
        loss = 0.0
        last_metrics = (torch.zeros(()), torch.zeros(()), torch.zeros(()), torch.zeros(()))
        for t, state in enumerate(states, start=1):
            logits, h1, h2 = v2.forward_head(state, flat_batch)
            kl = v2.s0.kl_loss(logits, oracle_logits, 2.0)
            rel, moment = v2.head2_loss(h2, oracle_h2, mask)
            h1_rel = v2.h1_rel_loss(h1, oracle_h1, mask)
            step_loss = kl + rel + 0.5 * moment + 0.1 * h1_rel
            loss = loss + (t / denom) * step_loss
            last_metrics = (kl, rel, moment, h1_rel)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(editor.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % args.val_every == 0 or step == args.steps:
            score = val_score(editor, val_pairs, val_labels, num_steps)
            kl, rel, moment, h1_rel = last_metrics
            print(
                f"step={step} loss={loss.item():.4f} "
                f"kl={kl.item():.4f} rel={rel.item():.4f} "
                f"mom={moment.item():.4f} h1={h1_rel.item():.4f} "
                f"L1={diag.get('L1', 0.0):.4f} UV1={diag.get('UV1', 0.0):.4f} "
                f"L4={diag.get('L4', 0.0):.4f} UV4={diag.get('UV4', 0.0):.4f} "
                f"val={score:.4f}",
                flush=True,
            )
            if score < best_score:
                best_score = score
                best_step = step
                best_state = copy.deepcopy(editor.state_dict())
    return best_state, best_score, best_step


@torch.no_grad()
def evaluate_pair(
    editor: IterativeEditor,
    pair: dict,
    test_images: torch.Tensor,
    test_labels: torch.Tensor,
    probe_images: torch.Tensor,
    probe_labels: torch.Tensor,
    num_steps: int,
) -> dict:
    mask = test_labels == pair["cls"]
    states = editor.edit_state(
        pair, pair["cal_flat"], pair["cal_mask"], num_steps
    )
    flat_test = v2.flat_features(pair["base"], test_images)
    oracle_flat = v2.flat_features(pair["oracle"], test_images)
    oracle_logits, _, oracle_h2_test = v2.forward_head(
        pair["oracle"].state_dict(), oracle_flat
    )
    oracle_metrics = v2.s0.compute_metrics(
        oracle_logits, oracle_logits, test_labels, pair["cls"]
    )
    oracle_probe_h2 = v2.forward_head(
        pair["oracle"].state_dict(),
        v2.flat_features(pair["oracle"], probe_images),
    )[2]
    oracle_ridge = v2.probe.ridge_probe(
        oracle_probe_h2, probe_labels, oracle_h2_test, test_labels
    )

    base_logits, _, base_h2 = v2.forward_head(pair["base_state"], flat_test)
    base_metrics = v2.s0.compute_metrics(
        base_logits, oracle_logits, test_labels, pair["cls"]
    )
    base_probe_h2 = v2.forward_head(pair["base_state"], v2.flat_features(
        pair["base"], probe_images
    ))[2]
    base_ridge = v2.probe.ridge_probe(
        base_probe_h2, probe_labels, base_h2, test_labels
    )

    flat_probe = v2.flat_features(pair["base"], probe_images)
    steps = []
    for state in states:
        logits, _, h2 = v2.forward_head(state, flat_test)
        metrics = v2.s0.compute_metrics(
            logits, oracle_logits, test_labels, pair["cls"]
        )
        _, _, probe_h2 = v2.forward_head(state, flat_probe)
        ridge = v2.probe.ridge_probe(
            probe_h2, probe_labels, h2, test_labels
        )
        steps.append(
            {
                "forget": metrics.acc_forget,
                "retain": metrics.acc_retain_macro,
                "kl": metrics.kl_s_o,
                "probe_f": ridge.acc_forget,
                "probe_r": ridge.acc_retain_macro,
            }
        )

    return {
        "class": pair["cls"],
        "run": pair["run"],
        "editor": steps[-1],
        "steps": steps,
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
    parser.add_argument("--mode", choices=("iter_rec", "iter_nonrec"), required=True)
    parser.add_argument("--seeds", type=str, default="0")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--num-steps", type=int, default=3)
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
    test_images, test_labels = v2.s0.load_cifar_test(ROOT)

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

    recurrent = args.mode == "iter_rec"
    for seed in seeds:
        torch.manual_seed(seed * 1000 + (1 if recurrent else 0))
        editor = IterativeEditor(
            rank=args.rank, hidden=args.hidden, recurrent=recurrent
        )
        started = time.perf_counter()
        best_state, best_val, best_step = train_editor(
            editor,
            train_pairs,
            val_pairs,
            opt_labels,
            val_labels,
            args.num_steps,
            args,
        )
        editor.load_state_dict(best_state)
        results = {
            "mode": args.mode,
            "seed": seed,
            "num_steps": args.num_steps,
            "best_step": best_step,
            "best_val": best_val,
            "train_seconds": time.perf_counter() - started,
            "test": [],
        }
        for pair in test_pairs:
            result = evaluate_pair(
                editor,
                pair,
                test_images,
                test_labels,
                probe_images,
                probe_labels,
                args.num_steps,
            )
            results["test"].append(result)
            line = f"c{pair['cls']} {pair['run']}: "
            for t, step_metrics in enumerate(result["steps"], start=1):
                line += (
                    f"t{t} kl={step_metrics['kl']:.3f} "
                    f"probe_f={step_metrics['probe_f']:.3f} "
                    f"retain={step_metrics['retain']:.3f}; "
                )
            print(line, flush=True)
        seed_out = args.out / f"{args.mode}_s{seed}"
        seed_out.mkdir(parents=True, exist_ok=True)
        torch.save(editor.state_dict(), seed_out / "editor.pt")
        (seed_out / "results.json").write_text(json.dumps(results, indent=2))
        print("saved", seed_out, flush=True)


if __name__ == "__main__":
    main()
