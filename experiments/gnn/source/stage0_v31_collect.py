r"""Merge the per-rank v3.1 outputs into stage0_v31/ for probing."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

BASE = Path("experiments/convolutional/stage0_v31")
PARTS = [
    Path(f"experiments/convolutional/stage0_v31_r{rank}") for rank in (0, 1, 2, 4)
]


def main() -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, object]] = []
    config: dict[str, object] | None = None
    for part in PARTS:
        if not part.is_dir():
            continue
        for state in part.glob("c0_r*_s*.pt"):
            shutil.copy2(state, BASE / state.name)
        split = part / "probe_split.pt"
        if split.is_file() and not (BASE / "probe_split.pt").exists():
            shutil.copy2(split, BASE / "probe_split.pt")
        summary = part / "summary.json"
        if summary.is_file():
            payload = json.loads(summary.read_text())
            config = payload.get("config", config)
            runs.extend(payload.get("runs", []))
    if config is not None:
        (BASE / "summary.json").write_text(
            json.dumps({"config": config, "runs": runs}, indent=2)
        )
    print(f"merged {len(runs)} runs into {BASE}")


if __name__ == "__main__":
    main()
