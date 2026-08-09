#!/usr/bin/env python3
"""Aggregate the joint-GNN sweep outputs into ready-to-paste LaTeX table rows.

Reads the per-(split, backbone) JSON files written by the four eval scripts
(predict/rank x link/attr) into a sweep directory and prints the GNN-based rows
for the two paper tables:

  * Table 1 (link):  AP, MCC | MRR, Hit@5, Recall@5, NDCG@5   (trans then induc)
  * Table 2 (attr):  MAE, RMSE | tau, rho, Hit@1, NDCG@1      (trans then induc)

This does NOT run any model — it only formats numbers that scripts/run_gnn.sh
already produced. Run the sweep first, then:

    python scripts/make_gnn_table.py --sweep-dir data/joint_sweep

Missing files render as "{--}" so it is obvious which cells still need a run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Display name per backbone flag, in the row order used by the paper tables.
BACKBONES = [
    ("buddy", "BUDDY"),
    ("neognn", "NeoGNN"),
    ("ncn", "NCN"),
    ("ncnc", "NCNC"),
    ("gatv2", "GATv2Conv"),
]
SPLITS = ["trans", "induc"]

# (task filename stem, metric key) in table-column order.
LINK_COLS = [
    ("link_predictions", "lp_ap_auc"),   # AP
    ("link_predictions", "lp_mcc"),      # MCC
    ("link_rankings", "lr_mrr"),         # MRR
    ("link_rankings", "lr_hit5"),        # Hit@5
    ("link_rankings", "lr_recall5"),     # Recall@5
    ("link_rankings", "lr_ndcg5"),       # NDCG@5
]
ATTR_COLS = [
    ("attr_predictions", "attr_mae"),        # MAE
    ("attr_predictions", "attr_rmse"),       # RMSE
    ("attr_rankings", "attr_kendall_tau"),   # tau
    ("attr_rankings", "attr_spearman"),      # rho
    ("attr_rankings", "attr_hit1"),          # Hit@1
    ("attr_rankings", "attr_ndcg1"),         # NDCG@1
]


def _fmt(v: float | None) -> str:
    """3-decimal siunitx-style cell with no leading zero; missing -> {--}."""
    if v is None:
        return "{--}"
    s = f"{v:.3f}"
    # ".216", "-.001" (strip the leading zero of the integer part only)
    if s.startswith("0."):
        s = s[1:]
    elif s.startswith("-0."):
        s = "-" + s[2:]
    return s


def _load_metric(sweep: Path, prefix: str, bb: str, stem: str, key: str, emb: str) -> float | None:
    f = sweep / f"{prefix}_joint_{bb}_{stem}_{emb}.json"
    if not f.exists():
        return None
    try:
        data = json.loads(f.read_text())
    except Exception:
        return None
    metrics = data.get("test_metrics", data)
    v = metrics.get(key)
    return float(v) if isinstance(v, (int, float)) else None


def _row(sweep: Path, bb: str, display: str, cols, emb: str, name_width: int) -> str:
    cells = []
    for prefix in SPLITS:  # trans block then induc block
        for stem, key in cols:
            cells.append(_fmt(_load_metric(sweep, prefix, bb, stem, key, emb)))
    return f"{display:<{name_width}} & " + " & ".join(cells) + r" \\"


def _block(title: str, sweep: Path, cols, emb: str) -> str:
    name_width = max(len(d) for _, d in BACKBONES)
    lines = [f"% ---- {title}: GNN-based w/ joint training (trans | induc) ----"]
    for bb, display in BACKBONES:
        lines.append(_row(sweep, bb, display, cols, emb, name_width))
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Format joint-GNN sweep JSONs into LaTeX table rows.")
    p.add_argument("--sweep-dir", default="data/joint_sweep", help="dir with the eval JSON outputs")
    p.add_argument("--emb", default="emb", choices=["emb", "random"], help="embedding tag in filenames")
    args = p.parse_args()

    sweep = Path(args.sweep_dir)
    if not sweep.exists():
        raise SystemExit(f"sweep dir not found: {sweep} (run scripts/run_gnn.sh first)")

    print(_block("Table 1 (Link Prediction & Ranking)", sweep, LINK_COLS, args.emb))
    print()
    print(_block("Table 2 (Attribute Prediction & Ranking)", sweep, ATTR_COLS, args.emb))


if __name__ == "__main__":
    main()
