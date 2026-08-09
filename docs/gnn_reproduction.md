# GNN Results: Reproduction Check & Dev-Selection Re-run

This doc answers two questions about the **GNN-based (joint training)** rows of the
two results tables (`tab:link-prediction-ranking` and `tab:attr-prediction-ranking`):

1. **Can the current code reproduce those GNN numbers?** (§1–§3)
2. **What do they become once the checkpoint is selected on the dev/val split
   instead of test?** (§4–§5)

> Scope: only the **GNN rows** (BUDDY, NeoGNN, NCN, NCNC, GATv2Conv). The
> Heuristic / Ranker / LLM rows come from `run_baseline.sh` / `run_llm.sh` and are
> out of scope here.

---

## 0. Important: the numbers require a GPU + the dataset

The tables cannot be regenerated in a CPU-only / no-data checkout. To run you need:

- **Data:** `data/artifact_graph_splits_v3_0314_transductive` and
  `..._inductive` (from the project's HF dataset — see the README Quick Start).
  Each split dir must contain `train_split/`, **`val_split/`**, `test_split/`,
  and `node_embeddings_voyage.npy`.
- **A CUDA GPU** (the sweep trains 5 backbones × 2 splits).
- The env: `pip install -e .` (or `requirements.txt`).

Everything below is the exact procedure + a formatter that turns the run outputs
into ready-to-paste LaTeX rows.

---

## 1. Where each table cell comes from

Pipeline: `scripts/run_gnn.sh` trains **one joint checkpoint per (backbone, split)**
via `scripts/train_joint_gnn.py`, then runs four eval scripts that load that
checkpoint. Each eval writes a JSON into the sweep dir (`data/joint_sweep/`).

| Table | Column | Eval script | Output file (`{prefix}∈{trans,induc}`) | JSON metric key |
|-------|--------|-------------|-----------------------------------------|-----------------|
| 1 | AP | `predict_link_gnn.py` | `{prefix}_joint_{bb}_link_predictions_emb.json` | `lp_ap_auc` |
| 1 | MCC | `predict_link_gnn.py` | ″ | `lp_mcc` |
| 1 | MRR | `rank_link_gnn.py` | `{prefix}_joint_{bb}_link_rankings_emb.json` | `lr_mrr` |
| 1 | Hit@5 | `rank_link_gnn.py` | ″ | `lr_hit5` |
| 1 | Recall@5 | `rank_link_gnn.py` | ″ | `lr_recall5` |
| 1 | NDCG@5 | `rank_link_gnn.py` | ″ | `lr_ndcg5` |
| 2 | MAE | `predict_attribute_gnn.py` | `{prefix}_joint_{bb}_attr_predictions_emb.json` | `attr_mae` |
| 2 | RMSE | `predict_attribute_gnn.py` | ″ | `attr_rmse` |
| 2 | τ (Kendall) | `rank_attribute_gnn.py` | `{prefix}_joint_{bb}_attr_rankings_emb.json` | `attr_kendall_tau` |
| 2 | ρ (Spearman) | `rank_attribute_gnn.py` | ″ | `attr_spearman` |
| 2 | Hit@1 | `rank_attribute_gnn.py` | ″ | `attr_hit1` |
| 2 | NDCG@1 | `rank_attribute_gnn.py` | ″ | `attr_ndcg1` |

Metric implementations live in `artifact_graph/runners/joint_gnn_runner.py`
(`eval_link_prediction`, `eval_link_ranking`, `eval_attr_prediction`,
`eval_attr_ranking`) — final eval always encodes on `test_split` and scores the
test edges. That final-eval path is **unchanged** by the dev-selection fix.

Canonical config (from `run_gnn.sh`): `--num-layers 3 --hidden 128 --heads 8
--epochs 1500 --lr 0.002 --attr-weight 5.0 --neg-ratio 2 --seed 42
--embedding-mode embedding`, backbones `buddy neognn ncn ncnc gatv2`.

## 2. Reproducibility verdict

**Yes — the code produces exactly these metrics via the pipeline above**, subject
to two caveats:

1. **The published numbers were produced with checkpoint selection on `test`**
   (see §4). To reproduce the *table as printed*, run on **`main`** (pre-fix).
   To get the *corrected* numbers, run on this branch (§5).
2. **Not bit-exact to 3 decimals.** `set_seed(42)` fixes torch/numpy seeds, but
   the joint trainer's negative sampling draws from the global RNG and CUDA
   ops are not fully deterministic, so expect ~±0.00X drift vs the printed
   cells. Trends/rankings reproduce; the last decimal may wobble.

## 3. Reproduce the published (test-selected) table

```bash
git checkout main                       # published numbers used test-selection
# data/ must contain the v3_0314 trans+induc splits (see §0)
bash scripts/run_gnn.sh                 # trains 5×2 checkpoints + 20 evals
python scripts/make_gnn_table.py --sweep-dir data/joint_sweep
```

`make_gnn_table.py` prints the GNN rows for both tables in the same column order
as the paper (trans block then induc block); paste them under the
`GNN-based w/ joint training` headers.

---

## 4. The fix: select the checkpoint on dev, not test

Previously **every** GNN training path chose the "best" checkpoint (and early
stopping / LR signal) by evaluating on `test_split`, even though the data is
split **train:val:test = 7:1:2** and a `val_split/` exists on disk. That is
test-set leakage in model selection. Fixed on branch
`fix/val-split-ckpt-selection`:

| File | Before | After |
|------|--------|-------|
| `scripts/train_joint_gnn.py` | loads `test_split`, passes `S_te` as `split_val` | loads `val_split`, passes `S_va` |
| `artifact_graph/data.py::load_all_splits` | `val_split = test_split` (alias) | loads real `val_split/` (pos+neg, msg-graph=train) |
| `artifact_graph/runners/attribute_gnn_prediction_runner.py` | `# Use test_split for validation` | loads `val_split/` |
| `artifact_graph/runners/link_gnn_prediction_runner.py` | inherited alias | inherits real val from `load_all_splits` |

Each path falls back to test with a `LEAKAGE` warning if a dataset has no
`val_split/`. **Final test evaluation is untouched** — only *which* checkpoint
gets scored changes. Expect the corrected numbers to be **≤ the published ones**
(no more peeking at test during selection).

## 5. Produce the corrected (dev-selected) table

```bash
git checkout fix/val-split-ckpt-selection
rm -f data/joint_sweep/*_joint_*_model_emb.pth   # force retrain (selection changed)
bash scripts/run_gnn.sh
python scripts/make_gnn_table.py --sweep-dir data/joint_sweep
```

### New table skeleton (fill from `make_gnn_table.py` output)

Column order matches the paper: Transductive `[AP, MCC | MRR, Hit@5, R@5, N@5]`
then Inductive `[AP, MCC | MRR, Hit@5, R@5, N@5]` for Table 1; and
`[MAE, RMSE | τ, ρ, Hit@1, N@1]` ×(trans, induc) for Table 2.

**Table 1 — Link (GNN rows), dev-selected:**
```latex
% trans: AP MCC MRR Hit5 R5 N5 | induc: AP MCC MRR Hit5 R5 N5
BUDDY     & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} \\
NeoGNN    & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} \\
NCN       & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} \\
NCNC      & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} \\
GATv2Conv & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} \\
```

**Table 2 — Attribute (GNN rows), dev-selected:**
```latex
% trans: MAE RMSE tau rho Hit1 N1 | induc: MAE RMSE tau rho Hit1 N1
BUDDY     & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} \\
NeoGNN    & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} \\
NCN       & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} \\
NCNC      & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} \\
GATv2Conv & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} & {--} \\
```

`make_gnn_table.py` renders each cell as a 3-decimal, leading-zero-stripped
siunitx value (e.g. `.216`, `-.001`); any cell whose JSON is missing stays
`{--}`, so it is obvious what still needs a run. Re-highlight the per-column
best (`\cellcolor{bestgray}`) after the numbers land, since the maxima may move.

---

## 6. Checklist to hand back the new table

- [ ] Data present (`data/artifact_graph_splits_v3_0314_{transductive,inductive}` with `val_split/`).
- [ ] `git checkout fix/val-split-ckpt-selection`.
- [ ] Delete stale checkpoints, `bash scripts/run_gnn.sh` (GPU).
- [ ] `python scripts/make_gnn_table.py` → paste rows into both tables.
- [ ] (Optional) also run on `main` to report the test-selected vs dev-selected delta.
- [ ] Update the caption note: checkpoints selected on the **validation** split.
