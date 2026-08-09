#!/bin/bash
# Reproduce the two GNN tables (test-selected == published) AND produce the
# corrected val-selected tables, in one SLURM job.
#
# Both split configs are regenerated from data/hf_graph/full/ (the only fully
# downloaded folder). Verified against step7a/step7b: test = first 20% of the
# seed-42 shuffle, INDEPENDENT of val_ratio, and test's message graph = train+val
# edge set = the same 80%. So:
#   * 8:2  regen (val_ratio 0.0, no val_split) -> code falls back to test-selection = published repro
#   * 7:1:2 regen (val_ratio 0.1, has val_split) -> selection on val               = corrected
# and their TEST sets are identical -> the two tables are directly comparable.
#
# Submit:  sbatch scripts/repro_sweep.sbatch
# Watch :  squeue -u $USER ;  tail -f logs/gnn-repro-*.out
#SBATCH --job-name=gnn-repro
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --output=logs/gnn-repro-%j.out
set -euo pipefail

cd /storage/home/haofeiyu/artifact-linker
mkdir -p logs data/joint_sweep_testsel data/joint_sweep_valsel

# ---- environment: use the swm-train conda env by ABSOLUTE PATH. It is a
#      self-contained env on shared storage (own libpython), so it works
#      identically on login + compute nodes -- unlike a venv built off the
#      node-local /opt/conda base. torch's wheel bundles CUDA+NCCL; only the
#      node driver is needed. ----
export PYTHON="$HOME/.conda/envs/swm-train/bin/python"
export PATH="$(dirname "$PYTHON"):$PATH"
NCCL_DIR=$("$PYTHON" -c "import os,nvidia.nccl as n;print(os.path.join(os.path.dirname(n.__file__),'lib'))" 2>/dev/null || true)
[ -n "${NCCL_DIR:-}" ] && export LD_LIBRARY_PATH="$NCCL_DIR:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
"$PYTHON" -c "import torch;print('[env] torch',torch.__version__,'cuda',torch.cuda.is_available(),'ngpu',torch.cuda.device_count())"

DATA=data/hf_graph
FULL=$DATA/full
GPUS="0,1"; export GPUS

# ---- 0. sanity: full/ blobs are real (not pointers) ----
for f in edges.npz node_metadata.json edge_metadata_normalized.json node_embeddings_voyage.npy; do
  sz=$(stat -c%s "$FULL/$f" 2>/dev/null || echo 0)
  [ "$sz" -gt 500 ] || { echo "ERROR: $FULL/$f is $sz B (LFS pointer). Download full/ first." >&2; exit 1; }
done

# ---- 1. regenerate BOTH split configs from full/ (step7b nests under new_models/) ----
T82=$DATA/transductive_82;   I82=$DATA/inductive_82/new_models
T712=$DATA/transductive_712; I712=$DATA/inductive_712/new_models
[ -d "$T82/test_split"  ] || "$PYTHON" scripts/step7a_split_graph_transductive.py --input-dir "$FULL" --output-dir "$T82"                --val-ratio 0.0 --test-ratio 0.2 --seed 42
[ -d "$I82/test_split"  ] || "$PYTHON" scripts/step7b_split_graph_inductive.py    --input-dir "$FULL" --output-dir "$DATA/inductive_82"  --mode new_models --val-ratio 0.0 --test-ratio 0.2 --seed 42
[ -d "$T712/val_split"  ] || "$PYTHON" scripts/step7a_split_graph_transductive.py --input-dir "$FULL" --output-dir "$T712"               --val-ratio 0.1 --test-ratio 0.2 --seed 42
[ -d "$I712/val_split"  ] || "$PYTHON" scripts/step7b_split_graph_inductive.py    --input-dir "$FULL" --output-dir "$DATA/inductive_712" --mode new_models --val-ratio 0.1 --test-ratio 0.2 --seed 42
# The 8:2 config has no real val — step7a/b still write a 0-edge val_split/;
# remove it so it matches the published train+test layout and no reader chokes
# on an empty split (Sweep A must fall back to test-selection).
rm -rf "$T82/val_split" "$DATA/inductive_82/new_models/val_split"

# ---- 2. verify: 8:2 test matches published counts AND 8:2 test == 7:1:2 test ----
"$PYTHON" - <<'PY'
import json, numpy as np, sys
def eset(p): e=np.load(p)["edges"]; return e.shape[1], set(map(tuple,e.T))
for name, t82, t712, info in [
    ("trans","data/hf_graph/transductive_82/test_split/pos_edges.npz","data/hf_graph/transductive_712/test_split/pos_edges.npz","data/hf_graph/transductive/split_info.json"),
    ("induc","data/hf_graph/inductive_82/new_models/test_split/pos_edges.npz","data/hf_graph/inductive_712/new_models/test_split/pos_edges.npz","data/hf_graph/inductive/split_info.json"),
]:
    n82,s82 = eset(t82); n712,s712 = eset(t712)
    exp = json.load(open(info)).get("test_pos") or json.load(open(info)).get("test_edges")
    ok_pub  = (exp is None) or (n82 == exp)
    ok_same = (s82 == s712)
    print(f"[verify] {name}: regen82_test={n82} published_expected={exp} match={ok_pub} | 82==712 test identical={ok_same}")
    if not (ok_pub and ok_same):
        sys.exit(f"VERIFY FAILED for {name} — aborting.")
print("[verify] OK: 8:2 reproduces published test, and 7:1:2 shares the same test set.")
PY

# ---- 3a. reproduce published (8:2, no val_split -> test-selection fallback) ----
echo "===== SWEEP A: test-selected (reproduce published) ====="
OUT_DIR="$PWD/data/joint_sweep_testsel" TRANS="$PWD/$T82" INDUC="$PWD/$I82" bash scripts/run_gnn.sh

# ---- 3b. corrected (7:1:2, val_split present -> val-selection) ----
echo "===== SWEEP B: val-selected (corrected) ====="
OUT_DIR="$PWD/data/joint_sweep_valsel" TRANS="$PWD/$T712" INDUC="$PWD/$I712" bash scripts/run_gnn.sh

# ---- 4. emit LaTeX tables ----
echo "############ TABLE: test-selected (reproduces published) ############"
"$PYTHON" scripts/make_gnn_table.py --sweep-dir data/joint_sweep_testsel | tee data/table_testsel.txt
echo "############ TABLE: val-selected (corrected) ############"
"$PYTHON" scripts/make_gnn_table.py --sweep-dir data/joint_sweep_valsel | tee data/table_valsel.txt
echo "ALL DONE. Tables saved to data/table_testsel.txt and data/table_valsel.txt"
