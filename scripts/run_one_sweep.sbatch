#!/bin/bash
# Run ONE joint-GNN sweep (test-selected OR val-selected) with per-task val
# checkpoint selection, then emit its LaTeX table. Submit twice to run both
# concurrently:
#   sbatch --job-name=gnn-testsel --export=ALL,MODE=testsel scripts/run_one_sweep.sbatch
#   sbatch --job-name=gnn-valsel  --export=ALL,MODE=valsel  scripts/run_one_sweep.sbatch
#
# MODE=testsel : 8:2 dirs (no val -> per-task selection falls back to TEST = leaky baseline)
# MODE=valsel  : 7:1:2 dirs (per-task selection on VAL = corrected)
# Both evaluate on the SAME test set (verified identical), so they isolate the leak.
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=8:00:00
#SBATCH --output=logs/gnn-%x-%j.out
set -euo pipefail

cd /storage/home/haofeiyu/artifact-linker
mkdir -p logs
MODE="${MODE:?set MODE=testsel|valsel}"

# ---- env: swm-train conda env by absolute path (node-portable) ----
export PYTHON="$HOME/.conda/envs/swm-train/bin/python"
export PATH="$(dirname "$PYTHON"):$PATH"
ND=$("$PYTHON" -c "import os,nvidia.nccl as n;print(os.path.join(os.path.dirname(n.__file__),'lib'))" 2>/dev/null || true)
[ -n "${ND:-}" ] && export LD_LIBRARY_PATH="$ND:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
"$PYTHON" -c "import torch;print('[env] torch',torch.__version__,'cuda',torch.cuda.is_available(),'ngpu',torch.cuda.device_count())"

DATA=data/hf_graph
case "$MODE" in
  testsel) TR=$DATA/transductive_82;  IN=$DATA/inductive_82/new_models;  OUT=data/joint_sweep_testsel; TBL=data/table_testsel.txt;;
  valsel)  TR=$DATA/transductive_712; IN=$DATA/inductive_712/new_models; OUT=data/joint_sweep_valsel;  TBL=data/table_valsel.txt;;
  *) echo "bad MODE=$MODE (use testsel|valsel)"; exit 1;;
esac
[ -d "$TR/test_split" ] && [ -d "$IN/test_split" ] || { echo "ERROR: missing splits for $MODE ($TR / $IN)"; exit 1; }

mkdir -p "$OUT"
echo "===== SWEEP $MODE : TRANS=$TR INDUC=$IN OUT=$OUT ====="
OUT_DIR="$PWD/$OUT" TRANS="$PWD/$TR" INDUC="$PWD/$IN" GPUS="0,1" bash scripts/run_gnn.sh

echo "############ TABLE ($MODE) ############"
"$PYTHON" scripts/make_gnn_table.py --sweep-dir "$OUT" | tee "$TBL"
echo "DONE $MODE -> $TBL"
