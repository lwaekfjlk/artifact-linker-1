#!/bin/bash
# One (MODE, SPLIT, BACKBONE) cell as its own 1-GPU job: train the joint
# checkpoint (per-task val selection) then run its 4 evals. Submit 20 of these
# for maximal parallelism.
#   sbatch --job-name=c-testsel-trans-buddy --export=ALL,MODE=testsel,SPLIT=trans,BB=buddy scripts/run_cell.sbatch
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=logs/cell-%x-%j.out
set -euo pipefail

cd /storage/home/haofeiyu/artifact-linker
mkdir -p logs
: "${MODE:?set MODE}"; : "${SPLIT:?set SPLIT}"; : "${BB:?set BB}"

export PYTHON="$HOME/.conda/envs/swm-train/bin/python"
export PATH="$(dirname "$PYTHON"):$PATH"
ND=$("$PYTHON" -c "import os,nvidia.nccl as n;print(os.path.join(os.path.dirname(n.__file__),'lib'))" 2>/dev/null || true)
[ -n "${ND:-}" ] && export LD_LIBRARY_PATH="$ND:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

DATA=data/hf_graph
case "$MODE:$SPLIT" in
  testsel:trans) SD=$DATA/transductive_82;;
  testsel:induc) SD=$DATA/inductive_82/new_models;;
  valsel:trans)  SD=$DATA/transductive_712;;
  valsel:induc)  SD=$DATA/inductive_712/new_models;;
  lastep:trans)  SD=$DATA/transductive_82;;
  lastep:induc)  SD=$DATA/inductive_82/new_models;;
  *) echo "bad MODE/SPLIT: $MODE/$SPLIT"; exit 1;;
esac
[ -d "$SD/test_split" ] || { echo "ERROR: missing split $SD"; exit 1; }
# no-selection baseline: eval the final-epoch weights
[ "$MODE" = lastep ] && export CKPT_TASK=last

OUT=data/joint_sweep_$MODE; mkdir -p "$OUT"
CFG="--embedding-mode embedding --num-layers 3 --hidden 128 --heads 8 --epochs 1500 --lr 0.002 --attr-weight 5.0 --neg-ratio 2 --seed 42"
PFX=$("$PYTHON" -c "from artifact_graph.runners.runner_utils import detect_split_type; print(detect_split_type('$SD'))")
[ "$PFX" = trans ] || [ "$PFX" = induc ] || { echo "ERROR: bad prefix '$PFX' for $SD"; exit 1; }
CKPT="$OUT/${PFX}_joint_${BB}_model_emb.pth"

"$PYTHON" -c "import torch;print('[env] torch',torch.__version__,'cuda',torch.cuda.is_available())"
echo "[cell] MODE=$MODE SPLIT=$SPLIT($PFX) BB=$BB SD=$SD -> $CKPT"
[ -s "$CKPT" ] || "$PYTHON" scripts/train_joint_gnn.py --split-dir "$SD" --output-dir "$OUT" --backbone "$BB" --model-path "$CKPT" $CFG
for task in predict_link rank_link predict_attribute rank_attribute; do
    "$PYTHON" scripts/${task}_gnn.py --split-dir "$SD" --output-dir "$OUT" --model-path "$CKPT" --backbone "$BB" --embedding-mode embedding
done
echo "DONE cell $MODE/$SPLIT/$BB"
