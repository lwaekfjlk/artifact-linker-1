#!/bin/bash
# Aggregate both sweeps into LaTeX tables. Submit with a dependency on all cells:
#   sbatch --dependency=afterany:<id1>:<id2>:... scripts/make_tables.sbatch
#SBATCH --job-name=make-tables
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/make-tables-%j.out
set -euo pipefail
cd /storage/home/haofeiyu/artifact-linker
P="$HOME/.conda/envs/swm-train/bin/python"
export PYTHONPATH="$PWD"
echo "############ TABLE: test-selected (leaky baseline) ############"
"$P" scripts/make_gnn_table.py --sweep-dir data/joint_sweep_testsel | tee data/table_testsel.txt
echo "############ TABLE: val-selected (corrected, per-task) ############"
"$P" scripts/make_gnn_table.py --sweep-dir data/joint_sweep_valsel | tee data/table_valsel.txt
echo "ALL DONE."
