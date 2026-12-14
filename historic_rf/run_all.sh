#!/usr/bin/env bash
# Runs the whole historic implementation from a clean start (about 2 minutes on a laptop CPU).
set -e
cd "$(dirname "$0")"
python src/stage_a_reproduce_official.py --data data/Dataset2_final_w_molblock.csv --out outputs
python src/stage_b_historic_rf.py        --data data/Dataset2_final_w_molblock.csv --out outputs
python src/stage_c_predict_smiles.py --demo
