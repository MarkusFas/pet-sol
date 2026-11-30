#!/usr/bin/env bash
# Loops over the 3 models x 3 salts (9 groups of 4 replicas each) of the
# highconc-final matrix (see run-remote.py) and calls deform_avg_replicas.py once
# per group. Each call handles all 4 replicas of that one (salt, model) group:
# it computes their shared, replica-averaged target volume (with uncertainty) and
# writes each replica's own lammps-restart.in / volume_summary.txt.
#
# This script does NOT submit any job -- it only generates files.
#
# Run this directly on the cluster, from within the directory that contains all
# 36 run subdirectories:
#
#   cd /scratch/fasching/pet-sol/highconc-final/runs
#   bash /home/fasching/PET-SOL/ion_md/run_deform_all.sh
#
# Optionally pass a different runs root as $1, and any extra deform_avg_replicas.py
# flags (e.g. --nvt-prod-ps 750) after that:
#
#   bash run_deform_all.sh /path/to/runs --nvt-prod-ps 750

source ~/miniforge3/etc/profile.d/conda.sh
conda activate 

DEFORM_PY="deform-replicas.py"

RUNS_ROOT="${1:-.}"
if [[ $# -gt 0 ]]; then
    shift
fi
EXTRA_ARGS=("$@")

# model stems as used in the run directory names (see run-remote.py)
MODELS=(
    "pet-mad-1.5-s_40nn_nostress"
    "pet_sol-s-best_nostress"
    "pet_sol-s-best_nostress_D3_r20"
)

# cation:anion:anion_stoich, as used in run-remote.py
SALTS=(
    #"Na:Cl:1"
    "Mg:Cl:2"
    #"Cs:Cl:1"
)

MOLARITY="1.0"

for model in "${MODELS[@]}"; do
    for salt in "${SALTS[@]}"; do
        IFS=":" read -r cation anion stoich <<< "${salt}"
        echo "=== ${cation}${anion}${stoich}_${MOLARITY}M_${model} ==="
        python3 "${DEFORM_PY}" \
            --runs-root "${RUNS_ROOT}" \
            --cation "${cation}" \
            --anion "${anion}" \
            --anion-stoich "${stoich}" \
            --molarity "${MOLARITY}" \
            --model "${model}" \
            --data-filename lammps.data \
            --nvt-prod-ps 1000 \
            "${EXTRA_ARGS[@]}"
        echo
    done
done
