#!/bin/bash
# Salt activity-coefficient derivative d(ln gamma)/d(ln c) from finite-size-
# corrected (kbkit, u2) Kirkwood-Buff integrals, for every (salt, model)
# group found under 1M/results. Requires scan.py's ion-ion/ion-water pairs
# (CationCation, AnionAnion, CationAnion, CationO, AnionO) and their
# per-block CSVs (for the error bar) to already exist -- see run-rdf.sh.
# Mirrors 3M/run-activity-coefficients.sh exactly.
set -euo pipefail
cd "$(dirname "$0")"

python ../activity_coefficients.py resultsnew --weight-type u0 u1 u2 geometric --outdir resultsnew
