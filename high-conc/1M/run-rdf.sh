#!/bin/bash
# Ion-water / ion-counterion / ion-ion RDFs for all (salt, 1.0M, model)
# groups. Unlike 3M (which has its own runs/ subfolder), the 1.0M matrix
# lives directly under high-conc/runs, so this points at ../runs instead of
# a local runs/ dir. These trajectories are still short (a few to ~40 ps
# per replica as of 2026-09-16) -- a preliminary structural check, not a
# converged result. Parallelism is internal to scan.py (multiprocessing
# over groups) -- no scheduler needed here.
set -euo pipefail
cd "$(dirname "$0")"

python ../scan.py runs --molarities 1.0 --results-dir resultsnew
