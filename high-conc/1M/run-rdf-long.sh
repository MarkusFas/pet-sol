#!/bin/bash
# Extended-range (beyond L/2) ion-water / ion-counterion / ion-ion RDFs for
# all (salt, 1.0M, model) groups, via periodic-image tiling (see
# ../scan_long_rdf.py's module docstring for the method). Mirrors
# run-rdf.sh exactly (same ../runs, same molarity filter) but writes to a
# separate results dir so the existing resultsnew/ tree from scan.py is
# left untouched. These trajectories are still short (a few to ~40 ps per
# replica as of 2026-09-16) -- a preliminary structural check, not a
# converged result.
set -euo pipefail
cd "$(dirname "$0")"

python ../scan_long_rdf.py ../runs --molarities 1.0 --results-dir resultsnew-long
