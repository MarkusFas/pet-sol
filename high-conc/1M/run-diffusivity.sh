#!/bin/bash
# Self-diffusion coefficients (cation, anion, water-O) for all (salt, 1.0M,
# model) groups, via sportran cepstral analysis + MSD cross-check. Points at
# ../runs (the 1.0M matrix lives directly under high-conc/runs, unlike 3M
# which has its own runs/ subfolder). These trajectories are well short of
# the --min-ps 100 default (a few to ~40 ps per replica as of 2026-09-16),
# so per-replica D values are still written out but the combined/weighted
# estimate will likely come back empty for most groups -- expected, not a
# bug: treat this as a preliminary check, not a converged diffusivity.
set -euo pipefail
cd "$(dirname "$0")"

python ../diffusivity.py runs --molarities 1.0 --results-dir resultsnew
