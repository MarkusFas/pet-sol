#!/bin/bash
# Neutron/X-ray S(Q) model-comparison panels (3 MLIP models per panel) for
# every salt group found under 3M/results, as produced by
# run-structure-factor.sh. One figure per salt (NaCl1_3.0M, CsCl1_3.0M,
# CaCl2_3.0M), each comparing all 3 models. Output goes to 3M/results/plots/.
#
# Also overlays experimental S(Q) from 3M/experimental/<Salt>_3.0M.csv if
# present (none ship yet -- see plot_structure_factor_modelcompare.py's
# module docstring for the CSV format/citation convention and a summary of
# the literature search done for 3 M NaCl/CsCl/CaCl2 experimental data).
set -euo pipefail
cd "$(dirname "$0")"

python ../plot_structure_factor_modelcompare.py runs
