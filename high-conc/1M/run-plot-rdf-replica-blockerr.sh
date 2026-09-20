#!/bin/bash
# Per-replica RDF plots with each replica's own block-to-block uncertainty
# shown as a shaded band, one primary ion at a time (script is scoped to a
# single ion per invocation) -- run once per salt/cation here. Mirrors the
# ad hoc 3M usage of plot_rdf_replica_blockerr.py (no wrapper script exists
# in 3M/ either; it's an investigation tool run directly).
set -euo pipefail
cd "$(dirname "$0")"

python ../plot_rdf_replica_blockerr.py resultsnew --primary-ion Na --salts NaCl1_1.0M
python ../plot_rdf_replica_blockerr.py resultsnew --primary-ion Ca --salts CaCl2_1.0M
python ../plot_rdf_replica_blockerr.py resultsnew --primary-ion Cs --salts CsCl1_1.0M
