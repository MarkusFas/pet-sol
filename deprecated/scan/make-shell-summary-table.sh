#!/bin/bash

python make_shell_summary_table.py \
    --rdf-root result \
    --out-csv si_table/shell_summary.csv \
    --out-tex si_table/shell_summary.tex
