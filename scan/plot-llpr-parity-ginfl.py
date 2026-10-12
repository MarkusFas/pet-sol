#!/usr/bin/env python3
"""Relative-error LLPR scatter for g_infl (Eq. 24 by default; --suffix
-reweight-rdf-eq22.npz for Eq. 22). See llpr_observable_parity.py."""
import llpr_observable_parity as lop

if __name__ == "__main__":
    lop.main("g_infl")
