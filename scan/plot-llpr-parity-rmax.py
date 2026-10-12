#!/usr/bin/env python3
"""LLPR scatter for the first-peak position r_max (sub-bin, absolute error in Angstrom; each member's own
peak detection, since a position has no fixed-bin version). See llpr_observable_parity.py."""
import llpr_observable_parity as lop

if __name__ == "__main__":
    lop.main("r_peak")
