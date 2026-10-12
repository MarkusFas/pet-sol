#!/bin/bash
#python scan.py PET-MAD-40nn/petmad --file positions_nvt.lammpstrj --results-dir result-bin150/PET-MAD-40nn-nostress --nbins 150
#python scan.py PET-SOL-S-nostress --file prod-correct/positions_nvt.lammpstrj --results-dir result-bin150/PET-SOL-S-nostress --nbins 150
python scan.py PET-SOL-S-D3-nostress --file prod-correct/positions_nvt.lammpstrj --results-dir result-bin150/PET-SOL-S-D3-nostress --nbins 150
