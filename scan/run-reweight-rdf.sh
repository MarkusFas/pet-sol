#!/usr/bin/env bash
# ion symbol -> atomic number (used as --sel1)
declare -A Z=(
  [Ba]=56 [Be]=4  [Br]=35 [Ca]=20 [Ce]=58 [Cl]=17 [Cs]=55 [Dy]=66
  [Er]=68 [Eu]=63 [F]=9   [Gd]=64 [Ho]=67 [I]=53  [K]=19  [La]=57
  [Li]=3  [Lu]=71 [Mg]=12 [Na]=11 [Nd]=60 [Pm]=61 [Pr]=59 [Ra]=88
  [Rb]=37 [Sm]=62 [Sr]=38 [Tb]=65 [Tm]=69 [Yb]=70
)

ions=(Ba Be Br Ca Ce Cl Cs Dy Er Eu F Gd Ho I K La Li Lu Mg Na Nd Pm Pr Ra Rb Sm Sr Tb Tm Yb)
ions=(Na)
for ion in "${ions[@]}"; do
  if [[ -z "${Z[$ion]}" ]]; then
    echo "!!! no atomic number for ${ion}, skipping" >&2
    continue
  fi
  echo "=== ${ion} (Z=${Z[$ion]}) ==="
  python /home/fasching/PET-SOL/scan/reweight.py \
    --temperature 330 --step 1 --nbins 200 --sel1 "${Z[$ion]}" --sel2 8 \
    --dump /home/fasching/PET-SOL/scan/PET-SOL-S-nostress/${ion}/cleaned-trj.xyz \
    --npz /home/fasching/PET-SOL/scan/PET-SOL-S-nostress/${ion}/cleaned-trj_energies.npz \
    --output llpr-result/PET-SOL-S-nostress/${ion}-reweight-rdf.npz &
done
