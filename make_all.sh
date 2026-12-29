#!/bin/sh
# Four files of 15000 jets per sample. Takes about 45 minutes on 2 cores.
mkdir -p data
for seed in 1 2 3 4; do for s in simple low_alpha vincia; do echo "$s 7500 $seed$( [ $s = low_alpha ] && echo 0; [ $s = vincia ] && echo 00)"; done; done \
  | xargs -P 2 -L 1 python3 make_jets.py | grep label
