#!/usr/bin/env bash
# Runs every script in order. Results go to out/ and figs/ (data and figures) and paper/ (LaTeX tables).
set -e
for s in 00_quick_check.py 01_cayley_figures.py 02_spectral.py 03_mixing.py 04_functional_graph.py 05_keystream.py \
         06_security.py 07_robustness.py 08_figures.py 09_scatter_3d.py 10_sbox_eval.py 11_tables.py; do
  echo "=== $s"; python3 "$s"
done
