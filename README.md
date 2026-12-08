# Cayley-graph colour image encryption

Code for the paper **"Keyed walks on Cayley graphs of SL(2, F_p) for joint-channel colour image encryption with Möbius S-boxes"** (Furqan Ahmad).

The cipher takes every stage from a walk on a Cayley graph:

- **Keystream:** a keyed, self-driven walk on the Cayley graph of SL(2, F_p), p = 2^31 − 1, with four secret generators. The next generator is picked by hashing the current vertex together with a step counter. Each step outputs a non-linear 32-bit word.
- **Permutation:** a Fisher–Yates shuffle, read as a walk on the transposition Cayley graph of the symmetric group. It acts on all 3HW colour values at once, so pixels move between the R, G and B channels.
- **S-box:** the Möbius map of a matrix reached by a keyed walk on the Cayley graph of SL(2, GF(2^8)). Every such S-box has nonlinearity 112 and differential uniformity 4.
- A keyed SHA-256 salt and two non-linear diffusion passes complete the cipher.

Every figure and table in the paper can be reproduced with the scripts below. Run them in numbered order.

## Setup

You need Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

The code was tested with Python 3.13, numpy 2.5, numba 0.68, scipy 1.18, matplotlib 3.11, Pillow, scikit-image 0.26 and networkx 3.7.

## Quick check (about 1 minute)

```bash
python 00_quick_check.py
```

This encrypts and decrypts Peppers (512×512). Expected output (the time depends on the machine):

```
Lossless decryption : True
Encryption time     : 0.1134 s
Cipher entropy      : 7.9997
Corr. horizontal R  : +0.0019
Corr. horizontal G  : -0.0001
Corr. horizontal B  : +0.0009
NPCR / UACI (%)     : 99.6058 / 33.4579
```

## Full reproduction

```bash
./run_all.sh
```

| Step | Script | What it does | Paper |
|---|---|---|---|
| – | `common.py` | Generators of SL(2, F_p), the step rule (hash + step counter), output word, the walk, GF(2^8) arithmetic, Möbius S-box, plot style | (module) |
| – | `graphlib.py` | Builds Cayley graphs of SL(2, F_p) for small p: neighbour tables, adjacency matrix, diameter, functional graph, rho lengths, coverage | (module) |
| – | `cipher.py` | The cipher: keyed salt, session key, Fisher–Yates walk, S-box walk, two-pass diffusion, decryption | (module) |
| – | `nist_tests.py` | Ten NIST SP 800-22 tests written from the specification | (module) |
| 0 | `00_quick_check.py` | Encrypt/decrypt check on Peppers | – |
| 1 | `01_cayley_figures.py` | Cayley graphs of SL(2,F_3) and SL(2,F_5); Schreier graph on P^1(GF(16)) | Fig. 1 |
| 2 | `02_spectral.py` | Second eigenvalue, spectral gap and diameter over random keys; spectrum vs Kesten–McKay | Fig. 2, Table 1 |
| 3 | `03_mixing.py` | Total-variation distance of the random walk to uniform; mixing times | Fig. 3, Table 1 |
| 4 | `04_functional_graph.py` | Functional graph of the walk without counter (in-degrees, rho lengths); coverage with and without counter | Fig. 4, Table 1 |
| 5 | `05_keystream.py` | Keystream key sensitivity; NIST tests on 100 × 10^6 bits | Fig. 5, Table 2 |
| 6 | `06_security.py` | Encryption of all test images, key space, key sensitivity, entropy, local entropy, chi-square, correlations, NPCR/UACI, special images, speed | Tables 5–16, 18, 19 |
| 7 | `07_robustness.py` | Salt-and-pepper noise, Gaussian noise and cropping | Table 17 |
| 8 | `08_figures.py` | Encryption results, histograms, key sensitivity, special images, robustness figures | Figs. 7–9, 11, 12 |
| 9 | `09_scatter_3d.py` | 3D adjacent-pixel scatter plots | Fig. 10 |
| 10 | `10_sbox_eval.py` | NL, SAC, BIC, LP and DP for the Peppers S-box, for AES and over 1000 random keys | Tables 3, 4 |
| 11 | `11_tables.py` | Writes all LaTeX tables and numbers from the saved JSON results to `paper/` | all tables |

Steps 2, 4, 5 and 6 are the slow ones, at a few minutes to about 20 minutes each on a laptop. The figures from steps 1–5 go to `figs/`, and the rest go to `out/`.

## Secret key

The default key is in `cipher.py`. It consists of eight integers in [1, p − 1]: the generator parameters (a, b, c, d) and the start-vertex parameters (u, v, w, z). The salt s = SHA256(K ‖ H‖W‖3 ‖ P) is sent with the cipher image and is needed for decryption.

## Test images

The `imgs/` folder holds the colour test images used in the paper:

- Peppers, Baboon, Airplane and Fruits at 256×256 and 512×512, from the USC-SIPI image database
- Kodak image 23 at its original size and at 1024×1024, for the speed test

They are included only so that the results can be reproduced. Their copyright stays with their owners.

## Comparison values

Values for other schemes in the paper's comparison tables are copied from the cited papers. They are not computed by this code, except for the AES S-box row in `10_sbox_eval.py`.

## AI assistance

An AI assistant (Claude, Anthropic) helped to write and debug parts of this code. The author checked the code and its outputs.
