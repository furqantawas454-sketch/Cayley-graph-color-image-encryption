# Keystream of the self-driven Cayley walk: key sensitivity of the word stream (Fig.), and a subset of
# the NIST SP 800-22 tests on 100 sequences of 10^6 bits from 100 random keys (Table).
import numpy as np, json
from common import *
from cipher import KEY, session_key, start_vertex
from nist_tests import TESTS

def stream(key, salt, nwords, burn=1000):
    k = session_key(key, salt)
    return walk_words(start_vertex(*k[4:]), generators(*k[:4], int(P31)), nwords, burn, P31)

rng = np.random.default_rng(99)
# 1) key sensitivity: flip each key integer by +1, measure the fraction of differing bits per word
names = ["a", "b", "c", "d", "u", "v", "w", "z"]; T = 200; NK = 100
hd = np.zeros((8, T))
for r in range(NK):
    key = tuple(int(v) for v in rng.integers(1, 2**31 - 1, 8)); salt = rng.integers(0, 256, 32, dtype=np.uint8)
    s0 = stream(key, salt, T)
    for i in range(8):
        k2 = list(key); k2[i] += 1
        s1 = stream(tuple(k2), salt, T)
        hd[i] += np.unpackbits((s0 ^ s1).view(np.uint8)).reshape(T, 32).mean(1)
hd /= NK
# also with burn-in 0: how fast do two walks that differ in one key unit separate?
hd0 = np.zeros((8, 40))
for r in range(NK):
    key = tuple(int(v) for v in rng.integers(1, 2**31 - 1, 8)); salt = np.zeros(32, np.uint8)
    s0 = stream(key, salt, 40, burn=0)
    for i in range(8):
        k2 = list(key); k2[i] += 1
        hd0[i] += np.unpackbits((s0 ^ stream(tuple(k2), salt, 40, burn=0)).view(np.uint8)).reshape(40, 32).mean(1)
hd0 /= NK

# 2) NIST subset
NS = 100; NB = 10**6; pv = {nm: [] for nm, _ in TESTS}
for s in range(NS):
    key = tuple(int(v) for v in rng.integers(1, 2**31 - 1, 8)); salt = rng.integers(0, 256, 32, dtype=np.uint8)
    bits = np.unpackbits(stream(key, salt, NB//32).view(np.uint8))
    for nm, f in TESTS: pv[nm].append([float(x) for x in f(bits)])
    if s % 10 == 0: print("nist", s, flush=True)
from scipy.special import gammaincc
nist = {}
for nm, _ in TESTS:
    P = np.array(pv[nm])                                   # NS x (number of p-values)
    for j in range(P.shape[1]):
        p = P[:, j]; prop = float((p >= 0.01).mean())
        cnt = np.histogram(p, bins=10, range=(0, 1))[0]; chi = ((cnt - NS/10)**2 / (NS/10)).sum()
        lab = nm if P.shape[1] == 1 else f"{nm} ({['forward','backward'][j] if 'Cumulative' in nm else j+1})"
        nist[lab] = {"mean_p": float(p.mean()), "pass_rate": prop, "uniformity_p": float(gammaincc(9/2, chi/2))}
lo = 0.99 - 3*np.sqrt(0.99*0.01/NS)
json.dump({"hd": hd.tolist(), "hd_noburn": hd0.tolist(), "nist": nist, "nist_min_pass": lo, "NS": NS, "NB": NB},
          open("out/keystream.json", "w"), indent=1)
print(json.dumps(nist, indent=1))

fig, axs = plt.subplots(1, 2, figsize=(W2*0.72, 2.3))
cols = [C1, C2, C3, C4, "#56B4E9", "#E69F00", "#000000", "#999999"]
for i in range(8):
    axs[0].plot(np.arange(1, 41), hd0[i], color=cols[i], lw=0.9, label=f"${names[i]}+1$")
axs[0].axhline(0.5, color="0.4", ls=":", lw=0.8)
axs[0].set_xlabel("Word index $t$ (no burn-in)"); axs[0].set_ylabel("Fraction of differing bits"); axs[0].set_ylim(0, 0.6)
axs[0].legend(frameon=False, fontsize=5.8, ncol=2, loc="lower right"); axs[0].set_title("(a)", fontsize=8.5)
for i in range(8):
    axs[1].plot(np.arange(1, T+1), hd[i], color=cols[i], lw=0.6)
axs[1].axhline(0.5, color="0.4", ls=":", lw=0.8)
axs[1].set_xlabel("Word index $t$ (after 1000 burn-in steps)"); axs[1].set_ylabel("Fraction of differing bits")
axs[1].set_ylim(0.46, 0.54); axs[1].set_title("(b)", fontsize=8.5)
fig.tight_layout(w_pad=0.8)
savefig(fig, "fig_keystream_sens")
print("done")
