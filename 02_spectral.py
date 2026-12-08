# Expansion of Cay(SL(2,F_p), S u S^-1) for random keys: second eigenvalue, spectral gap, diameter,
# and the full spectrum for p = 13 against the Kesten-McKay law. Saves out/spectral.json, Fig. 2, Table 1.
import numpy as np, json, os
from scipy.sparse.linalg import eigsh
from common import *
from graphlib import cayley, sym_adjacency, bfs_eccentricity
os.makedirs("out", exist_ok=True)
PRIMES = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
NKEYS = 10; k = 8; RAM = 2*np.sqrt(k-1)
rng = np.random.default_rng(2026)
res = {}
for p in PRIMES:
    lam2, lamabs, diam = [], [], []
    for t in range(NKEYS):
        key4 = tuple(int(v) for v in rng.integers(1, p, 4))
        E, look, nbr, ni = cayley(p, key4); A = sym_adjacency(nbr, ni); n = len(E)
        if n <= 2500:
            ev = np.sort(np.linalg.eigvalsh(A.toarray()))
        else:
            top = np.sort(eigsh(A, k=3, which="LA", return_eigenvectors=False, tol=1e-8))
            bot = np.sort(eigsh(A, k=2, which="SA", return_eigenvectors=False, tol=1e-8))
            ev = np.concatenate([bot, top])
        l2 = ev[-2]; lmin = ev[0]
        lam2.append(float(l2)); lamabs.append(float(max(abs(l2), abs(lmin)))); diam.append(bfs_eccentricity(nbr, ni)[0])
    res[p] = {"n": int(n), "lambda2": lam2, "lambda_abs": lamabs, "diam": diam}
    print(p, n, np.mean(lam2), max(lam2), np.mean(diam), flush=True)

# full spectrum for p = 13 (default-style key) vs Kesten-McKay density of the infinite 8-regular tree
E, look, nbr, ni = cayley(13, (3, 5, 7, 11)); ev13 = np.linalg.eigvalsh(sym_adjacency(nbr, ni).toarray())
json.dump({"by_p": res, "ev13": ev13.tolist(), "ramanujan": RAM}, open("out/spectral.json", "w"), indent=1)

fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3))
ps = np.array(PRIMES)
m = np.array([np.mean(res[p]["lambda2"]) for p in PRIMES]); lo = np.array([min(res[p]["lambda2"]) for p in PRIMES]); hi = np.array([max(res[p]["lambda2"]) for p in PRIMES])
ax = axs[0]
ax.fill_between(ps, lo, hi, color=C1, alpha=0.2, lw=0, label="range, 10 keys")
ax.plot(ps, m, "o-", color=C1, ms=3, lw=1, label=r"mean $\lambda_2$")
ax.axhline(RAM, color=C2, ls="--", lw=0.9, label=r"$2\sqrt{7}$ (Ramanujan)")
ax.axhline(k, color="0.4", ls=":", lw=0.9, label=r"$k=8$")
ax.set_xlabel(r"Prime $p$"); ax.set_ylabel(r"Second eigenvalue $\lambda_2$"); ax.set_ylim(4, 9.6)
ax.legend(frameon=False, fontsize=6, loc="upper right", ncol=2); ax.set_title("(a)", fontsize=8.5)
ax = axs[1]
gap = 1 - np.array([[l/k for l in res[p]["lambda2"]] for p in PRIMES])
ax.boxplot(gap.T, positions=ps, widths=1.6, showfliers=False, patch_artist=True,
           boxprops=dict(facecolor=C3, alpha=0.35, lw=0.6), medianprops=dict(color="k", lw=0.8),
           whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
ax.axhline(1 - RAM/k, color=C2, ls="--", lw=0.9)
ax.set_xlim(2, 56); ax.set_xticks([5, 13, 23, 31, 41, 53]); ax.set_xticklabels([5, 13, 23, 31, 41, 53])
ax.set_xlabel(r"Prime $p$"); ax.set_ylabel(r"Spectral gap $1-\lambda_2/k$"); ax.set_ylim(0, 0.5); ax.set_title("(b)", fontsize=8.5)
ax = axs[2]
ax.hist(ev13, bins=60, density=True, color=C1, alpha=0.45, lw=0, label=r"Cay(SL(2,$\mathbb{F}_{13}$))")
x = np.linspace(-RAM+1e-6, RAM-1e-6, 400)
km = k*np.sqrt(4*(k-1) - x**2)/(2*np.pi*(k**2 - x**2))
ax.plot(x, km, color=C2, lw=1.0, label="Kesten--McKay")
ax.set_xlabel(r"Eigenvalue $\lambda$"); ax.set_ylabel("Density"); ax.legend(frameon=False, fontsize=6.5, loc="upper right")
ax.set_xlim(-8.5, 8.5); ax.set_title("(c)", fontsize=8.5)
fig.tight_layout(w_pad=0.6)
savefig(fig, "fig_spectral")
print("done")
