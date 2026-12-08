# Mixing of the walk on Cay(SL(2,F_p), {A,B,C,D}): total-variation distance to the uniform distribution
# after t steps, for several primes, and the number of steps needed to reach TV < 0.01 versus log|V|.
import numpy as np, json
from common import *
from graphlib import cayley
PRIMES = [7, 11, 13, 17, 23, 31, 41]
rng = np.random.default_rng(7)
res = {}
for p in PRIMES:
    curves = []; tmix = []
    for t in range(5):
        key4 = tuple(int(v) for v in rng.integers(1, p, 4))
        E, look, nbr, ni = cayley(p, key4); n = len(E)
        pi = np.zeros(n); pi[int(look[((1*p+0)*p+0)*p+1])] = 1.0
        tv = []
        for s in range(120):
            nxt = np.zeros(n)
            for j in range(4): np.add.at(nxt, nbr[:, j], pi/4)
            pi = nxt; tv.append(0.5*np.abs(pi - 1/n).sum())
        tv = np.array(tv); curves.append(tv.tolist())
        tmix.append(int(np.argmax(tv < 0.01)) + 1 if (tv < 0.01).any() else None)
    res[p] = {"n": n, "tv": curves, "tmix": tmix}
    print(p, n, tmix, flush=True)
json.dump(res, open("out/mixing.json", "w"), indent=1)

fig, axs = plt.subplots(1, 2, figsize=(W2*0.72, 2.3))
cm = plt.get_cmap("viridis")
for i, p in enumerate(PRIMES):
    tv = np.mean(res[p]["tv"], axis=0)
    axs[0].semilogy(np.arange(1, 121), tv, color=cm(i/(len(PRIMES)-1)), lw=1, label=f"$p={p}$")
axs[0].axhline(0.01, color="0.4", ls=":", lw=0.8)
axs[0].set_xlabel("Walk length $t$"); axs[0].set_ylabel(r"$\|\pi_t-U\|_{TV}$"); axs[0].set_ylim(1e-4, 1.2); axs[0].set_xlim(0, 80)
axs[0].legend(frameon=False, fontsize=6, ncol=2); axs[0].set_title("(a)", fontsize=8.5)
lg = np.array([np.log(res[p]["n"]) for p in PRIMES])
for i, p in enumerate(PRIMES):
    axs[1].plot(np.full(5, lg[i]), res[p]["tmix"], "o", color=C1, ms=3, alpha=0.6, mec="none")
axs[1].plot(lg, [np.median(res[p]["tmix"]) for p in PRIMES], "-", color=C2, lw=0.9, label="median of 5 keys")
axs[1].set_xlabel(r"$\ln|V|$"); axs[1].set_ylabel(r"Steps to $\|\pi_t-U\|_{TV}<0.01$"); axs[1].legend(frameon=False, fontsize=6.5)
axs[1].set_ylim(0, None); axs[1].set_title("(b)", fontsize=8.5)
fig.tight_layout(w_pad=0.8)
savefig(fig, "fig_mixing")
json.dump({str(k): v for k, v in res.items()}, open("out/mixing.json", "w"), indent=1)
print("done")
