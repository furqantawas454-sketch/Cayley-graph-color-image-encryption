# Why the step rule has a Weyl counter.
# Without the counter, the walk is a map F(M) = M * G[choose(M,0)] of SL(2,F_p) to itself, and the keystream
# becomes periodic once the orbit enters a cycle of F. For small p we measure the in-degree law, the rho
# length (tail + cycle) and the number of components of this functional graph over many keys.
# With the counter we measure how many distinct vertices the walk covers in T = n steps; a walk that
# behaves like uniform random sampling covers n(1 - 1/e) = 0.632 n vertices.
import numpy as np, json
from common import *
from graphlib import cayley, functional_map, rho_lengths, functional_graph_stats, coverage
PRIMES = [11, 13, 17, 19, 23, 29, 31, 37, 41, 47, 53, 61]
NKEYS = 10; NSTART = 300
rng = np.random.default_rng(11)
res = {}
for p in PRIMES:
    rho, lam, comps, cov0, cov1, chi, indeg = [], [], [], [], [], [], np.zeros(5)
    for t in range(NKEYS):
        key4 = tuple(int(v) for v in rng.integers(1, p, 4))
        E, look, nbr, ni = cayley(p, key4); n = len(E)
        F = functional_map(E, nbr, p)
        rl = rho_lengths(F, rng.integers(0, n, NSTART))
        rho.append(float(rl.sum(1).mean())); lam.append(float(rl[:, 1].mean()))
        comps.append(functional_graph_stats(F)[0])
        indeg += np.bincount(np.bincount(F, minlength=n), minlength=5)[:5] / n
        s0 = int(rng.integers(0, n))
        c0, _ = coverage(E, look, nbr, p, s0, n, False); c1, _ = coverage(E, look, nbr, p, s0, n, True)
        _, vis = coverage(E, look, nbr, p, s0, 20*n, True)
        e = 20.0; chi.append(float(((vis - e)**2 / e).sum() / (n - 1)))      # chi^2 / dof of visit counts
        cov0.append(c0/n); cov1.append(c1/n)
    res[p] = {"n": int(n), "rho": rho, "cycle": lam, "components": comps, "indegree": (indeg/NKEYS).tolist(),
              "coverage_no_counter": cov0, "coverage_counter": cov1, "visit_chi2_per_dof": chi}
    print(p, n, np.mean(rho), np.sqrt(np.pi*n/1.5), np.mean(comps), np.mean(cov0), np.mean(cov1), np.mean(chi), flush=True)
json.dump(res, open("out/functional.json", "w"), indent=1)

ns = np.array([res[p]["n"] for p in PRIMES], float)
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3))
ax = axs[0]
ax.loglog(ns, [np.mean(res[p]["rho"]) for p in PRIMES], "o", color=C1, ms=3.5, label=r"mean $\rho$ (tail + cycle)")
ax.loglog(ns, [np.mean(res[p]["cycle"]) for p in PRIMES], "s", color=C3, ms=3, label="mean cycle length")
xx = np.logspace(np.log10(ns.min()/1.5), np.log10(ns.max()*1.5), 20)
ax.loglog(xx, np.sqrt(np.pi*xx/1.5), color=C2, ls="--", lw=0.9, label=r"$\sqrt{\pi n/(2\sigma^2)}$")
ax.loglog(xx, xx, color="0.4", ls=":", lw=0.9, label=r"$n$")
ax.set_xlabel(r"$n=|\mathrm{SL}(2,\mathbb{F}_p)|$"); ax.set_ylabel("Length (steps)"); ax.legend(frameon=False, fontsize=6)
ax.set_title("(a) No counter: orbit lengths", fontsize=8.5)
ax = axs[1]
k = np.arange(5); binom = np.array([0.31640625, 0.421875, 0.2109375, 0.046875, 0.00390625])
ax.bar(k-0.18, res[61]["indegree"], width=0.36, color=C1, alpha=0.7, label=r"measured, $p=61$")
ax.bar(k+0.18, binom, width=0.36, color=C2, alpha=0.7, label=r"Binomial$(4,1/4)$")
ax.set_xlabel("In-degree"); ax.set_ylabel("Fraction of vertices"); ax.legend(frameon=False, fontsize=6.5); ax.set_xticks(k)
ax.set_title("(b) No counter: in-degrees", fontsize=8.5)
ax = axs[2]
ax.semilogx(ns, [np.mean(res[p]["coverage_counter"]) for p in PRIMES], "o-", color=C1, ms=3.5, lw=0.9, label="with counter")
ax.semilogx(ns, [np.mean(res[p]["coverage_no_counter"]) for p in PRIMES], "s-", color=C2, ms=3, lw=0.9, label="without counter")
ax.axhline(1 - np.exp(-1), color="0.4", ls=":", lw=0.9, label=r"$1-e^{-1}$")
ax.set_xlabel(r"$n$"); ax.set_ylabel(r"Vertices visited in $n$ steps / $n$"); ax.set_ylim(-0.03, 0.75)
ax.legend(frameon=False, fontsize=6.5, loc="center right"); ax.set_title("(c) Coverage", fontsize=8.5)
fig.tight_layout(w_pad=0.6)
savefig(fig, "fig_functional")
print("done")
