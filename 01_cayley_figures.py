# Fig. 1: small examples of the graphs used by the cipher.
# (a) Cay(SL(2,F_3), {A,B,C,D}), (b) Cay(SL(2,F_5), {A,B,C,D}), (c) Schreier graph of the Mobius action on P^1(GF(16))
import numpy as np, networkx as nx
from common import *
from graphlib import cayley
from matplotlib.lines import Line2D

GC = [C1, C2, C3, C4]          # one colour per generator A, B, C, D
GN = ["A", "B", "C", "D"]

def draw_cayley(ax, p, key4, layout, node_size, arrows, title, lw=0.7):
    E, look, nbr, _ = cayley(p, key4)
    n = len(E); D = nx.MultiDiGraph(); D.add_nodes_from(range(n))
    for i in range(n):
        for j in range(4): D.add_edge(i, int(nbr[i, j]), g=j)
    U = nx.Graph(); U.add_nodes_from(range(n)); U.add_edges_from((i, int(nbr[i, j])) for i in range(n) for j in range(4))
    pos = layout(U)
    for j in range(4):
        el = [(u, v) for u, v, d in D.edges(data=True) if d["g"] == j and u != v]
        nx.draw_networkx_edges(D, pos, edgelist=el, ax=ax, edge_color=GC[j], width=lw, alpha=0.8,
                               arrows=arrows, arrowsize=5, node_size=node_size, connectionstyle="arc3,rad=0.08")
    ident = int(look[((1*p + 0)*p + 0)*p + 1])
    cols = ["0.15"]*n; cols[ident] = "#E69F00"
    nx.draw_networkx_nodes(U, pos, ax=ax, node_size=node_size, node_color=cols, linewidths=0)
    ax.set_title(title, fontsize=8.5); ax.set_axis_off()

fig, axs = plt.subplots(1, 3, figsize=(W2, 2.6))
draw_cayley(axs[0], 3, (1, 2, 1, 2), lambda G: nx.kamada_kawai_layout(G), 22, True,
            r"(a) Cay(SL(2,$\mathbb{F}_3$)), 24 vertices")
draw_cayley(axs[1], 5, (1, 2, 3, 4), lambda G: nx.spring_layout(G, seed=4, iterations=300), 5, False,
            r"(b) Cay(SL(2,$\mathbb{F}_5$)), 120 vertices", lw=0.35)

# (c) Schreier graph: the four generators acting on the 17 points of P^1(GF(2^4)) by Mobius maps
def gmul(x, y, poly=0x13, deg=4):
    r = 0
    while y:
        if y & 1: r ^= x
        x <<= 1
        if x >> deg: x ^= poly
        y >>= 1
    return r
q = 16; INFq = 16
ginv = {x: next(y for y in range(1, q) if gmul(x, y) == 1) for x in range(1, q)}
G = [np.array([[1, 2], [0, 1]]), np.array([[1, 0], [3, 1]]), np.array([[5, 1], [1, 0]]), np.array([[0, 1], [1, 7]])]
def mob(N, x):
    al, be, ga, de = (int(t) for t in N.ravel())
    if x == INFq: return INFq if ga == 0 else gmul(al, ginv[ga])
    den = gmul(ga, x) ^ de
    return INFq if den == 0 else gmul(gmul(al, x) ^ be, ginv[den])
S = nx.MultiDiGraph(); S.add_nodes_from(range(q+1))
for x in range(q+1):
    for j in range(4): S.add_edge(x, mob(G[j], x), g=j)
pos = nx.circular_layout(range(q+1))
ax = axs[2]
for j in range(4):
    el = [(u, v) for u, v, d in S.edges(data=True) if d["g"] == j and u != v]
    nx.draw_networkx_edges(S, pos, edgelist=el, ax=ax, edge_color=GC[j], width=0.8, arrows=True, arrowsize=6,
                           node_size=150, connectionstyle="arc3,rad=0.12")
nx.draw_networkx_nodes(S, pos, ax=ax, node_size=150, node_color="white", edgecolors="0.2", linewidths=0.6)
nx.draw_networkx_labels(S, pos, ax=ax, labels={x: (r"$\infty$" if x == q else str(x)) for x in range(q+1)}, font_size=6.5,
                        font_family="serif")
ax.set_title(r"(c) Schreier graph on $P^1(\mathrm{GF}(2^4))$", fontsize=8.5); ax.set_axis_off()
h = [Line2D([0], [0], color=GC[j], lw=1.2, label=f"${GN[j]}$") for j in range(4)]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(w_pad=0.5)
savefig(fig, "fig_cayley_examples")
print("done")
