# Tools for studying the Cayley graph Cay(SL(2,F_p), {A,B,C,D}) for small primes p
import numpy as np
import scipy.sparse as sp
from numba import njit
from common import generators, choose

def sl2_elements(p):
    """All elements of SL(2,F_p) as an (n,4) array (m00,m01,m10,m11) and a code->index lookup table."""
    a, b, c, d = np.meshgrid(*(np.arange(p),)*4, indexing="ij")
    a, b, c, d = a.ravel(), b.ravel(), c.ravel(), d.ravel()
    m = (a*d - b*c) % p == 1
    E = np.stack([a[m], b[m], c[m], d[m]], 1).astype(np.int64)
    look = -np.ones(p**4, np.int64)
    look[((E[:,0]*p + E[:,1])*p + E[:,2])*p + E[:,3]] = np.arange(len(E))
    return E, look

@njit(cache=True)
def right_mult(E, look, G, p):
    """nbr[i, j] = index of E[i] * G[j]."""
    n = E.shape[0]; k = G.shape[0]
    nbr = np.empty((n, k), np.int64)
    for i in range(n):
        for j in range(k):
            g = G[j]
            r00 = (E[i,0]*g[0,0] + E[i,1]*g[1,0]) % p
            r01 = (E[i,0]*g[0,1] + E[i,1]*g[1,1]) % p
            r10 = (E[i,2]*g[0,0] + E[i,3]*g[1,0]) % p
            r11 = (E[i,2]*g[0,1] + E[i,3]*g[1,1]) % p
            nbr[i, j] = look[((r00*p + r01)*p + r10)*p + r11]
    return nbr

def cayley(p, key4):
    """Out-neighbour table for the four generators, and for the generators with their inverses."""
    E, look = sl2_elements(p)
    G = generators(*key4, p)
    Gi = np.array([[[g[1,1], (-g[0,1]) % p], [(-g[1,0]) % p, g[0,0]]] for g in G], dtype=np.int64)
    nbr = right_mult(E, look, G, p)
    nbr_inv = right_mult(E, look, Gi, p)
    return E, look, nbr, nbr_inv

def sym_adjacency(nbr, nbr_inv):
    """Adjacency matrix of the undirected 8-regular Cayley multigraph (S together with S^{-1})."""
    n = nbr.shape[0]; rows = np.repeat(np.arange(n), 8)
    cols = np.concatenate([nbr, nbr_inv], 1).ravel()
    return sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))

def bfs_eccentricity(nbr, nbr_inv, src=0):
    """Eccentricity of a vertex in the undirected Cayley graph (equal to the diameter: Cayley graphs are vertex-transitive)."""
    n = nbr.shape[0]; dist = -np.ones(n, np.int64); dist[src] = 0
    front = np.array([src]); d = 0
    N = np.concatenate([nbr, nbr_inv], 1)
    while front.size:
        nxt = np.unique(N[front].ravel()); nxt = nxt[dist[nxt] < 0]
        d += 1; dist[nxt] = d; front = nxt
    return int(dist.max()), dist

@njit(cache=True)
def functional_map(E, nbr, p):
    """F(M) = M * G[choose(M, 0)]: the walk WITHOUT the Weyl counter, as a map of the vertex set to itself."""
    n = E.shape[0]; F = np.empty(n, np.int64); M = np.empty((2,2), np.int64)
    for i in range(n):
        M[0,0] = E[i,0]; M[0,1] = E[i,1]; M[1,0] = E[i,2]; M[1,1] = E[i,3]
        F[i] = nbr[i, choose(M, 0)]
    return F

@njit(cache=True)
def rho_lengths(F, starts):
    """Tail length and cycle length of the orbit of each start vertex under F."""
    n = F.size; out = np.empty((starts.size, 2), np.int64)
    seen = -np.ones(n, np.int64)
    for s in range(starts.size):
        x = starts[s]; t = 0
        while seen[x] != s:
            seen[x] = s; x = F[x]; t += 1
        # x is the first repeated vertex; find where it was first visited
        y = starts[s]; mu = 0
        while y != x:
            y = F[y]; mu += 1
        lam = t - mu
        out[s, 0] = mu; out[s, 1] = lam
        # reset marks lazily by using the start index as stamp
    return out

def functional_graph_stats(F):
    """Number of components and cyclic vertices of the functional graph of F."""
    n = F.size
    G = sp.csr_matrix((np.ones(n), (np.arange(n), F)), shape=(n, n))
    from scipy.sparse.csgraph import connected_components
    ncomp, lab = connected_components(G, directed=True, connection="weak")
    # cyclic vertices: iterate F n times is too slow; use in-degree peeling
    indeg = np.bincount(F, minlength=n); alive = np.ones(n, bool)
    stack = list(np.where(indeg == 0)[0])
    while stack:
        v = stack.pop(); alive[v] = False; w = F[v]; indeg[w] -= 1
        if indeg[w] == 0: stack.append(w)
    return int(ncomp), int(alive.sum())

@njit(cache=True)
def coverage(E, look, nbr, p, M0idx, T, counter):
    """Number of distinct vertices visited in T steps of the self-driven walk, with or without the counter."""
    n = E.shape[0]; seen = np.zeros(n, np.uint8); x = M0idx; cnt = 0; M = np.empty((2,2), np.int64)
    visits = np.zeros(n, np.int64)
    for t in range(T):
        M[0,0] = E[x,0]; M[0,1] = E[x,1]; M[1,0] = E[x,2]; M[1,1] = E[x,3]
        x = nbr[x, choose(M, t if counter else 0)]
        visits[x] += 1
        if seen[x] == 0:
            seen[x] = 1; cnt += 1
    return cnt, visits
