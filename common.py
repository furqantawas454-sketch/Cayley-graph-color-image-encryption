# Common settings: Cayley graph of SL(2, F_p), keyed walk, Mobius S-box over GF(2^8), plot style
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit

P31 = np.int64(2147483647)          # p = 2^31 - 1 (Mersenne prime) used by the cipher

plt.rcParams.update({
 "font.family":"serif","font.serif":["STIXGeneral","DejaVu Serif"],"mathtext.fontset":"stix",
 "font.size":9,"axes.labelsize":10,"axes.titlesize":10,"legend.fontsize":8,
 "xtick.direction":"in","ytick.direction":"in","xtick.top":True,"ytick.right":True,
 "axes.linewidth":0.8,"savefig.dpi":600,"savefig.bbox":"tight","figure.dpi":150})
C1, C2, C3, C4 = "#0072B2", "#D55E00", "#009E73", "#CC79A7"   # Okabe-Ito
W2 = 7.16   # double-column width (inches)
W1 = 3.5    # single-column width

def savefig(fig, name, out="figs/"):
    import os; os.makedirs(out, exist_ok=True)
    fig.savefig(out + name + ".pdf"); fig.savefig(out + name + ".png", dpi=600)
    plt.close(fig)

# ---------------------------------------------------------------- generators
def generators(a, b, c, d, p):
    """The four key-dependent generators of SL(2, F_p), each of determinant 1.
    A = [[1,a],[0,1]], B = [[1,0],[b,1]], C = [[c,1],[-1,0]], D = [[0,-1],[1,d]]."""
    a, b, c, d = (int(t) % p for t in (a, b, c, d))
    G = np.array([[[1, a], [0, 1]],
                  [[1, 0], [b, 1]],
                  [[c, 1], [p-1, 0]],
                  [[0, p-1], [1, d]]], dtype=np.int64)
    return G

def mat_inv(M, p):
    """Inverse of a matrix in SL(2, F_p): [[d,-b],[-c,a]]."""
    return np.array([[M[1,1], (-M[0,1]) % p], [(-M[1,0]) % p, M[0,0]]], dtype=np.int64)

@njit(cache=True)
def mul(M, G, p):
    """2x2 matrix product mod p (entries < 2^31, so products fit in int64)."""
    r00 = (M[0,0]*G[0,0] + M[0,1]*G[1,0]) % p
    r01 = (M[0,0]*G[0,1] + M[0,1]*G[1,1]) % p
    r10 = (M[1,0]*G[0,0] + M[1,1]*G[1,0]) % p
    r11 = (M[1,0]*G[0,1] + M[1,1]*G[1,1]) % p
    out = np.empty((2,2), np.int64)
    out[0,0] = r00; out[0,1] = r01; out[1,0] = r10; out[1,1] = r11
    return out

@njit(cache=True)
def choose(M, t):
    """Step rule of the self-driven walk: the next generator index (0..3) is the top two bits of a
    multiplicative hash of the four entries of the current vertex, mixed with a Weyl counter t*phi (mod 2^64).
    The counter stops the walk from being trapped in a short cycle of the Cayley graph."""
    h = (np.uint64(M[0,0]) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(M[0,1]) * np.uint64(0xC2B2AE3D27D4EB4F)
         + np.uint64(M[1,0]) * np.uint64(0x165667B19E3779F9) + np.uint64(M[1,1]) * np.uint64(0xD6E8FEB86659FD93))
    h ^= np.uint64(t) * np.uint64(0x9E3779B97F4A7C15)
    h ^= h >> np.uint64(31)
    h *= np.uint64(0xBF58476D1CE4E5B9)
    return np.int64(h >> np.uint64(62))

@njit(cache=True)
def out_word(M):
    """32-bit output word: the two diagonal and the two off-diagonal entries are packed into two
    62-bit integers u and v, and the word is the high half of the 64-bit product u*v (mod 2^64),
    folded with u. The product makes the output a non-linear function of the vertex."""
    u = np.uint64((M[0,0] << 31) | M[1,1]) | np.uint64(1)
    v = np.uint64((M[0,1] << 31) | M[1,0])
    r = u * v
    r ^= r >> np.uint64(29)
    return np.int64((r >> np.uint64(32)) ^ (u & np.uint64(0xFFFFFFFF)))

@njit(cache=True)
def walk_words(M0, G, n, burn, p):
    """Self-driven walk on Cay(SL(2,F_p), {A,B,C,D}): M_{t+1} = M_t * G[choose(M_t, t)].
    Returns n 32-bit words after `burn` discarded steps."""
    M = M0.copy()
    for t in range(burn):
        M = mul(M, G[choose(M, t)], p)
    out = np.empty(n, np.uint32)
    for t in range(n):
        M = mul(M, G[choose(M, burn + t)], p)
        out[t] = np.uint32(out_word(M))
    return out

@njit(cache=True)
def walk_vertices(M0, G, n, p):
    """Vertices visited by the self-driven walk (for analysis on small p)."""
    M = M0.copy(); V = np.empty((n, 4), np.int64)
    for t in range(n):
        M = mul(M, G[choose(M, t)], p)
        V[t,0] = M[0,0]; V[t,1] = M[0,1]; V[t,2] = M[1,0]; V[t,3] = M[1,1]
    return V

# ---------------------------------------------------------------- Mobius S-box over GF(2^8)
# GF(2^8) = F_2[x]/(x^8 + x^4 + x^3 + x + 1). The projective line P^1(GF(2^8)) has 257 points:
# the 256 field elements and the point at infinity, stored as 256.
INF = 256

def _gf_tables():
    mul = np.zeros((256, 256), np.int64)
    for x in range(256):
        for y in range(256):
            a, b, r = x, y, 0
            while b:
                if b & 1: r ^= a
                a <<= 1
                if a & 0x100: a ^= 0x11B
                b >>= 1
            mul[x, y] = r
    inv = np.zeros(256, np.int64)
    for x in range(1, 256): inv[x] = int(np.where(mul[x] == 1)[0][0])
    return mul, inv
GF_MUL, GF_INV = _gf_tables()

def gf_matmul(M, N):
    m = GF_MUL
    return np.array([[m[M[0,0],N[0,0]] ^ m[M[0,1],N[1,0]], m[M[0,0],N[0,1]] ^ m[M[0,1],N[1,1]]],
                     [m[M[1,0],N[0,0]] ^ m[M[1,1],N[1,0]], m[M[1,0],N[0,1]] ^ m[M[1,1],N[1,1]]]], dtype=np.int64)

def gf_generators(a, b, c, d):
    """Generators of SL(2, GF(2^8)) (determinant 1; -1 = 1 in characteristic 2), with non-zero a,b,c,d."""
    return [np.array([[1, a], [0, 1]]), np.array([[1, 0], [b, 1]]),
            np.array([[c, 1], [1, 0]]), np.array([[0, 1], [1, d]])]

def mobius(N, x):
    """Action of N = [[al,be],[ga,de]] on P^1(GF(2^8)): x -> (al x + be)/(ga x + de)."""
    al, be, ga, de = int(N[0,0]), int(N[0,1]), int(N[1,0]), int(N[1,1])
    if x == INF:
        return INF if ga == 0 else int(GF_MUL[al, GF_INV[ga]])
    den = int(GF_MUL[ga, x]) ^ de
    if den == 0: return INF
    return int(GF_MUL[int(GF_MUL[al, x]) ^ be, GF_INV[den]])

def mobius_sbox(N):
    """Bijective 8-bit S-box from the Mobius map of N on the projective line. The single point sent to
    infinity is mapped again (cycle walking), so it lands on N(infinity) = al/ga."""
    S = np.empty(256, np.int64)
    for x in range(256):
        y = mobius(N, x)
        while y == INF: y = mobius(N, y)
        S[x] = y
    assert len(set(S.tolist())) == 256
    return S.astype(np.uint8)

def sbox_matrix(words, a, b, c, d, steps=64):
    """Walk of `steps` steps on Cay(SL(2,GF(2^8)), {A,B,C,D}) with key-dependent non-zero entries,
    driven by 2 bits of each keystream word. Extra steps are taken until the lower-left entry is non-zero
    (an affine map would be a weak S-box)."""
    G = gf_generators(*(1 + (int(t) % 255) for t in (a, b, c, d)))
    M = np.eye(2, dtype=np.int64); k = 0
    for t in range(steps):
        M = gf_matmul(M, G[int(words[k]) & 3]); k += 1
    while M[1,0] == 0:
        M = gf_matmul(M, G[int(words[k]) & 3]); k += 1
    return M
