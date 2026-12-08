# A subset of the NIST SP 800-22 rev.1a statistical tests (written from the specification).
# Each test takes a 0/1 numpy array and returns one or more p-values.
import numpy as np
from scipy.special import gammaincc, erfc
from scipy.stats import norm
from numba import njit

def monobit(e):
    n = e.size; s = abs(int(2*e.sum()) - n) / np.sqrt(n)
    return [erfc(s/np.sqrt(2))]

def block_frequency(e, M=128):
    N = e.size // M; pi = e[:N*M].reshape(N, M).mean(1)
    chi = 4*M*((pi - 0.5)**2).sum()
    return [gammaincc(N/2, chi/2)]

def cusum(e):
    x = 2*e.astype(np.int64) - 1; n = x.size; out = []
    for seq in (x, x[::-1]):
        z = np.abs(np.cumsum(seq)).max()
        k1 = np.arange(int((-n/z + 1)//4), int((n/z - 1)//4) + 1)
        k2 = np.arange(int((-n/z - 3)//4), int((n/z - 1)//4) + 1)
        sq = np.sqrt(n)
        p = 1 - (norm.cdf((4*k1+1)*z/sq) - norm.cdf((4*k1-1)*z/sq)).sum() \
              + (norm.cdf((4*k2+3)*z/sq) - norm.cdf((4*k2+1)*z/sq)).sum()
        out.append(float(p))
    return out

def runs(e):
    n = e.size; pi = e.mean()
    if abs(pi - 0.5) >= 2/np.sqrt(n): return [0.0]
    v = 1 + int((e[1:] != e[:-1]).sum())
    return [erfc(abs(v - 2*n*pi*(1-pi)) / (2*np.sqrt(2*n)*pi*(1-pi)))]

def longest_run(e):
    # n >= 750000: M = 10^4, K = 6, classes <=10, 11, ..., 15, >=16
    M = 10000; N = e.size // M; blocks = e[:N*M].reshape(N, M)
    v = np.zeros(7)
    for b in blocks:
        d = np.diff(np.concatenate([[0], b, [0]]).astype(np.int8))
        st = np.where(d == 1)[0]; en = np.where(d == -1)[0]
        L = (en - st).max() if st.size else 0
        v[min(max(L, 10), 16) - 10] += 1
    pi = np.array([0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727])
    chi = ((v - N*pi)**2 / (N*pi)).sum()
    return [gammaincc(6/2, chi/2)]

@njit(cache=True)
def _rank32(rows):
    """Rank over GF(2) of a 32x32 matrix given as 32 uint32 rows."""
    r = rows.copy(); rank = 0
    for col in range(31, -1, -1):
        bit = np.uint32(1) << np.uint32(col); piv = -1
        for i in range(rank, 32):
            if r[i] & bit: piv = i; break
        if piv < 0: continue
        tmp = r[rank]; r[rank] = r[piv]; r[piv] = tmp
        for i in range(32):
            if i != rank and (r[i] & bit): r[i] ^= r[rank]
        rank += 1
    return rank

def matrix_rank(e):
    N = e.size // 1024; words = np.packbits(e[:N*1024]).view(">u4").astype(np.uint32).reshape(N, 32)
    rk = np.array([_rank32(w) for w in words])
    F32 = (rk == 32).sum(); F31 = (rk == 31).sum(); rest = N - F32 - F31
    pr = np.array([0.2888, 0.5776, 0.1336])
    chi = ((np.array([F32, F31, rest]) - N*pr)**2 / (N*pr)).sum()
    return [float(np.exp(-chi/2))]

def dft(e):
    n = e.size; x = 2*e.astype(float) - 1
    m = np.abs(np.fft.rfft(x))[:n//2]
    T = np.sqrt(np.log(1/0.05)*n); N0 = 0.95*n/2; N1 = (m < T).sum()
    d = (N1 - N0) / np.sqrt(n*0.95*0.05/4)
    return [erfc(abs(d)/np.sqrt(2))]

def universal(e, L=7, Q=1280):
    n = e.size; K = n//L - Q
    v = np.packbits(np.concatenate([np.zeros((n//L, 1), np.uint8), e[:(n//L)*L].reshape(-1, L)], 1), axis=1, bitorder="big")
    blocks = (v[:, 0] >> 0).astype(np.int64)
    T = np.zeros(2**L, np.int64); s = 0.0
    for i in range(Q): T[blocks[i]] = i + 1
    for i in range(Q, Q + K):
        s += np.log2(i + 1 - T[blocks[i]]); T[blocks[i]] = i + 1
    f = s / K; ev, var = 6.1962507, 3.125
    c = 0.7 - 0.8/L + (4 + 32/L) * K**(-3/L) / 15
    sig = c*np.sqrt(var/K)
    return [erfc(abs(f - ev)/(np.sqrt(2)*sig))]

def _psi(e, m):
    if m <= 0: return 0.0
    n = e.size; x = np.concatenate([e, e[:m-1]]).astype(np.int64)
    idx = np.zeros(n, np.int64)
    for j in range(m): idx = (idx << 1) | x[j:j+n]
    c = np.bincount(idx, minlength=2**m)
    return (c.astype(float)**2).sum() * 2**m / n - n

def serial(e, m=16):
    p0, p1, p2 = _psi(e, m), _psi(e, m-1), _psi(e, m-2)
    d1 = p0 - p1; d2 = p0 - 2*p1 + p2
    return [gammaincc(2**(m-2), d1/2), gammaincc(2**(m-3), d2/2)]

def approx_entropy(e, m=10):
    n = e.size
    def phi(m):
        x = np.concatenate([e, e[:m-1]]).astype(np.int64); idx = np.zeros(n, np.int64)
        for j in range(m): idx = (idx << 1) | x[j:j+n]
        c = np.bincount(idx, minlength=2**m) / n; c = c[c > 0]
        return (c*np.log(c)).sum()
    ap = phi(m) - phi(m+1); chi = 2*n*(np.log(2) - ap)
    return [gammaincc(2**(m-1), chi/2)]

TESTS = [("Frequency (monobit)", monobit), ("Block frequency", block_frequency), ("Cumulative sums", cusum),
         ("Runs", runs), ("Longest run of ones", longest_run), ("Binary matrix rank", matrix_rank),
         ("Discrete Fourier transform", dft), ("Maurer's universal", universal),
         ("Approximate entropy", approx_entropy), ("Serial", serial)]
