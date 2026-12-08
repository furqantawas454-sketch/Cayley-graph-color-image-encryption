# Proposed colour image cipher: keyed salt, self-driven walk on the Cayley graph of SL(2, F_p),
# Fisher-Yates walk on the transposition Cayley graph of S_N (global cross-channel permutation),
# key-dependent Mobius S-box over GF(2^8), and two-pass cross-channel diffusion.
import numpy as np, hashlib, struct
from numba import njit
from common import P31, generators, walk_words, mul, sbox_matrix, mobius_sbox

# Secret key: generator parameters (a, b, c, d) and start-vertex parameters (u, v, w, z), each in [1, p-1].
KEY = (1234567891, 987654321, 1597534562, 741852963, 1928374655, 1029384756, 564738291, 2010203040)

def key_bytes(key):
    return struct.pack("<8Q", *key)

def make_salt(img, key):
    """256-bit keyed salt: SHA-256(secret key || image size || image bytes). Sent with the cipher image."""
    h = hashlib.sha256(); h.update(key_bytes(key)); h.update(struct.pack("<3I", *img.shape)); h.update(img.tobytes())
    return np.frombuffer(h.digest(), dtype=np.uint8).copy()

def session_key(key, salt):
    """Mix the 256-bit salt into the eight key integers (mod p, never 0)."""
    p = int(P31); t = [int.from_bytes(salt[4*i:4*i+4].tobytes(), "little") for i in range(8)]
    k = [((int(key[i]) + t[i]) % (p - 1)) + 1 for i in range(8)]
    return k

def start_vertex(u, v, w, z, p=int(P31)):
    """Start vertex M0 = A(u) B(v) C(w) D(z), an element of SL(2, F_p)."""
    G = generators(u, v, w, z, p)
    M = np.eye(2, dtype=np.int64)
    for j in range(4): M = mul(M, G[j], P31)
    return M

@njit(cache=True)
def fy_permutation(words, N):
    """Fisher-Yates shuffle read as a walk of N-1 steps on the Cayley graph Cay(S_N, T) of the
    symmetric group with transposition generators: step i applies the transposition (i, j_i).
    j_i is drawn from 64 bits (two words), so the modulo bias is below 2^-40."""
    perm = np.arange(N)
    k = 0
    for i in range(N-1, 0, -1):
        r = (np.uint64(words[k]) << np.uint64(32)) | np.uint64(words[k+1]); k += 2
        j = np.int64(r % np.uint64(i+1))
        tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp
    return perm

def schedule(key, salt, L, burn=1000):
    k = session_key(key, salt)
    G = generators(k[0], k[1], k[2], k[3], int(P31))
    M0 = start_vertex(k[4], k[5], k[6], k[7])
    nw = 2*L + L//2 + 1 + 300                       # permutation + two diffusion keystreams + S-box walk
    w = walk_words(M0, G, nw, burn, P31)
    perm = fy_permutation(w[:2*L], L)
    kb = w[2*L:2*L + L//2 + 1].view(np.uint8)       # 4 bytes per word
    k1 = kb[:L].copy(); k2 = kb[L:2*L].copy()
    S = mobius_sbox(sbox_matrix(w[-300:], k[0], k[1], k[2], k[3]))
    Si = np.empty(256, np.uint8); Si[S] = np.arange(256, dtype=np.uint8)
    return perm, k1, k2, S, Si

@njit(cache=True)
def diffuse(v, k1, k2, S, iv):
    """Two-pass diffusion over the joint R,G,B byte stream.
    forward : c_i = S[v_i xor k1_i xor c_{i-1}] + c_{i-2}   (mod 256)
    backward: d_i = S[c_i xor k2_i xor d_{i+1}] + d_{i+2}   (mod 256)"""
    L = v.size
    c = np.empty(L, np.uint8); d = np.empty(L, np.uint8)
    p1, p2 = np.int64(iv[0]), np.int64(iv[1])
    for i in range(L):
        c[i] = (np.int64(S[np.int64(v[i]) ^ np.int64(k1[i]) ^ p1]) + p2) & 255
        p2 = p1; p1 = np.int64(c[i])
    n1, n2 = np.int64(iv[2]), np.int64(iv[3])
    for i in range(L-1, -1, -1):
        d[i] = (np.int64(S[np.int64(c[i]) ^ np.int64(k2[i]) ^ n1]) + n2) & 255
        n2 = n1; n1 = np.int64(d[i])
    return d

@njit(cache=True)
def undiffuse(d, k1, k2, Si, iv):
    L = d.size
    c = np.empty(L, np.uint8); v = np.empty(L, np.uint8)
    for i in range(L):
        n1 = np.int64(iv[2]) if i == L-1 else np.int64(d[i+1])
        if i == L-1: n2 = np.int64(iv[3])
        elif i == L-2: n2 = np.int64(iv[2])
        else: n2 = np.int64(d[i+2])
        c[i] = np.int64(Si[(np.int64(d[i]) - n2) & 255]) ^ np.int64(k2[i]) ^ n1
    for i in range(L):
        p1 = np.int64(iv[0]) if i == 0 else np.int64(c[i-1])
        if i == 0: p2 = np.int64(iv[1])
        elif i == 1: p2 = np.int64(iv[0])
        else: p2 = np.int64(c[i-2])
        v[i] = np.int64(Si[(np.int64(c[i]) - p2) & 255]) ^ np.int64(k1[i]) ^ p1
    return v

def encrypt(img, key, salt=None):
    """img: uint8 array H x W x 3. Returns (cipher image, salt)."""
    if salt is None: salt = make_salt(img, key)
    L = img.size
    perm, k1, k2, S, Si = schedule(key, salt, L)
    v = img.reshape(-1)[perm]                # one permutation over R, G and B together
    d = diffuse(v, k1, k2, S, salt[28:32].astype(np.int64))
    return d.reshape(img.shape), salt

def decrypt(cimg, key, salt):
    L = cimg.size
    perm, k1, k2, S, Si = schedule(key, salt, L)
    v = undiffuse(cimg.reshape(-1), k1, k2, Si, salt[28:32].astype(np.int64))
    out = np.empty(L, np.uint8); out[perm] = v
    return out.reshape(cimg.shape)

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    im = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    c, s = encrypt(im, KEY); assert (decrypt(c, KEY, s) == im).all(); print("round trip ok")
