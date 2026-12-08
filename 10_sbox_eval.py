# Cryptographic evaluation of the key-dependent Mobius S-box over GF(2^8): nonlinearity, SAC, BIC, LP and DP,
# for the S-box of Peppers and averaged over 1000 random keys and salts
import numpy as np, json
from PIL import Image
from cipher import schedule, make_salt, KEY

def walsh_all(S):
    """Walsh spectra of all 255 non-zero component functions b.S (rows) and of the 8 output bits."""
    S = np.asarray(S, np.int64); x = np.arange(256)
    par = np.array([[bin(v).count("1") & 1 for v in range(256)]])
    dot = lambda m, v: np.array([bin(int(t)).count("1") & 1 for t in (m & v)])
    H = np.array([[1]]);
    for _ in range(8): H = np.block([[H, H], [H, -H]])
    comps = np.array([dot(b, S) for b in range(1, 256)])        # 255 x 256 boolean functions
    return H @ (1 - 2*comps).T                                    # 256 x 255 Walsh values

def metrics(S):
    S = np.asarray(S, np.int64)
    W = walsh_all(S)                                              # columns: b = 1..255
    nl_comp = 128 - np.abs(W).max(axis=0)//2
    bit_cols = [(1 << i) - 1 for i in range(8)]                   # b = 2^i -> column 2^i - 1
    NL = nl_comp[bit_cols]
    LP = np.abs(W[1:, :]).max()/2/256                             # exclude a = 0
    sac = np.zeros((8, 8))
    for j in range(8):
        d = S ^ S[np.arange(256) ^ (1 << j)]
        for i in range(8): sac[j, i] = np.mean((d >> i) & 1)
    pair_cols = [((1 << i) | (1 << k)) - 1 for i in range(8) for k in range(i+1, 8)]
    BICNL = nl_comp[pair_cols]
    # BIC-SAC
    bs = []
    for j in range(8):
        d = S ^ S[np.arange(256) ^ (1 << j)]
        for i in range(8):
            for k in range(i+1, 8):
                bs.append(np.mean(((d >> i) ^ (d >> k)) & 1))
    dp = 0
    for dx in range(1, 256):
        dp = max(dp, np.bincount(S ^ S[np.arange(256) ^ dx], minlength=256).max())
    return {"NL_min": int(NL.min()), "NL_max": int(NL.max()), "NL_avg": float(NL.mean()),
            "SAC_avg": float(sac.mean()), "SAC_min": float(sac.min()), "SAC_max": float(sac.max()),
            "BIC_NL": float(BICNL.mean()), "BIC_SAC": float(np.mean(bs)), "LP": float(LP), "DP": float(dp/256)}

P = np.array(Image.open("imgs/Peppers_512.png").convert("RGB"))
salt = make_salt(P, KEY); S0 = schedule(KEY, salt, P.size)[3]          # the S-box actually used for Peppers
res = {"peppers": metrics(S0), "sbox_peppers": S0.tolist()}
from common import sbox_matrix
# AES S-box for reference (same metric code)
def aes_sbox():
    from common import GF_INV
    S = []
    for x in range(256):
        b = int(GF_INV[x]) if x else 0; r = b
        for k in range(1, 5): r ^= ((b << k) | (b >> (8-k))) & 0xFF
        S.append(r ^ 0x63)
    return np.array(S)
res["aes"] = metrics(aes_sbox())
rng = np.random.default_rng(2026); runs = []
S_set = set()
for t in range(1000):
    K = tuple(int(v) for v in rng.integers(1, 2**31 - 1, 8))
    s = rng.integers(0, 256, 32, dtype=np.uint8)
    Sx = schedule(K, s, 3)[3]; S_set.add(Sx.tobytes()); runs.append(metrics(Sx))
agg = {}
for k in runs[0]:
    v = np.array([r[k] for r in runs]); agg[k] = {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "max": float(v.max())}
res["over_1000_keys"] = agg; res["distinct_sboxes_in_1000"] = len(S_set)
json.dump(res, open("out/sbox.json", "w"), indent=1)
print(json.dumps({"peppers": res["peppers"], "agg": agg}, indent=1))
