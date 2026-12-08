# Quick check (about 1 minute): encrypt and decrypt Peppers 512x512, verify lossless decryption,
# and print entropy, adjacent-pixel correlation and one NPCR/UACI value.
import numpy as np, time
from PIL import Image
from cipher import encrypt, decrypt, KEY

P = np.array(Image.open("imgs/Peppers_512.png").convert("RGB"))
encrypt(P[:16, :16], KEY)                                   # compile numba functions once
t = time.perf_counter(); C, salt = encrypt(P, KEY); te = time.perf_counter() - t
D = decrypt(C, KEY, salt)
print("Lossless decryption :", np.array_equal(P, D))
print(f"Encryption time     : {te:.4f} s")
h = np.bincount(C.ravel(), minlength=256) / C.size
print(f"Cipher entropy      : {-(h[h > 0] * np.log2(h[h > 0])).sum():.4f}")
for ch, name in enumerate("RGB"):
    g = C[..., ch].astype(float)
    print(f"Corr. horizontal {name}  : {np.corrcoef(g[:, :-1].ravel(), g[:, 1:].ravel())[0, 1]:+.4f}")
P2 = P.copy(); P2[100, 200, 0] ^= 1                          # change one colour value by one level
C2, _ = encrypt(P2, KEY)
print(f"NPCR / UACI (%)     : {100 * np.mean(C != C2):.4f} / {100 * np.mean(np.abs(C.astype(int) - C2.astype(int))) / 255:.4f}")
