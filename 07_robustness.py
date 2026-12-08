# Noise and cropping attacks on the Peppers cipher image (updates security.json and saves images)
import numpy as np, json
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from cipher import encrypt, decrypt, KEY
OUT = "out/"; R = json.load(open(OUT+"security.json"))
P = np.array(Image.open("imgs/Peppers_512.png").convert("RGB")); C, salt = encrypt(P, KEY)
def psnr(a, b):
    m = np.mean((a.astype(float)-b.astype(float))**2); return float(10*np.log10(255**2/m)) if m > 0 else float("inf")
rob = {}; outs = {}; rr = np.random.default_rng(3)
def record(k, Cn):
    D = decrypt(Cn, KEY, salt); rob[k] = {"psnr": psnr(P, D), "ssim": float(ssim(P, D, channel_axis=2))}; outs[k] = D; outs[k+"_cipher"] = Cn
for dens in (0.001, 0.005, 0.01, 0.05):
    Cn = C.copy(); m = rr.random(C.shape[:2]) < dens
    Cn[m] = np.where(rr.random((int(m.sum()), 1)) < 0.5, 0, 255); record(f"sp_{dens}", Cn)
for var in (0.0001, 0.0005, 0.001):
    Cn = np.round(np.clip(C/255 + rr.normal(0, np.sqrt(var), C.shape), 0, 1)*255).astype(np.uint8); record(f"gauss_{var}", Cn)
for nm, sl in (("crop_1_16", (slice(0,128), slice(0,128))), ("crop_1_4", (slice(128,384), slice(128,384))), ("crop_1_2", (slice(0,512), slice(0,256)))):
    Cn = C.copy(); Cn[sl] = 0; record(nm, Cn)
R["robustness"] = rob; json.dump(R, open(OUT+"security.json", "w"), indent=1)
np.savez_compressed(OUT+"robust_outputs.npz", **outs); print(json.dumps(rob))
