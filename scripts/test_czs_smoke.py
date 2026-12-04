import sys
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(r"C:\Users\Black Mamba\.gemini\antigravity\scratch\cyto-zstack")
sys.path.insert(0, str(ROOT))

from src.dataset import discover_isbi2015_stacks, load_stack_rgb
from src.czs_container import encode_czs, CZSReader, encode_clinical_wsi_jpeg

st_entry = [s for s in discover_isbi2015_stacks() if "frame004" in s["id"]][0]
st = load_stack_rgb(st_entry)

td = Path(tempfile.mkdtemp())
w_res = encode_clinical_wsi_jpeg(st, td / "f4.wsi")
c_res = encode_czs(st, td / "f4.czs")

with CZSReader(td / "f4.czs") as rdr:
    dec = rdr.decode_full_volume()
    _, objs, _ = rdr.load_index()
    bag, b_read = rdr.load_ml_sieved_bag()

nugt = np.array(Image.open(ROOT / "data/isbi2015/extracted/Training_R1_01Dec2014/Training/NucleusGT/frame004_NUGT.png")) > 0
lbl, n_gt = ndimage.label(nugt)

hit_tier12 = 0
hit_ml = 0
for cid in range(1, n_gt + 1):
    ys, xs = np.where(lbl == cid)
    cy, cx = float(ys.mean()), float(xs.mean())
    if (c_res["tile_tiers_map"][ys // 128, xs // 128] > 0).all():
        hit_tier12 += 1
    if any(
        (o["bbox"][0] <= cx <= o["bbox"][0] + o["bbox"][2])
        and (o["bbox"][1] <= cy <= o["bbox"][1] + o["bbox"][3])
        for o in objs
    ):
        hit_ml += 1

mse_all = float(np.mean((st.astype(np.float32) - dec.astype(np.float32)) ** 2))
mse_nuc = float(np.mean((st[:, nugt].astype(np.float32) - dec[:, nugt].astype(np.float32)) ** 2))

print(
    f"Raw MB: {st.nbytes / 1e6:.2f} | Clinical WSI JPEG KB: {w_res['total_bytes'] / 1024:.1f} "
    f"| CZS KB: {c_res['total_bytes'] / 1024:.1f} "
    f"({w_res['total_bytes'] / c_res['total_bytes']:.2f}x vs WSI-JPEG, {st.nbytes / c_res['total_bytes']:.1f}x vs Raw!)"
)
print("Tiers:", c_res["tier_counts"])
print("Bytes:", c_res["tier_bytes"])
print(
    f"GT Nuclei: {n_gt} | In Tier1/2 (0 dropped as glass): {hit_tier12}/{n_gt} | In ML Index: {hit_ml}/{n_gt} "
    f"| PSNR all={10 * np.log10(255**2 / mse_all):.2f} dB, nuc={10 * np.log10(255**2 / mse_nuc):.2f} dB "
    f"| ML bag read KB={b_read / 1024:.1f}, bag shape={bag.shape}"
)
