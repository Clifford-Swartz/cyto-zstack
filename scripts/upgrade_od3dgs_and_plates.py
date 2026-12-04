import sys
import json
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"C:\Users\Black Mamba\.gemini\antigravity\scratch\cyto-zstack")
sys.path.insert(0, str(ROOT))

from src.metrics import compute_cytology_masks, evaluate_stack
from src.solvers import fit_and_pack_od_3dgs

VIEWER_DATA = ROOT / "viewer" / "data"
RESULTS_JSON = ROOT / "results" / "benchmark_results.json"
ARTIFACT_DIR = Path(r"C:\Users\Black Mamba\.gemini\antigravity\brain\7672a9ed-d301-47be-bec4-bc7c08af4352")


def load_ttf(size: int, bold: bool = False):
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\consola.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size=size)
    return ImageFont.load_default()


FONT_TITLE = load_ttf(17, bold=True)
FONT_HDR = load_ttf(13, bold=True)
FONT_SUB = load_ttf(12, bold=False)

# 1. Refresh OD-3DGS on all 4 exported viewer specimens using Hierarchical Continuum + Nuclear Splats!
manifest = json.loads((VIEWER_DATA / "manifest.json").read_text(encoding="utf-8"))
bench_all = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

for spec in manifest:
    slug = spec["slug"]
    spec_dir = VIEWER_DATA / slug
    Z = spec["Z"]
    gt = np.stack([np.array(Image.open(spec_dir / "gt" / f"z_{z:02d}.jpg").convert("RGB")) for z in range(Z)], axis=0)
    masks = compute_cytology_masks(gt)
    obs_idx = spec["obs_indices"]
    held_idx = [z for z in range(Z) if z not in obs_idx]

    budget = 2600 if spec["H"] <= 384 else 3600
    gs_stack, b_odgs, unpacked_splats, odgs_blob = fit_and_pack_od_3dgs(gt, obs_indices=obs_idx, max_splats=budget)
    (spec_dir / "splats.odgs").write_bytes(odgs_blob)
    splat_json = {
        "H": spec["H"], "W": spec["W"], "Z": Z, "dz_um": spec["dz_um"],
        "kappa": 0.92, "sigma0": 0.45,
        "i0": [round(float(x), 2) for x in unpacked_splats["i0"]],
        "M": int(len(unpacked_splats["x"])),
        "odgs_bytes": b_odgs,
        "x": [round(float(x), 2) for x in unpacked_splats["x"]],
        "y": [round(float(y), 2) for y in unpacked_splats["y"]],
        "z": [round(float(z), 3) for z in unpacked_splats["z"]],
        "s": [round(float(s), 3) for s in unpacked_splats["sigma"]],
        "r": [round(float(c), 4) for c in unpacked_splats["od_rgb"][:, 0]],
        "g": [round(float(c), 4) for c in unpacked_splats["od_rgb"][:, 1]],
        "b": [round(float(c), 4) for c in unpacked_splats["od_rgb"][:, 2]],
    }
    (spec_dir / "splats.json").write_text(json.dumps(splat_json), encoding="utf-8")
    for z in range(Z):
        Image.fromarray(gs_stack[z]).save(spec_dir / "od3dgs" / f"z_{z:02d}.jpg", format="JPEG", quality=95, subsampling=0)

    spec["bytes"]["od_3dgs"] = b_odgs
    spec["metrics"]["od_3dgs_heldout"] = evaluate_stack(gt, gs_stack, masks, eval_z_indices=held_idx, dz_um=spec["dz_um"])
    print(f"[{slug}] Upgraded Hierarchical OD-3DGS: {b_odgs/1024:.1f} KB | Held-Out Nucleus PSNR = {spec['metrics']['od_3dgs_heldout']['psnr_nucleus_db']:.2f} dB (Whole = {spec['metrics']['od_3dgs_heldout']['psnr_whole_db']:.2f} dB)")

(VIEWER_DATA / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
bench_all["viewer_specimens"] = manifest
RESULTS_JSON.write_text(json.dumps(bench_all, indent=2), encoding="utf-8")


# 2. Re-render clean TrueType plates & strips (and pick best held-out focal plane near nuclear sharpness peak for BMA!)
def make_comparison_plate(slug: str, z_held: int, out_name: str, crop_size: int = 192):
    spec_dir = VIEWER_DATA / slug
    spec = [m for m in manifest if m["slug"] == slug][0]

    gt = np.array(Image.open(spec_dir / "gt" / f"z_{z_held:02d}.jpg").convert("RGB"))
    hevc = np.array(Image.open(spec_dir / "hevc444" / f"z_{z_held:02d}.jpg").convert("RGB"))
    otf = np.array(Image.open(spec_dir / "sparse_otf" / f"z_{z_held:02d}.jpg").convert("RGB"))
    lin = np.array(Image.open(spec_dir / "sparse_linear" / f"z_{z_held:02d}.jpg").convert("RGB"))
    odgs = np.array(Image.open(spec_dir / "od3dgs" / f"z_{z_held:02d}.jpg").convert("RGB"))
    edof = np.array(Image.open(spec_dir / "edof.jpg").convert("RGB"))

    H, W, _ = gt.shape
    gray = 0.299 * gt[..., 0] + 0.587 * gt[..., 1] + 0.114 * gt[..., 2]
    from scipy import ndimage
    # Pick crop where THIS plane z_held has sharpest dark nuclei!
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    interest = ndimage.uniform_filter((255.0 - gray) * np.sqrt(gx * gx + gy * gy), size=crop_size // 2)
    margin = crop_size // 2 + 4
    sub = interest[margin:H - margin, margin:W - margin]
    cy, cx = np.unravel_index(np.argmax(sub), sub.shape)
    y0, x0 = (cy + margin) - crop_size // 2, (cx + margin) - crop_size // 2

    panels = [
        (f"1. Ground Truth (Plane z={z_held}, {z_held*spec['dz_um']:.1f} µm)", f"Full {spec['Z']}-plane scan ({spec['bytes']['jpeg_q85']/1024:.0f} KB JPEG)", gt),
        (f"2. Full-Stack HEVC 4:4:4 GOP", f"{spec['bytes']['hevc_444']/1024:.1f} KB ({spec['bytes']['jpeg_q85']/spec['bytes']['hevc_444']:.1f}× smaller) · {spec['metrics']['hevc_444']['psnr_nucleus_db']:.1f} dB", hevc),
        (f"3. Vendor 2D EDOF (Flattened)", f"{spec['bytes']['edof_2d']/1024:.1f} KB · Z-Focus Err: {spec['metrics']['edof_2d']['z_peak_mae_um']:.2f} µm (Flat!)", edof),
        (f"4. Sparse ({len(spec['obs_indices'])}/{spec['Z']} scans) + Radial-OTF", f"{spec['bytes']['sparse_hevc_plus_otf']/1024:.1f} KB ({spec['bytes']['jpeg_q85']/spec['bytes']['sparse_hevc_plus_otf']:.1f}×) · Held-out {spec['metrics']['sparse_otf_heldout']['psnr_nucleus_db']:.1f} dB", otf),
        (f"5. Sparse ({len(spec['obs_indices'])}/{spec['Z']} scans) Linear Interp", f"Held-out {spec['metrics']['sparse_linear_heldout']['psnr_nucleus_db']:.1f} dB · Z-Err {spec['metrics']['sparse_linear_heldout']['z_peak_mae_um']:.2f} µm", lin),
        (f"6. Hierarchical OD-3DGS (.odgs)", f"{spec['bytes']['od_3dgs']/1024:.1f} KB ({spec['bytes']['jpeg_q85']/spec['bytes']['od_3dgs']:.1f}×) · Held-out {spec['metrics']['od_3dgs_heldout']['psnr_nucleus_db']:.1f} dB", odgs),
    ]

    tile_px = 350
    hdr_h = 52
    pad = 14
    cols, rows = 3, 2
    title_h = 50
    canvas_w = pad + cols * (tile_px + pad)
    canvas_h = title_h + pad + rows * (tile_px + hdr_h + pad)

    plate = Image.new("RGB", (canvas_w, canvas_h), (11, 14, 20))
    draw = ImageDraw.Draw(plate)
    draw.text(
        (pad, 14),
        f"{spec['title']}  —  Unseen Held-Out Plane z = {z_held} (Scanned Anchors = {spec['obs_indices']})",
        fill=(230, 237, 247),
        font=FONT_TITLE,
    )

    for idx, (lbl1, lbl2, arr) in enumerate(panels):
        r_i, c_i = divmod(idx, cols)
        px0 = pad + c_i * (tile_px + pad)
        py0 = title_h + pad + r_i * (tile_px + hdr_h + pad)
        draw.rectangle([px0 - 1, py0 - 1, px0 + tile_px + 1, py0 + hdr_h + tile_px + 1], outline=(42, 54, 78), fill=(18, 23, 34))
        col1 = (56, 189, 248) if ("Radial-OTF" in lbl1 or "OD-3DGS" in lbl1) else ((251, 113, 133) if "EDOF" in lbl1 else (230, 237, 247))
        draw.text((px0 + 9, py0 + 7), lbl1, fill=col1, font=FONT_HDR)
        draw.text((px0 + 9, py0 + 27), lbl2, fill=(148, 163, 184), font=FONT_SUB)
        crop = Image.fromarray(arr[y0:y0 + crop_size, x0:x0 + crop_size, :]).resize((tile_px, tile_px), Image.Resampling.BICUBIC)
        plate.paste(crop, (px0, py0 + hdr_h))

    plate.save(ARTIFACT_DIR / out_name, format="PNG")
    print(f"Saved polished plate: {out_name}")


def make_through_focus_strip(slug: str, z_list: list, out_name: str, crop_size: int = 180):
    spec_dir = VIEWER_DATA / slug
    spec = [m for m in manifest if m["slug"] == slug][0]

    gt_mid = np.array(Image.open(spec_dir / "gt" / f"z_{spec['Z']//2:02d}.jpg").convert("RGB"))
    H, W, _ = gt_mid.shape
    gray = 0.299 * gt_mid[..., 0] + 0.587 * gt_mid[..., 1] + 0.114 * gt_mid[..., 2]
    from scipy import ndimage
    dark_smooth = ndimage.uniform_filter(255.0 - gray, size=crop_size // 2)
    margin = crop_size // 2 + 4
    sub = dark_smooth[margin:H - margin, margin:W - margin]
    cy, cx = np.unravel_index(np.argmax(sub), sub.shape)
    y0, x0 = (cy + margin) - crop_size // 2, (cx + margin) - crop_size // 2

    edof_crop = Image.fromarray(np.array(Image.open(spec_dir / "edof.jpg").convert("RGB"))[y0:y0 + crop_size, x0:x0 + crop_size])

    cell_px = 195
    left_lbl_w = 215
    top_h = 58
    pad = 8
    cols = len(z_list)
    cw = left_lbl_w + cols * (cell_px + pad) + pad
    ch = top_h + 3 * (cell_px + pad) + pad

    strip = Image.new("RGB", (cw, ch), (11, 14, 20))
    draw = ImageDraw.Draw(strip)
    draw.text((14, 12), f"Through-Focus Z-Roll: {spec['title']}  (● Scanned Anchor vs ○ Unseen Synthesized Plane)", fill=(230, 237, 247), font=FONT_TITLE)

    row_labels = [
        (f"Ground Truth", f"{spec['Z']} scans · {spec['bytes']['jpeg_q85']/1024:.0f} KB JPEG", (230, 237, 247)),
        (f"Sparse + Radial-OTF", f"{len(spec['obs_indices'])} scans · {spec['bytes']['sparse_hevc_plus_otf']/1024:.1f} KB ({spec['bytes']['jpeg_q85']/spec['bytes']['sparse_hevc_plus_otf']:.1f}×)", (56, 189, 248)),
        (f"Vendor 2D EDOF", f"1 flat layer · {spec['metrics']['edof_2d']['z_peak_mae_um']:.1f} µm Z-err", (251, 113, 133)),
    ]
    for r_i, (r1, r2, col) in enumerate(row_labels):
        ry = top_h + r_i * (cell_px + pad) + cell_px // 2 - 18
        draw.text((14, ry), r1, fill=col, font=FONT_HDR)
        draw.text((14, ry + 20), r2, fill=(148, 163, 184), font=FONT_SUB)

    for c_i, z in enumerate(z_list):
        cx0 = left_lbl_w + c_i * (cell_px + pad)
        is_obs = z in spec["obs_indices"]
        tag = f"● z={z} ({z*spec['dz_um']:.1f} µm)" if is_obs else f"○ z={z} ({z*spec['dz_um']:.1f} µm)"
        draw.text((cx0 + 8, 35), tag, fill=(52, 211, 153) if is_obs else (251, 191, 36), font=FONT_HDR)

        gt_z = Image.fromarray(np.array(Image.open(spec_dir / "gt" / f"z_{z:02d}.jpg").convert("RGB"))[y0:y0 + crop_size, x0:x0 + crop_size]).resize((cell_px, cell_px), Image.Resampling.BICUBIC)
        otf_z = Image.fromarray(np.array(Image.open(spec_dir / "sparse_otf" / f"z_{z:02d}.jpg").convert("RGB"))[y0:y0 + crop_size, x0:x0 + crop_size]).resize((cell_px, cell_px), Image.Resampling.BICUBIC)
        ed_z = edof_crop.resize((cell_px, cell_px), Image.Resampling.BICUBIC)

        for r_i, im_cell in enumerate([gt_z, otf_z, ed_z]):
            cy0 = top_h + r_i * (cell_px + pad)
            strip.paste(im_cell, (cx0, cy0))
            border_col = (52, 211, 153) if (r_i == 1 and is_obs) else ((56, 189, 248) if r_i == 1 else (42, 54, 78))
            draw.rectangle([cx0 - 1, cy0 - 1, cx0 + cell_px, cy0 + cell_px], outline=border_col, width=2 if (r_i == 1 and not is_obs) else 1)

    strip.save(ARTIFACT_DIR / out_name, format="PNG")
    print(f"Saved polished strip: {out_name}")


make_comparison_plate("cccid_hsil", z_held=4, out_name="plate_hsil_z3.png", crop_size=180)
make_comparison_plate("isbi_overlap", z_held=10, out_name="plate_isbi_z10.png", crop_size=220)
make_comparison_plate("ucl_bma_nhl", z_held=2, out_name="plate_bma_z7.png", crop_size=220)
make_through_focus_strip("cccid_hsil", z_list=[1, 3, 5, 7, 9], out_name="strip_hsil_zroll.png", crop_size=175)
make_through_focus_strip("isbi_overlap", z_list=[1, 4, 7, 10, 13, 16], out_name="strip_isbi_zroll.png", crop_size=215)
