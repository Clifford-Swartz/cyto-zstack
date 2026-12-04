import sys
import json
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"C:\Users\Black Mamba\.gemini\antigravity\scratch\cyto-zstack")
ARTIFACT_DIR = Path(r"C:\Users\Black Mamba\.gemini\antigravity\brain\7672a9ed-d301-47be-bec4-bc7c08af4352")
VIEWER_DATA = ROOT / "viewer" / "data"


def make_comparison_plate(slug: str, z_held: int, out_name: str, crop_size: int = 192):
    """
    Create a crisp 2x3 visual comparison plate at an UNSEEN held-out Z plane (z_held),
    zoomed 2x into the densest dysplastic/malignant nuclear cluster so chromatin & nuclear
    membrane folds are directly visible to the naked eye!
    """
    spec_dir = VIEWER_DATA / slug
    manifest = json.loads((VIEWER_DATA / "manifest.json").read_text(encoding="utf-8"))
    spec = [m for m in manifest if m["slug"] == slug][0]

    gt = np.array(Image.open(spec_dir / "gt" / f"z_{z_held:02d}.jpg").convert("RGB"))
    hevc = np.array(Image.open(spec_dir / "hevc444" / f"z_{z_held:02d}.jpg").convert("RGB"))
    otf = np.array(Image.open(spec_dir / "sparse_otf" / f"z_{z_held:02d}.jpg").convert("RGB"))
    lin = np.array(Image.open(spec_dir / "sparse_linear" / f"z_{z_held:02d}.jpg").convert("RGB"))
    odgs = np.array(Image.open(spec_dir / "od3dgs" / f"z_{z_held:02d}.jpg").convert("RGB"))
    edof = np.array(Image.open(spec_dir / "edof.jpg").convert("RGB"))

    H, W, _ = gt.shape
    # Center crop on darkest nuclear region
    gray = 0.299 * gt[..., 0] + 0.587 * gt[..., 1] + 0.114 * gt[..., 2]
    from scipy import ndimage
    dark_smooth = ndimage.uniform_filter(255.0 - gray, size=crop_size // 2)
    margin = crop_size // 2 + 4
    sub = dark_smooth[margin:H - margin, margin:W - margin]
    cy, cx = np.unravel_index(np.argmax(sub), sub.shape)
    cy += margin
    cx += margin
    y0, x0 = cy - crop_size // 2, cx - crop_size // 2

    panels = [
        (f"1. Ground Truth (Plane z={z_held}, {z_held*spec['dz_um']:.1f} µm)", f"Full {spec['Z']}-plane scan ({spec['bytes']['jpeg_q85']/1024:.0f} KB JPEG)", gt),
        (f"2. Full-Stack HEVC 4:4:4 GOP", f"{spec['bytes']['hevc_444']/1024:.1f} KB ({spec['bytes']['jpeg_q85']/spec['bytes']['hevc_444']:.1f}x smaller) | {spec['metrics']['hevc_444']['psnr_nucleus_db']:.1f} dB", hevc),
        (f"3. Vendor 2D EDOF (Flattened)", f"{spec['bytes']['edof_2d']/1024:.1f} KB | Z-Focus Err: {spec['metrics']['edof_2d']['z_peak_mae_um']:.2f} µm (Flat!)", edof),
        (f"4. Sparse ({len(spec['obs_indices'])}/{spec['Z']} scans) + Radial-OTF", f"{spec['bytes']['sparse_hevc_plus_otf']/1024:.1f} KB ({spec['bytes']['jpeg_q85']/spec['bytes']['sparse_hevc_plus_otf']:.1f}x) | Held-out {spec['metrics']['sparse_otf_heldout']['psnr_nucleus_db']:.1f} dB", otf),
        (f"5. Sparse ({len(spec['obs_indices'])}/{spec['Z']} scans) Linear Interp", f"Unseen plane ghosting | Held-out {spec['metrics']['sparse_linear_heldout']['psnr_nucleus_db']:.1f} dB", lin),
        (f"6. Continuous OD-3DGS (.odgs)", f"{spec['bytes']['od_3dgs']/1024:.1f} KB ({spec['bytes']['jpeg_q85']/spec['bytes']['od_3dgs']:.1f}x) | Sub-µm 3D Splats", odgs),
    ]

    tile_px = 340
    hdr_h = 48
    pad = 14
    cols, rows = 3, 2
    title_h = 46
    canvas_w = pad + cols * (tile_px + pad)
    canvas_h = title_h + pad + rows * (tile_px + hdr_h + pad)

    plate = Image.new("RGB", (canvas_w, canvas_h), (12, 16, 24))
    draw = ImageDraw.Draw(plate)
    draw.text(
        (pad, 14),
        f"{spec['title']}  —  Held-Out Unseen Plane z = {z_held} (Anchors = {spec['obs_indices']})",
        fill=(230, 237, 247),
    )

    for idx, (lbl1, lbl2, arr) in enumerate(panels):
        r_i, c_i = divmod(idx, cols)
        px0 = pad + c_i * (tile_px + pad)
        py0 = title_h + pad + r_i * (tile_px + hdr_h + pad)
        draw.rectangle([px0 - 1, py0 - 1, px0 + tile_px + 1, py0 + hdr_h + tile_px + 1], outline=(42, 54, 78), fill=(20, 26, 38))
        draw.text((px0 + 8, py0 + 7), lbl1, fill=(56, 189, 248) if "Radial-OTF" in lbl1 or "OD-3DGS" in lbl1 else (230, 237, 247))
        draw.text((px0 + 8, py0 + 25), lbl2, fill=(148, 163, 184))

        crop = Image.fromarray(arr[y0:y0 + crop_size, x0:x0 + crop_size, :]).resize((tile_px, tile_px), Image.Resampling.NEAREST)
        plate.paste(crop, (px0, py0 + hdr_h))

    out_path = ARTIFACT_DIR / out_name
    plate.save(out_path, format="PNG")
    print(f"Saved visual plate: {out_path}")


def make_through_focus_strip(slug: str, z_list: list, out_name: str, crop_size: int = 160):
    """
    Build a through-focus Z-roll strip (top row = Ground Truth, middle = 3-Plane Radial-OTF Physics, bottom = 2D EDOF)
    showing how focal structures roll cleanly in and out of focus across Z while EDOF stays frozen!
    """
    spec_dir = VIEWER_DATA / slug
    manifest = json.loads((VIEWER_DATA / "manifest.json").read_text(encoding="utf-8"))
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

    cell_px = 185
    left_lbl_w = 185
    top_h = 54
    pad = 8
    cols = len(z_list)
    cw = left_lbl_w + cols * (cell_px + pad) + pad
    ch = top_h + 3 * (cell_px + pad) + pad

    strip = Image.new("RGB", (cw, ch), (12, 16, 24))
    draw = ImageDraw.Draw(strip)
    draw.text((14, 12), f"Through-Focus Z-Roll Strip: {spec['title']} (Green [●] = Scanned Anchor, Amber [○] = Synthesized)", fill=(230, 237, 247))

    row_labels = [
        f"Ground Truth\n({spec['Z']} scans, {spec['bytes']['jpeg_q85']/1024:.0f} KB)",
        f"Sparse + Radial-OTF\n({len(spec['obs_indices'])} scans, {spec['bytes']['sparse_hevc_plus_otf']/1024:.1f} KB)",
        f"Vendor 2D EDOF\n(Frozen flat 2D!)",
    ]
    for r_i, rlbl in enumerate(row_labels):
        ry = top_h + r_i * (cell_px + pad) + cell_px // 2 - 16
        draw.text((14, ry), rlbl, fill=(56, 189, 248) if r_i == 1 else ((251, 113, 133) if r_i == 2 else (230, 237, 247)))

    for c_i, z in enumerate(z_list):
        cx0 = left_lbl_w + c_i * (cell_px + pad)
        is_obs = z in spec["obs_indices"]
        tag = f"● z={z} ({z*spec['dz_um']:.1f}µm)" if is_obs else f"○ z={z} ({z*spec['dz_um']:.1f}µm)"
        draw.text((cx0 + 8, 34), tag, fill=(52, 211, 153) if is_obs else (251, 191, 36))

        gt_z = Image.fromarray(np.array(Image.open(spec_dir / "gt" / f"z_{z:02d}.jpg").convert("RGB"))[y0:y0 + crop_size, x0:x0 + crop_size]).resize((cell_px, cell_px), Image.Resampling.BILINEAR)
        otf_z = Image.fromarray(np.array(Image.open(spec_dir / "sparse_otf" / f"z_{z:02d}.jpg").convert("RGB"))[y0:y0 + crop_size, x0:x0 + crop_size]).resize((cell_px, cell_px), Image.Resampling.BILINEAR)
        ed_z = edof_crop.resize((cell_px, cell_px), Image.Resampling.BILINEAR)

        for r_i, im_cell in enumerate([gt_z, otf_z, ed_z]):
            cy0 = top_h + r_i * (cell_px + pad)
            strip.paste(im_cell, (cx0, cy0))
            border_col = (52, 211, 153) if (r_i == 1 and is_obs) else ((56, 189, 248) if r_i == 1 else (42, 54, 78))
            draw.rectangle([cx0 - 1, cy0 - 1, cx0 + cell_px, cy0 + cell_px], outline=border_col)

    out_path = ARTIFACT_DIR / out_name
    strip.save(out_path, format="PNG")
    print(f"Saved through-focus strip: {out_path}")


if __name__ == "__main__":
    make_comparison_plate("cccid_hsil", z_held=3, out_name="plate_hsil_z3.png", crop_size=180)
    make_comparison_plate("isbi_overlap", z_held=10, out_name="plate_isbi_z10.png", crop_size=220)
    make_comparison_plate("ucl_bma_nhl", z_held=7, out_name="plate_bma_z7.png", crop_size=220)
    make_through_focus_strip("cccid_hsil", z_list=[1, 3, 5, 7, 9], out_name="strip_hsil_zroll.png", crop_size=170)
    make_through_focus_strip("isbi_overlap", z_list=[1, 4, 7, 10, 13, 16], out_name="strip_isbi_zroll.png", crop_size=210)
