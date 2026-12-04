"""
registration.py — Pre-Wipe Macro Dot Extraction & Rotation-Safe Homography/Similarity Registration

Solves Section 2 Gotcha ('ThinPrep Rotational Symmetry'):
  1. Extracts cytotech Sharpie / wax-pencil dotting-pen coordinates from pre-wipe macro photos.
  2. Digitally inpaints the ink marks on the registration template so missing ink on the post-wipe
     40x scan does not corrupt cross-correlation.
  3. Locks full 360-degree rotation + scale + translation on internal cellular-clump constellations
     (plus coverslip edges when visible), mapping pre-wipe ink dots onto post-wipe 40x WSI coordinates
     even when a circular ThinPrep slide is rotated arbitrarily or loaded 180 degrees flipped.
"""

import math
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage, optimize


def extract_and_inpaint_macro_dots(macro_rgb: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
    """
    Locate cytotech pen dots / ink circles (black, blue, green, or red Sharpie on glass)
    in a pre-wipe macro photo, return their centroids/radii in macro pixel coordinates,
    and return a dot-inpainted copy of the macro image for clean registration against wiped WSI.
    """
    H, W, _ = macro_rgb.shape
    arr = macro_rgb.astype(np.float32)
    bg = np.percentile(arr.reshape(-1, 3), 92.0, axis=0)

    # Ink marks are either broadband opaque black (max RGB < 55) or vivid saturated pen dye (chroma > 55)
    max_rgb = arr.max(axis=-1)
    min_rgb = arr.min(axis=-1)
    chroma = max_rgb - min_rgb

    # Distinguish sharp vivid/opaque marker ink from soft biological Pap/Giemsa stain
    is_opaque_black = max_rgb < 62.0
    is_vivid_marker = (chroma > 60.0) & (min_rgb < 120.0)
    ink_mask = is_opaque_black | is_vivid_marker
    # Remove isolated 1-px sensor noise without breaking diagonal 3-4 px rotated ring strokes,
    # then close <=8 px pen-lift gaps so broken 'C'-shaped cytotech circles still fill to lesion center!
    ink_mask = ndimage.binary_opening(ink_mask, structure=np.ones((2, 2)))
    ink_mask = ndimage.binary_closing(ink_mask, structure=np.ones((9, 9)))

    lbl, n_c = ndimage.label(ink_mask)
    dots = []
    clean_mask = np.zeros((H, W), dtype=bool)

    for cid, sl in enumerate(ndimage.find_objects(lbl), start=1):
        if sl is None:
            continue
        ys, xs = sl
        sub = lbl[ys, xs] == cid
        area = int(sub.sum())
        if area < 12:
            continue
        # Handle both solid dots AND hollow ink circles (centroid of bounding ring = target lesion center!)
        filled = ndimage.binary_fill_holes(sub)
        fy, fx = np.where(filled)
        cy = float(ys.start + fy.mean())
        cx = float(xs.start + fx.mean())
        rad = float(math.sqrt(filled.sum() / math.pi))
        dots.append({
            "macro_cx": round(cx, 2),
            "macro_cy": round(cy, 2),
            "macro_radius_px": round(rad, 2),
            "ink_area_px": area,
        })
        clean_mask[ys, xs] |= sub

    inpainted = macro_rgb.copy()
    if clean_mask.any():
        dil = ndimage.binary_dilation(clean_mask, iterations=4)
        for c in range(3):
            inpainted[..., c][dil] = int(round(bg[c]))

    return inpainted, dots


def _to_isotropic_square(rgb: np.ndarray, work_size: int = 256) -> Tuple[np.ndarray, Dict]:
    """
    Fit an arbitrary-aspect-ratio RGB image isotropically into a centered (work_size x work_size)
    canvas so 1 px in X == 1 px in Y (preserving rigid SO(2) geometry across all 360 degrees
    even when macro photos and rectangular WSIs have different aspect ratios).
    """
    H, W, _ = rgb.shape
    scale = work_size / float(max(H, W))
    nh = max(4, int(round(H * scale)))
    nw = max(4, int(round(W * scale)))
    bg = np.percentile(rgb.reshape(-1, 3), 92.0, axis=0).astype(np.uint8)
    canvas = np.broadcast_to(bg[None, None, :], (work_size, work_size, 3)).copy()
    resized = np.array(Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.uint8)
    pad_y = (work_size - nh) // 2
    pad_x = (work_size - nw) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, {"iso_scale": scale, "pad_y": pad_y, "pad_x": pad_x, "orig_h": H, "orig_w": W}


def _cellular_constellation_feature(rgb: np.ndarray, work_size: int = 256) -> Tuple[np.ndarray, Dict]:
    """
    Convert an overview/macro RGB image into a zero-mean, illumination-invariant
    high-pass cellular-clump density map (work_size x work_size) whose internal constellation
    breaks circular ThinPrep symmetry across all 360 degrees.
    """
    sq_rgb, iso_meta = _to_isotropic_square(rgb, work_size=work_size)
    gray = np.array(Image.fromarray(sq_rgb).convert("L"), dtype=np.float32)
    # Optical absorbance above local slowly-varying illumination envelope
    envelope = ndimage.gaussian_filter(gray, sigma=20.0)
    absorbance = np.maximum(0.0, envelope - gray)
    # Radial apodization window (zeroes square corners so rectangular FOV edges never create 90-deg lock bias!)
    yy, xx = np.ogrid[:work_size, :work_size]
    cy, cx = (work_size - 1) * 0.5, (work_size - 1) * 0.5
    r_norm = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / (0.48 * work_size)
    radial_win = np.where(r_norm < 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(r_norm, 0.0, 1.0))), 0.0).astype(np.float32)
    feat = ndimage.gaussian_filter(absorbance, sigma=1.3) * radial_win
    std = float(feat.std())
    return (feat - float(feat.mean())) / max(std, 1e-5), iso_meta


def _warp_similarity(img: np.ndarray, theta_deg: float, scale: float, dy: float, dx: float) -> np.ndarray:
    """Warp 2D array by similarity transform around image center: macro -> target."""
    H, W = img.shape
    cy, cx = (H - 1) * 0.5, (W - 1) * 0.5
    rad = math.radians(theta_deg)
    cos_t = math.cos(rad) / max(scale, 1e-4)
    sin_t = math.sin(rad) / max(scale, 1e-4)
    # Inverse mapping from target coords (y, x) back to source macro coords
    mat = np.array([[cos_t, sin_t], [-sin_t, cos_t]], dtype=np.float32)
    center = np.array([cy, cx], dtype=np.float32)
    shifted_target = center + np.array([dy, dx], dtype=np.float32)
    offset = center - mat @ shifted_target
    return ndimage.affine_transform(img, mat, offset=offset, order=1, mode="constant", cval=0.0)


def _fft_best_translation(fixed: np.ndarray, moving_rot: np.ndarray) -> Tuple[float, float, float]:
    """2D FFT phase/cross-correlation returning (best_dy, best_dx, ncc_score)."""
    H, W = fixed.shape
    f_fix = np.fft.rfft2(fixed)
    f_mov = np.fft.rfft2(moving_rot)
    cc = np.fft.irfft2(f_fix * np.conj(f_mov), s=(H, W))
    idx = int(np.argmax(cc))
    py, px = divmod(idx, W)
    dy = float(py - H if py > H // 2 else py)
    dx = float(px - W if px > W // 2 else px)
    denom = float(np.linalg.norm(fixed) * np.linalg.norm(moving_rot)) + 1e-6
    score = float(cc[py, px]) / denom
    return dy, dx, score


def register_prewipe_dots_to_wsi(
    prewipe_macro_rgb: np.ndarray,
    postwipe_wsi_overview_rgb: np.ndarray,
    wsi_full_shape_hw: Tuple[int, int],
    work_size: int = 256,
) -> Dict:
    """
    Full 'Snap, Wipe, Scan' coordinate mapper:
      1. Extracts ink dots from `prewipe_macro_rgb` and inpaints them out.
      2. Sweeps full 360-degree rotation + scale via FFT correlation on the internal cellular
         clump constellation (handles arbitrary slide rotation AND 180-degree inverted loading
         even on circular ThinPrep deposits!).
      3. Refines (theta, scale, dy, dx) with sub-pixel Powell optimization.
      4. Projects every pre-wipe ink dot to exact 40x WSI pixel coordinates (wsi_x, wsi_y).
    """
    inpainted_macro, dots = extract_and_inpaint_macro_dots(prewipe_macro_rgb)
    f_wsi, wsi_iso = _cellular_constellation_feature(postwipe_wsi_overview_rgb, work_size=work_size)
    f_mac, mac_iso = _cellular_constellation_feature(inpainted_macro, work_size=work_size)

    best = (-1e9, 0.0, 1.0, 0.0, 0.0, False)
    # Coarse global sweep across all 360 degrees (every 5 deg), scale [0.85 .. 1.18], plus mirror check
    for mirrored in (False, True):
        src_feat = f_mac[:, ::-1] if mirrored else f_mac
        for scale in (0.86, 0.94, 1.0, 1.06, 1.14):
            for ang in range(0, 360, 5):
                warped = _warp_similarity(src_feat, float(ang), scale, 0.0, 0.0)
                dy, dx, sc = _fft_best_translation(f_wsi, warped)
                if sc > best[0]:
                    best = (sc, float(ang), float(scale), dy, dx, mirrored)

    # Fine 1-degree sweep around coarse winner
    _, c_ang, c_sc, _, _, is_mirrored = best
    src_feat_best = f_mac[:, ::-1] if is_mirrored else f_mac
    for scale in np.linspace(c_sc * 0.94, c_sc * 1.06, 5):
        for ang in np.linspace(c_ang - 5.0, c_ang + 5.0, 11):
            warped = _warp_similarity(src_feat_best, float(ang), float(scale), 0.0, 0.0)
            dy, dx, sc = _fft_best_translation(f_wsi, warped)
            if sc > best[0]:
                best = (sc, float(ang), float(scale), dy, dx, is_mirrored)

    # Sub-pixel continuous refinement via Powell
    def _loss(params):
        ang, sc, dy, dx = params
        if sc < 0.6 or sc > 1.6:
            return 10.0
        w_img = _warp_similarity(src_feat_best, float(ang), float(sc), float(dy), float(dx))
        nrm = float(np.linalg.norm(f_wsi) * np.linalg.norm(w_img)) + 1e-6
        return -float(np.sum(f_wsi * w_img)) / nrm

    opt_res = optimize.minimize(
        _loss,
        x0=np.array([best[1], best[2], best[3], best[4]], dtype=np.float64),
        method="Powell",
        options={"maxiter": 160, "ftol": 1e-6},
    )
    est_ang, est_scale, est_dy, est_dx = [float(v) for v in opt_res.x]
    ncc_final = float(-opt_res.fun)

    # Forward transform pre-wipe macro coordinates -> isotropic work_size -> overview -> full 40x WSI coordinates
    wsi_H, wsi_W = wsi_full_shape_hw
    ov_to_40x_y = wsi_H / float(wsi_iso["orig_h"])
    ov_to_40x_x = wsi_W / float(wsi_iso["orig_w"])
    center_w = (work_size - 1) * 0.5
    rad = math.radians(est_ang)
    R_fwd = est_scale * np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]], dtype=np.float64)

    mapped_dots = []
    for d in dots:
        # Macro pixel -> isotropic work_size coordinates
        wy = mac_iso["pad_y"] + d["macro_cy"] * mac_iso["iso_scale"]
        wx = mac_iso["pad_x"] + d["macro_cx"] * mac_iso["iso_scale"]
        if is_mirrored:
            wx = (work_size - 1) - wx
        vec = np.array([wy - center_w, wx - center_w], dtype=np.float64)
        ty_w, tx_w = (R_fwd @ vec) + np.array([center_w + est_dy, center_w + est_dx], dtype=np.float64)

        # Isotropic work_size -> overview pixel -> full 40x WSI pixel
        ov_y = (ty_w - wsi_iso["pad_y"]) / wsi_iso["iso_scale"]
        ov_x = (tx_w - wsi_iso["pad_x"]) / wsi_iso["iso_scale"]
        wsi_y = float(ov_y * ov_to_40x_y)
        wsi_x = float(ov_x * ov_to_40x_x)
        wsi_rad = float(
            d["macro_radius_px"] * mac_iso["iso_scale"] * est_scale / wsi_iso["iso_scale"] * 0.5 * (ov_to_40x_x + ov_to_40x_y)
        )
        mapped_dots.append({
            **d,
            "wsi_40x_cx": round(wsi_x, 1),
            "wsi_40x_cy": round(wsi_y, 1),
            "wsi_40x_radius_px": round(wsi_rad, 1),
        })

    return {
        "theta_deg": round(est_ang % 360.0, 3),
        "scale": round(est_scale, 4),
        "mirrored": bool(is_mirrored),
        "shift_work_yx": [round(est_dy, 3), round(est_dx, 3)],
        "ncc_confidence": round(ncc_final, 4),
        "mapped_dots": mapped_dots,
    }
