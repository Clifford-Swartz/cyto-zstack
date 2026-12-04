import numpy as np
from scipy import ndimage


def estimate_background_i0(stack_rgb: np.ndarray, percentile: float = 98.0) -> np.ndarray:
    """
    Estimate blank-glass illumination I0 (3,) from bright background pixels across the stack.
    stack_rgb: (Z, H, W, 3) uint8 or float32 in [0, 255].
    """
    flat = stack_rgb.reshape(-1, 3).astype(np.float32)
    i0 = np.percentile(flat, percentile, axis=0)
    return np.clip(i0, 180.0, 255.0)


def rgb_to_od(img_rgb: np.ndarray, i0: np.ndarray) -> np.ndarray:
    """Beer-Lambert Optical Density D = -ln(I / I0), linear in chromophore concentration."""
    arr = np.clip(img_rgb.astype(np.float32), 1.0, 255.0)
    ratio = np.clip(arr / i0.reshape((1,) * (arr.ndim - 1) + (3,)), 1e-3, 1.5)
    return -np.log(ratio)


def od_to_rgb(od: np.ndarray, i0: np.ndarray) -> np.ndarray:
    """Inverse Beer-Lambert I = I0 * exp(-D), returned as float32 in [0, 255]."""
    rgb = i0.reshape((1,) * (od.ndim - 1) + (3,)) * np.exp(-od)
    return np.clip(rgb, 0.0, 255.0)


def compute_cytology_masks(gt_stack_rgb: np.ndarray):
    """
    Build diagnostic masks from ground-truth Z-stack (Z, H, W, 3) in [0, 255]:
      - cell_mask (H, W): pixels containing cytoplasm or nuclei (max OD across Z > 0.12)
      - nucleus_mask (H, W): dark stained chromatin / nuclear membranes (top dark staining + high OD)
      - z_best_map (H, W): ground-truth focal plane index z* where each pixel has maximum local Tenengrad sharpness
    """
    i0 = estimate_background_i0(gt_stack_rgb)
    od = rgb_to_od(gt_stack_rgb, i0)  # (Z, H, W, 3)
    od_gray = od.mean(axis=-1)        # (Z, H, W)
    max_od = od_gray.max(axis=0)      # (H, W)

    # Cell cluster mask (anything meaningfully absorbing light vs bare glass)
    cell_mask = max_od > 0.12
    cell_mask = ndimage.binary_dilation(cell_mask, iterations=2)

    # Nucleus / dense chromatin mask: adaptive threshold on high optical density
    if cell_mask.sum() > 100:
        nuc_thresh = max(0.32, float(np.percentile(max_od[cell_mask], 70)))
    else:
        nuc_thresh = 0.32
    nucleus_mask = max_od >= nuc_thresh
    nucleus_mask = ndimage.binary_opening(nucleus_mask, structure=np.ones((3, 3), dtype=bool))
    nucleus_mask = ndimage.binary_dilation(nucleus_mask, iterations=1)
    if nucleus_mask.sum() < 64:
        # Fallback to top 5% darkest pixels in FOV
        nucleus_mask = max_od >= np.percentile(max_od, 95)

    # Per-pixel sharpness across Z (Tenengrad energy smoothed in 9x9 window)
    gray = 0.299 * gt_stack_rgb[..., 0] + 0.587 * gt_stack_rgb[..., 1] + 0.114 * gt_stack_rgb[..., 2]
    sharpness = np.zeros_like(gray, dtype=np.float32)
    for z in range(gray.shape[0]):
        gx = ndimage.sobel(gray[z].astype(np.float32), axis=1)
        gy = ndimage.sobel(gray[z].astype(np.float32), axis=0)
        energy = gx * gx + gy * gy
        sharpness[z] = ndimage.uniform_filter(energy, size=9)

    z_best_map = np.argmax(sharpness, axis=0)  # (H, W) integer plane index
    return {
        "i0": i0,
        "cell_mask": cell_mask,
        "nucleus_mask": nucleus_mask,
        "z_best_map": z_best_map,
        "gt_sharpness": sharpness,
        "cell_fraction": float(cell_mask.mean()),
        "nucleus_fraction": float(nucleus_mask.mean()),
    }


def masked_psnr(gt: np.ndarray, pred: np.ndarray, mask_hw: np.ndarray = None) -> float:
    """PSNR (dB) on (Z, H, W, 3) or (H, W, 3) arrays in [0, 255]."""
    diff = gt.astype(np.float32) - pred.astype(np.float32)
    if mask_hw is not None:
        if diff.ndim == 4:
            sel = diff[:, mask_hw, :]
        else:
            sel = diff[mask_hw, :]
        if sel.size == 0:
            return 99.0
        mse = float(np.mean(sel * sel))
    else:
        mse = float(np.mean(diff * diff))
    if mse < 1e-10:
        return 99.0
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def ssim_2d_gray(a: np.ndarray, b: np.ndarray) -> float:
    """Fast structural similarity on 2D float32 [0, 255] arrays."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = ndimage.uniform_filter(a, size=7)
    mu_b = ndimage.uniform_filter(b, size=7)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = ndimage.uniform_filter(a * a, size=7) - mu_a2
    sig_b2 = ndimage.uniform_filter(b * b, size=7) - mu_b2
    sig_ab = ndimage.uniform_filter(a * b, size=7) - mu_ab
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    ssim_map = num / (den + 1e-8)
    return ssim_map


def evaluate_stack(
    gt_stack: np.ndarray,
    pred_stack: np.ndarray,
    masks: dict,
    eval_z_indices: list = None,
    dz_um: float = 1.0,
) -> dict:
    """
    Comprehensive cytopathology-specific fidelity evaluation:
      1. Whole-FOV PSNR (for literature comparison)
      2. Cell-cluster PSNR (ignores bare glass background inflation!)
      3. Nucleus/Chromatin PSNR & SSIM (diagnostic nuclear interior & membrane)
      4. Chromatin High-Frequency Gradient Correlation (detects over-smoothing / oatmeal blur)
      5. Z-Focus Peak Error in micrometers (does rolling the focus knob snap each nucleus sharp at the right Z?)
    """
    if eval_z_indices is None:
        eval_z_indices = list(range(gt_stack.shape[0]))

    gt_sub = gt_stack[eval_z_indices].astype(np.float32)
    pr_sub = pred_stack[eval_z_indices].astype(np.float32)

    cell_mask = masks["cell_mask"]
    nuc_mask = masks["nucleus_mask"]

    psnr_all = masked_psnr(gt_sub, pr_sub, None)
    psnr_cell = masked_psnr(gt_sub, pr_sub, cell_mask)
    psnr_nuc = masked_psnr(gt_sub, pr_sub, nuc_mask)

    # Nuclear SSIM & High-frequency Laplacian correlation on evaluated slices
    ssim_nuc_vals = []
    hf_corr_vals = []
    for i in range(gt_sub.shape[0]):
        g_gray = 0.299 * gt_sub[i, ..., 0] + 0.587 * gt_sub[i, ..., 1] + 0.114 * gt_sub[i, ..., 2]
        p_gray = 0.299 * pr_sub[i, ..., 0] + 0.587 * pr_sub[i, ..., 1] + 0.114 * pr_sub[i, ..., 2]
        smap = ssim_2d_gray(g_gray, p_gray)
        ssim_nuc_vals.append(float(smap[nuc_mask].mean()) if nuc_mask.any() else float(smap.mean()))

        # High-frequency chromatin texture via Laplacian inside nucleus mask
        g_lap = ndimage.laplace(g_gray)[nuc_mask]
        p_lap = ndimage.laplace(p_gray)[nuc_mask]
        if g_lap.size > 16 and np.std(g_lap) > 1e-4 and np.std(p_lap) > 1e-4:
            corr = float(np.corrcoef(g_lap, p_lap)[0, 1])
            hf_corr_vals.append(corr)

    # Z-focus peak accuracy across full stack inside nucleus mask
    p_gray_full = 0.299 * pred_stack[..., 0] + 0.587 * pred_stack[..., 1] + 0.114 * pred_stack[..., 2]
    p_sharp = np.zeros_like(p_gray_full, dtype=np.float32)
    for z in range(p_gray_full.shape[0]):
        gx = ndimage.sobel(p_gray_full[z].astype(np.float32), axis=1)
        gy = ndimage.sobel(p_gray_full[z].astype(np.float32), axis=0)
        p_sharp[z] = ndimage.uniform_filter(gx * gx + gy * gy, size=9)
    p_z_best = np.argmax(p_sharp, axis=0)
    z_err_um = np.abs(p_z_best[nuc_mask] - masks["z_best_map"][nuc_mask]) * dz_um
    mean_z_err_um = float(z_err_um.mean()) if z_err_um.size > 0 else 0.0
    exact_1um_frac = float((z_err_um <= dz_um).mean()) if z_err_um.size > 0 else 1.0

    return {
        "psnr_whole_db": round(psnr_all, 2),
        "psnr_cell_db": round(psnr_cell, 2),
        "psnr_nucleus_db": round(psnr_nuc, 2),
        "ssim_nucleus": round(float(np.mean(ssim_nuc_vals)), 4),
        "chromatin_hf_corr": round(float(np.mean(hf_corr_vals)) if hf_corr_vals else 0.0, 4),
        "z_peak_mae_um": round(mean_z_err_um, 3),
        "z_peak_within_1step_pct": round(exact_1um_frac * 100.0, 1),
    }
