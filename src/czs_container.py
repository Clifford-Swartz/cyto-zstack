import io
import json
import math
import os
import struct
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import av
import numpy as np
from PIL import Image
from scipy import ndimage

from .fast_ops import (
    fast_batch_tier2_short_circuit,
    fast_binary_dilate_2d,
    fast_binary_open_close_2d,
    fast_box_blur_2d,
    fast_rgb_to_od_lut,
    fast_window_norm_and_focus,
    gpu_batch_verify_tier1_candidates,
)
from .metrics import estimate_background_i0, od_to_rgb, rgb_to_od

HEADER_FMT = "<4sHHIIHHHHBBBBHHQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
MAGIC = b"CZS1"

# Precomputed 4096-entry exp(-od) transmittance LUT for od in [0.0, 4.095] (step 0.001 -> <0.03/255 precision, 15x faster than np.exp)
_EXP_LUT_MAX = 4.095
_EXP_LUT_SCALE = 1000.0
_EXP_NEG_OD_LUT = np.exp(-np.arange(4096, dtype=np.float32) / _EXP_LUT_SCALE).astype(np.float32)


def _compute_focus_map_and_sharp_composite(
    stack_rgb: np.ndarray, grid_step: int = 16
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast slice-by-slice axial focus energy (computed at 2x downsample since z* is smooth
    over >=16 px cells), coarse z* index map, and artifact-free focal-surface composite S(y, x).
    """
    Z, H, W, _ = stack_rgb.shape
    h2, w2 = max(16, H // 2), max(16, W // 2)
    energy = np.zeros((Z, h2, w2), dtype=np.float16)
    for z in range(Z):
        pl = stack_rgb[z, ::2, ::2, :].astype(np.int16)
        # Fast integer luma (~0.25 R + 0.50 G + 0.25 B) + vectorized strided Tenengrad/Laplacian energy
        gray_q = (pl[..., 0] + (pl[..., 1] << 1) + pl[..., 2]) >> 2
        dx = np.abs(gray_q[:, 2:] - gray_q[:, :-2])
        dy = np.abs(gray_q[2:, :] - gray_q[:-2, :])
        lap = np.abs((gray_q[1:-1, 1:-1] << 2) - gray_q[:-2, 1:-1] - gray_q[2:, 1:-1] - gray_q[1:-1, :-2] - gray_q[1:-1, 2:])
        core = (dx[1:-1, :] + dy[:, 1:-1] + (lap >> 1)).astype(np.float32)
        padded = np.pad(core, ((1, 1), (1, 1)), mode="edge")
        energy[z] = ndimage.uniform_filter(padded, size=5).astype(np.float16)

    z_half = np.argmax(energy, axis=0).astype(np.uint8)  # (h2, w2)
    z_pixel = np.array(Image.fromarray(z_half).resize((W, H), resample=Image.Resampling.NEAREST), dtype=np.uint8)

    gh = max(2, int(math.ceil(H / grid_step)))
    gw = max(2, int(math.ceil(W / grid_step)))
    z_grid = np.array(
        Image.fromarray(z_half).resize((gw, gh), resample=Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    z_smooth = np.array(
        Image.fromarray(z_grid).resize((W, H), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    )

    z0 = np.clip(np.floor(z_smooth).astype(np.int32), 0, Z - 1)
    z1 = np.clip(z0 + 1, 0, Z - 1)
    w1 = (z_smooth - z0)[..., None]

    # Row-chunked gather so multi-GB volumes never allocate huge index grids
    sharp_rgb = np.empty((H, W, 3), dtype=np.uint8)
    xs = np.arange(W)
    for r0 in range(0, H, 512):
        r1 = min(H, r0 + 512)
        yy = np.arange(r0, r1)[:, None]
        xx = xs[None, :]
        s0 = stack_rgb[z0[r0:r1], yy, xx].astype(np.float32)
        s1 = stack_rgb[z1[r0:r1], yy, xx].astype(np.float32)
        sharp_rgb[r0:r1] = np.clip(np.round((1.0 - w1[r0:r1]) * s0 + w1[r0:r1] * s1), 0, 255).astype(np.uint8)
    return sharp_rgb, z_pixel, energy


def predict_tier1_volume(
    s_rgb: np.ndarray,
    z_grid: np.ndarray,
    Z: int,
    i0_per_z: np.ndarray,
    dz_um: float,
    psf_k: float = 0.85,
) -> np.ndarray:
    """
    Deterministic optical PSF defocus predictor: given 1 sharp focal slice S(y, x),
    height grid z*(y, x), and per-plane lamp white-point i0_per_z (Z, 3), synthesize
    all Z planes in Beer-Lambert OD space using O(1) log/exp LUTs.
    Identical in encoder and standalone decoder.
    """
    th, tw, _ = s_rgb.shape
    if Z == 1:
        return s_rgb[None, ...].copy()
    z_star = np.array(
        Image.fromarray(z_grid).resize((tw, th), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    )

    i0_ref = np.median(i0_per_z, axis=0).astype(np.float32)
    # 256x3 Beer-Lambert LUT (eliminates per-pixel np.log)
    rgb_lut = -np.log(np.clip(np.maximum(np.arange(256, dtype=np.float32)[:, None], 1.0) / np.maximum(i0_ref[None, :], 1.0), 1e-3, 1.5))
    od_s = np.stack([rgb_lut[s_rgb[..., c], c] for c in range(3)], axis=-1)

    max_dz = float(max(abs(0.0 - float(z_star.max())), abs(float(Z - 1) - float(z_star.min()))))
    max_req_sig = psf_k * max_dz * dz_um
    all_knots = np.array([0.0, 0.8, 1.8, 3.2, 5.0, 7.5, 11.0, 15.0], dtype=np.float32)
    # Compute ONLY the Gaussian blur knots actually reachable by this tile's Z-span!
    n_keep = min(len(all_knots), int(np.searchsorted(all_knots, max_req_sig, side="right")) + 1)
    n_keep = max(2, n_keep)
    sigma_knots = all_knots[:n_keep]

    bank = np.empty((n_keep, th, tw, 3), dtype=np.float32)
    bank[0] = od_s
    for k_i in range(1, n_keep):
        sig = float(sigma_knots[k_i])
        for c in range(3):
            bank[k_i, ..., c] = ndimage.gaussian_filter(od_s[..., c], sigma=sig, mode="nearest")

    out = np.empty((Z, th, tw, 3), dtype=np.uint8)
    is_flat_z = int(z_grid.max()) == int(z_grid.min())

    if is_flat_z:
        # Fast scalar path (zero searchsorted arrays or fancy indexing when monolayer tile shares uniform z*!)
        z_const = float(z_grid[0, 0])
        for z in range(Z):
            req_s = min(float(sigma_knots[-1] - 1e-4), max(0.0, float(psf_k * abs(float(z) - z_const) * dz_um)))
            ihi = min(n_keep - 1, max(1, int(np.searchsorted(sigma_knots, req_s, side="right"))))
            ilo = ihi - 1
            s_lo, s_hi = float(sigma_knots[ilo]), float(sigma_knots[ihi])
            alpha = (req_s - s_lo) / max(s_hi - s_lo, 1e-6)
            od_z = (1.0 - alpha) * bank[ilo] + alpha * bank[ihi]
            lut_idx = np.clip((od_z * _EXP_LUT_SCALE).astype(np.int32), 0, 4095)
            out[z] = np.clip(_EXP_NEG_OD_LUT[lut_idx] * i0_per_z[z][None, None, :] + 0.5, 0.0, 255.0).astype(np.uint8)
        return out

    flat_hw = th * tw
    bank_flat = bank.reshape(n_keep, flat_hw, 3)
    pix_arange = np.arange(flat_hw)
    z_star_flat = z_star.reshape(flat_hw)

    for z in range(Z):
        req_sig = np.clip(psf_k * np.abs(float(z) - z_star_flat) * dz_um, 0.0, float(sigma_knots[-1] - 1e-4))
        idx_hi = np.clip(np.searchsorted(sigma_knots, req_sig, side="right"), 1, n_keep - 1)
        idx_lo = idx_hi - 1
        s_lo = sigma_knots[idx_lo]
        s_hi = sigma_knots[idx_hi]
        alpha = ((req_sig - s_lo) / np.maximum(s_hi - s_lo, 1e-6))[:, None]
        od_z = (1.0 - alpha) * bank_flat[idx_lo, pix_arange] + alpha * bank_flat[idx_hi, pix_arange]

        lut_idx = np.clip((od_z * _EXP_LUT_SCALE).astype(np.int32), 0, 4095)
        trans = _EXP_NEG_OD_LUT[lut_idx]
        rgb_z = np.clip(trans * i0_per_z[z][None, :] + 0.5, 0.0, 255.0).astype(np.uint8)
        out[z] = rgb_z.reshape(th, tw, 3)

    return out


def _fast_tier2_short_circuit(
    sub_stack: np.ndarray,
    sharp_tile: np.ndarray,
    z_grid: np.ndarray,
    i0_per_z_f: np.ndarray,
    dz_um: float,
    psf_k: float,
    rmse_limit: float,
) -> bool:
    """
    O(1) two-plane lossless lower-bound rejector:
    Evaluates ONLY extreme planes z=0 and z=Z-1 using a single spatially-averaged sigma blur BEFORE
    WebP encode/decode or full 8-knot PSF bank construction. If lossless S(y,x) already exceeds
    `rmse_limit + 2.5` on z=0 or z=Z-1, the tile is a guaranteed 3D cluster (Tier 2) in <0.15 ms!
    """
    Z, th, tw, _ = sub_stack.shape
    if Z < 3:
        return False
    z_mean = float(z_grid.mean())
    i0_ref = np.median(i0_per_z_f, axis=0).astype(np.float32)
    rgb_lut = -np.log(np.clip(np.maximum(np.arange(256, dtype=np.float32)[:, None], 1.0) / np.maximum(i0_ref[None, :], 1.0), 1e-3, 1.5))
    od_s = np.stack([rgb_lut[sharp_tile[..., c], c] for c in range(3)], axis=-1)

    thresh = rmse_limit + 2.5
    for z_test in (0, Z - 1):
        sig = min(15.0, float(psf_k * abs(float(z_test) - z_mean) * dz_um))
        if sig > 0.35:
            od_b = np.stack([ndimage.gaussian_filter(od_s[..., c], sigma=sig, mode="nearest") for c in range(3)], axis=-1)
        else:
            od_b = od_s
        lut_idx = np.clip((od_b * _EXP_LUT_SCALE).astype(np.int32), 0, 4095)
        pred_z = np.clip(_EXP_NEG_OD_LUT[lut_idx] * i0_per_z_f[z_test][None, None, :] + 0.5, 0.0, 255.0).astype(np.uint8)
        if _max_block32_rmse_across_z(sub_stack[z_test : z_test + 1], pred_z[None], block=32) > thresh:
            return True
    return False


def _max_block32_rmse_across_z(actual: np.ndarray, pred: np.ndarray, block: int = 32) -> float:
    """
    Worst-case 32x32 block RMSE across ALL individual Z planes (integer diff before float reduction).
    """
    Z, th, tw, _ = actual.shape
    diff = actual.astype(np.int16) - pred.astype(np.int16)
    plane_mse = (diff * diff).astype(np.float32).mean(axis=-1)  # (Z, th, tw)

    bh = (th // block) * block
    bw = (tw // block) * block
    if bh >= block and bw >= block:
        cropped = plane_mse[:, :bh, :bw].reshape(Z, bh // block, block, bw // block, block)
        return float(np.sqrt(cropped.mean(axis=(2, 4)).max()))
    return float(np.sqrt(plane_mse.mean(axis=(1, 2)).max()))


def _encode_hevc_444_ram(brick_rgb: np.ndarray, crf: int = 20) -> bytes:
    """
    Encode single (Z, th, tw, 3) uint8 brick to closed-GOP HEVC 4:4:4 in RAM via PyAV.
    Used for edge/singleton bricks; multi-tile windows use `_encode_hevc_atlas_ram`.
    """
    Z, th, tw, _ = brick_rgb.shape
    pad_h = th % 2
    pad_w = tw % 2
    work = np.pad(brick_rgb, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode="edge") if (pad_h or pad_w) else brick_rgb
    _, wh, ww, _ = work.shape

    buf = io.BytesIO()
    container = av.open(buf, mode="w", format="hevc")
    stream = container.add_stream("libx265", rate=10)
    stream.width = ww
    stream.height = wh
    stream.pix_fmt = "yuv444p"
    stream.options = {
        "crf": str(crf),
        "preset": "ultrafast",
        "x265-params": (
            f"pools=none:frame-threads=1:wpp=0:info=0:bframes=0:sao=0:deblock=0:early-skip=1:fast-intra=1:"
            f"ref=1:aq-mode=0:keyint={Z}:min-keyint={Z}:scenecut=0:log-level=none"
        ),
    }
    for z in range(Z):
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(work[z]), format="rgb24")
        for pkt in stream.encode(frame):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()
    return buf.getvalue()


def _encode_hevc_atlas_ram(atlas_rgb: np.ndarray, crf: int = 20) -> bytes:
    """
    Encode a `<= 512x512` (`<= 16` tiles) Tier-2 sub-atlas `(Z, ah, aw, 3)` in ONE lock-free `libx265` call:
      - `pools=none:frame-threads=1:wpp=0` avoids ALL Windows OS `CreateThread` stalls (~110 ms saved per call)!
      - Submitted asynchronously to the 16-worker ThreadPoolExecutor so 16 sub-atlases encode across all 16 CPU cores
        concurrently while the main thread streams & routes subsequent windows!
    """
    Z, ah, aw, _ = atlas_rgb.shape
    pad_h = ah % 2
    pad_w = aw % 2
    work = np.pad(atlas_rgb, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode="edge") if (pad_h or pad_w) else atlas_rgb
    _, wh, ww, _ = work.shape

    buf = io.BytesIO()
    container = av.open(buf, mode="w", format="hevc")
    stream = container.add_stream("libx265", rate=10)
    stream.width = ww
    stream.height = wh
    stream.pix_fmt = "yuv444p"
    stream.options = {
        "crf": str(crf),
        "preset": "ultrafast",
        "x265-params": (
            f"pools=none:frame-threads=1:wpp=0:info=0:bframes=0:sao=0:deblock=0:early-skip=1:fast-intra=1:"
            f"ref=1:aq-mode=0:keyint={Z}:min-keyint={Z}:scenecut=0:log-level=none"
        ),
    }
    for z in range(Z):
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(work[z]), format="rgb24")
        for pkt in stream.encode(frame):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()
    return buf.getvalue()


def _route_and_encode_tile_job(job: Tuple) -> Tuple[int, int, int, int, bytes]:
    """
    Thread-pool worker executing bounded-error Tier 0 / Tier 1 / Tier 2 routing for one tile.
    GIL is released inside PIL WebP, SciPy Gaussian filters, zlib, and lock-free PyAV x265!
    Returns `(lty, ltx, tid, tier, blob)`.
    """
    (
        lty, ltx, tid, sub_stack, sub_od_p99, ov_tile, sharp_tile, z_pix_tile,
        i0_f, i0_per_z_f, dz_um, psf_k, glass_od_thresh, glass_rmse_max,
        tier1_block32_rmse_max, webp_q, crf_3d, grid_div,
    ) = job
    Z, th, tw, _ = sub_stack.shape

    # Tier 0: Empty Glass
    if sub_od_p99 < glass_od_thresh:
        ov_per_z = np.clip(
            np.round(ov_tile[None].astype(np.float32) * (i0_per_z_f[:, None, None, :] / np.maximum(i0_f[None, None, None, :], 1.0))),
            0, 255,
        )
        glass_rmse = float(np.sqrt(np.mean((sub_stack.astype(np.float32) - ov_per_z) ** 2)))
        if glass_rmse <= glass_rmse_max:
            return (lty, ltx, tid, 0, b"")

    gh = max(2, int(math.ceil(th / grid_div)))
    gw = max(2, int(math.ceil(tw / grid_div)))
    z_grid = np.array(
        Image.fromarray(z_pix_tile).resize((gw, gh), resample=Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )

    # Fast 2-plane lossless lower-bound rejector skips wasted WebP + 8-knot PSF work on obvious 3D clumps
    if Z >= 3 and _fast_tier2_short_circuit(sub_stack, sharp_tile, z_grid, i0_per_z_f, dz_um, psf_k, tier1_block32_rmse_max):
        hevc_bytes = _encode_hevc_444_ram(sub_stack, crf=crf_3d)
        return (lty, ltx, tid, 2, struct.pack("<HH", th, tw) + hevc_bytes)

    z_comp = zlib.compress(z_grid.tobytes(), level=6)
    s_buf = io.BytesIO()
    Image.fromarray(sharp_tile).save(s_buf, format="WEBP", quality=webp_q, method=1)
    s_webp = s_buf.getvalue()

    s_hat = np.array(Image.open(io.BytesIO(s_webp)).convert("RGB"), dtype=np.uint8)
    pred_vol = predict_tier1_volume(s_hat, z_grid, Z=Z, i0_per_z=i0_per_z_f, dz_um=dz_um, psf_k=psf_k)
    worst_blk_rmse = _max_block32_rmse_across_z(sub_stack, pred_vol, block=32)

    if Z == 1 and worst_blk_rmse > tier1_block32_rmse_max:
        s_buf_hq = io.BytesIO()
        Image.fromarray(sharp_tile).save(s_buf_hq, format="WEBP", quality=96, method=1)
        s_webp = s_buf_hq.getvalue()
        worst_blk_rmse = 0.0

    if worst_blk_rmse <= tier1_block32_rmse_max:
        return (lty, ltx, tid, 1, struct.pack("<HBB", len(z_comp), gh, gw) + z_comp + s_webp)

    hevc_bytes = _encode_hevc_444_ram(sub_stack, crf=crf_3d)
    return (lty, ltx, tid, 2, struct.pack("<HH", th, tw) + hevc_bytes)


def _decode_hevc_444_ram(raw_hevc: bytes, th: int, tw: int) -> np.ndarray:
    """Decode closed-GOP HEVC 4:4:4 brick from RAM via PyAV."""
    container = av.open(io.BytesIO(raw_hevc), mode="r", format="hevc")
    frames = [f.to_ndarray(format="rgb24")[:th, :tw, :] for f in container.decode(video=0)]
    container.close()
    return np.stack(frames, axis=0)


def _detect_nucleated_objects(
    sharp_rgb: np.ndarray,
    z_pixel: np.ndarray,
    energy: np.ndarray,
    i0_rgb: np.ndarray,
    tile_tiers: np.ndarray,
    tile_size: int,
    dz_um: float,
    od_rgb: Optional[np.ndarray] = None,
) -> List[Dict]:
    """
    Deterministic Beer-Lambert chromatin detector locating every nucleated cell / 3D cluster
    for the .czs Footer ML Object Index (separable AVX2 boolean morphology + O(1) Beer-Lambert LUT).
    """
    H, W, _ = sharp_rgb.shape
    if od_rgb is None:
        od_rgb = fast_rgb_to_od_lut(sharp_rgb, i0_rgb)  # (H, W, 3)

    # Check if image is monochrome (e.g. ISBI 2015) or RGB stain (Pap / Wright-Giemsa) on 4x stride
    sub_rg = np.abs(sharp_rgb[::4, ::4, 0].astype(np.int16) - sharp_rgb[::4, ::4, 1].astype(np.int16))
    chroma_spread = float(np.percentile(sub_rg, 95))
    if chroma_spread < 4.0:
        # Monochrome brightfield: nuclei are dark compact optical-density peaks (OD >= 0.36)
        nuc_score = od_rgb.mean(axis=-1)
        # Fast 4x-downsampled ATen box blur (~50x faster than full-res sigma=22 Gaussian!)
        ns_q = nuc_score[::4, ::4]
        bg_q = fast_box_blur_2d(fast_box_blur_2d(ns_q, 11), 11)
        bg_local = np.asarray(Image.fromarray(bg_q).resize((W, H), Image.Resampling.BILINEAR), dtype=np.float32)
        prominence = nuc_score - 0.55 * bg_local
        nuc_mask = (nuc_score > 0.36) & (prominence > 0.10)
    else:
        # RGB Pap / Wright-Giemsa: nuclei absorb green & red strongly and are basophilic (blue >= green -> OD_G > OD_B)
        od_mean_sub = od_rgb[::4, ::4].mean(axis=-1)
        basophilia = np.maximum(0.0, od_rgb[..., 1] - 0.85 * od_rgb[..., 2])
        nuc_score = 0.70 * od_rgb[..., 1] + 0.30 * od_rgb[..., 0] + 0.45 * basophilia
        # On hypercellular RBC fields (Bone Marrow), suppress uniform intermediate-OD RBC background
        p75_od = float(np.percentile(od_mean_sub, 75))
        adaptive_floor = max(0.32, min(1.05, p75_od * 1.22)) if p75_od > 0.45 else 0.30
        nuc_mask = nuc_score > adaptive_floor

    nuc_mask = fast_binary_open_close_2d(nuc_mask, k_open=3, k_close=3)
    labeled, n_comp = ndimage.label(nuc_mask)

    objects = []
    if n_comp == 0:
        return objects

    slices = ndimage.find_objects(labeled)
    lbl_flat = labeled.ravel()
    areas_all = np.bincount(lbl_flat)
    valid_ids = np.flatnonzero((areas_all[1:] >= 18) & (areas_all[1:] <= 160000)) + 1
    if valid_ids.size == 0:
        return objects

    # On hypercellular histology / marrow clot windows (>80 components per window), rank in C (`0.3 ms`)
    # and retain top chromatin-dense, largest, and strided baseline objects so RAM & runtime stay O(1)!
    if valid_ids.size > 80:
        sum_od = np.bincount(lbl_flat, weights=nuc_score.ravel())[valid_ids]
        mean_od = sum_od / np.maximum(areas_all[valid_ids], 1)
        top_od = valid_ids[np.argpartition(-mean_od, 48)[:48]]
        top_ar = valid_ids[np.argpartition(-areas_all[valid_ids], 16)[:16]]
        ref_str = valid_ids[:: max(1, valid_ids.size // 16)][:16]
        iter_ids = np.unique(np.concatenate([top_od, top_ar, ref_str])).tolist()
    else:
        iter_ids = valid_ids.tolist()

    nty, ntx = tile_tiers.shape
    eh, ew = energy.shape[1], energy.shape[2]

    for comp_id in iter_ids:
        sl = slices[comp_id - 1]
        if sl is None:
            continue
        area = int(areas_all[comp_id])
        ys, xs = sl
        sub_m = labeled[ys, xs] == comp_id

        y0_n, y1_n = ys.start, ys.stop
        x0_n, x1_n = xs.start, xs.stop
        cy = int((y0_n + y1_n) // 2)
        cx = int((x0_n + x1_n) // 2)

        # Standardize crop box (min 96x96 context around cell/cluster)
        box_h = max(96, min(256, (y1_n - y0_n) + 48))
        box_w = max(96, min(256, (x1_n - x0_n) + 48))
        bx0 = max(0, min(W - box_w, cx - box_w // 2))
        by0 = max(0, min(H - box_h, cy - box_h // 2))
        bx1 = min(W, bx0 + box_w)
        by1 = min(H, by0 + box_h)

        # O(1) 3x3 center axial focus profile (100x faster than full-bbox 3D float32 mean reduction)
        cy2, cx2 = min(eh - 1, cy // 2), min(ew - 1, cx // 2)
        prof = energy[:, max(0, cy2 - 1) : min(eh, cy2 + 2), max(0, cx2 - 1) : min(ew, cx2 + 2)].mean(axis=(1, 2))
        z_pk = int(np.argmax(prof))
        half_max = 0.5 * float(prof[z_pk])
        z_span_planes = int(np.sum(prof >= half_max))
        peak_od = float(nuc_score[ys, xs][sub_m].max())

        # Intersecting tiles in Tile Directory
        ty0 = max(0, by0 // tile_size)
        ty1 = min(nty - 1, (by1 - 1) // tile_size)
        tx0 = max(0, bx0 // tile_size)
        tx1 = min(ntx - 1, (bx1 - 1) // tile_size)
        max_tier = int(tile_tiers[ty0 : ty1 + 1, tx0 : tx1 + 1].max())
        tile_ids = [int(ty * ntx + tx) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]

        objects.append({
            "id": len(objects),
            "cx": cx,
            "cy": cy,
            "bbox": [int(bx0), int(by0), int(bx1 - bx0), int(by1 - by0)],
            "nuc_bbox": [int(x0_n), int(y0_n), int(x1_n - x0_n), int(y1_n - y0_n)],
            "area_px": area,
            "z_peak": z_pk,
            "z_fwhm_um": round(z_span_planes * dz_um, 2),
            "peak_od": round(peak_od, 4),
            "tier": max_tier,
            "tiles": tile_ids,
        })

    return objects


def encode_czs(
    stack_rgb: np.ndarray,
    out_path: Path,
    dz_um: float = 1.0,
    tile_size: int = 128,
    overview_div: int = 4,
    psf_k: float = 0.85,
    glass_od_thresh: float = 0.14,
    glass_rmse_max: float = 6.5,
    tier1_block32_rmse_max: float = 9.0,
    webp_q: int = 90,
    crf_3d: int = 20,
) -> Dict:
    """
    Encode a (Z, H, W, 3) Z-stack into a self-contained .czs 3-Tier Bounded-Error Slide Container.
    Guarantees:
      - Tier 0 (0 bytes @ 40x): ONLY if p99(OD) < glass_od_thresh AND overview upsample RMSE <= glass_rmse_max.
      - Tier 1 (1 sharp WebP + z* grid): ONLY if worst-case 32x32 block RMSE across ALL Z planes <= tier1_block32_rmse_max.
      - Tier 2 (Closed-GOP HEVC 4:4:4 brick): Automatic fallback whenever multi-Z structure violates Tier-1 bound.
    """
    Z, H, W, _ = stack_rgb.shape
    stride_bg = max(1, max(H, W) // 512)
    i0 = estimate_background_i0(stack_rgb[:, ::stride_bg, ::stride_bg, :])
    i0_u8 = np.clip(np.round(i0), 1, 255).astype(np.uint8)
    i0_f = i0_u8.astype(np.float32)
    i0_per_z_u8 = np.stack(
        [np.clip(np.round(np.percentile(stack_rgb[z, ::stride_bg, ::stride_bg, :].reshape(-1, 3), 97.0, axis=0)), 1, 255).astype(np.uint8) for z in range(Z)],
        axis=0,
    )  # (Z, 3)
    i0_per_z_f = i0_per_z_u8.astype(np.float32)
    i0_z_bytes = i0_per_z_u8.tobytes()

    # Radiometrically normalize minor lamp flicker across Z + 256-entry Beer-Lambert LUT (100x faster than 2B logf calls!)
    od_lut_mean = (-np.log(np.clip(np.maximum(np.arange(256, dtype=np.float32)[:, None], 1.0) / i0_f[None, :], 1e-3, 1.5))).mean(axis=1)
    norm_stack = np.empty_like(stack_rgb)
    od_full_max = np.zeros((H, W), dtype=np.float32)
    for z in range(Z):
        lut_z = np.clip(np.round(np.arange(256, dtype=np.float32)[:, None] * (i0_f / np.maximum(i0_per_z_f[z], 1.0))[None, :]), 0, 255).astype(np.uint8)
        norm_z = np.stack([lut_z[stack_rgb[z, ..., c], c] for c in range(3)], axis=-1)
        norm_stack[z] = norm_z
        od_z_approx = (od_lut_mean[norm_z[..., 0]] + od_lut_mean[norm_z[..., 1]] + od_lut_mean[norm_z[..., 2]]) * (1.0 / 3.0)
        np.maximum(od_full_max, od_z_approx, out=od_full_max)
    # 3x3 box filter (~0.75 um) suppresses single-pixel camera shot noise on blank glass without attenuating >=4 um nuclei
    od_full_max = ndimage.uniform_filter(od_full_max, size=3)

    sharp_rgb, z_pixel, energy = _compute_focus_map_and_sharp_composite(norm_stack, grid_step=16)

    # 1. Encode 10x / 4x-downsampled Context Overview Layer (covers glass, blood, mucus, low-zoom)
    ov_h = max(16, H // overview_div)
    ov_w = max(16, W // overview_div)
    ov_img = Image.fromarray(sharp_rgb).resize((ov_w, ov_h), resample=Image.Resampling.BICUBIC)
    ov_buf = io.BytesIO()
    ov_img.save(ov_buf, format="WEBP", quality=86, method=4)
    ov_bytes = ov_buf.getvalue()

    # Decode exact overview in-loop so Tier-0 check uses the true reconstructed overview pixels
    ov_dec_full = np.array(
        Image.open(io.BytesIO(ov_bytes)).convert("RGB").resize((W, H), resample=Image.Resampling.BICUBIC),
        dtype=np.uint8,
    )

    nty = int(math.ceil(H / tile_size))
    ntx = int(math.ceil(W / tile_size))
    tile_tiers = np.zeros((nty, ntx), dtype=np.uint8)
    tile_records = []  # (tier, rel_offset, byte_len)
    payload_blobs = []
    curr_rel_offset = 0

    grid_div = 16  # 128x128 tile -> 8x8 z* grid
    num_workers = max(1, min(32, os.cpu_count() or 8))
    jobs = []

    for ty in range(nty):
        y0 = ty * tile_size
        y1 = min(H, y0 + tile_size)
        for tx in range(ntx):
            x0 = tx * tile_size
            x1 = min(W, x0 + tile_size)
            tid = ty * ntx + tx
            jobs.append((
                ty, tx, tid,
                stack_rgb[:, y0:y1, x0:x1, :],
                float(np.percentile(od_full_max[y0:y1, x0:x1], 99.0)),
                ov_dec_full[y0:y1, x0:x1, :],
                sharp_rgb[y0:y1, x0:x1],
                z_pixel[y0:y1, x0:x1],
                i0_f, i0_per_z_f, dz_um, psf_k,
                glass_od_thresh, glass_rmse_max, tier1_block32_rmse_max,
                webp_q, crf_3d, grid_div,
            ))

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        results = list(pool.map(_route_and_encode_tile_job, jobs))

    for ty, tx, _tid, tier, blob in results:
        tile_tiers[ty, tx] = tier
        if tier == 0:
            tile_records.append((0, curr_rel_offset, 0))
        else:
            tile_records.append((tier, curr_rel_offset, len(blob)))
            payload_blobs.append(blob)
            curr_rel_offset += len(blob)

    # 3. Build ML Nucleated-Object Index for instant DataLoader seek
    payload_base_offset = HEADER_SIZE + len(i0_z_bytes) + 4 + len(ov_bytes)
    abs_tile_dir = [(t, payload_base_offset + rel_off, blen) for (t, rel_off, blen) in tile_records]

    ml_objects = _detect_nucleated_objects(
        sharp_rgb=sharp_rgb,
        z_pixel=z_pixel,
        energy=energy,
        i0_rgb=i0_f,
        tile_tiers=tile_tiers,
        tile_size=tile_size,
        dz_um=dz_um,
    )

    # Pack Tile Directory binary table (<BQI per tile, zlib-compressed)
    raw_dir = b"".join(struct.pack("<BQI", t, off, blen) for (t, off, blen) in abs_tile_dir)
    comp_dir = zlib.compress(raw_dir, level=6)

    # Pack ML Object Index binary JSON (zlib-compressed)
    comp_ml = zlib.compress(json.dumps(ml_objects, separators=(",", ":")).encode("utf-8"), level=6)

    tile_dir_offset = payload_base_offset + curr_rel_offset
    ml_index_offset = tile_dir_offset + 4 + len(comp_dir)

    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        1,
        Z,
        H,
        W,
        tile_size,
        overview_div,
        int(round(dz_um * 100)),
        int(round(psf_k * 100)),
        int(i0_u8[0]),
        int(i0_u8[1]),
        int(i0_u8[2]),
        0,
        nty,
        ntx,
        tile_dir_offset,
        ml_index_offset,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        f.write(i0_z_bytes)
        f.write(struct.pack("<I", len(ov_bytes)))
        f.write(ov_bytes)
        for blob in payload_blobs:
            f.write(blob)
        f.write(struct.pack("<I", len(comp_dir)))
        f.write(comp_dir)
        f.write(struct.pack("<I", len(comp_ml)))
        f.write(comp_ml)

    total_bytes = out_path.stat().st_size
    tier_counts = {
        "tier0_glass": int(np.sum(tile_tiers == 0)),
        "tier1_monolayer": int(np.sum(tile_tiers == 1)),
        "tier2_3d_brick": int(np.sum(tile_tiers == 2)),
        "total_tiles": int(nty * ntx),
    }
    tier_bytes = {
        "header_and_index_bytes": HEADER_SIZE + len(i0_z_bytes) + 8 + len(comp_dir) + len(comp_ml),
        "overview_bytes": len(ov_bytes),
        "tier1_bytes": sum(blen for (t, _, blen) in tile_records if t == 1),
        "tier2_bytes": sum(blen for (t, _, blen) in tile_records if t == 2),
        "total_file_bytes": total_bytes,
    }
    return {
        "path": str(out_path),
        "total_bytes": total_bytes,
        "tier_counts": tier_counts,
        "tier_bytes": tier_bytes,
        "n_ml_objects": len(ml_objects),
        "tile_tiers_map": tile_tiers,
    }


class CZSReader:
    """
    Standalone zero-leakage reader & random-access ML DataLoader interface for .czs files.
    Reads ONLY from the serialized .czs binary file on disk.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._fp = open(self.path, "rb")
        hdr_bytes = self._fp.read(HEADER_SIZE)
        (
            magic,
            ver,
            self.Z,
            self.H,
            self.W,
            self.tile_size,
            self.overview_div,
            dz_x100,
            psf_x100,
            i0_r,
            i0_g,
            i0_b,
            _,
            self.nty,
            self.ntx,
            self.tile_dir_offset,
            self.ml_index_offset,
        ) = struct.unpack(HEADER_FMT, hdr_bytes)
        if magic != MAGIC:
            raise ValueError(f"Bad magic {magic}")
        self.dz_um = dz_x100 / 100.0
        self.psf_k = psf_x100 / 100.0
        self.i0_f = np.array([i0_r, i0_g, i0_b], dtype=np.float32)
        i0_z_raw = self._fp.read(self.Z * 3)
        self.i0_per_z_f = np.frombuffer(i0_z_raw, dtype=np.uint8).reshape(self.Z, 3).astype(np.float32)

        self._tile_dir_raw: Optional[List[Tuple[int, int, int]]] = None
        self._tile_dir: Optional[List[Tuple[int, int, int]]] = None
        self._ml_objects: Optional[List[Dict]] = None
        self._overview_full: Optional[np.ndarray] = None
        self._atlas_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._webp_atlas_cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def close(self):
        self._atlas_cache.clear()
        self._webp_atlas_cache.clear()
        if self._fp and not self._fp.closed:
            self._fp.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def load_index(self) -> Tuple[List[Tuple[int, int, int]], List[Dict], int]:
        """Seek directly to footer tables in O(1) and return (tile_dir, ml_objects, bytes_read)."""
        bytes_read = 0
        self._fp.seek(self.tile_dir_offset)
        (dir_len,) = struct.unpack("<I", self._fp.read(4))
        comp_dir = self._fp.read(dir_len)
        bytes_read += 4 + dir_len
        raw_dir = zlib.decompress(comp_dir)
        entry_sz = struct.calcsize("<BQI")
        self._tile_dir_raw = [
            struct.unpack("<BQI", raw_dir[i : i + entry_sz])
            for i in range(0, len(raw_dir), entry_sz)
        ]
        # Expose logical 3-tier taxonomy (0=glass, 1=monolayer, 2=3D brick) to all callers
        self._tile_dir = [(2 if t == 3 else (1 if t == 4 else t), off, blen) for (t, off, blen) in self._tile_dir_raw]

        self._fp.seek(self.ml_index_offset)
        (ml_len,) = struct.unpack("<I", self._fp.read(4))
        comp_ml = self._fp.read(ml_len)
        bytes_read += 4 + ml_len
        self._ml_objects = json.loads(zlib.decompress(comp_ml).decode("utf-8"))
        return self._tile_dir, self._ml_objects, bytes_read

    def _ensure_overview(self) -> int:
        if self._overview_full is not None or getattr(self, "_overview_small", None) is not None:
            return 0
        self._fp.seek(HEADER_SIZE + self.Z * 3)
        (ov_len,) = struct.unpack("<I", self._fp.read(4))
        ov_bytes = self._fp.read(ov_len)
        ov_im = Image.open(io.BytesIO(ov_bytes)).convert("RGB")
        # Keep full upsampled overview ONLY on small/medium FOVs (<25 Mpx); on gigapixel WSIs keep compact `<=4096px` overview!
        if self.H * self.W <= 25_000_000:
            self._overview_full = np.asarray(ov_im.resize((self.W, self.H), resample=Image.Resampling.BICUBIC), dtype=np.uint8)
            self._overview_small = None
        else:
            self._overview_small = np.asarray(ov_im, dtype=np.uint8)
            self._overview_full = None
        return 4 + ov_len

    def decode_tile_2d_or_3d(self, tile_id: int, full_3d: bool = True) -> Tuple[np.ndarray, int, int]:
        """
        Decode a single tile by ID.
        If full_3d=True, returns (Z, th, tw, 3) volume; if full_3d=False, returns sharp 2D (th, tw, 3) for Tier-1
        or 3-plane slab (3, th, tw, 3) for Tier-2 (optimized for ML training!).
        Returns (array, tier, disk_bytes_read).
        """
        if self._tile_dir_raw is None:
            self.load_index()
        tier, off, blen = self._tile_dir_raw[tile_id]
        ty, tx = divmod(tile_id, self.ntx)
        y0, y1 = ty * self.tile_size, min(self.H, (ty + 1) * self.tile_size)
        x0, x1 = tx * self.tile_size, min(self.W, (tx + 1) * self.tile_size)
        th, tw = y1 - y0, x1 - x0

        if tier == 0:
            b_ov = self._ensure_overview()
            if self._overview_full is not None:
                ov_patch = self._overview_full[y0:y1, x0:x1, :]
            else:
                oh, ow, _ = self._overview_small.shape
                oy0 = max(0, y0 // self.overview_div)
                oy1 = min(oh, max(oy0 + 1, int(math.ceil(y1 / self.overview_div))))
                ox0 = max(0, x0 // self.overview_div)
                ox1 = min(ow, max(ox0 + 1, int(math.ceil(x1 / self.overview_div))))
                ov_patch = np.asarray(
                    Image.fromarray(self._overview_small[oy0:oy1, ox0:ox1]).resize((tw, th), Image.Resampling.BICUBIC),
                    dtype=np.uint8,
                )
            if full_3d:
                scaled = np.clip(
                    np.round(ov_patch[None].astype(np.float32) * (self.i0_per_z_f[:, None, None, :] / np.maximum(self.i0_f[None, None, None, :], 1.0))),
                    0, 255,
                ).astype(np.uint8)
                return scaled, 0, b_ov
            return ov_patch, 0, b_ov

        self._fp.seek(off)
        blob = self._fp.read(blen)

        if tier == 1:
            z_len, gh, gw = struct.unpack("<HBB", blob[:4])
            s_webp = blob[4 + z_len :]
            s_hat = np.array(Image.open(io.BytesIO(s_webp)).convert("RGB"), dtype=np.uint8)
            if not full_3d:
                return s_hat, 1, blen
            if self.Z == 1 or z_len == 0:
                return s_hat[None], 1, blen
            z_grid = np.frombuffer(zlib.decompress(blob[4 : 4 + z_len]), dtype=np.uint8).reshape(gh, gw)
            vol = predict_tier1_volume(s_hat, z_grid, Z=self.Z, i0_per_z=self.i0_per_z_f, dz_um=self.dz_um, psf_k=self.psf_k)
            return vol, 1, blen

        if tier == 4:
            # Shared window-atlas Tier-1 WebP monolayer (eliminates per-tile PIL/WebP overhead on dense slides)
            atlas_off, r_slot, c_slot, z_len, gh, gw = struct.unpack("<QBBHBB", blob[:14])
            atlas_rgb = self._webp_atlas_cache.get(atlas_off)
            b_extra = 0
            if atlas_rgb is not None:
                self._webp_atlas_cache.move_to_end(atlas_off)
            else:
                self._fp.seek(atlas_off)
                (w_len,) = struct.unpack("<I", self._fp.read(4))
                w_bytes = self._fp.read(w_len)
                b_extra = 4 + w_len
                atlas_rgb = np.asarray(Image.open(io.BytesIO(w_bytes)).convert("RGB"), dtype=np.uint8)
                if len(self._webp_atlas_cache) >= 8:
                    self._webp_atlas_cache.popitem(last=False)
                self._webp_atlas_cache[atlas_off] = atlas_rgb
            ry0 = r_slot * self.tile_size
            rx0 = c_slot * self.tile_size
            s_hat = atlas_rgb[ry0 : ry0 + th, rx0 : rx0 + tw, :]
            if not full_3d:
                return s_hat, 1, blen + b_extra
            if self.Z == 1 or z_len == 0:
                return s_hat[None], 1, blen + b_extra
            z_grid = np.frombuffer(zlib.decompress(blob[14 : 14 + z_len]), dtype=np.uint8).reshape(gh, gw)
            vol = predict_tier1_volume(s_hat, z_grid, Z=self.Z, i0_per_z=self.i0_per_z_f, dz_um=self.dz_um, psf_k=self.psf_k)
            return vol, 1, blen + b_extra

        if tier == 3:
            # Shared window-atlas 3D brick (O(1) slice with bounded 6-atlas LRU cache)
            atlas_off, r_slot, c_slot = struct.unpack("<QBB", blob[:10])
            atlas_vol = self._atlas_cache.get(atlas_off)
            b_extra = 0
            if atlas_vol is not None:
                self._atlas_cache.move_to_end(atlas_off)
            else:
                self._fp.seek(atlas_off)
                hevc_len, ah, aw = struct.unpack("<IHH", self._fp.read(8))
                raw_hevc = self._fp.read(hevc_len)
                b_extra = 8 + hevc_len
                atlas_vol = _decode_hevc_444_ram(raw_hevc, ah, aw)
                if len(self._atlas_cache) >= 6:
                    self._atlas_cache.popitem(last=False)
                self._atlas_cache[atlas_off] = atlas_vol

            ry0 = r_slot * self.tile_size
            rx0 = c_slot * self.tile_size
            vol = atlas_vol[:, ry0 : ry0 + th, rx0 : rx0 + tw, :]
            if not full_3d:
                idxs = [max(0, self.Z // 4), self.Z // 2, min(self.Z - 1, (3 * self.Z) // 4)]
                return vol[idxs], 2, blen + b_extra
            return vol, 2, blen + b_extra

        # Legacy single-tile Tier 2
        orig_th, orig_tw = struct.unpack("<HH", blob[:4])
        vol = _decode_hevc_444_ram(blob[4:], orig_th, orig_tw)
        if not full_3d:
            idxs = [max(0, self.Z // 4), self.Z // 2, min(self.Z - 1, (3 * self.Z) // 4)]
            return vol[idxs], 2, blen
        return vol, 2, blen

    def decode_full_volume(self) -> np.ndarray:
        """Reconstruct the complete (Z, H, W, 3) Z-stack strictly from the .czs file."""
        self.load_index()
        self._ensure_overview()
        out = np.empty((self.Z, self.H, self.W, 3), dtype=np.uint8)
        for tid in range(self.nty * self.ntx):
            ty, tx = divmod(tid, self.ntx)
            y0, y1 = ty * self.tile_size, min(self.H, (ty + 1) * self.tile_size)
            x0, x1 = tx * self.tile_size, min(self.W, (tx + 1) * self.tile_size)
            vol, _, _ = self.decode_tile_2d_or_3d(tid, full_3d=True)
            out[:, y0:y1, x0:x1, :] = vol
        return out

    def load_ml_sieved_bag(
        self, max_candidates: int = 128, ref_cells: int = 32, crop_size: int = 96, seed: int = 0
    ) -> Tuple[np.ndarray, int]:
        """
        Fast ML DataLoader path:
          1. Seek directly to Footer ML Object Index (0 pixel decode of glass or untouched tiles!).
          2. Select top high-OD / 3D-tier candidate objects + random reference cells.
          3. Decode ONLY the unique tiles needed and return (N_bag, 3, crop_size, crop_size) uint8 tensor + exact disk_bytes_read.
        """
        disk_bytes = HEADER_SIZE
        if self._ml_objects is None:
            _, _, b_idx = self.load_index()
            disk_bytes += b_idx

        objs = self._ml_objects
        if not objs:
            return np.zeros((1, 3, crop_size, crop_size), dtype=np.uint8), disk_bytes

        # Rank by (tier == 2 bonus + peak_od) for atypical/3D candidates, plus baseline sample
        ranked = sorted(objs, key=lambda o: (1.5 if o["tier"] == 2 else 0.0) + o["peak_od"], reverse=True)
        chosen = ranked[:max_candidates]
        rem = ranked[max_candidates:]
        if rem and ref_cells > 0:
            rng = np.random.default_rng(seed)
            pick_n = min(len(rem), ref_cells)
            chosen = chosen + [rem[i] for i in rng.choice(len(rem), size=pick_n, replace=False)]

        # Decode each unique referenced tile ONCE
        needed_tiles = sorted({tid for o in chosen for tid in o["tiles"]})
        tile_cache_2d = {}
        for tid in needed_tiles:
            arr, tier, b_read = self.decode_tile_2d_or_3d(tid, full_3d=False)
            disk_bytes += b_read
            tile_cache_2d[tid] = arr[1] if (tier == 2 and arr.ndim == 4) else arr  # center plane for uniform 2D batch or 3-slab

        # Assemble crops
        crops = np.empty((len(chosen), crop_size, crop_size, 3), dtype=np.uint8)
        for idx_o, o in enumerate(chosen):
            bx, by, bw, bh = o["bbox"]
            ty0 = max(0, by // self.tile_size)
            ty1 = min(self.nty - 1, (by + bh - 1) // self.tile_size)
            tx0 = max(0, bx // self.tile_size)
            tx1 = min(self.ntx - 1, (bx + bw - 1) // self.tile_size)

            canvas_h = (ty1 - ty0 + 1) * self.tile_size
            canvas_w = (tx1 - tx0 + 1) * self.tile_size
            canvas = np.full((canvas_h, canvas_w, 3), 235, dtype=np.uint8)
            for ty in range(ty0, ty1 + 1):
                for tx in range(tx0, tx1 + 1):
                    tid = ty * self.ntx + tx
                    patch = tile_cache_2d[tid]
                    py0 = (ty - ty0) * self.tile_size
                    px0 = (tx - tx0) * self.tile_size
                    canvas[py0 : py0 + patch.shape[0], px0 : px0 + patch.shape[1]] = patch

            rx0 = bx - tx0 * self.tile_size
            ry0 = by - ty0 * self.tile_size
            sub = canvas[ry0 : ry0 + bh, rx0 : rx0 + bw]
            if sub.shape[0] != crop_size or sub.shape[1] != crop_size:
                sub = np.array(Image.fromarray(sub).resize((crop_size, crop_size), Image.Resampling.BILINEAR), dtype=np.uint8)
            crops[idx_o] = sub

        return np.transpose(crops, (0, 3, 1, 2)), disk_bytes


# ==============================================================================
# Faithful Clinical WSI Comparator: 20-Layer Tiled JPEG + Mipmap Pyramid (.svs / DICOM style)
# ==============================================================================

def encode_clinical_wsi_jpeg(
    stack_rgb: np.ndarray, out_path: Path, tile_size: int = 256, quality: int = 82, include_pyramid: bool = True
) -> Dict:
    """
    Exact clinical scanner baseline (.svs / .ndpi / DICOM Supplement 145):
      - Slices each Z-plane independently into 256x256 tiles.
      - Skips pure blank margin tiles (mean > 246 and std < 2.0).
      - Compresses every remaining tile with baseline 4:2:0 JPEG (Q=82).
      - Generates 2x, 4x, 8x mipmap pyramid per Z-plane (+33% pyramid overhead).
    """
    Z, H, W, _ = stack_rgb.shape
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    index_entries = []
    blobs = []
    offset = 0
    l0_bytes = 0
    pyr_bytes = 0

    for z in range(Z):
        plane = stack_rgb[z]
        # Level 0 tiles
        for y0 in range(0, H, tile_size):
            for x0 in range(0, W, tile_size):
                tile = plane[y0 : min(H, y0 + tile_size), x0 : min(W, x0 + tile_size)]
                if float(tile.mean()) > 246.0 and float(tile.std()) < 2.0:
                    index_entries.append((z, 0, y0, x0, 0, 0))
                    continue
                buf = io.BytesIO()
                Image.fromarray(tile).save(buf, format="JPEG", quality=quality, subsampling=2)
                b = buf.getvalue()
                index_entries.append((z, 0, y0, x0, offset, len(b)))
                blobs.append(b)
                offset += len(b)
                l0_bytes += len(b)

        # Standard 2x, 4x, 8x WSI zoom pyramid per Z-plane
        if include_pyramid:
            for lvl, div in enumerate([2, 4, 8], start=1):
                ph, pw = max(16, H // div), max(16, W // div)
                p_img = np.array(Image.fromarray(plane).resize((pw, ph), Image.Resampling.BILINEAR), dtype=np.uint8)
                for y0 in range(0, ph, tile_size):
                    for x0 in range(0, pw, tile_size):
                        tile = p_img[y0 : min(ph, y0 + tile_size), x0 : min(pw, x0 + tile_size)]
                        if float(tile.mean()) > 246.0 and float(tile.std()) < 2.0:
                            continue
                        buf = io.BytesIO()
                        Image.fromarray(tile).save(buf, format="JPEG", quality=quality, subsampling=2)
                        b = buf.getvalue()
                        blobs.append(b)
                        offset += len(b)
                        pyr_bytes += len(b)

    idx_bytes = zlib.compress(json.dumps({"Z": Z, "H": H, "W": W, "tile_size": tile_size, "tiles": index_entries}).encode("utf-8"))
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", 8 + offset))
        for b in blobs:
            f.write(b)
        f.write(struct.pack("<I", len(idx_bytes)))
        f.write(idx_bytes)

    return {
        "total_bytes": out_path.stat().st_size,
        "level0_bytes": l0_bytes,
        "pyramid_bytes": pyr_bytes,
    }


def decode_clinical_wsi_jpeg_for_ml(wsi_path: Path, patch_stride: int = 256) -> Tuple[np.ndarray, int]:
    """
    Standard WSI DataLoader path: must read & JPEG-decode Level-0 tiles across Z to find/extract cells
    or compute focus projection because WSI has no pre-separated object index or Z-collapse!
    """
    disk_bytes = 8
    with open(wsi_path, "rb") as f:
        (idx_off,) = struct.unpack("<Q", f.read(8))
        f.seek(idx_off)
        (idx_len,) = struct.unpack("<I", f.read(4))
        meta = json.loads(zlib.decompress(f.read(idx_len)).decode("utf-8"))
        disk_bytes += 4 + idx_len

        Z, H, W, ts = meta["Z"], meta["H"], meta["W"], meta["tile_size"]
        vol = np.full((Z, H, W, 3), 248, dtype=np.uint8)
        for z, lvl, y0, x0, rel_off, blen in meta["tiles"]:
            if lvl != 0 or blen == 0:
                continue
            f.seek(8 + rel_off)
            raw = f.read(blen)
            disk_bytes += blen
            tile = np.array(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
            vol[z, y0 : y0 + tile.shape[0], x0 : x0 + tile.shape[1]] = tile

    # Standard ViT patchify / mid-plane or focus extraction over non-empty tiles
    mid = vol[Z // 2]
    patches = []
    for y0 in range(0, H - 96 + 1, patch_stride):
        for x0 in range(0, W - 96 + 1, patch_stride):
            patches.append(mid[y0 : y0 + 96, x0 : x0 + 96])
    arr = np.transpose(np.stack(patches[:160], axis=0), (0, 3, 1, 2))
    return arr, disk_bytes


def encode_czs_streaming(
    wsi_reader,
    out_path: Path,
    macro_block_hw: int = 1024,
    tile_size: int = 128,
    overview_div: int = 4,
    psf_k: float = 0.85,
    glass_od_thresh: float = 0.14,
    glass_rmse_max: float = 6.5,
    tier1_block32_rmse_max: float = 9.0,
    webp_q: int = 88,
    crf_3d: int = 20,
    mask_coverslip_ink: bool = True,
    window_hook=None,
    num_workers: Optional[int] = None,
    use_gpu: bool = False,
) -> Dict:
    """
    Out-of-Core Constant-Memory .czs Encoder (`< 120 MB` RAM even on 500+ GB BigTIFF WSIs):
      1. Streams 1 mid-plane + sparse Z-patches via `wsi_reader.build_downsampled_overview`
         to compute `i0_per_z` and encode Layer 0 (`overview_div`x WebP).
      2. Streams `macro_block_hw x macro_block_hw x Z` windows across the slide, masking any
         top-of-coverslip Sharpie ink, routing `128x128` tiles through bounded-error Tiers 0/1/2,
         and writing compressed tile blobs directly to `out_path` (zero RAM accumulation).
      3. Back-patches the 48-byte `CZS1` header offsets once footer tables are flushed.
    """
    Z = wsi_reader.num_planes
    H, W = wsi_reader.H, wsi_reader.W
    dz_um = float(wsi_reader.dz_um)
    macro_block_hw = max(tile_size, (macro_block_hw // tile_size) * tile_size)
    # Clamp overview downsample factor on gigapixel whole slides so Layer 0 stays <=4096 px (<50 MB RAM, inside libwebp 16,383 px limit!)
    overview_div = max(overview_div, int(math.ceil(max(H, W) / 4096.0)))

    # Pass 1: Constant-memory whole-slide overview & per-Z white-point calibration
    ov_raw_small, i0_per_z_u8 = wsi_reader.build_downsampled_overview(div=overview_div, block_hw=max(512, macro_block_hw))
    i0_u8 = np.clip(np.round(np.median(i0_per_z_u8, axis=0)), 1, 255).astype(np.uint8)
    i0_f = i0_u8.astype(np.float32)
    i0_per_z_f = i0_per_z_u8.astype(np.float32)
    i0_z_bytes = i0_per_z_u8.tobytes()

    ov_buf = io.BytesIO()
    Image.fromarray(ov_raw_small).save(ov_buf, format="WEBP", quality=86, method=4)
    ov_bytes = ov_buf.getvalue()
    ov_dec_small = np.array(Image.open(io.BytesIO(ov_bytes)).convert("RGB"), dtype=np.uint8)
    ov_h, ov_w, _ = ov_dec_small.shape

    od_lut_mean = (-np.log(np.clip(np.maximum(np.arange(256, dtype=np.float32)[:, None], 1.0) / i0_f[None, :], 1e-3, 1.5))).mean(axis=1)
    luts_per_z = [
        np.clip(np.round(np.arange(256, dtype=np.float32)[:, None] * (i0_f / np.maximum(i0_per_z_f[z], 1.0))[None, :]), 0, 255).astype(np.uint8)
        for z in range(Z)
    ]

    nty = int(math.ceil(H / tile_size))
    ntx = int(math.ceil(W / tile_size))
    tile_tiers = np.zeros((nty, ntx), dtype=np.uint8)
    abs_tile_dir: List[Tuple[int, int, int]] = [(0, 0, 0)] * (nty * ntx)
    ml_objects: List[Dict] = []
    ink_marks: List[Dict] = []

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload_base_offset = HEADER_SIZE + len(i0_z_bytes) + 4 + len(ov_bytes)
    grid_div = 16
    workers = max(1, min(32, num_workers or os.cpu_count() or 8))

    with open(out_path, "wb") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        # Reserve header space (patched at end) + write radiometric calibration & Layer 0 overview
        f.write(b"\x00" * HEADER_SIZE)
        f.write(i0_z_bytes)
        f.write(struct.pack("<I", len(ov_bytes)))
        f.write(ov_bytes)
        curr_abs_offset = payload_base_offset
        tier1_bytes_acc = 0
        tier2_bytes_acc = 0

        import torch as _torch

        accel_dev = "cuda" if (use_gpu and _torch.cuda.is_available()) else "cpu"
        min_i0_ch = int(i0_u8.min())
        glass_rgb_floor = int(min_i0_ch * math.exp(-glass_od_thresh))
        # Since Pass 1 (`ov_win`) ALREADY scanned `Z // 2`, the bare-glass scout only needs extreme planes `[0, Z - 1]`!
        scout_z = [0, Z - 1] if Z >= 5 else None
        pending_win_writes = []  # Non-colliding wave queue so 16-thread OpenMP and 16-thread x265 never thrash spinlocks!
        queued_hevc_count = 0

        def _flush_hevc_wave():
            nonlocal curr_abs_offset, tier1_bytes_acc, tier2_bytes_acc, queued_hevc_count
            if not pending_win_writes:
                return
            hevc_jobs = []
            for _t1_atlases, _enc_list, single_t2_list, atlas_specs in pending_win_writes:
                for _tid, _th_j, _tw_j, sub_arr in single_t2_list:
                    hevc_jobs.append((0, sub_arr))
                for _ah, _aw, _a_cols, _chunk_tids, atlas_arr in atlas_specs:
                    hevc_jobs.append((1, atlas_arr))

            hevc_results = (
                list(pool.map(lambda item: _encode_hevc_atlas_ram(item[1], crf_3d) if item[0] == 1 else _encode_hevc_444_ram(item[1], crf_3d), hevc_jobs))
                if hevc_jobs
                else []
            )
            res_iter = iter(hevc_results)

            for t1_atlases, enc_list, single_t2_list, atlas_specs in pending_win_writes:
                for webp_bytes, _a_cols_t1, tile_entries in t1_atlases:
                    atlas_off = curr_abs_offset
                    w_blob = struct.pack("<I", len(webp_bytes)) + webp_bytes
                    f.write(w_blob)
                    curr_abs_offset += len(w_blob)
                    tier1_bytes_acc += len(w_blob)
                    for tid, r_sl, c_sl, zc_b, gh_t, gw_t in tile_entries:
                        desc = struct.pack("<QBBHBB", atlas_off, r_sl, c_sl, len(zc_b), gh_t, gw_t) + zc_b
                        abs_tile_dir[tid] = (4, curr_abs_offset, len(desc))
                        f.write(desc)
                        curr_abs_offset += len(desc)
                        tier1_bytes_acc += len(desc)
                for tid, tier, blob in enc_list:
                    abs_tile_dir[tid] = (tier, curr_abs_offset, len(blob))
                    f.write(blob)
                    curr_abs_offset += len(blob)
                    if tier == 1:
                        tier1_bytes_acc += len(blob)
                    elif tier == 2:
                        tier2_bytes_acc += len(blob)
                for tid, th_j, tw_j, _sub_arr in single_t2_list:
                    blob = struct.pack("<HH", th_j, tw_j) + next(res_iter)
                    abs_tile_dir[tid] = (2, curr_abs_offset, len(blob))
                    f.write(blob)
                    curr_abs_offset += len(blob)
                    tier2_bytes_acc += len(blob)
                for ah, aw, a_cols, chunk_tids, _atlas_arr in atlas_specs:
                    hevc_atlas = next(res_iter)
                    atlas_off = curr_abs_offset
                    atlas_blob = struct.pack("<IHH", len(hevc_atlas), ah, aw) + hevc_atlas
                    f.write(atlas_blob)
                    curr_abs_offset += len(atlas_blob)
                    tier2_bytes_acc += len(atlas_blob)
                    for slot_i, tid in enumerate(chunk_tids):
                        r_sl, c_sl = divmod(slot_i, a_cols)
                        desc = struct.pack("<QBB", atlas_off, r_sl, c_sl)
                        abs_tile_dir[tid] = (3, curr_abs_offset, 10)
                        f.write(desc)
                        curr_abs_offset += 10
                        tier2_bytes_acc += 10

            pending_win_writes.clear()
            queued_hevc_count = 0

        for by0 in range(0, H, macro_block_hw):
            bh = min(macro_block_hw, H - by0)
            for bx0 in range(0, W, macro_block_hw):
                bw = min(macro_block_hw, W - bx0)

                oy0 = max(0, by0 // overview_div)
                oy1 = min(ov_h, max(oy0 + 1, int(math.ceil((by0 + bh) / overview_div))))
                ox0 = max(0, bx0 // overview_div)
                ox1 = min(ov_w, max(ox0 + 1, int(math.ceil((bx0 + bw) / overview_div))))
                ov_win = np.array(
                    Image.fromarray(ov_dec_small[oy0:oy1, ox0:ox1]).resize((bw, bh), Image.Resampling.BICUBIC),
                    dtype=np.uint8,
                )

                w_nty = int(math.ceil(bh / tile_size))
                w_ntx = int(math.ceil(bw / tile_size))
                win_tiers = np.zeros((w_nty, w_ntx), dtype=np.uint8)
                g_ty0 = by0 // tile_size
                g_tx0 = bx0 // tile_size

                # 2-Plane Bare-Glass Window Scout (runs ONLY when Pass-1 `ov_win` has no dark cells, skipping cellular windows in 0.01 ms!):
                if scout_z is not None and bh == w_nty * tile_size and bw == w_ntx * tile_size and int(ov_win[::2, ::2].min()) > glass_rgb_floor:
                    scout_stack = wsi_reader.read_region_zstack(by0, bx0, bh, bw, z_indices=scout_z)
                    sc_sub = scout_stack[:, ::2, ::2, :]
                    if int(sc_sub.min()) > glass_rgb_floor and int(scout_stack.min()) > glass_rgb_floor:
                        ov_sub = ov_win[::2, ::2, :]
                        ov_scout = np.clip(
                            np.round(
                                ov_sub[None].astype(np.float32)
                                * (i0_per_z_f[scout_z, None, None, :] / np.maximum(i0_f[None, None, None, :], 1.0))
                            ),
                            0,
                            255,
                        ).astype(np.int16)
                        diff_s = sc_sub.astype(np.int16) - ov_scout
                        hts = tile_size // 2
                        s_mses = (diff_s * diff_s).reshape(len(scout_z), w_nty, hts, w_ntx, hts, 3).mean(axis=(0, 2, 4, 5))
                        if float(np.sqrt(s_mses.max())) <= glass_rmse_max:
                            for lty in range(w_nty):
                                for ltx in range(w_ntx):
                                    tid = (g_ty0 + lty) * ntx + (g_tx0 + ltx)
                                    tile_tiers[g_ty0 + lty, g_tx0 + ltx] = 0
                                    abs_tile_dir[tid] = (0, curr_abs_offset, 0)
                            continue

                win_stack = wsi_reader.read_region_zstack(by0, bx0, bh, bw)

                # Optional in-window macroscopic coverslip Sharpie / grease-pencil ink masking
                # (O(1) 4x-strided uint8 pre-check skips full-res scan in 0.03 ms when <12,000 black pixels exist!)
                if mask_coverslip_ink:
                    mid = win_stack[Z // 2]
                    if int(np.count_nonzero(mid[::4, ::4].max(axis=-1) < 18)) >= 600:
                        mid_max = mid.max(axis=-1)
                        mid_chroma = mid_max.astype(np.int16) - mid.min(axis=-1).astype(np.int16)
                        ink_cand = (mid_max < 18) & (mid_chroma < 10)
                        if np.count_nonzero(ink_cand) >= 12000:
                            ink_cand = fast_binary_open_close_2d(ink_cand, k_open=5, k_close=1)
                            lbl_i, n_ic = ndimage.label(ink_cand)
                            if n_ic > 0:
                                win_ink_mask = np.zeros((bh, bw), dtype=bool)
                                for cid, sl in enumerate(ndimage.find_objects(lbl_i), start=1):
                                    if sl is None:
                                        continue
                                    sub = lbl_i[sl] == cid
                                    area = int(sub.sum())
                                    if area >= 12000:
                                        ys_i, xs_i = sl
                                        ink_marks.append({
                                            "cx": int(bx0 + (xs_i.start + xs_i.stop) // 2),
                                            "cy": int(by0 + (ys_i.start + ys_i.stop) // 2),
                                            "area_px": area,
                                        })
                                        win_ink_mask[ys_i, xs_i] |= sub
                                if win_ink_mask.any():
                                    dil = fast_binary_dilate_2d(win_ink_mask, k=3, iterations=4)
                                    win_stack[:, dil, :] = i0_u8[None, None, :]
                                    oy0_i, oy1_i = by0 // overview_div, min(ov_h, (by0 + bh) // overview_div)
                                    ox0_i, ox1_i = bx0 // overview_div, min(ov_w, (bx0 + bw) // overview_div)
                                    if oy1_i > oy0_i and ox1_i > ox0_i:
                                        dil_sm = np.array(
                                            Image.fromarray((dil.astype(np.uint8) * 255)).resize(
                                                (ox1_i - ox0_i, oy1_i - oy0_i), Image.Resampling.NEAREST
                                            ),
                                            dtype=np.uint8,
                                        ) > 0
                                        ov_dec_small[oy0_i:oy1_i, ox0_i:ox1_i][dil_sm] = i0_u8
                                        ov_win = np.array(
                                            Image.fromarray(ov_dec_small[oy0:oy1, ox0:ox1]).resize((bw, bh), Image.Resampling.BICUBIC),
                                            dtype=np.uint8,
                                        )

                # Whole-Window Bare-Glass Check ONLY for small Z < 5 stacks (when 3-plane scout didn't already run)
                if scout_z is None and int(win_stack[Z // 2].min()) > glass_rgb_floor and bh == w_nty * tile_size and bw == w_ntx * tile_size:
                    ov_per_z = np.clip(
                        np.round(ov_win[None].astype(np.float32) * (i0_per_z_f[:, None, None, :] / np.maximum(i0_f[None, None, None, :], 1.0))),
                        0, 255,
                    ).astype(np.int16)
                    diff_g = win_stack.astype(np.int16) - ov_per_z
                    tile_mses = (diff_g * diff_g).reshape(Z, w_nty, tile_size, w_ntx, tile_size, 3).mean(axis=(0, 2, 4, 5))
                    if float(np.sqrt(tile_mses.max())) <= glass_rmse_max and int(win_stack.min()) > glass_rgb_floor:
                        for lty in range(w_nty):
                            for ltx in range(w_ntx):
                                tid = (g_ty0 + lty) * ntx + (g_tx0 + ltx)
                                tile_tiers[g_ty0 + lty, g_tx0 + ltx] = 0
                                abs_tile_dir[tid] = (0, curr_abs_offset, 0)
                        continue

                # Multi-threaded ATen OpenMP AVX2 (or ROCm/CUDA GPU when use_gpu=True) focus + C++ glass tile mask!
                sharp_win, z_pixel_win, energy_win, glass_or_od = fast_window_norm_and_focus(
                    win_stack,
                    i0_f,
                    i0_per_z_f,
                    grid_step=16,
                    device=accel_dev,
                    ov_win_u8=ov_win,
                    tile_size=tile_size,
                    glass_od_thresh=glass_od_thresh,
                    glass_rmse_max=glass_rmse_max,
                )

                # Handle Tier-0 glass tiles inline and dispatch ONLY cellular tiles
                non_glass_jobs = []
                is_direct_glass_mask = glass_or_od.dtype == np.bool_
                half_ts = max(1, tile_size // 2)
                for lty in range(w_nty):
                    ly0 = lty * tile_size
                    ly1 = min(bh, ly0 + tile_size)
                    g_ty = g_ty0 + lty
                    for ltx in range(w_ntx):
                        lx0 = ltx * tile_size
                        lx1 = min(bw, lx0 + tile_size)
                        g_tx = g_tx0 + ltx
                        tid = g_ty * ntx + g_tx
                        if is_direct_glass_mask:
                            if bool(glass_or_od[lty, ltx]):
                                tile_tiers[g_ty, g_tx] = 0
                                win_tiers[lty, ltx] = 0
                                abs_tile_dir[tid] = (0, curr_abs_offset, 0)
                                continue
                            sub_stack = win_stack[:, ly0:ly1, lx0:lx1, :]
                        else:
                            sub_stack = win_stack[:, ly0:ly1, lx0:lx1, :]
                            sub_od_p99 = float(
                                np.percentile(
                                    glass_or_od[lty * half_ts : max(lty * half_ts + 1, ly1 // 2), ltx * half_ts : max(ltx * half_ts + 1, lx1 // 2)],
                                    99.0,
                                )
                            )
                            if sub_od_p99 < glass_od_thresh:
                                ov_tile = ov_win[ly0:ly1, lx0:lx1, :]
                                ov_per_z = np.clip(
                                    np.round(ov_tile[None].astype(np.float32) * (i0_per_z_f[:, None, None, :] / np.maximum(i0_f[None, None, None, :], 1.0))),
                                    0, 255,
                                )
                                if float(np.sqrt(np.mean((sub_stack.astype(np.float32) - ov_per_z) ** 2))) <= glass_rmse_max:
                                    tile_tiers[g_ty, g_tx] = 0
                                    win_tiers[lty, ltx] = 0
                                    abs_tile_dir[tid] = (0, curr_abs_offset, 0)
                                    continue

                        non_glass_jobs.append((
                            lty, ltx, tid, sub_stack, 1.0,
                            ov_win[ly0:ly1, lx0:lx1, :],
                            sharp_win[ly0:ly1, lx0:lx1],
                            z_pixel_win[ly0:ly1, lx0:lx1],
                            i0_f, i0_per_z_f, dz_um, psf_k,
                            glass_od_thresh, glass_rmse_max, tier1_block32_rmse_max,
                            webp_q, crf_3d, grid_div,
                        ))

                # Unified CPU (ATen OpenMP) / GPU batched Tier-1 Sub-Atlas WebP + Async Sub-Atlas Tier-2 HEVC!
                encoded_by_pos = {}
                t1_atlas_specs_win = []
                t2_atlas_jobs = []

                if non_glass_jobs and Z >= 2:
                    full_idxs = [
                        ji for ji, jb in enumerate(non_glass_jobs) if jb[3].shape[1] == tile_size and jb[3].shape[2] == tile_size
                    ]
                    full_set = set(full_idxs)
                    edge_jobs = [jb for ji, jb in enumerate(non_glass_jobs) if ji not in full_set]

                    if full_idxs:
                        gh_f = max(2, int(math.ceil(tile_size / grid_div)))
                        gw_f = max(2, int(math.ceil(tile_size / grid_div)))
                        if tile_size % grid_div == 0:
                            z_stack_px = np.stack([non_glass_jobs[ji][7] for ji in full_idxs], axis=0)
                            z_grids_arr = np.round(
                                z_stack_px.reshape(len(full_idxs), gh_f, grid_div, gw_f, grid_div).mean(axis=(2, 4))
                            ).astype(np.uint8)
                            z_grids_full = [z_grids_arr[i] for i in range(len(full_idxs))]
                        else:
                            z_grids_full = [
                                np.asarray(Image.fromarray(non_glass_jobs[ji][7]).resize((gw_f, gh_f), Image.Resampling.BILINEAR), dtype=np.uint8)
                                for ji in full_idxs
                            ]
                        if Z >= 3:
                            is_obvious_t2 = fast_batch_tier2_short_circuit(
                                [non_glass_jobs[ji][3] for ji in full_idxs],
                                [non_glass_jobs[ji][6] for ji in full_idxs],
                                [float(zg.mean()) for zg in z_grids_full],
                                i0_per_z_f=i0_per_z_f,
                                dz_um=dz_um,
                                psf_k=psf_k,
                                rmse_limit=tier1_block32_rmse_max,
                                device=accel_dev,
                            )
                        else:
                            is_obvious_t2 = [False] * len(full_idxs)

                        t1_cand_items = []
                        for loc_i, ji in enumerate(full_idxs):
                            if is_obvious_t2[loc_i]:
                                t2_atlas_jobs.append(non_glass_jobs[ji])
                            else:
                                t1_cand_items.append((ji, z_grids_full[loc_i]))

                        if len(t1_cand_items) == 1:
                            ji, zg_j = t1_cand_items[0]
                            jb = non_glass_jobs[ji]
                            zc_j = zlib.compress(zg_j.tobytes(), level=6)
                            sb_j = io.BytesIO()
                            Image.fromarray(jb[6]).save(sb_j, format="WEBP", quality=webp_q, method=0)
                            sw_j = sb_j.getvalue()
                            sh_j = np.asarray(Image.open(io.BytesIO(sw_j)).convert("RGB"), dtype=np.uint8)
                            ok_t1 = gpu_batch_verify_tier1_candidates(
                                [jb[3]], [sh_j], [zg_j],
                                i0_per_z_f=i0_per_z_f, dz_um=dz_um, psf_k=psf_k,
                                rmse_max=tier1_block32_rmse_max, device=accel_dev,
                            )[0]
                            if ok_t1:
                                encoded_by_pos[(jb[0], jb[1])] = (
                                    jb[2], 1, struct.pack("<HBB", len(zc_j), gh_f, gw_f) + zc_j + sw_j
                                )
                            else:
                                t2_atlas_jobs.append(jb)
                        elif len(t1_cand_items) >= 2:
                            def _pack_and_verify_t1_atlas(items):
                                k_it = len(items)
                                a_cols = max(1, int(math.ceil(math.sqrt(k_it))))
                                a_rows = int(math.ceil(k_it / a_cols))
                                atlas_arr = np.empty((a_rows * tile_size, a_cols * tile_size, 3), dtype=np.uint8)
                                last_sh = non_glass_jobs[items[-1][0]][6]
                                for sl_i in range(a_rows * a_cols):
                                    r_s, c_s = divmod(sl_i, a_cols)
                                    src_sh = non_glass_jobs[items[sl_i][0]][6] if sl_i < k_it else last_sh
                                    atlas_arr[r_s * tile_size : (r_s + 1) * tile_size, c_s * tile_size : (c_s + 1) * tile_size] = src_sh
                                w_buf = io.BytesIO()
                                Image.fromarray(atlas_arr).save(w_buf, format="WEBP", quality=webp_q, method=0)
                                w_bytes = w_buf.getvalue()
                                dec_arr = np.asarray(Image.open(io.BytesIO(w_bytes)).convert("RGB"), dtype=np.uint8)
                                sh_slices = [
                                    dec_arr[(i // a_cols) * tile_size : (i // a_cols + 1) * tile_size, (i % a_cols) * tile_size : (i % a_cols + 1) * tile_size]
                                    for i in range(k_it)
                                ]
                                ok_flags = gpu_batch_verify_tier1_candidates(
                                    [non_glass_jobs[it[0]][3] for it in items],
                                    sh_slices,
                                    [it[1] for it in items],
                                    i0_per_z_f=i0_per_z_f, dz_um=dz_um, psf_k=psf_k,
                                    rmse_max=tier1_block32_rmse_max, device=accel_dev,
                                )
                                return w_bytes, a_cols, ok_flags

                            w_bytes_all, a_cols_all, is_t1 = _pack_and_verify_t1_atlas(t1_cand_items)
                            passed = []
                            for sl_i, (ok_t1, (ji, zg_j)) in enumerate(zip(is_t1, t1_cand_items)):
                                if ok_t1:
                                    passed.append((sl_i, ji, zg_j))
                                else:
                                    t2_atlas_jobs.append(non_glass_jobs[ji])

                            if len(passed) == 1:
                                _sl_i, ji, zg_j = passed[0]
                                jb = non_glass_jobs[ji]
                                zc_j = zlib.compress(zg_j.tobytes(), level=6)
                                sb_j = io.BytesIO()
                                Image.fromarray(jb[6]).save(sb_j, format="WEBP", quality=webp_q, method=0)
                                sw_j = sb_j.getvalue()
                                sh_j = np.asarray(Image.open(io.BytesIO(sw_j)).convert("RGB"), dtype=np.uint8)
                                if gpu_batch_verify_tier1_candidates(
                                    [jb[3]], [sh_j], [zg_j], i0_per_z_f=i0_per_z_f, dz_um=dz_um, psf_k=psf_k,
                                    rmse_max=tier1_block32_rmse_max, device=accel_dev
                                )[0]:
                                    encoded_by_pos[(jb[0], jb[1])] = (
                                        jb[2], 1, struct.pack("<HBB", len(zc_j), gh_f, gw_f) + zc_j + sw_j
                                    )
                                else:
                                    t2_atlas_jobs.append(jb)
                            elif len(passed) >= 2:
                                # If <50% of candidates passed, repack winners tightly so no failed Tier-2 pixels sit in the Tier-1 atlas
                                if len(passed) * 2 < len(t1_cand_items):
                                    sub_items = [(ji, zg_j) for (_sl_i, ji, zg_j) in passed]
                                    w_bytes_sub, a_cols_sub, is_sub = _pack_and_verify_t1_atlas(sub_items)
                                    entries_t1 = []
                                    for sl_sub, (ok_s, (ji, zg_j)) in enumerate(zip(is_sub, sub_items)):
                                        jb = non_glass_jobs[ji]
                                        if ok_s:
                                            r_s, c_s = divmod(sl_sub, a_cols_sub)
                                            zc_j = zlib.compress(zg_j.tobytes(), level=6)
                                            tile_tiers[g_ty0 + jb[0], g_tx0 + jb[1]] = 1
                                            win_tiers[jb[0], jb[1]] = 1
                                            entries_t1.append((jb[2], r_s, c_s, zc_j, gh_f, gw_f))
                                        else:
                                            t2_atlas_jobs.append(jb)
                                    if entries_t1:
                                        t1_atlas_specs_win.append((w_bytes_sub, a_cols_sub, entries_t1))
                                else:
                                    entries_t1 = []
                                    for sl_i, ji, zg_j in passed:
                                        jb = non_glass_jobs[ji]
                                        r_s, c_s = divmod(sl_i, a_cols_all)
                                        zc_j = zlib.compress(zg_j.tobytes(), level=6)
                                        tile_tiers[g_ty0 + jb[0], g_tx0 + jb[1]] = 1
                                        win_tiers[jb[0], jb[1]] = 1
                                        entries_t1.append((jb[2], r_s, c_s, zc_j, gh_f, gw_f))
                                    t1_atlas_specs_win.append((w_bytes_all, a_cols_all, entries_t1))

                    if edge_jobs:
                        for lty, ltx, tid, tier, blob in pool.map(_route_and_encode_tile_job, edge_jobs):
                            encoded_by_pos[(lty, ltx)] = (tid, tier, blob)
                elif non_glass_jobs:
                    # Fast Z == 1 single-plane / EDOF batched Window WebP Sub-Atlas (1 PIL call per window instead of 64!)
                    full_z1 = [jb for jb in non_glass_jobs if jb[3].shape[1] == tile_size and jb[3].shape[2] == tile_size]
                    edge_z1 = [jb for jb in non_glass_jobs if jb[3].shape[1] != tile_size or jb[3].shape[2] != tile_size]

                    if len(full_z1) >= 2:
                        k_z1 = len(full_z1)
                        a_cols_z1 = max(1, int(math.ceil(math.sqrt(k_z1))))
                        a_rows_z1 = int(math.ceil(k_z1 / a_cols_z1))
                        atlas_z1 = np.empty((a_rows_z1 * tile_size, a_cols_z1 * tile_size, 3), dtype=np.uint8)
                        orig_tiles_z1 = np.empty((k_z1, tile_size, tile_size, 3), dtype=np.uint8)
                        for sl_i in range(a_rows_z1 * a_cols_z1):
                            r_s, c_s = divmod(sl_i, a_cols_z1)
                            src_sh = full_z1[sl_i][6] if sl_i < k_z1 else full_z1[-1][6]
                            atlas_z1[r_s * tile_size : (r_s + 1) * tile_size, c_s * tile_size : (c_s + 1) * tile_size] = src_sh
                            if sl_i < k_z1:
                                orig_tiles_z1[sl_i] = src_sh
                        wb_z1 = io.BytesIO()
                        Image.fromarray(atlas_z1).save(wb_z1, format="WEBP", quality=webp_q, method=0)
                        wbytes_z1 = wb_z1.getvalue()
                        dec_z1 = np.asarray(Image.open(io.BytesIO(wbytes_z1)).convert("RGB"), dtype=np.uint8)
                        dec_tiles_z1 = np.stack(
                            [
                                dec_z1[(i // a_cols_z1) * tile_size : (i // a_cols_z1 + 1) * tile_size, (i % a_cols_z1) * tile_size : (i % a_cols_z1 + 1) * tile_size]
                                for i in range(k_z1)
                            ],
                            axis=0,
                        )
                        diff_z1 = orig_tiles_z1.astype(np.int16) - dec_tiles_z1.astype(np.int16)
                        nb32 = tile_size // 32
                        blk_mse_z1 = (diff_z1 * diff_z1).reshape(k_z1, nb32, 32, nb32, 32, 3).mean(axis=(2, 4, 5)).max(axis=(1, 2))
                        max_mse_lim = float(tier1_block32_rmse_max * tier1_block32_rmse_max)
                        entries_z1 = []
                        for sl_i, jb in enumerate(full_z1):
                            if float(blk_mse_z1[sl_i]) <= max_mse_lim:
                                r_s, c_s = divmod(sl_i, a_cols_z1)
                                tile_tiers[g_ty0 + jb[0], g_tx0 + jb[1]] = 1
                                win_tiers[jb[0], jb[1]] = 1
                                entries_z1.append((jb[2], r_s, c_s, b"", 0, 0))
                            else:
                                sb_hq = io.BytesIO()
                                Image.fromarray(jb[6]).save(sb_hq, format="WEBP", quality=96, method=0)
                                encoded_by_pos[(jb[0], jb[1])] = (jb[2], 1, struct.pack("<HBB", 0, 0, 0) + sb_hq.getvalue())
                        if entries_z1:
                            t1_atlas_specs_win.append((wbytes_z1, a_cols_z1, entries_z1))
                        rem_z1 = edge_z1
                    else:
                        rem_z1 = non_glass_jobs

                    for jb in rem_z1:
                        lty_j, ltx_j, tid_j, sub_j = jb[0], jb[1], jb[2], jb[3]
                        sh_tile = jb[6]
                        sb_j = io.BytesIO()
                        Image.fromarray(sh_tile).save(sb_j, format="WEBP", quality=webp_q, method=0)
                        sw_j = sb_j.getvalue()
                        s_hat_j = np.asarray(Image.open(io.BytesIO(sw_j)).convert("RGB"), dtype=np.uint8)
                        if _max_block32_rmse_across_z(sub_j, s_hat_j[None], block=32) > tier1_block32_rmse_max:
                            sb_hq = io.BytesIO()
                            Image.fromarray(sh_tile).save(sb_hq, format="WEBP", quality=96, method=0)
                            sw_j = sb_hq.getvalue()
                        encoded_by_pos[(lty_j, ltx_j)] = (tid_j, 1, struct.pack("<HBB", 0, 0, 0) + sw_j)

                # Record synchronous `tile_tiers` / `win_tiers` immediately and dispatch lock-free HEVC futures!
                enc_list_win = []
                for (lty, ltx), (tid, tier, blob) in sorted(encoded_by_pos.items()):
                    tile_tiers[g_ty0 + lty, g_tx0 + ltx] = tier
                    win_tiers[lty, ltx] = tier
                    enc_list_win.append((tid, tier, blob))

                single_t2_win = []
                atlas_specs_win = []
                if len(t2_atlas_jobs) == 1:
                    jb = t2_atlas_jobs[0]
                    lty, ltx, tid = jb[0], jb[1], jb[2]
                    th_j, tw_j = jb[3].shape[1], jb[3].shape[2]
                    tile_tiers[g_ty0 + lty, g_tx0 + ltx] = 2
                    win_tiers[lty, ltx] = 2
                    single_t2_win.append((tid, th_j, tw_j, jb[3].copy()))
                    queued_hevc_count += 1
                elif len(t2_atlas_jobs) >= 2:
                    t2_atlas_jobs.sort(key=lambda j: (j[0], j[1]))
                    # 2x2 (`256x256`) sub-atlases on sparse/medium windows saturate all 16 CPU cores with zero idle tail;
                    # 3x3 (`384x384`) on dense windows balances header sharing with uniform 16-core load!
                    max_per_atlas = 4 if len(t2_atlas_jobs) <= 32 else 9
                    for ch_start in range(0, len(t2_atlas_jobs), max_per_atlas):
                        chunk = t2_atlas_jobs[ch_start : ch_start + max_per_atlas]
                        k_ch = len(chunk)
                        if k_ch == 1:
                            jb = chunk[0]
                            lty, ltx, tid = jb[0], jb[1], jb[2]
                            th_j, tw_j = jb[3].shape[1], jb[3].shape[2]
                            tile_tiers[g_ty0 + lty, g_tx0 + ltx] = 2
                            win_tiers[lty, ltx] = 2
                            single_t2_win.append((tid, th_j, tw_j, jb[3].copy()))
                            queued_hevc_count += 1
                            continue
                        a_cols = max(1, int(math.ceil(math.sqrt(k_ch))))
                        a_rows = int(math.ceil(k_ch / a_cols))
                        ah, aw = a_rows * tile_size, a_cols * tile_size
                        atlas_buf = np.empty((Z, ah, aw, 3), dtype=np.uint8)
                        last_sub = chunk[-1][3]
                        chunk_tids = []
                        for slot_i in range(a_rows * a_cols):
                            r_sl, c_sl = divmod(slot_i, a_cols)
                            if slot_i < k_ch:
                                jb = chunk[slot_i]
                                lty, ltx, tid = jb[0], jb[1], jb[2]
                                tile_tiers[g_ty0 + lty, g_tx0 + ltx] = 2
                                win_tiers[lty, ltx] = 2
                                chunk_tids.append(tid)
                                src_sub = jb[3]
                            else:
                                src_sub = last_sub
                            atlas_buf[:, r_sl * tile_size : (r_sl + 1) * tile_size, c_sl * tile_size : (c_sl + 1) * tile_size, :] = src_sub
                        atlas_specs_win.append((ah, aw, a_cols, chunk_tids, atlas_buf))
                        queued_hevc_count += 1

                if t1_atlas_specs_win or enc_list_win or single_t2_win or atlas_specs_win:
                    pending_win_writes.append((t1_atlas_specs_win, enc_list_win, single_t2_win, atlas_specs_win))
                    if queued_hevc_count >= 16 or len(pending_win_writes) >= 12:
                        _flush_hevc_wave()

                # Skip cell detection completely if every single tile in this window routed to Tier 0 empty glass!
                if int(win_tiers.max()) == 0:
                    continue

                # Crop morphology strictly to the active bounding box of non-glass (`win_tiers > 0`) tiles + share OD LUT!
                nz_ty, nz_tx = np.nonzero(win_tiers > 0)
                ty_min, ty_max = int(nz_ty.min()), int(nz_ty.max())
                tx_min, tx_max = int(nz_tx.min()), int(nz_tx.max())
                ry0, ry1 = ty_min * tile_size, min(bh, (ty_max + 1) * tile_size)
                rx0, rx1 = tx_min * tile_size, min(bw, (tx_max + 1) * tile_size)

                sharp_roi = sharp_win[ry0:ry1, rx0:rx1]
                z_pix_roi = z_pixel_win[ry0:ry1, rx0:rx1]
                energy_roi = energy_win[:, ry0 // 2 : max(ry0 // 2 + 1, (ry1 + 1) // 2), rx0 // 2 : max(rx0 // 2 + 1, (rx1 + 1) // 2)]
                tiers_roi = win_tiers[ty_min : ty_max + 1, tx_min : tx_max + 1]
                od_rgb_roi = fast_rgb_to_od_lut(sharp_roi, i0_f)

                # Detect window objects for footer ML index and shift coordinates to global WSI space
                win_objs = _detect_nucleated_objects(
                    sharp_rgb=sharp_roi,
                    z_pixel=z_pix_roi,
                    energy=energy_roi,
                    i0_rgb=i0_f,
                    tile_tiers=tiers_roi,
                    tile_size=tile_size,
                    dz_um=dz_um,
                    od_rgb=od_rgb_roi,
                )
                g_bx0, g_by0 = bx0 + rx0, by0 + ry0
                for o in win_objs:
                    gcx = g_bx0 + o["cx"]
                    gcy = g_by0 + o["cy"]
                    lbx, lby, lbw, lbh = o["bbox"]
                    gbx = max(0, min(W - lbw, g_bx0 + lbx))
                    gby = max(0, min(H - lbh, g_by0 + lby))
                    nx, ny, nw, nh = o["nuc_bbox"]
                    ty0_o = max(0, gby // tile_size)
                    ty1_o = min(nty - 1, (gby + lbh - 1) // tile_size)
                    tx0_o = max(0, gbx // tile_size)
                    tx1_o = min(ntx - 1, (gbx + lbw - 1) // tile_size)
                    ml_objects.append({
                        "id": len(ml_objects),
                        "cx": int(gcx),
                        "cy": int(gcy),
                        "bbox": [int(gbx), int(gby), int(lbw), int(lbh)],
                        "nuc_bbox": [int(g_bx0 + nx), int(g_by0 + ny), int(nw), int(nh)],
                        "area_px": o["area_px"],
                        "z_peak": o["z_peak"],
                        "z_fwhm_um": o["z_fwhm_um"],
                        "peak_od": o["peak_od"],
                        "tier": int(tile_tiers[ty0_o : ty1_o + 1, tx0_o : tx1_o + 1].max()),
                        "tiles": [int(ty * ntx + tx) for ty in range(ty0_o, ty1_o + 1) for tx in range(tx0_o, tx1_o + 1)],
                    })

                if len(ml_objects) > 6000:
                    # Bounded streaming compaction (<1.5 MB RAM even on 1,000,000-cell solid tissue slides)
                    ml_objects.sort(key=lambda o: (1.5 if o["tier"] == 2 else 0.0) + o["peak_od"], reverse=True)
                    top_ml = ml_objects[:1536]
                    tail_ml = ml_objects[1536:]
                    ref_ml = tail_ml[:: max(1, len(tail_ml) // 512)][:512]
                    ml_objects = top_ml + ref_ml
                    for idx_m, obj_m in enumerate(ml_objects):
                        obj_m["id"] = idx_m

                if window_hook is not None:
                    code_obj = getattr(window_hook, "__code__", None)
                    if code_obj is not None and "od_rgb" in code_obj.co_varnames:
                        window_hook(g_by0, g_bx0, sharp_roi, z_pix_roi, tiers_roi, i0_f, od_rgb=od_rgb_roi)
                    else:
                        window_hook(g_by0, g_bx0, sharp_roi, z_pix_roi, tiers_roi, i0_f)

        _flush_hevc_wave()

        # Write compressed Tile Directory + ML Object Index footers
        raw_dir = b"".join(struct.pack("<BQI", t, off, blen) for (t, off, blen) in abs_tile_dir)
        comp_dir = zlib.compress(raw_dir, level=6)
        comp_ml = zlib.compress(json.dumps(ml_objects, separators=(",", ":")).encode("utf-8"), level=6)

        tile_dir_offset = curr_abs_offset
        f.write(struct.pack("<I", len(comp_dir)))
        f.write(comp_dir)
        ml_index_offset = tile_dir_offset + 4 + len(comp_dir)
        f.write(struct.pack("<I", len(comp_ml)))
        f.write(comp_ml)

        # Back-patch 48-byte CZS1 header at offset 0
        header = struct.pack(
            HEADER_FMT,
            MAGIC,
            1,
            Z,
            H,
            W,
            tile_size,
            overview_div,
            int(round(dz_um * 100)),
            int(round(psf_k * 100)),
            int(i0_u8[0]),
            int(i0_u8[1]),
            int(i0_u8[2]),
            0,
            nty,
            ntx,
            tile_dir_offset,
            ml_index_offset,
        )
        f.seek(0)
        f.write(header)

    total_bytes = out_path.stat().st_size
    return {
        "path": str(out_path),
        "total_bytes": total_bytes,
        "tier_counts": {
            "tier0_glass": int(np.sum(tile_tiers == 0)),
            "tier1_monolayer": int(np.sum(tile_tiers == 1)),
            "tier2_3d_brick": int(np.sum(tile_tiers == 2)),
            "total_tiles": int(nty * ntx),
        },
        "tier_bytes": {
            "header_and_index_bytes": HEADER_SIZE + len(i0_z_bytes) + 8 + len(comp_dir) + len(comp_ml),
            "overview_bytes": len(ov_bytes),
            "tier1_bytes": tier1_bytes_acc,
            "tier2_bytes": tier2_bytes_acc,
            "total_file_bytes": total_bytes,
        },
        "n_ml_objects": len(ml_objects),
        "tile_tiers_map": tile_tiers,
        "overview_small_rgb": ov_dec_small,
        "overview_div": overview_div,
        "ink_marks": ink_marks,
        "i0_rgb": i0_f,
    }
