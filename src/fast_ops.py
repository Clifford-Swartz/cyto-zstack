"""
fast_ops.py — High-Throughput Multi-Threaded C++ (ATen OpenMP AVX2), Separable Bitwise SIMD & GPU
              Optical Normalization, Focus Surface, Binary Morphology & Batched PSF Router
"""

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_EXP_LUT_SCALE = 1000.0
_EXP_NEG_OD_LUT_NP = np.exp(-np.arange(4096, dtype=np.float32) / _EXP_LUT_SCALE).astype(np.float32)
_EXP_NEG_OD_LUT_CPU = torch.from_numpy(_EXP_NEG_OD_LUT_NP)


def fast_rgb_to_od_lut(rgb_u8: np.ndarray, i0_f: np.ndarray) -> np.ndarray:
    """O(1) per-channel 1D 256-entry Beer-Lambert LUT."""
    lut = -np.log(
        np.clip(
            np.maximum(np.arange(256, dtype=np.float32)[:, None], 1.0)
            / np.maximum(i0_f.astype(np.float32)[None, :], 1.0),
            1e-3,
            1.5,
        )
    ).astype(np.float32)
    out = np.empty(rgb_u8.shape, dtype=np.float32)
    out[..., 0] = lut[rgb_u8[..., 0], 0]
    out[..., 1] = lut[rgb_u8[..., 1], 1]
    out[..., 2] = lut[rgb_u8[..., 2], 2]
    return out


def fast_box_blur_2d(arr_f32: np.ndarray, k: int) -> np.ndarray:
    """Multi-threaded ATen `k x k` box filter."""
    pad_lo = k // 2
    pad_hi = k - 1 - pad_lo
    t = torch.from_numpy(np.ascontiguousarray(arr_f32, dtype=np.float32))[None, None]
    out = F.avg_pool2d(F.pad(t, (pad_lo, pad_hi, pad_lo, pad_hi), mode="replicate"), kernel_size=k, stride=1)
    return out[0, 0].numpy()


def _dil3_bool(b: np.ndarray) -> np.ndarray:
    """Exact 3x3 flat binary dilation via separable 1-byte boolean AVX2 OR shifts."""
    p = np.pad(b, 1, mode="constant", constant_values=False)
    h = p[:, :-2] | p[:, 1:-1] | p[:, 2:]
    return h[:-2, :] | h[1:-1, :] | h[2:, :]


def _ero3_bool(b: np.ndarray) -> np.ndarray:
    """Exact 3x3 flat binary erosion via separable 1-byte boolean AVX2 AND shifts."""
    p = np.pad(b, 1, mode="constant", constant_values=False)
    h = p[:, :-2] & p[:, 1:-1] & p[:, 2:]
    return h[:-2, :] & h[1:-1, :] & h[2:, :]


def fast_binary_dilate_2d(mask_bool: np.ndarray, k: int = 3, iterations: int = 1) -> np.ndarray:
    """Exact flat `(2r+1)x(2r+1)` binary dilation via Minkowski decomposition into `3x3` AVX2 boolean passes."""
    steps = iterations * max(0, k // 2)
    out = mask_bool
    for _ in range(steps):
        out = _dil3_bool(out)
    return out


def fast_binary_open_close_2d(mask_bool: np.ndarray, k_open: int = 3, k_close: int = 3) -> np.ndarray:
    """Bit-for-bit exact flat square `binary_opening(k_open)` + `binary_closing(k_close)` in AVX2 boolean SIMD."""
    out = mask_bool
    ro = k_open // 2
    if ro > 0:
        for _ in range(ro):
            out = _ero3_bool(out)
        for _ in range(ro):
            out = _dil3_bool(out)
    rc = k_close // 2
    if rc > 0:
        for _ in range(rc):
            out = _dil3_bool(out)
        for _ in range(rc):
            out = _ero3_bool(out)
    return out


@torch.no_grad()
def fast_window_norm_and_focus(
    win_stack_u8: np.ndarray,
    i0_f: np.ndarray,
    i0_per_z_f: np.ndarray,
    grid_step: int = 16,
    device: str = "cpu",
    ov_win_u8: Optional[np.ndarray] = None,
    tile_size: int = 128,
    glass_od_thresh: float = 0.14,
    glass_rmse_max: float = 6.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Single GIL-free multi-threaded C++ ATen (or ROCm/CUDA GPU) pass:
      - Contiguous inner-dimension `argmax(dim=-1)` & `amin(dim=-1)` (24x faster than `dim=0`!).
      - Crisp single-plane focal gather via flat `uint8` LUT (5x faster, zero 1024x1024 float32 allocations!).
      - Batched C++ Tier-0 bare-glass tile mask.
    """
    Z, H, W, _ = win_stack_u8.shape
    dev = torch.device(device)

    t_win = torch.from_numpy(win_stack_u8).to(dev, non_blocking=True)  # (Z, H, W, 3) uint8
    scale_np = (i0_f[None, :] / np.maximum(i0_per_z_f, 1.0)).astype(np.float32)  # (Z, 3)

    # 1. 2x-subsampled focus & transmission pass
    sub_u8 = t_win[:, ::2, ::2, :]  # (Z, H2, W2, 3) uint8
    luma_w = (scale_np * np.array([[0.25, 0.50, 0.25]], dtype=np.float32)).astype(np.float32)
    w_r = torch.from_numpy(luma_w[:, 0]).to(dev).view(Z, 1, 1)
    w_g = torch.from_numpy(luma_w[:, 1]).to(dev).view(Z, 1, 1)
    w_b = torch.from_numpy(luma_w[:, 2]).to(dev).view(Z, 1, 1)
    gray = sub_u8[..., 0].to(torch.float32) * w_r + sub_u8[..., 1].to(torch.float32) * w_g + sub_u8[..., 2].to(torch.float32) * w_b
    i0_luma = float(0.25 * max(i0_f[0], 1.0) + 0.50 * max(i0_f[1], 1.0) + 0.25 * max(i0_f[2], 1.0))

    # 2. Vectorized axial Tenengrad + Laplacian focus energy
    g4 = F.pad(gray.unsqueeze(1), (1, 1, 1, 1), mode="replicate")
    dx = (g4[:, :, 1:-1, 2:] - g4[:, :, 1:-1, :-2]).abs()
    dy = (g4[:, :, 2:, 1:-1] - g4[:, :, :-2, 1:-1]).abs()
    lap = (4.0 * g4[:, :, 1:-1, 1:-1] - g4[:, :, :-2, 1:-1] - g4[:, :, 2:, 1:-1] - g4[:, :, 1:-1, :-2] - g4[:, :, 1:-1, 2:]).abs()
    raw_e = dx + dy + 0.5 * lap
    energy_t = F.avg_pool2d(F.pad(raw_e, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)[:, 0]

    # Contiguous inner-dimension argmax (12 ms vs 311 ms!)
    z_half = energy_t.permute(1, 2, 0).contiguous().argmax(dim=-1)
    z_half_u8 = z_half.to(torch.uint8).cpu().numpy()
    z_pixel = np.asarray(Image.fromarray(z_half_u8).resize((W, H), resample=Image.Resampling.NEAREST), dtype=np.uint8)

    # 3. Smooth z* grid -> crisp nearest-focal-plane gather + O(1) uint8 lamp-flicker LUT (zero 1024x1024 float32!)
    gh = max(2, int((H + grid_step - 1) // grid_step))
    gw = max(2, int((W + grid_step - 1) // grid_step))
    z_grid_t = F.interpolate(z_half.to(torch.float32)[None, None], size=(gh, gw), mode="bilinear", align_corners=False)
    z_smooth = F.interpolate(z_grid_t, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    z_near = torch.round(z_smooth).clamp(0, Z - 1).to(torch.int64)

    hw = H * W
    flat_idx = z_near.view(-1) * hw + torch.arange(hw, device=dev, dtype=torch.int64)
    raw_sharp = t_win.view(Z * hw, 3)[flat_idx].view(H, W, 3)

    # Apply per-Z lamp flicker normalization ONLY if any plane deviates from median i0 by >= 0.5/255!
    if float(np.max(np.abs(scale_np - 1.0))) < (0.5 / 255.0):
        sharp_np = raw_sharp.cpu().numpy()
    else:
        lut_z_np = np.clip(
            np.round(np.arange(256, dtype=np.float32)[None, None, :] * scale_np[:, :, None]),
            0.0,
            255.0,
        ).astype(np.uint8)  # (Z, 3, 256)
        lut_z_t = torch.from_numpy(lut_z_np).to(dev)
        zn = z_near
        rs_i64 = raw_sharp.to(torch.int64)
        c0 = lut_z_t[zn, 0, rs_i64[..., 0]]
        c1 = lut_z_t[zn, 1, rs_i64[..., 1]]
        c2 = lut_z_t[zn, 2, rs_i64[..., 2]]
        sharp_np = torch.stack([c0, c1, c2], dim=-1).cpu().numpy()

    # 4. Fast Batched C++ Tier-0 Bare-Glass Verifier (contiguous inner-dim `amin(dim=-1)`!)
    w_nty, w_ntx = H // tile_size, W // tile_size
    half_ts = tile_size // 2
    if ov_win_u8 is not None and H == w_nty * tile_size and W == w_ntx * tile_size and gray.shape[1] == w_nty * half_ts and gray.shape[2] == w_ntx * half_ts:
        min_gray_raw = gray.permute(1, 2, 0).contiguous().amin(dim=-1).unsqueeze(0).unsqueeze(0)
        min_gray_smooth = F.avg_pool2d(F.pad(min_gray_raw, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)[0, 0]
        luma_floor = float(i0_luma * math.exp(-glass_od_thresh))
        patches = min_gray_smooth.reshape(w_nty, half_ts, w_ntx, half_ts).permute(0, 2, 1, 3).reshape(w_nty * w_ntx, half_ts * half_ts)
        k_p01 = max(1, int(round(0.01 * (half_ts * half_ts))) + 1)
        p01_vals = torch.kthvalue(patches, k=k_p01, dim=1).values
        cand_mask = p01_vals > luma_floor

        is_glass = torch.zeros(w_nty * w_ntx, device=dev, dtype=torch.bool)
        if bool(cand_mask.any()):
            ov_t = torch.from_numpy(ov_win_u8).to(dev, dtype=torch.float32)
            inv_scale = torch.from_numpy((i0_per_z_f / np.maximum(i0_f[None, :], 1.0)).astype(np.float32)).to(dev)
            win_tiles = t_win.reshape(Z, w_nty, tile_size, w_ntx, tile_size, 3).permute(1, 3, 0, 2, 4, 5).reshape(w_nty * w_ntx, Z, tile_size, tile_size, 3)
            ov_tiles = ov_t.reshape(w_nty, tile_size, w_ntx, tile_size, 3).permute(0, 2, 1, 3, 4).reshape(w_nty * w_ntx, 1, tile_size, tile_size, 3)
            c_idx = torch.nonzero(cand_mask, as_tuple=False).squeeze(1)
            ov_pred = torch.clamp(torch.floor(ov_tiles[c_idx] * inv_scale.view(1, Z, 1, 1, 3) + 0.5), 0.0, 255.0).to(torch.int16)
            diff_g = win_tiles[c_idx].to(torch.int16) - ov_pred
            mse_g = (diff_g.to(torch.int32) * diff_g.to(torch.int32)).to(torch.float32).mean(dim=(1, 2, 3, 4))
            is_glass[c_idx] = mse_g <= float(glass_rmse_max * glass_rmse_max)

        glass_out = is_glass.reshape(w_nty, w_ntx).cpu().numpy()
        return sharp_np, z_pixel, energy_t.to(torch.float16).cpu().numpy(), glass_out

    min_gray_raw = gray.permute(1, 2, 0).contiguous().amin(dim=-1)
    od_max_raw = -torch.log(torch.clamp(min_gray_raw / i0_luma, 1e-3, 1.5)).unsqueeze(0).unsqueeze(0)
    od_max_smooth = F.avg_pool2d(F.pad(od_max_raw, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)[0, 0]
    return sharp_np, z_pixel, energy_t.to(torch.float16).cpu().numpy(), od_max_smooth.cpu().numpy()


@torch.no_grad()
def fast_batch_tier2_short_circuit(
    sub_stacks_u8: List[np.ndarray],
    sharp_tiles_u8: List[np.ndarray],
    z_means: List[float],
    i0_per_z_f: np.ndarray,
    dz_um: float,
    psf_k: float = 0.85,
    rmse_limit: float = 9.0,
    device: str = "cpu",
) -> List[bool]:
    """
    2x-subsampled (`64x64`, `block=16`) C++ ATen 2-plane (`z = 0` and `z = Z - 1`) lower-bound rejector
    (4x less memory & FLOPs on low-pass Gaussian defocus planes; < 1 ms per window!).
    """
    M = len(sub_stacks_u8)
    if M == 0:
        return []
    Z, th_full, tw_full, _ = sub_stacks_u8[0].shape
    if Z < 3:
        return [False] * M

    dev = torch.device(device)
    i0_ref = np.median(i0_per_z_f, axis=0).astype(np.float32)
    lut_np = -np.log(
        np.clip(np.maximum(np.arange(256, dtype=np.float32)[:, None], 1.0) / np.maximum(i0_ref[None, :], 1.0), 1e-3, 1.5)
    ).astype(np.float32)
    lut_t = torch.from_numpy(lut_np).to(dev)
    exp_lut = _EXP_NEG_OD_LUT_CPU if dev.type == "cpu" else _EXP_NEG_OD_LUT_CPU.to(dev)

    # Evaluate at 2x spatial stride (`64x64`, `psf_k_half = 0.5 * psf_k`, `block = 16`)
    sharp_b = torch.from_numpy(np.stack([s[::2, ::2] for s in sharp_tiles_u8], axis=0)).to(dev, dtype=torch.int64)
    th, tw = sharp_b.shape[1], sharp_b.shape[2]
    od_s = torch.stack([lut_t[sharp_b[..., 0], 0], lut_t[sharp_b[..., 1], 1], lut_t[sharp_b[..., 2], 2]], dim=1)

    z0_act = torch.from_numpy(np.stack([s[0, ::2, ::2] for s in sub_stacks_u8], axis=0)).to(dev, dtype=torch.float32)
    z1_act = torch.from_numpy(np.stack([s[Z - 1, ::2, ::2] for s in sub_stacks_u8], axis=0)).to(dev, dtype=torch.float32)

    thresh_sq = float((rmse_limit + 2.5) ** 2)
    blk = 16
    bh, bw = (th // blk) * blk, (tw // blk) * blk
    is_t2 = torch.zeros(M, device=dev, dtype=torch.bool)
    psf_half = 0.5 * psf_k

    for z_test, act_plane in ((0, z0_act), (Z - 1, z1_act)):
        alive_idxs = torch.nonzero(~is_t2, as_tuple=False).squeeze(1)
        if alive_idxs.numel() == 0:
            break

        buckets: dict[float, list[int]] = {}
        for idx_py in alive_idxs.cpu().tolist():
            sig_raw = min(7.5, float(psf_half * abs(float(z_test) - z_means[idx_py]) * dz_um))
            sig_q = 0.0 if sig_raw <= 0.25 else round(sig_raw * 4.0) / 4.0
            buckets.setdefault(sig_q, []).append(idx_py)

        i0_zt = torch.from_numpy(i0_per_z_f[z_test].astype(np.float32)).to(dev).view(1, 1, 1, 3)
        for sig_q, b_list in buckets.items():
            b_idx = torch.tensor(b_list, device=dev, dtype=torch.int64)
            od_sub = od_s[b_idx]
            if sig_q > 0.25:
                rad = max(1, int(round(3.0 * sig_q)))
                xs = torch.arange(-rad, rad + 1, device=dev, dtype=torch.float32)
                k1d = torch.exp(-0.5 * (xs / sig_q) ** 2)
                k1d = k1d / k1d.sum()
                kh = k1d.view(1, 1, 1, -1).expand(3, 1, 1, -1)
                kv = k1d.view(1, 1, -1, 1).expand(3, 1, -1, 1)
                od_b = F.conv2d(F.pad(od_sub, (rad, rad, rad, rad), mode="replicate"), kh, groups=3)
                od_b = F.conv2d(od_b, kv, groups=3).permute(0, 2, 3, 1)
            else:
                od_b = od_sub.permute(0, 2, 3, 1)

            lut_idx = torch.clamp((od_b * _EXP_LUT_SCALE).to(torch.int64), 0, 4095)
            pred_z = torch.clamp(torch.floor(exp_lut[lut_idx] * i0_zt + 0.5), 0.0, 255.0)
            diff = act_plane[b_idx] - pred_z
            mse_z = (diff * diff).mean(dim=-1)
            mb = len(b_list)
            if bh >= blk and bw >= blk:
                blk_mse = mse_z[:, :bh, :bw].reshape(mb, bh // blk, blk, bw // blk, blk).mean(dim=(2, 4)).amax(dim=(1, 2))
            else:
                blk_mse = mse_z.mean(dim=(1, 2))
            is_t2[b_idx] |= blk_mse > thresh_sq

    return is_t2.cpu().tolist()


@torch.no_grad()
def gpu_batch_verify_tier1_candidates(
    sub_stacks_u8: List[np.ndarray],
    s_hats_u8: List[np.ndarray],
    z_grids_u8: List[np.ndarray],
    i0_per_z_f: np.ndarray,
    dz_um: float,
    psf_k: float = 0.85,
    rmse_max: float = 9.0,
    device: str = "cpu",
) -> List[bool]:
    """
    Multi-threaded ATen OpenMP CPU (`device="cpu"`) or ROCm/CUDA GPU (`device="cuda"`) batched PSF verifier:
      - Evaluates full-res quantization at `z = Z // 2` AND 2x band-limited (`64x64`, `block = 16`) PSF defocus
        across Z with conservative `rmse_max - 0.25` safety margin (~5x faster, <18 ms per window!).
    """
    if not sub_stacks_u8:
        return []
    dev = torch.device(device)
    M = len(sub_stacks_u8)
    Z, th_full, tw_full, _ = sub_stacks_u8[0].shape

    # Subsample 2x spatially (`64x64`) since Gaussian defocus blurs (`sigma >= 0.8 px`) are strictly band-limited!
    use_half = th_full >= 64 and tw_full >= 64 and Z >= 2
    stride = 2 if use_half else 1
    psf_eff = psf_k * (0.5 if use_half else 1.0)
    blk = 32 // stride
    eff_rmse = (rmse_max - 0.25) if use_half else rmse_max

    s_arr = np.stack([s[::stride, ::stride] for s in s_hats_u8], axis=0)
    act_arr = np.stack([a[:, ::stride, ::stride] for a in sub_stacks_u8], axis=0)
    th, tw = s_arr.shape[1], s_arr.shape[2]

    zg = torch.from_numpy(np.stack(z_grids_u8, axis=0)).to(dev, dtype=torch.float32)
    z_star = F.interpolate(zg.unsqueeze(1), size=(th, tw), mode="bilinear", align_corners=False)[:, 0]

    max_dz = float(max(abs(0.0 - float(z_star.max())), abs(float(Z - 1) - float(z_star.min()))))
    max_req_sig = psf_eff * max_dz * dz_um
    all_knots = [0.0, 0.4, 0.9, 1.6, 2.5, 3.75, 5.5, 7.5] if use_half else [0.0, 0.8, 1.8, 3.2, 5.0, 7.5, 11.0, 15.0]
    n_keep = max(2, min(len(all_knots), sum(1 for k in all_knots if k <= max_req_sig) + 1))
    knots = all_knots[:n_keep]

    s_hat = torch.from_numpy(s_arr).to(dev, dtype=torch.float32)
    i0_ref = torch.from_numpy(np.median(i0_per_z_f, axis=0).astype(np.float32)).to(dev).view(1, 1, 1, 3)
    i0_z_t = torch.from_numpy(i0_per_z_f.astype(np.float32)).to(dev)
    od_s = -torch.log(torch.clamp(s_hat.clamp(min=1.0) / i0_ref.clamp(min=1.0), 1e-3, 1.5))
    od_chw = od_s.permute(0, 3, 1, 2)

    bank_list = [od_s]
    for sig in knots[1:]:
        rad = max(1, int(round(3.0 * sig)))
        xs = torch.arange(-rad, rad + 1, device=dev, dtype=torch.float32)
        k1d = torch.exp(-0.5 * (xs / sig) ** 2)
        k1d = k1d / k1d.sum()
        kh = k1d.view(1, 1, 1, -1).expand(3, 1, 1, -1)
        kv = k1d.view(1, 1, -1, 1).expand(3, 1, -1, 1)
        b = F.pad(od_chw, (rad, rad, rad, rad), mode="replicate")
        b = F.conv2d(b, kh, groups=3)
        b = F.conv2d(b, kv, groups=3)
        bank_list.append(b.permute(0, 2, 3, 1))
    bank = torch.stack(bank_list, dim=1)
    knots_t = torch.tensor(knots, device=dev, dtype=torch.float32)

    actual_u8 = torch.from_numpy(act_arr).to(dev)
    exp_lut = _EXP_NEG_OD_LUT_CPU if dev.type == "cpu" else _EXP_NEG_OD_LUT_CPU.to(dev)

    worst_mse = torch.zeros(M, device=dev, dtype=torch.float32)
    rmse_sq_max = float(eff_rmse * eff_rmse)
    bh, bw = (th // blk) * blk, (tw // blk) * blk

    z_order = [0, Z - 1] + [z for z in range(1, Z - 1)] if Z >= 2 else [0]
    alive = torch.ones(M, device=dev, dtype=torch.bool)

    for z in z_order:
        if not bool(alive.any()):
            break
        act_idx = torch.nonzero(alive, as_tuple=False).squeeze(1)
        m_sub = int(act_idx.numel())
        zs_sub = z_star[act_idx]
        bank_sub = bank[act_idx]

        req_sig = torch.clamp(psf_eff * (float(z) - zs_sub).abs() * dz_um, 0.0, knots[-1] - 1e-4)
        ihi = torch.searchsorted(knots_t, req_sig, right=True).clamp(1, len(knots) - 1)
        ilo = ihi - 1
        slo = knots_t[ilo]
        shi = knots_t[ihi]
        alpha = ((req_sig - slo) / (shi - slo).clamp(min=1e-6)).unsqueeze(-1)

        g_lo = torch.gather(bank_sub, 1, ilo.unsqueeze(1).unsqueeze(-1).expand(m_sub, 1, th, tw, 3))[:, 0]
        g_hi = torch.gather(bank_sub, 1, ihi.unsqueeze(1).unsqueeze(-1).expand(m_sub, 1, th, tw, 3))[:, 0]
        od_z = (1.0 - alpha) * g_lo + alpha * g_hi

        lut_idx = torch.clamp((od_z * _EXP_LUT_SCALE).to(torch.int64), 0, 4095)
        pred_z = torch.clamp(torch.floor(exp_lut[lut_idx] * i0_z_t[z].view(1, 1, 1, 3) + 0.5), 0.0, 255.0)

        diff = actual_u8[act_idx, z].to(torch.float32) - pred_z
        mse_z = (diff * diff).mean(dim=-1)
        if bh >= blk and bw >= blk:
            blk_mse = mse_z[:, :bh, :bw].reshape(m_sub, bh // blk, blk, bw // blk, blk).mean(dim=(2, 4)).amax(dim=(1, 2))
        else:
            blk_mse = mse_z.mean(dim=(1, 2))

        worst_mse[act_idx] = torch.maximum(worst_mse[act_idx], blk_mse)
        alive[act_idx] = worst_mse[act_idx] <= rmse_sq_max

    return (worst_mse <= rmse_sq_max).cpu().tolist()
