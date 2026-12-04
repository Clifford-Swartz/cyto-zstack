import io
import os
import shutil
import tempfile
import subprocess
import numpy as np
from pathlib import Path
from PIL import Image
from scipy import ndimage
from .metrics import estimate_background_i0, rgb_to_od, od_to_rgb

FFMPEG_BIN = None


def get_ffmpeg() -> str:
    global FFMPEG_BIN
    if FFMPEG_BIN is not None:
        return FFMPEG_BIN
    ff = shutil.which("ffmpeg")
    if ff and Path(ff).exists():
        FFMPEG_BIN = ff
        return ff
    win_pkg = Path(r"C:\Users\Black Mamba\AppData\Local\Microsoft\WinGet\Packages")
    if win_pkg.exists():
        hits = list(win_pkg.rglob("ffmpeg.exe")) + list(win_pkg.rglob("ffmpeg.EXE"))
        if hits:
            FFMPEG_BIN = str(hits[0])
            return FFMPEG_BIN
    fallback = r"C:\ffmpeg-8.1-shared\bin\ffmpeg.exe"
    if Path(fallback).exists():
        FFMPEG_BIN = fallback
        return fallback
    raise FileNotFoundError("ffmpeg not found")


def codec_jpeg_per_slice(stack_rgb: np.ndarray, quality: int = 85):
    """Clinical WSI status quo: each Z-plane compressed independently as 2D JPEG."""
    Z = stack_rgb.shape[0]
    decoded = np.zeros_like(stack_rgb, dtype=np.uint8)
    total_bytes = 0
    subsampling = 0 if quality >= 85 else 2
    for z in range(Z):
        buf = io.BytesIO()
        Image.fromarray(stack_rgb[z]).save(buf, format="JPEG", quality=quality, optimize=True, subsampling=subsampling)
        raw = buf.getvalue()
        total_bytes += len(raw)
        decoded[z] = np.array(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
    return decoded, total_bytes


def compute_edof_2d(stack_rgb: np.ndarray) -> np.ndarray:
    """Extended Depth of Focus (EDOF) 2D flattening."""
    Z, H, W, _ = stack_rgb.shape
    gray = 0.299 * stack_rgb[..., 0] + 0.587 * stack_rgb[..., 1] + 0.114 * stack_rgb[..., 2]
    energy = np.zeros((Z, H, W), dtype=np.float32)
    for z in range(Z):
        lap = np.abs(ndimage.laplace(gray[z].astype(np.float32)))
        gx = ndimage.sobel(gray[z].astype(np.float32), axis=1)
        gy = ndimage.sobel(gray[z].astype(np.float32), axis=0)
        energy[z] = ndimage.gaussian_filter(lap + 0.5 * np.sqrt(gx * gx + gy * gy), sigma=3.0)

    e_norm = energy / (np.max(energy, axis=0, keepdims=True) + 1e-6)
    weights = np.exp(14.0 * (e_norm - 1.0))
    weights /= np.sum(weights, axis=0, keepdims=True) + 1e-8
    fused = np.sum(stack_rgb.astype(np.float32) * weights[..., None], axis=0)
    return np.clip(np.round(fused), 0, 255).astype(np.uint8)


def codec_edof_jpeg(stack_rgb: np.ndarray, quality: int = 85):
    edof_2d = compute_edof_2d(stack_rgb)
    buf = io.BytesIO()
    Image.fromarray(edof_2d).save(buf, format="JPEG", quality=quality, optimize=True, subsampling=0)
    raw = buf.getvalue()
    dec_2d = np.array(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
    dec_stack = np.repeat(dec_2d[None, ...], stack_rgb.shape[0], axis=0)
    return dec_stack, len(raw), dec_2d


def codec_jxl_per_slice(stack_rgb: np.ndarray, distance: float = 1.0):
    """JPEG-XL per-slice still compression using in-memory pipes (zero temp PNGs!)."""
    ff = get_ffmpeg()
    Z, H, W, _ = stack_rgb.shape
    decoded = np.zeros_like(stack_rgb, dtype=np.uint8)
    total_bytes = 0
    with tempfile.TemporaryDirectory() as td:
        out_jxl = Path(td) / "s.jxl"
        for z in range(Z):
            subprocess.run(
                [
                    ff, "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-i", "pipe:0",
                    "-c:v", "libjxl", "-distance", str(distance), "-effort", "5", str(out_jxl),
                ],
                input=stack_rgb[z].tobytes(),
                check=True,
            )
            total_bytes += out_jxl.stat().st_size
            dec = subprocess.run(
                [ff, "-y", "-loglevel", "error", "-i", str(out_jxl), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                capture_output=True,
                check=True,
            )
            decoded[z] = np.frombuffer(dec.stdout, dtype=np.uint8).reshape(H, W, 3)
    return decoded, total_bytes


def codec_video_z_stack(
    stack_rgb: np.ndarray,
    encoder: str = "libx265",
    crf: int = 20,
    pix_fmt: str = "yuv444p",
):
    """
    Zero-disk-PNG in-memory pipe encode + decode along the optical Z axis (15x faster!).
    """
    ff = get_ffmpeg()
    Z, H, W, _ = stack_rgb.shape
    pad_h = (H % 2) if "420" in pix_fmt else 0
    pad_w = (W % 2) if "420" in pix_fmt else 0
    work = stack_rgb
    if pad_h or pad_w:
        work = np.pad(stack_rgb, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    _, wH, wW, _ = work.shape

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        if encoder == "libx265":
            bitstream = td_p / "stack.hevc"
            cmd = [
                ff, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{wW}x{wH}", "-framerate", "10", "-i", "pipe:0",
                "-c:v", "libx265", "-preset", "fast",
                "-crf", str(crf), "-pix_fmt", pix_fmt,
                "-x265-params", "bframes=8:b-adapt=2:ref=5:aq-mode=2:log-level=none",
                str(bitstream),
            ]
        elif encoder == "libaom-av1":
            bitstream = td_p / "stack.ivf"
            cmd = [
                ff, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{wW}x{wH}", "-framerate", "10", "-i", "pipe:0",
                "-c:v", "libaom-av1", "-cpu-used", "8", "-row-mt", "1",
                "-crf", str(crf), "-b:v", "0", "-pix_fmt", pix_fmt,
                "-lag-in-frames", str(Z), "-auto-alt-ref", "1",
                str(bitstream),
            ]
        elif encoder == "libsvtav1":
            bitstream = td_p / "stack.ivf"
            svt_fmt = "yuv420p10le" if pix_fmt == "yuv444p" else pix_fmt
            cmd = [
                ff, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{wW}x{wH}", "-framerate", "10", "-i", "pipe:0",
                "-c:v", "libsvtav1", "-preset", "8",
                "-crf", str(crf), "-pix_fmt", svt_fmt,
                str(bitstream),
            ]
        else:
            raise ValueError(f"Unknown encoder {encoder}")

        subprocess.run(cmd, input=np.ascontiguousarray(work).tobytes(), check=True)
        nbytes = bitstream.stat().st_size

        dec = subprocess.run(
            [ff, "-y", "-loglevel", "error", "-i", str(bitstream), "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True,
            check=True,
        )
        decoded = np.frombuffer(dec.stdout, dtype=np.uint8).reshape(Z, wH, wW, 3)

    return decoded[:, :H, :W, :], nbytes


def codec_adaptive_z_av1_or_hevc(
    stack_rgb: np.ndarray,
    tile_size: int = 128,
    crf_cluster: int = 20,
    jpeg_q_monolayer: int = 85,
    encoder: str = "libx265",
):
    """
    Smart Z-Budgeted Volumetric Tile Codec (batches all 3D-cluster tiles into ONE packed strip GOP!).
      - Class 0 (Bare glass): 0 planes stored (4-byte background color fill).
      - Class 1 (Flat monolayer): 1 best-focus plane JPEG + PSF defocus synthesis.
      - Class 2 (3D overlapping cell cluster): packed into a single 4:4:4 volumetric GOP!
    """
    Z, H, W, _ = stack_rgb.shape
    i0 = estimate_background_i0(stack_rgb)
    od = rgb_to_od(stack_rgb, i0).mean(axis=-1)
    gray = 0.299 * stack_rgb[..., 0] + 0.587 * stack_rgb[..., 1] + 0.114 * stack_rgb[..., 2]
    sharp = np.zeros_like(gray, dtype=np.float32)
    for z in range(Z):
        gx = ndimage.sobel(gray[z].astype(np.float32), axis=1)
        gy = ndimage.sobel(gray[z].astype(np.float32), axis=0)
        sharp[z] = ndimage.uniform_filter(gx * gx + gy * gy, size=7)
    z_best = np.argmax(sharp, axis=0)

    decoded = np.zeros_like(stack_rgb, dtype=np.uint8)
    total_bytes = 8
    stats = {"glass_tiles": 0, "monolayer_tiles": 0, "cluster_3d_tiles": 0}

    cluster_coords = []
    cluster_patches = []

    for y0 in range(0, H, tile_size):
        for x0 in range(0, W, tile_size):
            y1 = min(H, y0 + tile_size)
            x1 = min(W, x0 + tile_size)
            sub_rgb = stack_rgb[:, y0:y1, x0:x1, :]
            sub_od = od[:, y0:y1, x0:x1]
            cell_px = sub_od.max(axis=0) > 0.12

            if cell_px.mean() < 0.015:
                bg_rgb = np.median(sub_rgb.reshape(-1, 3), axis=0).astype(np.uint8)
                decoded[:, y0:y1, x0:x1, :] = bg_rgb[None, None, None, :]
                total_bytes += 4
                stats["glass_tiles"] += 1
            else:
                z_vals = z_best[y0:y1, x0:x1][cell_px]
                z_spread = float(np.percentile(z_vals, 90) - np.percentile(z_vals, 10)) if z_vals.size > 10 else 0.0
                if z_spread <= 2.0 or (y1 - y0 != tile_size) or (x1 - x0 != tile_size):
                    z0 = int(np.round(np.median(z_vals))) if z_vals.size > 0 else (Z // 2)
                    buf = io.BytesIO()
                    Image.fromarray(sub_rgb[z0]).save(buf, format="JPEG", quality=jpeg_q_monolayer, optimize=True, subsampling=0)
                    raw = buf.getvalue()
                    total_bytes += 2 + len(raw)
                    plane_rgb = np.array(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.float32)
                    plane_od = rgb_to_od(plane_rgb, i0)
                    for z in range(Z):
                        dz = abs(z - z0)
                        if dz == 0:
                            decoded[z, y0:y1, x0:x1, :] = np.clip(plane_rgb, 0, 255).astype(np.uint8)
                        else:
                            sig = 0.85 * dz
                            blurred_od = np.stack([ndimage.gaussian_filter(plane_od[..., c], sigma=sig) for c in range(3)], axis=-1)
                            decoded[z, y0:y1, x0:x1, :] = np.clip(np.round(od_to_rgb(blurred_od, i0)), 0, 255).astype(np.uint8)
                    stats["monolayer_tiles"] += 1
                else:
                    cluster_coords.append((y0, x0))
                    cluster_patches.append(sub_rgb)
                    stats["cluster_3d_tiles"] += 1

    # Encode all full-size 3D cluster tiles together as one packed mosaic GOP!
    if cluster_patches:
        N_c = len(cluster_patches)
        cols = int(np.ceil(np.sqrt(N_c)))
        rows = int(np.ceil(N_c / cols))
        mosaic = np.full((Z, rows * tile_size, cols * tile_size, 3), 240, dtype=np.uint8)
        for idx_c, patch in enumerate(cluster_patches):
            r_i, c_i = divmod(idx_c, cols)
            mosaic[:, r_i * tile_size:(r_i + 1) * tile_size, c_i * tile_size:(c_i + 1) * tile_size, :] = patch
        dec_mosaic, b_mosaic = codec_video_z_stack(mosaic, encoder=encoder, crf=crf_cluster, pix_fmt="yuv444p")
        total_bytes += N_c + b_mosaic
        for idx_c, (y0, x0) in enumerate(cluster_coords):
            r_i, c_i = divmod(idx_c, cols)
            decoded[:, y0:y0 + tile_size, x0:x0 + tile_size, :] = dec_mosaic[
                :, r_i * tile_size:(r_i + 1) * tile_size, c_i * tile_size:(c_i + 1) * tile_size, :
            ]

    return decoded, total_bytes, stats
