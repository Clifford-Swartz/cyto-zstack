import os
import sys
import json
import time
import base64
import numpy as np
from pathlib import Path
from PIL import Image

ROOT = Path(r"C:\Users\Black Mamba\.gemini\antigravity\scratch\cyto-zstack")
sys.path.insert(0, str(ROOT))

from src.dataset import (
    discover_cccid_stacks,
    discover_isbi2015_stacks,
    discover_ucl_bma_multipage_tiffs,
    load_stack_rgb,
)
from src.metrics import compute_cytology_masks, evaluate_stack, estimate_background_i0, rgb_to_od
from src.codecs import (
    codec_jpeg_per_slice,
    codec_jxl_per_slice,
    codec_edof_jpeg,
    codec_video_z_stack,
    codec_adaptive_z_av1_or_hevc,
    compute_edof_2d,
)
from src.solvers import (
    reconstruct_linear_z,
    reconstruct_pchip_od_z,
    AnalyticPSFTomography,
    CalibratedRadialOTFSolver,
    fit_and_pack_od_3dgs,
)

RESULTS_DIR = ROOT / "results"
VIEWER_DATA_DIR = ROOT / "viewer" / "data"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
VIEWER_DATA_DIR.mkdir(parents=True, exist_ok=True)


def nearest_z_hold(stack_rgb: np.ndarray, obs_indices: list) -> np.ndarray:
    Z = stack_rgb.shape[0]
    obs = np.array(sorted(obs_indices))
    out = np.zeros_like(stack_rgb)
    for z in range(Z):
        nearest = obs[int(np.argmin(np.abs(obs - z)))]
        out[z] = stack_rgb[nearest]
    return out


def avg_dict_list(dicts: list) -> dict:
    if not dicts:
        return {}
    keys = [k for k in dicts[0].keys() if isinstance(dicts[0][k], (int, float))]
    return {k: round(float(np.mean([d[k] for d in dicts])), 3) for k in keys}


def run_cccid_experiments():
    print("\n==================================================================")
    print("COHORT 1: CCCID Multi-Focus Cervical Pap Cytology (384x384 x 11 @ 1.0 um)")
    print("==================================================================", flush=True)
    all_stacks = discover_cccid_stacks()
    by_grp = {}
    for s in all_stacks:
        by_grp.setdefault(s["group"], []).append(s)
    print("Discovered CCCID stacks by Bethesda group:", {k: len(v) for k, v in by_grp.items()}, flush=True)

    # Disjoint Calibration Split (first 15 per group = 75 stacks) vs Held-Out Test Split (last 8 per group = 40 stacks!)
    cal_entries, test_entries = [], []
    for grp, items in sorted(by_grp.items()):
        cal_entries.extend(items[:15])
        test_entries.extend(items[-8:])
    print(f"Split: {len(cal_entries)} calibration stacks | {len(test_entries)} strictly held-out test stacks", flush=True)

    cal_stacks = [load_stack_rgb(e) for e in cal_entries]

    # Calibrate Radial-OTF Operators for K=3 ([1, 5, 9] -> 3.67x faster scan!) and K=4 ([0, 3, 7, 10])
    obs_k3 = [1, 5, 9]
    held_k3 = [z for z in range(11) if z not in obs_k3]
    obs_k4 = [0, 3, 7, 10]
    held_k4 = [z for z in range(11) if z not in obs_k4]

    t0 = time.time()
    otf_k3 = CalibratedRadialOTFSolver(11, obs_k3, n_bins=64).fit(cal_stacks)
    otf_k4 = CalibratedRadialOTFSolver(11, obs_k4, n_bins=64).fit(cal_stacks)
    print(f"Calibrated Radial-OTF operators in {time.time() - t0:.2f}s (model size: {otf_k3.byte_size() / 1024:.1f} KB!)", flush=True)

    analytic_k3 = AnalyticPSFTomography(11, obs_k3, psf_slope_px_per_slice=0.92, sigma0_px=0.50)

    comp_records = {
        "raw_rgb": [],
        "orig_disk_jpeg": [],
        "jpeg_q85_444": [],
        "jxl_d1_0": [],
        "edof_2d_jpeg": [],
        "hevc_444_crf20": [],
        "hevc_444_crf24": [],
        "hevc_420_crf20": [],
        "av1_444_crf26": [],
        "od_3dgs_full": [],
    }
    sparse_records = {
        "k3_nearest": [],
        "k3_linear": [],
        "k3_pchip_od": [],
        "k3_analytic_psf": [],
        "k3_radial_otf": [],
        "k3_hevc444_plus_otf": [],
        "k3_od_3dgs": [],
        "k4_radial_otf": [],
    }

    for idx, entry in enumerate(test_entries):
        gt = load_stack_rgb(entry)
        masks = compute_cytology_masks(gt)
        raw_bytes = gt.nbytes  # 384 * 384 * 11 * 3 = 4,866,048 B

        # --- TRACK A: COMPRESSION ---
        comp_records["raw_rgb"].append({"bytes": raw_bytes, "psnr_nucleus_db": 99.0, "ssim_nucleus": 1.0, "chromatin_hf_corr": 1.0, "z_peak_mae_um": 0.0})
        comp_records["orig_disk_jpeg"].append({"bytes": entry["disk_bytes"], "psnr_nucleus_db": 99.0, "ssim_nucleus": 1.0, "chromatin_hf_corr": 1.0, "z_peak_mae_um": 0.0})

        dec_jpg, b_jpg = codec_jpeg_per_slice(gt, quality=85)
        comp_records["jpeg_q85_444"].append({"bytes": b_jpg, **evaluate_stack(gt, dec_jpg, masks)})

        # Run JXL & AV1 & OD-3DGS on subset of 8 test stacks to keep runtime fast, and core codecs on all 40!
        is_deep_sample = (idx % 5 == 0)

        dec_edof, b_edof, _ = codec_edof_jpeg(gt, quality=85)
        comp_records["edof_2d_jpeg"].append({"bytes": b_edof, **evaluate_stack(gt, dec_edof, masks)})

        dec_h20, b_h20 = codec_video_z_stack(gt, encoder="libx265", crf=20, pix_fmt="yuv444p")
        comp_records["hevc_444_crf20"].append({"bytes": b_h20, **evaluate_stack(gt, dec_h20, masks)})

        dec_h24, b_h24 = codec_video_z_stack(gt, encoder="libx265", crf=24, pix_fmt="yuv444p")
        comp_records["hevc_444_crf24"].append({"bytes": b_h24, **evaluate_stack(gt, dec_h24, masks)})

        dec_h420, b_h420 = codec_video_z_stack(gt, encoder="libx265", crf=20, pix_fmt="yuv420p")
        comp_records["hevc_420_crf20"].append({"bytes": b_h420, **evaluate_stack(gt, dec_h420, masks)})

        if is_deep_sample:
            dec_jxl, b_jxl = codec_jxl_per_slice(gt, distance=1.0)
            comp_records["jxl_d1_0"].append({"bytes": b_jxl, **evaluate_stack(gt, dec_jxl, masks)})

            dec_av1, b_av1 = codec_video_z_stack(gt, encoder="libaom-av1", crf=26, pix_fmt="yuv444p")
            comp_records["av1_444_crf26"].append({"bytes": b_av1, **evaluate_stack(gt, dec_av1, masks)})

            dec_gs, b_gs, _, _ = fit_and_pack_od_3dgs(gt, obs_indices=list(range(11)), max_splats=2200)
            comp_records["od_3dgs_full"].append({"bytes": b_gs, **evaluate_stack(gt, dec_gs, masks)})

        # --- TRACK B: SPARSE-Z RECONSTRUCTION (strictly evaluated on HELD-OUT unseen Z slices!) ---
        p_near = nearest_z_hold(gt, obs_k3)
        sparse_records["k3_nearest"].append(evaluate_stack(gt, p_near, masks, eval_z_indices=held_k3))

        p_lin = reconstruct_linear_z(gt, obs_k3)
        sparse_records["k3_linear"].append(evaluate_stack(gt, p_lin, masks, eval_z_indices=held_k3))

        p_pch = reconstruct_pchip_od_z(gt, obs_k3)
        sparse_records["k3_pchip_od"].append(evaluate_stack(gt, p_pch, masks, eval_z_indices=held_k3))

        p_ana = analytic_k3.reconstruct(gt)
        sparse_records["k3_analytic_psf"].append(evaluate_stack(gt, p_ana, masks, eval_z_indices=held_k3))

        t_r = time.perf_counter()
        p_otf3 = otf_k3.reconstruct(gt)
        ms_otf = (time.perf_counter() - t_r) * 1000.0
        sparse_records["k3_radial_otf"].append({"recon_ms": ms_otf, **evaluate_stack(gt, p_otf3, masks, eval_z_indices=held_k3)})

        # Combined End-to-End: Compress ONLY the 3 sparse planes via HEVC 4:4:4 CRF=20, then Radial-OTF reconstruct!
        dec_3planes, b_3planes = codec_video_z_stack(gt[obs_k3], encoder="libx265", crf=20, pix_fmt="yuv444p")
        synth_in = np.zeros_like(gt)
        synth_in[obs_k3] = dec_3planes
        p_combo = otf_k3.reconstruct(synth_in)
        sparse_records["k3_hevc444_plus_otf"].append({
            "bytes": b_3planes,
            **evaluate_stack(gt, p_combo, masks, eval_z_indices=held_k3),
        })

        p_otf4 = otf_k4.reconstruct(gt)
        sparse_records["k4_radial_otf"].append(evaluate_stack(gt, p_otf4, masks, eval_z_indices=held_k4))

        if is_deep_sample:
            p_gs3, b_gs3, _, _ = fit_and_pack_od_3dgs(gt, obs_indices=obs_k3, max_splats=1800)
            sparse_records["k3_od_3dgs"].append({"bytes": b_gs3, **evaluate_stack(gt, p_gs3, masks, eval_z_indices=held_k3)})

        if (idx + 1) % 10 == 0:
            print(f"  Processed {idx + 1}/{len(test_entries)} CCCID test stacks...", flush=True)

    summary = {
        "num_calibration_stacks": len(cal_entries),
        "num_test_stacks": len(test_entries),
        "otf_operator_bytes": otf_k3.byte_size(),
        "compression_summary": {k: avg_dict_list(v) for k, v in comp_records.items()},
        "sparse_z_heldout_summary": {k: avg_dict_list(v) for k, v in sparse_records.items()},
    }
    print("\n--- CCCID Compression Summary ---")
    for k, v in summary["compression_summary"].items():
        print(f"  {k:22s}: {v}")
    print("\n--- CCCID Sparse-Z (Held-Out Planes) Summary ---")
    for k, v in summary["sparse_z_heldout_summary"].items():
        print(f"  {k:22s}: {v}", flush=True)
    return summary, otf_k3, test_entries


def run_isbi2015_experiments():
    print("\n==================================================================")
    print("COHORT 2: ISBI 2015 Overlapping Cervical Volumes (1024x1024 x 20 PNG)")
    print("==================================================================", flush=True)
    stacks = discover_isbi2015_stacks()
    train_s = [s for s in stacks if s["role"] == "Train"]
    test_s = [s for s in stacks if s["role"] == "Test"]
    print(f"ISBI 2015: {len(train_s)} Train volumes | {len(test_s)} Test volumes (1024x1024 x 20 planes)", flush=True)

    cal_vols = [load_stack_rgb(s) for s in train_s]
    obs_k4 = [1, 7, 13, 18]  # Only 4 planes out of 20 -> 5.0x scan speedup!
    held_k4 = [z for z in range(20) if z not in obs_k4]
    otf_20 = CalibratedRadialOTFSolver(20, obs_k4, n_bins=64).fit(cal_vols)

    comp_res = {
        "raw_20plane_rgb": [],
        "orig_lossless_png": [],
        "jpeg_q85_per_slice": [],
        "official_edof_jpeg": [],
        "hevc_444_crf20": [],
        "adaptive_tile_zbudget": [],
    }
    sparse_res = {
        "k4_of_20_linear": [],
        "k4_of_20_pchip_od": [],
        "k4_of_20_radial_otf": [],
        "k4_of_20_hevc_plus_otf": [],
    }
    tile_class_totals = {"glass_tiles": 0, "monolayer_tiles": 0, "cluster_3d_tiles": 0}

    for s in test_s:
        gt = load_stack_rgb(s)
        masks = compute_cytology_masks(gt)

        comp_res["raw_20plane_rgb"].append({"bytes": gt.nbytes, "psnr_nucleus_db": 99.0, "z_peak_mae_um": 0.0})
        comp_res["orig_lossless_png"].append({"bytes": s["disk_bytes"], "psnr_nucleus_db": 99.0, "z_peak_mae_um": 0.0})

        d_jpg, b_jpg = codec_jpeg_per_slice(gt, quality=85)
        comp_res["jpeg_q85_per_slice"].append({"bytes": b_jpg, **evaluate_stack(gt, d_jpg, masks)})

        d_edof, b_edof, _ = codec_edof_jpeg(gt, quality=85)
        comp_res["official_edof_jpeg"].append({"bytes": b_edof, **evaluate_stack(gt, d_edof, masks)})

        d_hevc, b_hevc = codec_video_z_stack(gt, encoder="libx265", crf=20, pix_fmt="yuv444p")
        comp_res["hevc_444_crf20"].append({"bytes": b_hevc, **evaluate_stack(gt, d_hevc, masks)})

        d_adap, b_adap, tstats = codec_adaptive_z_av1_or_hevc(gt, tile_size=128, crf_cluster=20, encoder="libx265")
        comp_res["adaptive_tile_zbudget"].append({"bytes": b_adap, **evaluate_stack(gt, d_adap, masks)})
        for tk in tile_class_totals:
            tile_class_totals[tk] += tstats[tk]

        # Sparse 4 of 20 (5.0x physical scan speedup!)
        p_lin = reconstruct_linear_z(gt, obs_k4)
        sparse_res["k4_of_20_linear"].append(evaluate_stack(gt, p_lin, masks, eval_z_indices=held_k4))

        p_pch = reconstruct_pchip_od_z(gt, obs_k4)
        sparse_res["k4_of_20_pchip_od"].append(evaluate_stack(gt, p_pch, masks, eval_z_indices=held_k4))

        t_r = time.perf_counter()
        p_otf = otf_20.reconstruct(gt)
        ms_otf = (time.perf_counter() - t_r) * 1000.0
        sparse_res["k4_of_20_radial_otf"].append({"recon_ms": ms_otf, **evaluate_stack(gt, p_otf, masks, eval_z_indices=held_k4)})

        dec_4p, b_4p = codec_video_z_stack(gt[obs_k4], encoder="libx265", crf=20, pix_fmt="yuv444p")
        tmp = np.zeros_like(gt)
        tmp[obs_k4] = dec_4p
        p_combo = otf_20.reconstruct(tmp)
        sparse_res["k4_of_20_hevc_plus_otf"].append({"bytes": b_4p, **evaluate_stack(gt, p_combo, masks, eval_z_indices=held_k4)})

    summary = {
        "num_train_volumes": len(train_s),
        "num_test_volumes": len(test_s),
        "tile_zbudget_breakdown": tile_class_totals,
        "compression_summary": {k: avg_dict_list(v) for k, v in comp_res.items()},
        "sparse_4_of_20_summary": {k: avg_dict_list(v) for k, v in sparse_res.items()},
    }
    print("\n--- ISBI 2015 (1024x1024 x 20) Compression Summary ---")
    for k, v in summary["compression_summary"].items():
        print(f"  {k:24s}: {v}")
    print("  Tile Z-Budget Breakdown (128x128 tiles):", tile_class_totals)
    print("\n--- ISBI 2015 Sparse 4-of-20 (5.0x Faster Scan, 16 Held-Out Planes) ---")
    for k, v in summary["sparse_4_of_20_summary"].items():
        print(f"  {k:24s}: {v}", flush=True)
    return summary, otf_20, test_s


def run_ucl_bma_experiment():
    print("\n==================================================================")
    print("COHORT 3: UCL Bone Marrow Aspirate (2560x2160 x 28 RGB @ 0.5 um, 464.5 MB Raw)")
    print("==================================================================", flush=True)
    bma_list = discover_ucl_bma_multipage_tiffs()
    if not bma_list:
        print("  [skip] No multipage BMA TIFF found yet.")
        return None, None
    entry = bma_list[0]
    print(f"Loading full 5.5 MP stack: {entry['id']} ({entry['num_planes']} planes, {entry['disk_bytes']/1e6:.1f} MB on disk)...", flush=True)
    gt_full = load_stack_rgb(entry)  # (Z, 2160, 2560, 3)
    Z, H, W, _ = gt_full.shape
    print(f"Loaded shape: {gt_full.shape} ({gt_full.nbytes / 1e6:.1f} MB in RAM)", flush=True)

    masks = compute_cytology_masks(gt_full)
    print(f"Cell coverage: {masks['cell_fraction']*100:.1f}% | Nuclear chromatin coverage: {masks['nucleus_fraction']*100:.1f}%", flush=True)

    d_jpg, b_jpg = codec_jpeg_per_slice(gt_full, quality=85)
    d_edof, b_edof, _ = codec_edof_jpeg(gt_full, quality=85)
    d_hevc, b_hevc = codec_video_z_stack(gt_full, encoder="libx265", crf=22, pix_fmt="yuv444p")
    d_adap, b_adap, tstats = codec_adaptive_z_av1_or_hevc(gt_full, tile_size=256, crf_cluster=22, encoder="libx265")

    # Zero-training-data Analytic PSF Tomography from ONLY K=4 planes out of Z (~3.5x faster scan!)
    k_bma = max(3, int(round(Z / 3.5)))
    obs_idx = np.linspace(1, Z - 2, k_bma).round().astype(int).tolist()
    held_idx = [z for z in range(Z) if z not in obs_idx]
    ana = AnalyticPSFTomography(Z, obs_idx, psf_slope_px_per_slice=1.15, sigma0_px=0.65)
    t0 = time.perf_counter()
    p_ana = ana.reconstruct(gt_full)
    ms_ana = (time.perf_counter() - t0) * 1000.0
    p_lin = reconstruct_linear_z(gt_full, obs_idx)

    dec_sparse, b_sparse = codec_video_z_stack(gt_full[obs_idx], encoder="libx265", crf=22, pix_fmt="yuv444p")
    tmp = np.zeros_like(gt_full)
    tmp[obs_idx] = dec_sparse
    p_combo = ana.reconstruct(tmp)

    summary = {
        "id": entry["id"],
        "shape": list(gt_full.shape),
        "dz_um": 0.5,
        "raw_tiff_mb": round(entry["disk_bytes"] / 1e6, 2),
        "cell_fraction": round(masks["cell_fraction"], 3),
        "tile_256_breakdown": tstats,
        "compression": {
            "raw_tiff": {"bytes": entry["disk_bytes"], "mb": round(entry["disk_bytes"] / 1e6, 2), "psnr_nucleus_db": 99.0, "z_peak_mae_um": 0.0},
            "jpeg_q85_per_slice": {"bytes": b_jpg, "mb": round(b_jpg / 1e6, 2), **evaluate_stack(gt_full, d_jpg, masks, dz_um=0.5)},
            "edof_2d_jpeg": {"bytes": b_edof, "mb": round(b_edof / 1e6, 2), **evaluate_stack(gt_full, d_edof, masks, dz_um=0.5)},
            "hevc_444_crf22": {"bytes": b_hevc, "mb": round(b_hevc / 1e6, 2), **evaluate_stack(gt_full, d_hevc, masks, dz_um=0.5)},
            "adaptive_tile_zbudget": {"bytes": b_adap, "mb": round(b_adap / 1e6, 2), **evaluate_stack(gt_full, d_adap, masks, dz_um=0.5)},
        },
        "sparse_6_of_28_heldout": {
            "obs_indices": obs_idx,
            "linear_z": evaluate_stack(gt_full, p_lin, masks, eval_z_indices=held_idx, dz_um=0.5),
            "analytic_psf_zero_data": {"recon_ms": round(ms_ana, 1), **evaluate_stack(gt_full, p_ana, masks, eval_z_indices=held_idx, dz_um=0.5)},
            "hevc_6plane_plus_psf": {"bytes": b_sparse, "mb": round(b_sparse / 1e6, 2), **evaluate_stack(gt_full, p_combo, masks, eval_z_indices=held_idx, dz_um=0.5)},
        },
    }
    print("\n--- UCL 5.5 MP Bone Marrow Aspirate Summary ---")
    print(json.dumps(summary, indent=2), flush=True)
    return summary, gt_full


def export_viewer_specimens(cccid_tests, otf_cccid, isbi_tests, otf_isbi, bma_full):
    print("\n=== Exporting Specimens & Live OD-3DGS Payloads for Interactive Microscope Viewer ===", flush=True)
    manifest = []

    # Pick 1 HSIL, 1 SCC from CCCID + 1 ISBI 2015 (cropped to richest 512x512 overlapping clump for fast browser switching) + 1 BMA 512x512 clump!
    hsil_cand = [e for e in cccid_tests if e["group"] == "HSIL"][0]
    scc_cand = [e for e in cccid_tests if e["group"] == "SCC_etc"][0]

    candidates = [
        ("cccid_hsil", "HSIL Dysplastic Cluster (Pap, 11 planes @ 1.0 µm)", load_stack_rgb(hsil_cand), 1.0, [1, 5, 9], otf_cccid),
        ("cccid_scc", "SCC Malignant Cluster (Pap, 11 planes @ 1.0 µm)", load_stack_rgb(scc_cand), 1.0, [1, 5, 9], otf_cccid),
    ]

    if isbi_tests:
        isbi_gt = load_stack_rgb(isbi_tests[0])  # (20, 1024, 1024, 3)
        # Find 512x512 window with maximum overlapping optical density!
        od_sum = rgb_to_od(isbi_gt, estimate_background_i0(isbi_gt)).mean(axis=(0, 3))
        from scipy import ndimage
        score = ndimage.uniform_filter(od_sum, size=256)
        cy, cx = np.unravel_index(np.argmax(score[256:-256, 256:-256]), (512, 512))
        y0, x0 = int(cy), int(cx)
        isbi_crop = isbi_gt[:, y0:y0 + 512, x0:x0 + 512, :]
        candidates.append(("isbi_overlap", "Overlapping Cervical Clump (ISBI, 20 planes @ 1.0 µm)", isbi_crop, 1.0, [1, 7, 13, 18], otf_isbi))

    if bma_full is not None:
        Z_b = bma_full.shape[0]
        od_b = rgb_to_od(bma_full[Z_b // 2], estimate_background_i0(bma_full[Z_b // 2:Z_b // 2 + 1])).mean(axis=-1)
        from scipy import ndimage
        score_b = ndimage.uniform_filter(od_b, size=256)
        cy, cx = np.unravel_index(np.argmax(score_b[256:-256, 256:-256]), (bma_full.shape[1] - 512, bma_full.shape[2] - 512))
        bma_crop = bma_full[:, int(cy):int(cy) + 512, int(cx):int(cx) + 512, :]
        k_b = max(3, int(round(Z_b / 3.5)))
        obs_b = np.linspace(1, Z_b - 2, k_b).round().astype(int).tolist()
        ana_b = AnalyticPSFTomography(Z_b, obs_b, psf_slope_px_per_slice=1.15, sigma0_px=0.65)
        candidates.append(("ucl_bma_nhl", f"Bone Marrow Aspirate NHL ({Z_b} planes @ 0.5 µm)", bma_crop, 0.5, obs_b, ana_b))

    for slug, title, gt, dz_um, obs_idx, solver in candidates:
        spec_dir = VIEWER_DATA_DIR / slug
        spec_dir.mkdir(parents=True, exist_ok=True)
        Z, H, W, _ = gt.shape
        masks = compute_cytology_masks(gt)
        held_idx = [z for z in range(Z) if z not in obs_idx]

        # Generate comparison stacks
        _, b_jpg = codec_jpeg_per_slice(gt, quality=85)
        dec_hevc, b_hevc = codec_video_z_stack(gt, encoder="libx265", crf=20, pix_fmt="yuv444p")
        _, b_edof, edof_2d = codec_edof_jpeg(gt, quality=85)

        dec_sparse_vid, b_sparse_vid = codec_video_z_stack(gt[obs_idx], encoder="libx265", crf=20, pix_fmt="yuv444p")
        tmp_in = np.zeros_like(gt)
        tmp_in[obs_idx] = dec_sparse_vid
        recon_sparse_otf = solver.reconstruct(tmp_in)
        recon_linear = reconstruct_linear_z(gt, obs_idx)

        # Fit OD-3DGS splats for live continuous browser rendering!
        gs_stack, b_odgs, unpacked_splats, odgs_blob = fit_and_pack_od_3dgs(gt, obs_indices=obs_idx, max_splats=2200)
        (spec_dir / "splats.odgs").write_bytes(odgs_blob)

        # Save JSON-friendly quantized splat arrays for instant zero-dep Canvas2D/WebGL live continuous-Z rendering!
        splat_json = {
            "H": H, "W": W, "Z": Z, "dz_um": dz_um,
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

        # Save PNG/WebP slices for GT, HEVC444, SparseOTF, Linear, and EDOF
        for mode_name, arr in [
            ("gt", gt),
            ("hevc444", dec_hevc),
            ("sparse_otf", recon_sparse_otf),
            ("sparse_linear", recon_linear),
            ("od3dgs", gs_stack),
        ]:
            mdir = spec_dir / mode_name
            mdir.mkdir(parents=True, exist_ok=True)
            for z in range(Z):
                Image.fromarray(arr[z]).save(mdir / f"z_{z:02d}.jpg", format="JPEG", quality=95, subsampling=0)
        Image.fromarray(edof_2d).save(spec_dir / "edof.jpg", format="JPEG", quality=95, subsampling=0)

        # Save nucleus mask overlay image
        nuc_vis = np.zeros((H, W, 4), dtype=np.uint8)
        nuc_edge = masks["nucleus_mask"] ^ (masks["nucleus_mask"] & np.pad(masks["nucleus_mask"][1:-1, 1:-1], 1))
        nuc_vis[masks["nucleus_mask"]] = [56, 189, 248, 55]
        Image.fromarray(nuc_vis, mode="RGBA").save(spec_dir / "nucleus_mask.png")

        meta_entry = {
            "slug": slug,
            "title": title,
            "H": H, "W": W, "Z": Z, "dz_um": dz_um,
            "obs_indices": obs_idx,
            "bytes": {
                "raw_rgb": int(gt.nbytes),
                "jpeg_q85": b_jpg,
                "hevc_444": b_hevc,
                "edof_2d": b_edof,
                "sparse_hevc_plus_otf": b_sparse_vid,
                "od_3dgs": b_odgs,
            },
            "metrics": {
                "hevc_444": evaluate_stack(gt, dec_hevc, masks, dz_um=dz_um),
                "edof_2d": evaluate_stack(gt, np.repeat(edof_2d[None, ...], Z, axis=0), masks, dz_um=dz_um),
                "sparse_otf_heldout": evaluate_stack(gt, recon_sparse_otf, masks, eval_z_indices=held_idx, dz_um=dz_um),
                "sparse_linear_heldout": evaluate_stack(gt, recon_linear, masks, eval_z_indices=held_idx, dz_um=dz_um),
                "od_3dgs_heldout": evaluate_stack(gt, gs_stack, masks, eval_z_indices=held_idx, dz_um=dz_um),
            },
        }
        manifest.append(meta_entry)
        print(f"  Exported viewer specimen [{slug}]: JPEG={b_jpg/1024:.1f}KB -> HEVC444={b_hevc/1024:.1f}KB -> Sparse+OTF={b_sparse_vid/1024:.1f}KB | OD3DGS={b_odgs/1024:.1f}KB", flush=True)

    (VIEWER_DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    all_results = {}
    cccid_sum, otf_cccid, cccid_tests = run_cccid_experiments()
    all_results["cccid"] = cccid_sum

    isbi_sum, otf_isbi, isbi_tests = run_isbi2015_experiments()
    all_results["isbi2015"] = isbi_sum

    bma_sum, bma_full = run_ucl_bma_experiment()
    all_results["ucl_bma"] = bma_sum

    manifest = export_viewer_specimens(cccid_tests, otf_cccid, isbi_tests, otf_isbi, bma_full)
    all_results["viewer_specimens"] = manifest

    out_json = RESULTS_DIR / "benchmark_results.json"
    out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved complete benchmark results to {out_json}", flush=True)
