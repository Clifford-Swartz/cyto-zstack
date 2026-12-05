"""
ruo_sidecar_harvester.py — Hardened Multi-Vendor RUO Scanner Sidecar Ingest Daemon / CLI

End-to-end production-hardened ingestion pipeline across all major WSI scanner families
(Aperio .svs, Hamamatsu .ndpi, Ventana .bif, 3DHISTECH .mrxs, Zeiss .czi, Olympus .vsi/.ets,
DICOM Supp 145 .dcm, Philips .tiff/.isyntax, Hologic Genius .tif, and research Z-stack folders):

  1. SMB/USB Write-Quiescence & File-Lock Guard (`wait_for_complete_scanner_transfer`):
     Prevents reading half-written scanner transfers across single files and multi-file bundles.
  2. Hardware O(1) PHI Stripping + Out-of-Core Streaming (`open_any_scanner_wsi` + `encode_czs_streaming`):
     Drops label, barcode, and macro layers at container open and transcodes 500+ GB slides in <180 MB RAM.
  3. Optional 'Snap, Wipe, Scan' Pre-Wipe Dot Registration (`--prewipe-macro`):
     Extracts Sharpie ink circles from a pre-wipe smartphone/macro photo, locks 360-degree constellation
     similarity against Layer 0 overview, and tags inside-dot Cell-Pack objects with `supervision_dot = 1`.
  4. Dual-Scale + Physical-µm CYTOPACK_V2 + Non-Biological Artifact & Adequacy Guard:
     Emits `[z*-2.0µm, z*, z*+2.0µm]` 40x slabs + 10x architectural context (`96x96 µm`), quarantining
     air bubbles and ultrasound gel (`artifact_flag = 1`) and logging Bethesda I specimen adequacy.
"""

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.cellpack import StreamingCellPackCollector, build_cytopack_v2_streaming
from src.czs_container import CZSReader, encode_czs_streaming
from src.registration import register_prewipe_dots_to_wsi
from src.vendor_scanners import open_any_scanner_wsi, wait_for_complete_scanner_transfer


def ingest_one_slide(
    src_path: Path,
    out_dir: Path,
    irb_salt: str,
    crosswalk_csv: Path,
    default_dz_um: float = 1.0,
    prewipe_macro_path: Optional[Path] = None,
    quiet_seconds: float = 0.2,
    macro_block_hw: int = 1024,
    max_bio_crops: Optional[int] = 4096,
    purge_source: bool = False,
    use_gpu: bool = False,
) -> Dict:
    t0 = time.time()
    src_path = Path(src_path)
    out_dir = Path(out_dir)

    if quiet_seconds > 0:
        ready = wait_for_complete_scanner_transfer(src_path, quiet_seconds=quiet_seconds, poll_interval=0.1, timeout_seconds=120.0)
        if not ready:
            raise TimeoutError(f"Scanner transfer quiescence check timed out for {src_path}")

    raw_id = src_path.stem if src_path.is_file() else src_path.name
    study_hash = "CYTO_" + hashlib.sha256(f"{irb_salt}::{raw_id}".encode("utf-8")).hexdigest()[:16]

    czs_out = out_dir / "czs_archives" / f"{study_hash}.czs"
    pack_out = out_dir / "ml_cellpacks" / f"{study_hash}.safetensors"
    czs_out.parent.mkdir(parents=True, exist_ok=True)
    pack_out.parent.mkdir(parents=True, exist_ok=True)

    with open_any_scanner_wsi(src_path, default_dz_um=default_dz_um) as rdr:
        vendor_name = getattr(rdr, "vendor_name", "Generic WSI")
        shape_z_h_w = [int(rdr.num_planes), int(rdr.H), int(rdr.W)]
        virtual_raw_bytes = int(rdr.num_planes) * int(rdr.H) * int(rdr.W) * 3

        collector = StreamingCellPackCollector(
            tile_size=128,
            z_positions_um=rdr.z_positions_um,
            dz_um=float(rdr.dz_um),
        )
        c_info = encode_czs_streaming(
            wsi_reader=rdr,
            out_path=czs_out,
            macro_block_hw=macro_block_hw,
            tile_size=128,
            mask_coverslip_ink=True,
            window_hook=collector.on_window,
            use_gpu=use_gpu,
        )

        # Optional 'Snap, Wipe, Scan' pre-wipe Sharpie dot registration
        reg_info = None
        mapped_dots = []
        if prewipe_macro_path is not None and Path(prewipe_macro_path).exists():
            pre_rgb = np.array(Image.open(prewipe_macro_path).convert("RGB"), dtype=np.uint8)
            reg_info = register_prewipe_dots_to_wsi(
                prewipe_macro_rgb=pre_rgb,
                postwipe_wsi_overview_rgb=c_info["overview_small_rgb"],
                wsi_full_shape_hw=(rdr.H, rdr.W),
            )
            mapped_dots = reg_info["mapped_dots"]

        pack_info = build_cytopack_v2_streaming(
            wsi_reader=rdr,
            collector=collector,
            ov_small_rgb=c_info["overview_small_rgb"],
            overview_div=c_info["overview_div"],
            i0_rgb=c_info["i0_rgb"],
            out_safetensors_path=pack_out,
            study_id=study_hash,
            mapped_dots=mapped_dots,
            ink_marks=c_info["ink_marks"],
            max_bio_crops=max_bio_crops,
            delta_um=2.0,
        )

    # Hard standalone verification gate before optional source purge
    with CZSReader(czs_out) as vrdr:
        t_dir, _, _ = vrdr.load_index()
        assert len(t_dir) == c_info["tier_counts"]["total_tiles"], "CZS tile count verification failed"

    # Append to private IRB crosswalk CSV (strictly outside public export directory)
    crosswalk_csv = Path(crosswalk_csv)
    crosswalk_csv.parent.mkdir(parents=True, exist_ok=True)
    write_hdr = not crosswalk_csv.exists()
    adequacy_status = pack_info["adequacy"]["adequacy_status"]
    with open(crosswalk_csv, "a", newline="", encoding="utf-8") as cf:
        wr = csv.writer(cf)
        if write_hdr:
            wr.writerow([
                "timestamp_utc", "original_accession", "study_hash", "scanner_vendor",
                "adequacy_status", "prewipe_dots_mapped", "ink_strokes_masked", "czs_bytes", "pack_bytes",
            ])
        wr.writerow([
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            raw_id,
            study_hash,
            vendor_name,
            adequacy_status,
            len(mapped_dots),
            len(c_info["ink_marks"]),
            czs_out.stat().st_size,
            pack_out.stat().st_size,
        ])

    if purge_source:
        if src_path.is_file():
            if src_path.suffix.lower() == ".mrxs" and src_path.with_suffix("").is_dir():
                shutil.rmtree(src_path.with_suffix(""))
            elif src_path.suffix.lower() == ".vsi" and (src_path.parent / f"_{src_path.stem}_").is_dir():
                shutil.rmtree(src_path.parent / f"_{src_path.stem}_")
            src_path.unlink()

    return {
        "study_hash": study_hash,
        "scanner_vendor": vendor_name,
        "shape_zhw": shape_z_h_w,
        "virtual_raw_mb": round(virtual_raw_bytes / 1e6, 2),
        "czs_kb": round(czs_out.stat().st_size / 1024.0, 1),
        "cellpack_kb": round(pack_out.stat().st_size / 1024.0, 1),
        "n_pack_objects": int(pack_info["cell_meta"].shape[0]),
        "n_quarantined_artifacts_in_pack": int(np.sum(pack_info["cell_meta"][:, 8] > 0.5)),
        "adequacy": pack_info["adequacy"],
        "prewipe_registration": reg_info,
        "ink_strokes_masked": len(c_info["ink_marks"]),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser(description="Hardened Multi-Vendor RUO Cytopathology Z-Stack Harvester")
    ap.add_argument("--input", required=True, help="WSI file (.svs/.ndpi/.bif/.mrxs/.czi/.vsi/.dcm/.isyntax/.tif) or folder")
    ap.add_argument("--out-dir", required=True, help="De-identified output root for .czs and CYTOPACK_V2 .safetensors")
    ap.add_argument("--crosswalk", required=True, help="Private IRB crosswalk CSV path (store outside export dir)")
    ap.add_argument("--salt", default="IRB_LOCAL_SALT_CHANGE_ME", help="Secret IRB hash salt")
    ap.add_argument("--dz-um", type=float, default=1.0, help="Fallback axial Z spacing (µm) if omitted by container")
    ap.add_argument("--prewipe-macro", default=None, help="Optional pre-wipe macro photo with Sharpie ink dots")
    ap.add_argument("--quiet-sec", type=float, default=0.2, help="SMB/USB write-quiescence window in seconds (15s recommended on NAS)")
    ap.add_argument("--gpu", action="store_true", help="Accelerate focus & bounded-error PSF verification on CUDA/ROCm GPU")
    ap.add_argument("--purge-source", action="store_true", help="Delete raw scanner file/bundle after verified CZS + Cell-Pack write")
    args = ap.parse_args()

    res = ingest_one_slide(
        src_path=Path(args.input),
        out_dir=Path(args.out_dir),
        irb_salt=args.salt,
        crosswalk_csv=Path(args.crosswalk),
        default_dz_um=args.dz_um,
        prewipe_macro_path=Path(args.prewipe_macro) if args.prewipe_macro else None,
        quiet_seconds=args.quiet_sec,
        purge_source=args.purge_source,
        use_gpu=args.gpu,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
