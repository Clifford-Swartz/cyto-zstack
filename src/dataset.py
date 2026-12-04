import re
import numpy as np
from pathlib import Path
from PIL import Image

ROOT = Path(r"C:\Users\Black Mamba\.gemini\antigravity\scratch\cyto-zstack")
DATA_DIR = ROOT / "data"


def discover_cccid_stacks(limit_per_group: int = None) -> list:
    """
    Discover all 11-plane (1.0 um spacing, 384x384 RGB) Z-stacks in CCCID.
    Filename pattern: <slide>_(<x>,<y>,<z>).jpeg where z in 0..10.
    """
    base = DATA_DIR / "cccid" / "extracted"
    pat = re.compile(r"^(.+_\(\d+,\d+),(\d+)\)\.(?:jpe?g|png)$", re.I)
    grouped = {}
    for p in base.rglob("*"):
        if not p.is_file() or p.name.startswith("._") or "__MACOSX" in str(p):
            continue
        m = pat.match(p.name)
        if not m:
            continue
        prefix, z_str = m.group(1), int(m.group(2))
        cat = p.parent.name
        top_grp = p.parts[len(base.parts)]
        key = (top_grp, cat, prefix)
        grouped.setdefault(key, {})[z_str] = p

    stacks = []
    per_grp_count = {}
    for (top_grp, cat, prefix), zmap in sorted(grouped.items()):
        if len(zmap) == 11 and all(z in zmap for z in range(11)):
            if limit_per_group is not None and per_grp_count.get(top_grp, 0) >= limit_per_group:
                continue
            per_grp_count[top_grp] = per_grp_count.get(top_grp, 0) + 1
            paths = [zmap[z] for z in range(11)]
            stacks.append({
                "id": f"{top_grp.replace('CCCID_', '')}/{cat}/{prefix}",
                "dataset": "CCCID",
                "group": top_grp.replace("CCCID_", ""),
                "category": cat,
                "dz_um": 1.0,
                "num_planes": 11,
                "paths": paths,
                "disk_bytes": sum(x.stat().st_size for x in paths),
            })
    return stacks


def discover_isbi2015_stacks() -> list:
    """
    Discover all 20-plane (1024x1024) overlapping cervical cytology volumes in ISBI 2015.
    Separates Training vs Testing volumes cleanly and deduplicates R1/R2 repeats.
    """
    base = DATA_DIR / "isbi2015" / "extracted"
    if not base.exists():
        return []
    stacks = []
    seen_frames = set()
    for stack_dir in sorted(base.rglob("frame*_stack")):
        if not stack_dir.is_dir() or "__MACOSX" in str(stack_dir):
            continue
        fovs = sorted([p for p in stack_dir.glob("fov*.png") if not p.name.startswith("._")])
        if len(fovs) >= 15:
            frame_name = stack_dir.name.replace("_stack", "")
            role = "Train" if "train" in str(stack_dir).lower() else "Test"
            dedup_key = (role, frame_name, fovs[0].stat().st_size)
            if dedup_key in seen_frames:
                continue
            seen_frames.add(dedup_key)
            edf_candidate = stack_dir.parent / "EDF" / f"{frame_name}.png"
            stacks.append({
                "id": f"ISBI15/{role}/{frame_name}",
                "dataset": "ISBI2015",
                "role": role,
                "group": role,
                "category": "Overlapping_Pap_1024",
                "dz_um": 1.0,
                "num_planes": len(fovs),
                "paths": fovs,
                "disk_bytes": sum(x.stat().st_size for x in fovs),
                "official_edf": edf_candidate if edf_candidate.exists() else None,
            })
    return stacks


def discover_ucl_bma_multipage_tiffs() -> list:
    """Discover multi-page OME/RGB TIFF Z-stacks in UCL Bone Marrow Aspirate subset (2560x2160 x ~28 @ 0.5um)."""
    base = DATA_DIR / "ucl_zstacks" / "bma_subset"
    if not base.exists():
        return []
    stacks = []
    for p in sorted(base.rglob("*.tif*")):
        if not p.is_file() or p.name.startswith("._") or "edof" in str(p).lower():
            continue
        im = Image.open(p)
        n_frames = getattr(im, "n_frames", 1)
        if n_frames >= 5:
            # Check matching official EDOF file if downloaded
            edof_cand = Path(str(p).replace("\\stacks\\", "\\edof\\").replace("/stacks/", "/edof/"))
            stacks.append({
                "id": f"UCL_BMA/{p.parent.name}/{p.stem}",
                "dataset": "UCL_BMA",
                "group": p.parent.name,
                "category": "Bone_Marrow_Aspirate_0.5um",
                "dz_um": 0.5,
                "num_planes": n_frames,
                "multipage_tiff": p,
                "disk_bytes": p.stat().st_size,
                "official_edf": edof_cand if edof_cand.exists() else None,
            })
    return stacks


def load_stack_rgb(entry: dict, crop_box: tuple = None) -> np.ndarray:
    """
    Load stack as (Z, H, W, 3) uint8 RGB array.
    crop_box: optional (y0, x0, h, w).
    """
    imgs = []
    if "multipage_tiff" in entry:
        im = Image.open(entry["multipage_tiff"])
        for z in range(entry["num_planes"]):
            im.seek(z)
            frame = im.convert("RGB")
            if crop_box is not None:
                y0, x0, h, w = crop_box
                frame = frame.crop((x0, y0, x0 + w, y0 + h))
            imgs.append(np.array(frame, dtype=np.uint8))
    else:
        for p in entry["paths"]:
            frame = Image.open(p).convert("RGB")
            if crop_box is not None:
                y0, x0, h, w = crop_box
                frame = frame.crop((x0, y0, x0 + w, y0 + h))
            imgs.append(np.array(frame, dtype=np.uint8))
    return np.stack(imgs, axis=0)
