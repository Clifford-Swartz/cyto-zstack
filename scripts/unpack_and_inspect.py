import io
import json
import zipfile
import urllib.request
import numpy as np
from pathlib import Path
from PIL import Image

ROOT = Path(r"C:\Users\Black Mamba\.gemini\antigravity\scratch\cyto-zstack")
DATA_DIR = ROOT / "data"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CytoZStackResearch/1.0"

# 1. Inspect & finish unpacking CCCID
cccid_ext = DATA_DIR / "cccid" / "extracted"
print("=== 1. Inspecting CCCID structure ===")
for p in sorted(cccid_ext.rglob("*"))[:40]:
    print(" ", p.relative_to(cccid_ext), "DIR" if p.is_dir() else f"FILE ({p.stat().st_size} B)")

# Unpack any nested .zip files anywhere under cccid_ext
for zpath in list(cccid_ext.rglob("*.zip")):
    if zpath.is_file():
        print(f"  Unpacking nested zip: {zpath}")
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(zpath.parent)
        zpath.unlink()

cccid_imgs = (
    list(cccid_ext.rglob("*.png"))
    + list(cccid_ext.rglob("*.jpg"))
    + list(cccid_ext.rglob("*.jpeg"))
    + list(cccid_ext.rglob("*.tif*"))
    + list(cccid_ext.rglob("*.bmp"))
)
print(f"CCCID image count after nested unpack: {len(cccid_imgs)}")
for s in sorted(cccid_imgs)[:15]:
    im = Image.open(s)
    print(f"  sample: {s.relative_to(cccid_ext)} -> size={im.size}, mode={im.mode}")

# 2. Inspect ISBI 2015 structure
isbi_ext = DATA_DIR / "isbi2015" / "extracted"
print("\n=== 2. Inspecting ISBI 2015 structure ===")
isbi_imgs = sorted(list(isbi_ext.rglob("*.png")) + list(isbi_ext.rglob("*.tif*")))
print(f"ISBI 2015 total images: {len(isbi_imgs)}")
# Group by parent directory
parents = {}
for p in isbi_imgs:
    rel_parent = str(p.parent.relative_to(isbi_ext))
    parents.setdefault(rel_parent, []).append(p.name)
for par, names in list(sorted(parents.items()))[:15]:
    sample_im = Image.open(isbi_ext / par / names[0])
    print(f"  folder [{par}]: {len(names)} files (e.g. {names[:3]} ... {names[-1]}), dim={sample_im.size}, mode={sample_im.mode}")

# 3. Fresh-URL HTTP Range wrapper for UCL Figshare 23.2 GB Bone Marrow Aspirates (re-resolves S3 presigned URL if 403!)
class FreshPresignedRangeFile(io.RawIOBase):
    def __init__(self, figshare_url: str):
        self.figshare_url = figshare_url
        self.s3_url = None
        self.size = 0
        self.pos = 0
        self.bytes_fetched = 0
        self._refresh_s3()
        self._tail_start = max(0, self.size - 6 * 1024 * 1024)
        self._tail_cache = self._range_get(self._tail_start, self.size - 1)

    def _refresh_s3(self):
        req = urllib.request.Request(self.figshare_url, headers={"User-Agent": UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            self.s3_url = resp.geturl()
            cr = resp.headers.get("Content-Range", "")
            self.size = int(cr.split("/")[-1]) if "/" in cr else int(resp.headers.get("Content-Length") or 0)

    def _range_get(self, start: int, end: int) -> bytes:
        for attempt in range(2):
            try:
                req = urllib.request.Request(self.s3_url, headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = resp.read()
                    self.bytes_fetched += len(data)
                    return data
            except urllib.error.HTTPError as e:
                if e.code in (401, 403) and attempt == 0:
                    self._refresh_s3()
                else:
                    raise
        return b""

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET: self.pos = offset
        elif whence == io.SEEK_CUR: self.pos += offset
        elif whence == io.SEEK_END: self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, n=-1):
        if self.pos >= self.size: return b""
        if n is None or n < 0: n = self.size - self.pos
        end = min(self.pos + n, self.size) - 1
        if end < self.pos: return b""
        if self.pos >= self._tail_start:
            rs = self.pos - self._tail_start
            re_ = (end + 1) - self._tail_start
            data = self._tail_cache[rs:re_]
            self.pos += len(data)
            return data
        data = self._range_get(self.pos, end)
        self.pos += len(data)
        return data

print("\n=== 3. Pulling Bone Marrow Aspirate Z-Stacks from UCL 23.2 GB ZIP64 ===")
try:
    bma_url = "https://ndownloader.figshare.com/files/25809977"
    frf = FreshPresignedRangeFile(bma_url)
    with zipfile.ZipFile(frf, "r") as zf:
        for info in zf.infolist()[:30]:
            print(f"  member: {info.filename} ({info.file_size / 1e6:.2f} MB uncompressed, {info.compress_size / 1e6:.2f} MB compressed)")
        # Group image members by folder
        stacks = {}
        for info in zf.infolist():
            if not info.is_dir() and info.filename.lower().endswith((".png", ".tif", ".tiff", ".jpg", ".bmp")):
                stacks.setdefault(str(Path(info.filename).parent), []).append(info)
        print(f"  Grouped stacks: {[(k, len(v), round(sum(x.file_size for x in v)/1e6, 1)) for k, v in stacks.items()]}")
        # Extract 2 complete Bone Marrow Z-stacks (if reasonable size < 500 MB) or first 20 slices of 2 stacks!
        out_bma = DATA_DIR / "ucl_zstacks" / "bma_subset"
        for folder, infos in list(sorted(stacks.items()))[:2]:
            infos_sorted = sorted(infos, key=lambda x: x.filename)[:25]
            for inf in infos_sorted:
                dest = out_bma / inf.filename
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(zf.read(inf.filename))
            sample_p = out_bma / infos_sorted[0].filename
            im = Image.open(sample_p)
            print(f"  Extracted {len(infos_sorted)} planes from [{folder}] -> dim={im.size}, mode={im.mode}")
    print(f"  Total bytes pulled from 23.2 GB archive: {frf.bytes_fetched / 1e6:.1f} MB!")
except Exception as e:
    print(f"  UCL BMA inspect error: {e}")
