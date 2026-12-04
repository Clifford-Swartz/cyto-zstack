import io
import zipfile
import urllib.request
import urllib.error
from pathlib import Path
from PIL import Image

ROOT = Path(r"C:\Users\Black Mamba\.gemini\antigravity\scratch\cyto-zstack")
DATA_DIR = ROOT / "data"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CytoZStackResearch/1.0"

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
        for attempt in range(3):
            try:
                req = urllib.request.Request(self.s3_url, headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = resp.read()
                    self.bytes_fetched += len(data)
                    return data
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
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

bma_url = "https://ndownloader.figshare.com/files/25809977"
frf = FreshPresignedRangeFile(bma_url)
with zipfile.ZipFile(frf, "r") as zf:
    stacks = {}
    for info in zf.infolist():
        if not info.is_dir() and not Path(info.filename).name.startswith("._"):
            if info.filename.lower().endswith((".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp")):
                stacks.setdefault(str(Path(info.filename).parent), []).append(info)
    for k, v in sorted(stacks.items()):
        print(f"Stack [{k}]: {len(v)} files, total uncompressed={sum(x.file_size for x in v)/1e6:.1f} MB, compressed={sum(x.compress_size for x in v)/1e6:.1f} MB")

    # Pick 2 smallest/cleanest Bone Marrow stacks or crop/extract 15 contiguous slices of 2 stacks!
    out_bma = DATA_DIR / "ucl_zstacks" / "bma_subset"
    for folder, infos in sorted(stacks.items(), key=lambda kv: sum(x.compress_size for x in kv[1]))[:2]:
        infos_sorted = sorted(infos, key=lambda x: x.filename)
        # Take middle 15 planes if huge, or all if <= 20 planes and < 80 MB
        total_c = sum(x.compress_size for x in infos_sorted)
        if total_c > 80 * 1024 * 1024 and len(infos_sorted) > 13:
            mid = len(infos_sorted) // 2
            infos_sorted = infos_sorted[max(0, mid - 6): mid + 7]
        for inf in infos_sorted:
            dest = out_bma / inf.filename
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(inf.filename))
        im = Image.open(out_bma / infos_sorted[0].filename)
        print(f"Pulled {len(infos_sorted)} planes from [{folder}] -> size={im.size}, mode={im.mode}")
print(f"Total fetched from 23.2 GB archive: {frf.bytes_fetched / 1e6:.1f} MB")
