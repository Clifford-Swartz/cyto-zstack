import io
import zipfile
import urllib.request
import urllib.error
from pathlib import Path
from PIL import Image, ImageSequence

ROOT = Path(r"C:\Users\Black Mamba\.gemini\antigravity\scratch\cyto-zstack")
OUT_DIR = ROOT / "data" / "ucl_zstacks" / "bma_subset"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CytoZStackResearch/1.0"

class ChunkedPresignedRangeFile(io.RawIOBase):
    def __init__(self, figshare_url: str):
        self.figshare_url = figshare_url
        self.s3_url = None
        self.size = 0
        self.pos = 0
        self._refresh()
        self._tail_start = max(0, self.size - 6 * 1024 * 1024)
        self._tail_cache = self._get_chunk(self._tail_start, self.size - 1)

    def _refresh(self):
        req = urllib.request.Request(self.figshare_url, headers={"User-Agent": UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            self.s3_url = resp.geturl()
            cr = resp.headers.get("Content-Range", "")
            self.size = int(cr.split("/")[-1]) if "/" in cr else int(resp.headers.get("Content-Length") or 0)

    def _get_chunk(self, start: int, end: int) -> bytes:
        for _ in range(3):
            try:
                req = urllib.request.Request(self.s3_url, headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return resp.read()
            except Exception:
                self._refresh()
        raise RuntimeError(f"Failed range {start}-{end}")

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
        # Cap single HTTP range request at 16 MB so presigned URL never expires mid-stream!
        n = min(n, 16 * 1024 * 1024)
        end = min(self.pos + n, self.size) - 1
        if self.pos >= self._tail_start:
            rs = self.pos - self._tail_start
            re_ = (end + 1) - self._tail_start
            data = self._tail_cache[rs:re_]
            self.pos += len(data)
            return data
        data = self._get_chunk(self.pos, end)
        self.pos += len(data)
        return data

rf = ChunkedPresignedRangeFile("https://ndownloader.figshare.com/files/25809977")
with zipfile.ZipFile(rf, "r") as zf:
    targets = [i for i in zf.infolist() if "test/stacks/bm-nhl/" in i.filename.replace("\\", "/") and not i.is_dir()]
    print("Targets:", [(t.filename, round(t.file_size / 1e6, 1)) for t in targets], flush=True)
    for t in targets[:1]:
        dest = OUT_DIR / t.filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or dest.stat().st_size < t.file_size:
            with zf.open(t.filename) as src, open(dest, "wb") as out:
                done = 0
                while True:
                    buf = src.read(8 * 1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
                    done += len(buf)
                    if done % (64 * 1024 * 1024) == 0:
                        print(f"  downloaded {done / 1e6:.0f} / {t.file_size / 1e6:.0f} MB...", flush=True)
        im = Image.open(dest)
        n_frames = getattr(im, "n_frames", 1)
        print(f"Saved multi-page Bone Marrow Z-Stack: {dest} | size={im.size}, mode={im.mode}, Z-planes={n_frames}!", flush=True)
