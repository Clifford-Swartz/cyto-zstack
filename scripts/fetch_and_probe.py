import io
import os
import re
import sys
import json
import time
import shutil
import zipfile
import subprocess
import urllib.request
import urllib.error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(r"C:\Users\Black Mamba\.gemini\antigravity\scratch\cyto-zstack")
DATA_DIR = ROOT / "data"
REPORT_PATH = ROOT / "data" / "probe_report.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CytoZStackResearch/1.0"


def http_get_json(url: str, timeout: int = 30):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def http_get_text(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def download_file(url: str, dest: Path, timeout: int = 180):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"  [skip] {dest.name} already exists ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    dt = max(time.time() - t0, 1e-3)
    print(f"  [ok] {dest.name}: {dest.stat().st_size / 1e6:.1f} MB in {dt:.1f}s ({dest.stat().st_size / 1e6 / dt:.1f} MB/s)", flush=True)
    return dest


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only HTTP Range wrapper so zipfile.ZipFile can read 20+ GB ZIP64 archives remotely."""

    def __init__(self, url: str):
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            self.final_url = resp.geturl()
            cr = resp.headers.get("Content-Range", "")
            if "/" in cr:
                self.size = int(cr.split("/")[-1])
            else:
                self.size = int(resp.headers.get("Content-Length") or 0)
        self.pos = 0
        self.bytes_fetched = 0
        self._tail_cache = None
        self._tail_start = max(0, self.size - 6 * 1024 * 1024)

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def _ensure_tail(self):
        if self._tail_cache is None and self.size > 0:
            req = urllib.request.Request(
                self.final_url,
                headers={"User-Agent": UA, "Range": f"bytes={self._tail_start}-{self.size - 1}"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                self._tail_cache = resp.read()
                self.bytes_fetched += len(self._tail_cache)

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            n = self.size - self.pos
        end = min(self.pos + n, self.size) - 1
        if end < self.pos:
            return b""
        if self.pos >= self._tail_start:
            self._ensure_tail()
            rel_s = self.pos - self._tail_start
            rel_e = (end + 1) - self._tail_start
            data = self._tail_cache[rel_s:rel_e]
            self.pos += len(data)
            return data
        req = urllib.request.Request(
            self.final_url,
            headers={"User-Agent": UA, "Range": f"bytes={self.pos}-{end}"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
            self.bytes_fetched += len(data)
            self.pos += len(data)
            return data


def probe_environment():
    print("=== 1. Probing Local Compute & Media Tools ===", flush=True)
    env_info = {
        "default_python": sys.executable,
        "python_version": sys.version,
        "venvs": [],
        "ffmpeg": None,
        "extractors": {},
    }

    candidate_pythons = [Path(sys.executable)]
    e_venvs = Path(r"E:\venvs")
    if e_venvs.exists():
        for sub in e_venvs.iterdir():
            py = sub / "Scripts" / "python.exe"
            if py.exists():
                candidate_pythons.append(py)
    e_comfy = Path(r"E:\comfyui-rocm\venv\Scripts\python.exe")
    if e_comfy.exists():
        candidate_pythons.append(e_comfy)

    for py in candidate_pythons:
        probe_cmd = (
            "import json, importlib.util; "
            "mods = ['numpy','scipy','PIL','cv2','skimage','torch','tifffile','av']; "
            "avail = {m: (importlib.util.find_spec(m) is not None) for m in mods}; "
            "print(json.dumps({'avail': avail}))"
        )
        try:
            r = subprocess.run([str(py), "-c", probe_cmd], capture_output=True, text=True, timeout=15)
            if r.returncode == 0 and r.stdout.strip():
                info = json.loads(r.stdout.strip().splitlines()[-1])
                if info["avail"].get("torch"):
                    rg = subprocess.run(
                        [str(py), "-c", "import json, torch; print(json.dumps({'cuda': torch.cuda.is_available(), 'dev': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'ver': torch.__version__}))"],
                        capture_output=True, text=True, timeout=60
                    )
                    if rg.returncode == 0 and rg.stdout.strip():
                        info["gpu"] = json.loads(rg.stdout.strip().splitlines()[-1])
                env_info["venvs"].append({"python": str(py), **info})
                print(f"  Python {py}: {info}", flush=True)
        except Exception as e:
            print(f"  Python {py} probe error: {e}", flush=True)

    for ff in [
        shutil.which("ffmpeg"),
        r"C:\ffmpeg-8.1-shared\bin\ffmpeg.exe",
    ]:
        if ff and Path(ff).exists():
            try:
                r = subprocess.run([ff, "-codecs"], capture_output=True, text=True, timeout=10)
                codecs = [c for c in ["libsvtav1", "libaom-av1", "av1_amf", "libx265", "hevc_amf", "libx264", "libjxl"] if c in r.stdout]
                env_info["ffmpeg"] = {"path": ff, "codecs": codecs}
                print(f"  FFmpeg: {ff} | codecs: {codecs}", flush=True)
                break
            except Exception:
                pass

    for z7 in [shutil.which("7z"), r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"]:
        if z7 and Path(z7).exists():
            env_info["extractors"]["7z"] = z7
            break
    tar_bin = r"C:\Windows\System32\tar.exe"
    if Path(tar_bin).exists():
        env_info["extractors"]["bsdtar"] = tar_bin
    return env_info


def extract_archive(archive_path: Path, out_dir: Path, extractors: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    if "7z" in extractors:
        r = subprocess.run([extractors["7z"], "x", "-y", f"-o{out_dir}", str(archive_path)], capture_output=True, text=True)
        if r.returncode == 0:
            for inner_zip in list(out_dir.glob("*.zip")):
                if inner_zip.is_file():
                    with zipfile.ZipFile(inner_zip, "r") as zf:
                        zf.extractall(out_dir)
                    inner_zip.unlink()
            return True
    if "bsdtar" in extractors:
        r = subprocess.run([extractors["bsdtar"], "-xf", str(archive_path), "-C", str(out_dir)], capture_output=True, text=True)
        if r.returncode == 0:
            for inner_zip in list(out_dir.glob("*.zip")):
                if inner_zip.is_file():
                    with zipfile.ZipFile(inner_zip, "r") as zf:
                        zf.extractall(out_dir)
                    inner_zip.unlink()
            return True
    return False


def fetch_cccid(extractors: dict):
    print("\n=== 2. Fetching CCCID in Parallel (Zenodo 18904734 — 11-plane 1.0um Pap Z-Stacks) ===", flush=True)
    cccid_raw = DATA_DIR / "cccid" / "raw"
    cccid_ext = DATA_DIR / "cccid" / "extracted"
    cccid_raw.mkdir(parents=True, exist_ok=True)
    cccid_ext.mkdir(parents=True, exist_ok=True)

    rec = http_get_json("https://zenodo.org/api/records/18904734")
    files = rec.get("files", [])
    manifest = []
    tasks = []
    for f in files:
        key = f.get("key")
        size = f.get("size", 0)
        url = (f.get("links") or {}).get("self") or f"https://zenodo.org/records/18904734/files/{key}?download=1"
        manifest.append({"key": key, "size_mb": round(size / 1e6, 2), "url": url})
        tasks.append((key, url, cccid_raw / key))

    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(download_file, url, dest): (key, dest) for key, url, dest in tasks}
        for fut in as_completed(futs):
            key, dest = futs[fut]
            try:
                fut.result()
                sub_name = key.split(".")[0]
                target_sub = cccid_ext / sub_name
                existing_imgs = list(target_sub.rglob("*.png")) + list(target_sub.rglob("*.jpg")) + list(target_sub.rglob("*.tif*")) if target_sub.exists() else []
                if not existing_imgs:
                    ok = extract_archive(dest, target_sub, extractors)
                    print(f"  Extracted {key} -> {target_sub.name}: {ok}", flush=True)
                else:
                    print(f"  [skip extract] {target_sub.name} already has {len(existing_imgs)} images", flush=True)
            except Exception as e:
                print(f"  [warn] CCCID {key} error: {e}", flush=True)

    img_files = list(cccid_ext.rglob("*.png")) + list(cccid_ext.rglob("*.jpg")) + list(cccid_ext.rglob("*.tif*")) + list(cccid_ext.rglob("*.bmp"))
    print(f"  CCCID total extracted image files: {len(img_files)}", flush=True)
    sample_paths = [str(p.relative_to(cccid_ext)) for p in sorted(img_files)[:25]]
    return {"files": manifest, "extracted_image_count": len(img_files), "sample_paths": sample_paths}


def fetch_isbi2015(extractors: dict):
    print("\n=== 3. Checking ISBI 2015 (1024x1024 x 20-plane Overlapping Cervical Volumes) ===", flush=True)
    isbi_dir = DATA_DIR / "isbi2015"
    isbi_dir.mkdir(parents=True, exist_ok=True)
    found_links = []
    for page_url in [
        "https://cs.adelaide.edu.au/~carneiro/isbi15_challenge/dataset.html",
        "https://cs.adelaide.edu.au/~carneiro/isbi15_challenge/index.html",
        "https://cs.adelaide.edu.au/~carneiro/isbi14_challenge/dataset.html",
    ]:
        try:
            html = http_get_text(page_url, timeout=15)
            hrefs = re.findall(r'href=["\']([^"\']+\.(?:zip|tar\.gz|tgz|rar|7z))["\']', html, flags=re.I)
            for h in hrefs:
                full = urllib.parse.urljoin(page_url, h)
                if full not in found_links:
                    found_links.append(full)
        except Exception as e:
            print(f"  [note] {page_url}: {e}", flush=True)

    print(f"  Found ISBI archive links: {found_links}", flush=True)
    downloaded = []
    for url in found_links[:6]:
        fname = url.split("/")[-1]
        dest = isbi_dir / "raw" / fname
        try:
            download_file(url, dest, timeout=240)
            ext_sub = isbi_dir / "extracted" / fname.split(".")[0]
            if not ext_sub.exists() or not any(ext_sub.iterdir()):
                extract_archive(dest, ext_sub, extractors)
            downloaded.append(fname)
        except Exception as e:
            print(f"  [warn] Failed {url}: {e}", flush=True)

    imgs = list((isbi_dir / "extracted").rglob("*.png")) + list((isbi_dir / "extracted").rglob("*.tif*")) if (isbi_dir / "extracted").exists() else []
    print(f"  ISBI total extracted image files: {len(imgs)}", flush=True)
    return {"found_links": found_links, "downloaded": downloaded, "extracted_image_count": len(imgs), "sample_paths": [str(p.relative_to(isbi_dir)) for p in sorted(imgs)[:25]]}


def fetch_ucl_bonemarrow_subset():
    print("\n=== 4. Surgical HTTP-Range Pull from UCL Bone Marrow & Blood Z-Stacks (Figshare 13402301, 0.5um steps) ===", flush=True)
    ucl_dir = DATA_DIR / "ucl_zstacks"
    ucl_dir.mkdir(parents=True, exist_ok=True)
    result = {"archives": [], "extracted_stacks": []}
    try:
        art = http_get_json("https://api.figshare.com/v2/articles/13402301", timeout=25)
        for f in art.get("files", []):
            fname = f.get("name")
            size_gb = round(f.get("size", 0) / 1e9, 3)
            dl_url = f.get("download_url")
            result["archives"].append({"name": fname, "size_gb": size_gb, "url": dl_url})
            print(f"  Figshare file: {fname} ({size_gb} GB) -> {dl_url}", flush=True)

            if fname == "bma_stacks.zip" and dl_url:
                print("  Opening 21.6 GB bma_stacks.zip remotely via HTTP Range...", flush=True)
                hrf = HttpRangeFile(dl_url)
                with zipfile.ZipFile(hrf, "r") as zf:
                    names = zf.namelist()
                    print(f"  Remote ZIP64 directory read! {len(names)} entries (used only {hrf.bytes_fetched / 1e6:.2f} MB!).", flush=True)
                    stacks = {}
                    for n in names:
                        if n.lower().endswith((".png", ".tif", ".tiff", ".jpg", ".bmp")):
                            parent = str(Path(n).parent)
                            stacks.setdefault(parent, []).append(n)
                    sorted_stacks = sorted(stacks.items(), key=lambda kv: kv[0])
                    print(f"  Found {len(sorted_stacks)} distinct Bone Marrow Z-stack folders inside bma_stacks.zip!", flush=True)
                    step = max(1, len(sorted_stacks) // 10)
                    chosen = [sorted_stacks[i] for i in range(0, min(len(sorted_stacks), step * 10), step)][:10]
                    for folder, member_list in chosen:
                        for m in member_list:
                            out_p = ucl_dir / "bma_subset" / m
                            if not out_p.exists():
                                out_p.parent.mkdir(parents=True, exist_ok=True)
                                out_p.write_bytes(zf.read(m))
                        result["extracted_stacks"].append({"folder": folder, "num_planes": len(member_list)})
                    print(f"  Pulled {len(chosen)} full Bone Marrow Z-stacks via HTTP Range (total fetched: {hrf.bytes_fetched / 1e6:.1f} MB out of 21,640 MB!)", flush=True)
    except Exception as e:
        print(f"  [warn] UCL Figshare Range pull error: {e}", flush=True)
        result["error"] = str(e)
    return result


if __name__ == "__main__":
    report = {}
    report["env"] = probe_environment()
    report["cccid"] = fetch_cccid(report["env"]["extractors"])
    report["isbi2015"] = fetch_isbi2015(report["env"]["extractors"])
    report["ucl_bma"] = fetch_ucl_bonemarrow_subset()
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nAll done! Wrote {REPORT_PATH}", flush=True)
