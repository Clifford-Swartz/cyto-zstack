<p align="center">
  <img src="docs/assets/hero_banner.png" alt="Cyto Z-Stack: Bounded-Error Volumetric Container & Dual-Scale ML Cell-Packs" width="100%" />
</p>

<h1 align="center">Cyto Z-Stack (<code>.czs</code> + <code>CYTOPACK_V2</code>)</h1>

<p align="center">
  <b>Volumetric Data Reduction, Multi-Vendor Out-of-Core Streaming, and Object-Centric ML Serialization for Digital Cytopathology Z-Stacks</b>
</p>

<p align="center">
  <a href="https://clifford-swartz.github.io/cyto-zstack/"><img src="https://img.shields.io/badge/%F0%9F%94%AC_Live_Interactive_Bench-Roll_Focus_%26_3D_Triage-0284c7?style=for-the-badge" alt="Live Interactive Bench" /></a>
  <a href="Cyto_ZStack_Compression_Whitepaper.pdf"><img src="https://img.shields.io/badge/%F0%9F%93%84_Technical_Whitepaper-8--Page_PDF-0f766e?style=for-the-badge" alt="Technical Whitepaper PDF" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-334155?style=for-the-badge" alt="MIT License" /></a>
</p>

---

> **Executive Summary:** 3D cytology slides (Pap smears, FNAs, bone marrows) are too big (`15–35 GB` per slide) to store at hospital scale or feed directly into AI models. This project tests two simple claims: **(1) we can compress 3D Z-stack slides at scanner speed (`25×` smaller) on a standard CPU without losing a single cell or 3D focus on thick clusters**, and **(2) models trained directly on this compressed representation match—or beat—models trained on raw slides at `75×` the speed.** Across public cervical and bone marrow Z-stacks plus 13 real scanner files, `100%` (`314/314`) of human-annotated nuclei were preserved and slide-level AI accuracy improved from `77.0%` to `84.6%`.

## Why 3D Cytopathology Has Missing Foundation Models

Unlike flat $4\;\mu\text{m}$ surgical histology biopsies ($\sim 0.8\;\text{GB}$/slide), cytopathology preparations—**Pap smears, fine-needle aspirates (FNAs), serous effusions, urine cytology, and bone marrow aspirates**—deposit intact whole cells and 3D papillary/acinar clusters spanning **$10\text{–}20\;\mu\text{m}$ of vertical depth**.

Scanning a $20\;\text{mm} \times 30\;\text{mm}$ smear at $40\times$ ($0.25\;\mu\text{m/px}$) across $20$ focal planes generates **$576\;\text{GB}$ of raw RGB bytes per slide** ($15\text{–}35\;\text{GB}$ in legacy per-plane tiled JPEG `.svs` / `.ndpi` / `.mrxs` / DICOM pyramids). A $10,000$-slide cohort balloons to **$250+\;\text{TB}$** on disk and **$\sim 780\;\text{million}$ ViT tokens per slide**, while vendor 2D Extended Depth-of-Field (EDOF) flattening destroys axial focus rolling and sums Beer-Lambert optical densities ($D_{\text{total}} = D_A + D_B$) across overlapping benign nuclei.

**`cyto-zstack`** solves storage, out-of-core multi-vendor ingestion, and GPU training throughput simultaneously by exploiting the three physical redundancies of cytology glass:
1. **Lateral ($XY$) sparsity ($70\%\text{–}90\%$):** Bare glass, plasma, or anucleate RBC background.
2. **Axial ($Z$) sparsity on monolayers ($90\%+$ of nucleated cells):** One focal plane $z^*$ plus deterministic optical point-spread-function (PSF) defocus blur across the remaining $13\text{–}19$ planes.
3. **Localized 3D thickness ($1\%\text{–}8\%$ of slide area):** Only stacked clusters, marrow spicules, and overlapping nuclei carry true multi-plane volumetric structure.

---

## Live Browser Optical Bench & 3D Triage Demo

👉 **[Launch the Interactive Optical Bench (`clifford-swartz.github.io/cyto-zstack`)](https://clifford-swartz.github.io/cyto-zstack/)**

- **Continuous Focus Knob & Mouse-Wheel Scrubbing:** Compare Ground-Truth 20-plane Z-stacks side-by-side against **Sparse-Z + Radial-OTF**, **Live Continuous Beer-Lambert 3D Gaussian Splats (`OD-3DGS`)**, **Closed-GOP HEVC 4:4:4**, and **Vendor 2D EDOF** (with `5×` pixel residual toggle).
- **🧪 Blind Pathologist A/B Trial:** Randomizes left/right viewports so cytotechnologists and pathologists can grade unseen intermediate Z-planes blind.
- **⚡ `CYTOPACK_V2` 3D Triage & 1-Keystroke Bootstrap Grid:** Scroll-wheel physical `[z* - 2.0 µm, z*, z* + 2.0 µm]` focal scrubbing, `X`-key `40× Fovea / 10× Context` toggle, and `1=Benign`, `2=Atypical`, `3=Malignant`, `4=Artifact` hotkeys ($\sim 1,500+$ cells/hr).

---

## Dual-Output Architecture: `.czs` Slide Container + `CYTOPACK_V2` Cell-Packs

<p align="center">
  <img src="docs/assets/arch_portrait.png" alt="Dual-Output Z-Stack Architecture" width="680" />
</p>

Incoming slides stream out-of-core in $512 \times 512 \times Z$ windows (`< 150 MB` Python heap even on $500+\;\text{GB}$ BigTIFF WSIs) into two synchronized outputs:

1. **Bounded-Error `.czs` Volumetric Slide Archive (`CZS1` binary container):**
   - **Header & Radiometric Calibration:** $3Z$-byte per-plane white-point vector $I_0(z)$ removes stage-step lamp flicker; a $256$-entry Beer-Lambert LUT $D = -\ln(I / I_0)$ replaces billions of `log()` calls with $O(1)$ indexing.
   - **Layer 0 ($10\times$ Whole-Slide Overview):** Single $4\times$-downsampled WebP focal-surface composite replacing $20$ separate mipmap pyramids.
   - **Tier 0 — Empty Glass ($0\;\text{bytes}$ @ $40\times$):** Committed *only* if $3\times 3$-smoothed $D_{99} < 0.14$ **and** Layer-0 bicubic upsampling satisfies $\text{RMSE} \le 6.5 / 255$ across $Z$ (preserving unstained crystals/organisms).
   - **Tier 1 — Monolayer + Optical PSF ($\sim 0.6\;\text{KB/tile}$):** One sharp WebP slice $S(y,x)$ + $8\times 8$ zlib height map $z^*(y,x)$. Off-peak planes synthesize in OD space via $\sigma(z,y,x) = \kappa |z - z^*(y,x)|\Delta z$ and commit **if and only if** in-loop reconstruction satisfies **worst-case $32\times 32$ block $\text{RMSE} \le 9.0 / 255$ across every single $Z$-plane**.
   - **Tier 2 — True 3D Volumetric Brick ($\sim 5.8\;\text{KB/tile}$):** Automatic fallback to closed-GOP **HEVC 4:4:4 (`yuv444p`, CRF=20, SEI-stripped)** whenever multi-$Z$ nuclear overlap violates the Tier-1 bound—zero generative hallucination, full nuclear chroma.
2. **Pre-Cut `CYTOPACK_V2` `.safetensors` ML Cell-Pack ("Whole-Slide 3D CellaVision"):**
   - **4-Axis Morphology Sieve:** Balances hyperchromatic/3D clusters (`Axis 1`), pale high-membrane-edge nuclei (`Axis 2`—preventing *"Orphan Annie"* papillary thyroid & signet-ring blindness), giant/vacuolated outliers (`Axis 3`), and intra-slide normal reference cells (`Axis 4`).
   - **Physical-Micrometer ($\pm 2.0\;\mu\text{m}$) Slabs & Dual-Scale Vision:** Interpolates exact `[z* - 2.0 µm, z*, z* + 2.0 µm]` `40×` slabs ($24\times 24\;\mu\text{m}$) invariant to scanner step size ($0.5\;\mu\text{m}$ vs. $1.0\;\mu\text{m}$), paired with co-centered `10×` architectural context patches ($96\times 96\;\mu\text{m}$).
   - **Non-Biological Artifact Quarantine & Bethesda I Adequacy Guard:** Spatially pre-carves purple ultrasound-gel sheets and flags Becke-line air-bubble refraction halos (`artifact_flag = 1`), preventing contaminants from crowding out malignant cells or biasing MIL attention.

---

## Empirical Compression, Safety & GPU Throughput Proofs

All benchmarks were executed on real public Z-stacks (**ISBI 2015** 20-plane cervical clumps with human pixel-level `NucleusGT` masks, **UCL Bone Marrow Aspirates** $464.5\;\text{MB}$ 16-bit multi-page TIFFs, and **CCCID** $1,159$ Pap Z-stacks across $169$ slides) decoded strictly from standalone `.czs` files on disk:

<p align="center">
  <img src="docs/assets/proof_portrait.png" alt="Empirical Compression and Recall Proof" width="720" />
</p>

| Cohort & Geometry | Raw Size | Clinical WSI JPEG | `.czs` Archive | Reduction vs. WSI | Reduction vs. Raw | Decoded PSNR / Z-MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-FOV Smear (19% cell)** · `4096×8192 × 20` | `2,013.3 MB` | `32.52 MB` | **`1.32 MB`** | **`24.6×`** | **`1,525×`** | `44.11 dB` / `< 1.0 µm` |
| **Multi-FOV Dense (95% cell)** · `4096×8192 × 20` | `2,013.3 MB` | `80.56 MB` | **`9.08 MB`** | **`8.9×`** | **`222×`** | `41.10 dB` / `< 1.0 µm` |
| **ISBI 2015 Clumps ($n = 17$)** · `1024×1024 × 20 @ 1.0 µm` | `62.91 MB` | `2,126.6 KB` | **`221.5 KB`** | **`9.6×`** | **`277×`** | `40.82 dB` / `0.98 µm` |
| **ISBI `frame004` (33-cell clump)** · `1024×1024 × 20` | `62.91 MB` | `1,828.7 KB` | **`157.6 KB`** | **`11.6×`** | **`390×`** | `41.80 dB` nuc / `0.86 µm` |
| **UCL Bone Marrow — AML** · `2560×2160 × 14 @ 0.5 µm` | `464.5 MB` (16b) | `9.58 MB` | **`1.45 MB`** | **`6.6×`** | **`320×`** | `39.21 dB` / `0.35 µm` |
| **UCL Bone Marrow — NHL** · `2560×2160 × 14 @ 0.5 µm` | `464.5 MB` (16b) | `10.13 MB` | **`1.49 MB`** | **`6.8×`** | **`311×`** | `40.70 dB` / `0.53 µm` |

### Biological Recall & Inner-Loop GPU Training Speed (`AMD Radeon RX 7900 XTX`, 24 GB)

- **Human `NucleusGT` Retention (`ISBI 2015`, 8 annotated volumes):** **`314 / 314` (`100.0%`)** nuclei retained in Tier 1/2 (`0` dropped into Tier-0 bare glass) and **`314 / 314` (`100.0%`)** indexed in the `.czs` footer.
- **Zero Codec Lock-In (`RAW` $\leftrightarrow$ `.czs` & `CYTOPACK_V3_ATLAS` Zero-Shot Transfer):** Models trained exclusively on `.czs` archives (`RMSE ≤ 9.0`) transfer zero-shot to raw uncompressed scanner pixels with **`0.9989` logit cosine similarity** (`98.71%` exact class agreement; `0.9523` vs. `0.9485` `HSIL+` AUROC)—proving future inference is never locked into compressed inputs.
- **Zero-Drop All-Cell `CYTOPACK_V3_ATLAS` + Stage-1 Rare-Cell Scout:** Packs **100% of detected slide cells** (up to `32,000` candidates, `0` heuristic drop) into `WebP q=90` sprite sheets (`40.00 dB`, `~5.2 KB/cell`), lifting 3-cell rare-lesion slide recall on `10,000`-cell slides from `35.1%` (legacy heuristic) to **`99.29%`** at a `5%` budget (**`99.89%`** at `10%`, `36.6 ms` GPU Stage-1 scan).
- **Out-of-Slide Generalization (`CCCID`, $1,159$ Z-stacks / $169$ patient slides):** Removing empty-glass dilution improved 5-fold patient-stratified classification from **`77.0%` $\rightarrow$ `84.6%`** ($p = 6.28 \times 10^{-9}$).
- **Inner-Loop Training Latency (`BF16` NVMe $\rightarrow$ H2D $\rightarrow$ Forward/Backward $\rightarrow$ AdamW):**
  - Clinical 20-Layer Tiled JPEG WSI: `2,933.1 ms / slide` (`8.15 hours` per $10,000$ slides)
  - On-the-Fly `libavcodec` HEVC Tile Seek: `26,622.1 ms / slide` *(anti-pattern: thread-pool init bound)*
  - **Pre-Cut `.safetensors` Cell-Pack:** **`38.7 ms / slide` (`75.8×` speedup · `6.45 minutes` per $10,000$ slides)**

<p align="center">
  <img src="docs/assets/strip_isbi_zroll.png" alt="Through-focus Z-roll vs Vendor 2D EDOF" width="100%" />
</p>

---

## Native Multi-Vendor Clinical Scanner Support (`< 250 MB` RAM, Zero Vendor SDKs)

Standard `OpenSlide` flattens or ignores Z-stacks on multiple proprietary scanner formats. `src/wsi_streamer.py` and `src/vendor_scanners.py` implement out-of-core region streamers verified against **both synthetic edge-case fixtures and 13 genuine manufacturer-firmware WSI/Z-stack files** across **10 clinical scanner families**, guarding against half-written SMB/USB transfers and stripping barcode/label/macro PHI in $O(1)$ at header open:

| Clinical Scanner Family | Container / Bundle | Real-Firmware Binary Quirks Verified in the Wild | $O(1)$ Hardware PHI Stripping | Wild Firmware Verified |
| :--- | :--- | :--- | :--- | :---: |
| **Leica / Aperio** (`GT 450`, `AT2`, `CS2`) | `.svs` / `.tif` (`v42` & BigTIFF `v43`) | Splices `Tag 347` (`JPEGTables`) + injects 14B Adobe `APP14` (`transform=0`) on raw RGB DCT (`Tag 262=2`); `JP2K 33005`; `OffsetZ` | Drops `label` & `macro` IFDs | `CMU-1.svs` (`0.00` ch diff vs JP2K) |
| **Hamamatsu** (`NanoZoomer S360MD`, `S60`, `XR`) | `.ndpi` (`NDPI-64` `hi_ext` & `v43`) | 64-bit `>4 GB` `hi_ext` Classic-TIFF IFDs; `Tag 65426` (`McuStarts`) restart-marker virtual tile splicer on single-strip gigapixel scans; `Tag 65424` Z (`nm`) | Drops `Tag 65421 < 0` (`-1` macro, `-2` barcode) | `CMU-1.ndpi` & `5.78 GB` `SR1274` |
| **Roche / Ventana** (`DP 200`, `DP 600`, `iScan`) | `.bif` (BigTIFF `v43`) | Parses `Tag 700` `<iScan>` XMP, `1024×1024` JFIF tiles (`Tag 262=2` + `JFIF`), & `Tag 32997` (`IMAGE_DEPTH`) multi-Z banks | Drops `Label_Image` & `Probability` IFDs | `Ventana-1.bif` (full `1.59 GB` slide) |
| **3DHISTECH** (`Pannoramic 1000`, `250 Flash III`) | `.mrxs` + `Slidedat.ini` + `Index.dat` | Parses `DIGITIZER_WIDTH/HEIGHT`, `HIER_0_COUNT`, `gcd` decimated `Saved-1_k` strides, & paged `hier_root` into `DataXXXX.dat` | Never traverses `nonhier_root` barcode blobs | `CMU-1-Saved-1_16.mrxs` (`109.2×`) |
| **Zeiss** (`Axioscan 7`, `ZEN`) | `.czi` (`ZISRAWFILE`) | Walks 32B-aligned `ZISRAWSUBBLOCK` + `DimensionEntryDV1` physical Z across `Bgr24`, `Bgr48`, `Gray8`, `Gray16`, & multi-`C` | Skips `ZISRAWATTACH` (`Label`/`SlidePreview`) | `Tumor_HE` & `z16_ch3.czi` (`Z=16`) |
| **Olympus / Evident** (`VS200`, `VS120`) | `.vsi` + `_<Slide>_/stack10000/*.ets` | Unpacks 64-bit `SIS v3` (`0x10`/`0x20` `uint64`) + `ETS\0` headers & 6D `(tx,ty,tt,tz,tc,pyr)` tile tables | Skips macro/label `.ets` stacks | `metadataTest_01.vsi` (`Z=18`, `110×`) |
| **DICOM Supplement 145** (`WG26` / `PACS`) | `.dcm` (File or Series Folder) | O(1) Basic Offset Table (`BOT`) indexing (`37 ms` on `2.54 Gpx`), undefined-length `SQ` delimiters, `1/8` IDCT overview, `(0040,074A)` Z | Skips `(0010,xxxx)` Patient group & `LABEL` | `3DHISTECH-1` & `2.54 Gpx` `NDPI-DCM` |
| **Philips** (`Ultra Fast Scanner` `UFS` / `SG300`) | `.tiff` & `.isyntax` (`DPUfsImport` + `0x04`) | Redacts Base64 `PIM_DP_UFS_BARCODE` before `0x04` EOT; wavelet pyramid overview + `pyisyntax` / `ISBT` decode | Scrubs `UFS_BARCODE` & `LABELIMAGE` | `testslide.isyntax` (`73k×37k`) |
| **Argos / Volumetric BigTIFF** (`5–20` Plane WSI) | `.avs` / `.ome.tif` (BigTIFF `v43`) | Hardware mipmap overview (`23 ms` on `112.5 GB` virtual raw RGB) + 48 MB byte-capped out-of-core Z-window streaming | Drops trailing macro & label IFDs | `Argos-1-Stacked.avs` (`130k×57k×5`) |
| **Hologic** (`Genius Digital Diagnostics`) | `.tif` / `.dcm` (14-plane onboard EDOF `Z=1`) | Direct `Z=1` fast WebP monolayer path (with automatic `Q=96` fallback on high-frequency chromatin blocks) | Drops barcode/macro pages | `99.0 dB` · `0` PHI |

---

## Clinical Hardening Highlights

- **Circular ThinPrep "Snap, Wipe, Scan" Registration (`src/registration.py`):** Maps pre-wipe smartphone macro photos containing cytotech Sharpie ink circles onto post-wipe $40\times$ WSIs across arbitrary $360^\circ$ slide rotation and non-square camera aspect ratios via radial-windowed constellation FFT + Powell refinement (**`2.07 µm` / `8.3 px` error at $40\times$, `NCC = 0.986`**).
- **Physical-Micrometer ($\pm 2.0\;\mu\text{m}$) Axial Invariance (`src/cellpack.py`):** Eliminates scanner Z-step coupling (**`0.0000` RMSE** between $0.5\;\mu\text{m}$ 14-plane and $1.0\;\mu\text{m}$ 7-plane acquisitions vs. `4.24` RMSE mismatch under integer slice offsets).
- **Reference-Conditioned Dual-Scale 3D MIL (`src/mil_model.py`):** `ReferenceConditionedDualScale3DMIL` normalizes both Beer-Lambert optical density and latent embeddings against each slide's own `Axis-4` normal reference cells $(\mu_{\text{ref}}, \sigma_{\text{ref}})$ and hard-masks `artifact_flag == 1` objects—achieving **`0.0000` MIL attention** on air-bubble/ultrasound-gel contaminants and **`0.9999` slide-logit cosine similarity** across heavy cross-scanner LED/stain shifts.

---

## CPU-Only Sidecar Throughput vs. Clinical Scanner Line-Rate

Measured out-of-core on a 16-thread desktop/mini-PC CPU (`use_gpu=False`, `< 150 MB` RAM) via GIL-free ATen OpenMP AVX2 focus/PSF routing, separable 1-byte boolean SIMD morphology, 2-plane bare-glass scouting, and shared window-atlas `libx265` encoding:

| Workload | Raw 8-bit RGB | `.czs` Size | `.czs` + `CYTOPACK_V2` Wall Time | Raw RGB Rate | Full `15×15 mm × 11` Slide (`110 GB` RGB) | Reconstruction PSNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Whole-Slide Smear / ThinPrep** (`4096×4096×11` `.svs`, `~79%` glass) | `553.6 MB` | `0.60 MB` | **`2.09 s`** *(+`0.16 s` pack)* | **`265.3 MB/s`** | **`~6.9 min`** *(matches non-stop `Aperio GT 450` ~6.5 min)* | `47.10 dB` |
| **Dense ThinPrep ROI** (`4096×4096×11` `.svs`, `11%` 3D clumps) | `553.6 MB` | `0.71 MB` | **`2.61 s`** *(+`0.17 s` pack)* | **`211.8 MB/s`** | **`~8.6 min`** *(3.5× faster than `AT2` / `Axioscan 7`)* | `46.57 dB` |
| **Argos Real 5-Plane WSI** (`12288×12288×5` `.avs` ROI, `2,375` cells) | `2,264.9 MB` | `19.74 MB` | **`15.51 s`** *(batched Tier-1 WebP atlas)* | **`146.0 MB/s`** | **`3.6×` faster** than per-tile PIL `WebP` (`55.4 s`) | `44.16 dB` *(cell)* |
| **Hypercellular Bone Marrow WSI** (`2560×2160×14` `464.5 MB` 16-bit TIFF, `87%` solid 3D) | `232.2 MB` | `1.12 MB` | **`3.22 s`** *(+`0.44 s` pack)* | **`72.1 MB/s`** *(`144 MB/s` 16-bit disk)* | **`~25.4 min`** *(worst-case 87% 3D marrow floor)* | `39.73 dB` |

### Wild Hospital & Manufacturer Firmware Verification (`results/wild_scanner_verification.json`)

Stress-tested out-of-core against genuine public manufacturer WSI/Z-stack binaries (spanning dense H&E surgical sections with `>10^6` nuclei, coverslip shading, and vendor-specific compression streams):

| Wild Manufacturer Fixture | Geometry & Scope | Raw RGB | `.czs` Size | Compression | Tier `0 / 1 / 2` | Decoded PSNR (Cell) | Peak Py RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Argos 5-Plane Z-Stack** (`Argos-1-Stacked.avs`) | `12288×12288 × 5` ROI *(of `130k×57k×5`)* | `2,264.9 MB` | **`19.58 MB`** | **`115.7×`** | `32.6% / 53.7% / 13.7%` | `40.92 dB` (**`44.16 dB`**) | `237.6 MB` |
| **Roche Ventana DP 200** (`Ventana-1.bif`) | **`24576×21504 × 1` Full Slide** | `1,585.4 MB` | `54.86 MB` | `28.9×` | `66.2% / 33.8% / 0.0%` | `37.57 dB` (`36.88 dB`) | `224.1 MB` |
| **3DHISTECH MIRAX** (`CMU-1-Saved-1_16.mrxs`) | **`7480×15616 × 1` Full Slide** | `350.4 MB` | **`3.21 MB`** | **`109.2×`** | `92.9% / 7.1% / 0.0%` | `38.25 dB` (`37.01 dB`) | `131.1 MB` |
| **3DHISTECH WG26 DICOM** (`3DHISTECH-1`) | `12288×12288 × 1` ROI *(of `57k×60k`)* | `453.0 MB` | `13.65 MB` | `33.2×` | `44.3% / 55.7% / 0.0%` | `39.43 dB` (`39.26 dB`) | `258.0 MB` |
| **Hamamatsu NanoZoomer** (`CMU-1.ndpi`) | `12288×12288 × 1` ROI *(of `51k×38k`)* | `453.0 MB` | `36.96 MB` | `12.3×` | `37.2% / 62.8% / 0.0%` | `34.01 dB` (`32.93 dB`) | `186.0 MB` |
| **Leica Aperio AT2** (`CMU-1.svs` RGB `APP14`) | `12288×12288 × 1` ROI *(of `46k×33k`)* | `453.0 MB` | `41.20 MB` | `11.0×` | `38.7% / 61.3% / 0.0%` | `32.72 dB` (`31.64 dB`) | `188.6 MB` |
| **Philips UFS iSyntax** (`testslide.isyntax`) | `8192×8192 × 1` ROI *(of `37k×73k`)* | `201.3 MB` | `7.74 MB` | `26.0×` | `36.0% / 64.0% / 0.0%` | `38.98 dB` (`38.17 dB`) | `106.7 MB` |
| **Olympus Evident VS200** (`metadataTest_01.vsi`) | **`260×216 × 18` Full Z-Stack** | `3.0 MB` | **`0.03 MB`** | **`110.2×`** | `0.0% / 66.7% / 33.3%` | `34.50 dB` (`34.50 dB`) | `14.0 MB` |
| **Zeiss ZEN / Axioscan** (`z16_ch3.czi`) | **`512×512 × 16` Full 3-Ch Z-Stack** | `12.6 MB` | `0.78 MB` | `16.2×` | `0.0% / 0.0% / 100.0%` | `31.70 dB` (`31.70 dB`) | `42.7 MB` |

---

## Quickstart

```bash
git clone https://github.com/Clifford-Swartz/cyto-zstack.git
cd cyto-zstack
pip install -r requirements.txt
```

### 1. Transcode Any Clinical WSI Z-Stack into `.czs` + `CYTOPACK_V2` `.safetensors`
```bash
python scripts/ruo_sidecar_harvester.py \
  --input /path/to/slide.ndpi \
  --out-dir ./exports \
  --crosswalk ./private_irb/crosswalk.csv \
  --salt "SECRET_IRB_PROTOCOL_SALT" \
  --prewipe-macro ./optional_prewipe_phone_photo.jpg \
  --quiet-sec 15
```

### 2. Run the Local Optical Bench & 3D Triage Server
```bash
python viewer/serve.py
# Open http://127.0.0.1:8795
```

### 3. Run the 5-Part Multi-Vendor & GPU Hardening Verification Suite
```bash
python scripts/test_hardened_pipeline.py
```

---

## Repository Structure

```text
cyto-zstack/
├── src/
│   ├── czs_container.py     # CZS1 3-tier bounded-error encoder, out-of-core streamer & random-access CZSReader
│   ├── wsi_streamer.py      # Classic TIFF (v42) + BigTIFF (v43) streamer, Tag 347 splicer, SMB quiescence guard
│   ├── vendor_scanners.py   # Native drivers for .svs, .ndpi, .bif, .mrxs, .czi, .vsi/.ets, DICOM .dcm, .isyntax
│   ├── registration.py      # 360° circular ThinPrep 'Snap, Wipe, Scan' Sharpie dot registration
│   ├── cellpack.py          # CYTOPACK_V2 physical ±2.0 µm slabs, 10x context, gel/bubble guard & Bethesda I check
│   ├── mil_model.py         # ReferenceConditionedDualScale3DMIL (PyTorch BF16, intra-slide Axis-4 calibration)
│   ├── solvers.py           # Radial-OTF tomographic & Beer-Lambert 3D Gaussian Splatting (OD-3DGS) solvers
│   └── metrics.py           # Beer-Lambert OD conversions, nuclear SSIM/PSNR, and axial Z-MAE metrics
├── scripts/
│   ├── ruo_sidecar_harvester.py       # De-identified RUO USB/SMB scanner sidecar CLI
│   ├── test_hardened_pipeline.py      # End-to-end 8-vendor + registration + GPU MIL verification suite
│   └── generate_whitepaper_proofs.py  # Reproducible compression, NucleusGT recall & GPU timing benchmarks
├── viewer/                  # Zero-dependency HTML5/Canvas Optical Bench + 3D Triage & Hotkey Bootstrap UI
├── results/                 # Empirical benchmark & hardening verification JSON receipts
└── Cyto_ZStack_Compression_Whitepaper.pdf
```

> **Research Use Only (RUO):** Reference engineering architecture and benchmark suite for volumetric pathology compression and ML ingestion research. Not cleared or intended for primary clinical diagnostic sign-out.
