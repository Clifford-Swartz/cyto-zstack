"""
build_github_assets.py — Populate docs/assets/ and render the GitHub Hero Banner (1600x620)
                         from real ISBI 2015 (GT nuclei + Tier map) and UCL Bone Marrow Z-stacks.
"""

import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
BRAIN = Path(r"C:\Users\Black Mamba\.gemini\antigravity\brain\7672a9ed-d301-47be-bec4-bc7c08af4352")
ASSETS = ROOT / "docs" / "assets"


def _font(size: int, bold: bool = False):
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def _font_mono(size: int):
    for c in ["C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/consola.ttf"]:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    # Copy verified high-DPI figures into docs/assets/
    copies = [
        (BRAIN / "scratch" / "arch_portrait.png", ASSETS / "arch_portrait.png"),
        (BRAIN / "scratch" / "proof_portrait.png", ASSETS / "proof_portrait.png"),
        (BRAIN / "strip_isbi_zroll.png", ASSETS / "strip_isbi_zroll.png"),
        (BRAIN / "strip_hsil_zroll.png", ASSETS / "strip_hsil_zroll.png"),
        (BRAIN / "plate_bma_z7.png", ASSETS / "plate_bma_z7.png"),
    ]
    for src, dst in copies:
        if src.exists():
            shutil.copy2(src, dst)

    # Build a crisp 1600x600 dark-mode GitHub Hero Banner combining headline metrics + real microscopy panels
    W, H = 1600, 600
    hero = Image.new("RGB", (W, H), (11, 14, 20))
    dr = ImageDraw.Draw(hero)

    # Subtle top accent bar
    dr.rectangle([0, 0, W, 5], fill=(56, 189, 248))
    dr.rounded_rectangle([28, 26, W - 28, H - 26], radius=16, fill=(17, 23, 34), outline=(38, 48, 69), width=2)

    # Left column: Title, subtitle, and 4 empirical KPI cards
    f_tag = _font_mono(16)
    f_h1 = _font(42, bold=True)
    f_sub = _font(20, bold=False)
    f_kpi_val = _font_mono(34)
    f_kpi_lbl = _font(15, bold=True)
    f_kpi_sub = _font(14, bold=False)

    dr.rounded_rectangle([56, 52, 522, 84], radius=6, fill=(20, 42, 66), outline=(56, 189, 248), width=1)
    dr.text((70, 58), "OPEN REFERENCE ARCHITECTURE · .CZS + CYTOPACK_V2", fill=(56, 189, 248), font=f_tag)

    dr.text((56, 102), "Volumetric Cytopathology Z-Stacks", fill=(235, 242, 252), font=f_h1)
    dr.text((56, 152), "Without the 500 GB Storage & ViT Token Tax", fill=(148, 163, 184), font=_font(32, bold=True))
    dr.text(
        (56, 204),
        "Bounded-error 3-tier optical container (.czs) + dual-scale physical-µm ML Cell-Packs\n"
        "streaming natively across 9 clinical WSI scanner formats in <150 MB RAM.",
        fill=(148, 163, 184),
        font=f_sub,
    )

    kpis = [
        ("24.6×", "Smaller vs. WSI JPEG", "1,525× vs raw · 44.1 dB PSNR", (52, 211, 153)),
        ("314 / 314", "Human GT Nuclei Kept", "100.0% recall · 0 dropped to glass", (56, 189, 248)),
        ("75.8×", "Faster GPU Training", "38.7 ms/slide · 6.5m / 10k slides", (251, 191, 36)),
        ("9 Scanners", "Zero-Dep Streamers", "SVS·NDPI·BIF·MRXS·CZI·VSI·DCM", (192, 132, 252)),
    ]
    kx0, ky0, kw, kh, kgap = 56, 282, 415, 122, 16
    for idx, (val, title, sub, col) in enumerate(kpis):
        r, c = divmod(idx, 2)
        x = kx0 + c * (kw + kgap)
        y = ky0 + r * (kh + kgap)
        dr.rounded_rectangle([x, y, x + kw, y + kh], radius=12, fill=(11, 15, 24), outline=(42, 54, 78), width=2)
        dr.rectangle([x, y + 18, x + 5, y + kh - 18], fill=col)
        dr.text((x + 20, y + 14), val, fill=col, font=f_kpi_val)
        dr.text((x + 20, y + 58), title, fill=(230, 237, 247), font=f_kpi_lbl)
        dr.text((x + 20, y + 84), sub, fill=(139, 155, 180), font=f_kpi_sub)

    # Right column: Composite real visual proof card cropped cleanly from proof_portrait.png & plate_bma_z7.png
    rx0, ry0, rw, rh = 935, 52, 610, 496
    dr.rounded_rectangle([rx0, ry0, rx0 + rw, ry0 + rh], radius=12, fill=(10, 13, 20), outline=(56, 189, 248), width=2)

    proof_img = Image.open(ASSETS / "proof_portrait.png").convert("RGB")
    # Crop Panel A (Tier routing vs Human GT Nuclei) & Panel C (Bone Marrow Lymphoma) from proof_portrait
    pw, ph = proof_img.size
    pan_a = proof_img.crop((int(pw * 0.035), int(ph * 0.045), int(pw * 0.965), int(ph * 0.308)))
    pan_a = pan_a.resize((rw - 24, 236), Image.Resampling.LANCZOS)
    hero.paste(pan_a, (rx0 + 12, ry0 + 14))

    pan_c = proof_img.crop((int(pw * 0.035), int(ph * 0.625), int(pw * 0.965), int(ph * 0.875)))
    pan_c = pan_c.resize((rw - 24, 224), Image.Resampling.LANCZOS)
    hero.paste(pan_c, (rx0 + 12, ry0 + 260))

    out_hero = ASSETS / "hero_banner.png"
    hero.save(out_hero, format="PNG", optimize=True)
    print(f"Saved {out_hero} ({out_hero.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
