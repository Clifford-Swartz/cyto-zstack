import zipfile
from pathlib import Path
from xml.sax.saxutils import escape
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"C:\Users\Black Mamba\.gemini\antigravity\scratch\cyto-zstack")
ARTIFACT_DIR = Path(r"C:\Users\Black Mamba\.gemini\antigravity\brain\7672a9ed-d301-47be-bec4-bc7c08af4352")

OUT_DOCX = ROOT / "Cyto_ZStack_Compression_Whitepaper.docx"
ARCH_PNG = ARTIFACT_DIR / "scratch" / "arch_diagram_clean.png"
PROOF_PNG = ARTIFACT_DIR / "czs_compression_proof.png"
STRIP_PNG = ARTIFACT_DIR / "strip_isbi_zroll.png"


def load_font(sz: int, bold: bool = False):
    p = r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf"
    return ImageFont.truetype(p, sz) if Path(p).exists() else ImageFont.load_default()


def render_clean_architecture_diagram(out_path: Path):
    """Render a crisp 300-DPI technical block diagram suitable for Word & print."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    W, H = 2000, 560
    im = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(im)

    f_title = load_font(26, True)
    f_box_b = load_font(21, True)
    f_box = load_font(18, False)
    f_sm = load_font(16, False)

    dr.rectangle([6, 6, W - 7, H - 7], outline=(203, 213, 225), width=2)
    dr.text(
        (36, 22),
        "Dual-Output Z-Stack Ingestion Pipeline: Bounded-Error .czs Archive + Pre-Cut ML Cell-Pack",
        fill=(15, 23, 42),
        font=f_title,
    )

    def draw_box(x0, y0, x1, y1, bg, border, title, lines, title_col=(15, 23, 42)):
        dr.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=bg, outline=border, width=3)
        dr.text((x0 + 18, y0 + 14), title, fill=title_col, font=f_box_b)
        yy = y0 + 46
        for ln in lines:
            dr.text((x0 + 18, yy), ln, fill=(51, 65, 85), font=f_box)
            yy += 25

    def draw_arrow(x0, y0, x1, y1, col=(71, 85, 105)):
        dr.line([(x0, y0), (x1, y1)], fill=col, width=4)
        # Arrowhead at (x1, y1) pointing right
        dr.polygon([(x1, y1), (x1 - 14, y1 - 8), (x1 - 14, y1 + 8)], fill=col)

    # Stage 1: Raw Scanner Stream
    draw_box(
        36, 175, 350, 395,
        bg=(248, 250, 252), border=(100, 116, 139),
        title="1. Scanner Z-Stack",
        lines=[
            "USB 3.x / 10GbE SMB",
            "80k x 120k x 20 planes",
            "210–576 GB raw RGB",
            "(15–35 GB legacy JPEG)",
        ],
    )
    draw_arrow(350, 285, 410, 285)

    # Stage 2: Calibration & Tile Router
    draw_box(
        410, 145, 760, 425,
        bg=(239, 246, 255), border=(37, 99, 235),
        title="2. Optical Router (RAM)",
        lines=[
            "• Strip label/barcode PHI",
            "• Per-plane white I0(z)",
            "• 256-entry Beer-Lambert LUT",
            "• Layer 0: 1x 10x overview",
            "  (replaces 20 pyramids)",
            "• Route 128x128xZ tiles:",
        ],
        title_col=(30, 64, 175),
    )

    # 3 Tier branches
    dr.line([(760, 285), (795, 285)], fill=(71, 85, 105), width=4)
    dr.line([(795, 135), (795, 455)], fill=(71, 85, 105), width=4)
    draw_arrow(795, 135, 845, 135)
    draw_arrow(795, 285, 845, 285)
    draw_arrow(795, 455, 845, 455)

    draw_box(
        845, 78, 1345, 192,
        bg=(241, 245, 249), border=(148, 163, 184),
        title="Tier 0: Empty Glass (~75–85% tiles)",
        lines=[
            "OD < 0.14 & Overview RMSE <= 6.5/255  ->  0 Bytes at 40x",
            "Reconstructed from Layer 0 overview",
        ],
    )
    draw_box(
        845, 218, 1345, 352,
        bg=(240, 249, 255), border=(14, 165, 233),
        title="Tier 1: Monolayer (~12–20% tiles)",
        lines=[
            "Worst 32x32 block RMSE <= 9.0/255 across all Z",
            "1 sharp slice S (WebP) + z* grid + PSF synthesis",
            "(~0.6 KB/tile; 19 blur slices discarded safely)",
        ],
        title_col=(3, 105, 161),
    )
    draw_box(
        845, 378, 1345, 518,
        bg=(255, 251, 235), border=(217, 119, 6),
        title="Tier 2: True 3D Cluster (~2–8% tiles)",
        lines=[
            "Triggered automatically when RMSE > 9.0/255",
            "Closed-GOP HEVC 4:4:4 volumetric brick",
            "(Zero generative hallucination; preserves overlaps)",
        ],
        title_col=(180, 83, 9),
    )

    # Merge into Dual Outputs
    dr.line([(1345, 135), (1385, 135)], fill=(71, 85, 105), width=4)
    dr.line([(1345, 285), (1385, 285)], fill=(71, 85, 105), width=4)
    dr.line([(1345, 455), (1385, 455)], fill=(71, 85, 105), width=4)
    dr.line([(1385, 135), (1385, 455)], fill=(71, 85, 105), width=4)
    draw_arrow(1385, 195, 1440, 195, col=(15, 118, 110))
    draw_arrow(1385, 395, 1440, 395, col=(22, 101, 52))

    draw_box(
        1440, 95, 1964, 280,
        bg=(240, 253, 250), border=(13, 148, 136),
        title="Output A: .czs Slide Archive",
        lines=[
            "• ~50–120 MB / whole slide (vs 25 GB)",
            "• Full Z focus-roll & bounded error",
            "• Footer table indexes 100% of nuclei",
        ],
        title_col=(15, 118, 110),
    )
    draw_box(
        1440, 310, 1964, 505,
        bg=(240, 253, 244), border=(22, 163, 74),
        title="Output B: .safetensors Cell-Pack",
        lines=[
            "• ~3.0–4.4 MB / slide ('3D CellaVision')",
            "• Pre-cut candidate + reference crops",
            "• 38.7 ms/slide GPU step (75.8x faster)",
            "• 10,000 slides = ~40 GB (6.5 min/epoch)",
        ],
        title_col=(21, 128, 61),
    )

    im.save(out_path, format="PNG", dpi=(300, 300))


# ==============================================================================
# Clean Zero-Dependency OpenXML (.docx) Builder
# ==============================================================================

class CleanDocxBuilder:
    def __init__(self):
        self.body_xml = []
        self.images = []  # (rel_id, media_name, path)
        self._doc_pr_id = 1

    def _run_xml(self, text: str, bold=False, italic=False, mono=False, color=None, size_pt=None) -> str:
        rpr = []
        if mono:
            rpr.append('<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/>')
        if bold:
            rpr.append("<w:b/>")
        if italic:
            rpr.append("<w:i/>")
        if color:
            rpr.append(f'<w:color w:val="{color}"/>')
        if size_pt:
            val = int(round(size_pt * 2))
            rpr.append(f'<w:sz w:val="{val}"/><w:szCs w:val="{val}"/>')
        rpr_str = f"<w:rPr>{''.join(rpr)}</w:rPr>" if rpr else ""
        parts = text.split("\n")
        inner_t = "<w:br/>".join(f'<w:t xml:space="preserve">{escape(p)}</w:t>' for p in parts)
        return f"<w:r>{rpr_str}{inner_t}</w:r>"

    def _format_rich_runs(self, runs_spec, default_size_pt=10.5, default_color="1E293B") -> str:
        """
        runs_spec: either a plain str or a list of tuples/dicts/strings.
        Tuple format: (text, style_flags_str) where flags can contain 'b', 'i', 'm' (mono).
        """
        if isinstance(runs_spec, str):
            return self._run_xml(runs_spec, color=default_color, size_pt=default_size_pt)
        out = []
        for item in runs_spec:
            if isinstance(item, str):
                out.append(self._run_xml(item, color=default_color, size_pt=default_size_pt))
            else:
                txt, flags = item[0], item[1]
                col = item[2] if len(item) > 2 else ("0F172A" if "b" in flags else default_color)
                sz = default_size_pt - 0.5 if "m" in flags else default_size_pt
                out.append(
                    self._run_xml(
                        txt,
                        bold=("b" in flags),
                        italic=("i" in flags),
                        mono=("m" in flags),
                        color=col,
                        size_pt=sz,
                    )
                )
        return "".join(out)

    def add_title_block(self, title: str, subtitle: str, meta_line: str):
        self.body_xml.append(
            f'<w:p><w:pPr><w:spacing w:before="0" w:after="80" w:line="300" w:lineRule="auto"/></w:pPr>'
            f'{self._run_xml(title, bold=True, color="0F172A", size_pt=20)}</w:p>'
        )
        self.body_xml.append(
            f'<w:p><w:pPr><w:spacing w:before="0" w:after="80"/></w:pPr>'
            f'{self._run_xml(subtitle, italic=True, color="334155", size_pt=11.5)}</w:p>'
        )
        self.body_xml.append(
            f'<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="12" w:space="6" w:color="1E3A8A"/></w:pBdr>'
            f'<w:spacing w:before="0" w:after="180"/></w:pPr>'
            f'{self._run_xml(meta_line, color="475569", size_pt=9.5)}</w:p>'
        )

    def add_callout_box(self, heading: str, runs_spec):
        inner = (
            f'<w:p><w:pPr><w:spacing w:before="40" w:after="60"/></w:pPr>'
            f'{self._run_xml(heading, bold=True, color="1E3A8A", size_pt=11)}</w:p>'
            f'<w:p><w:pPr><w:spacing w:before="0" w:after="40" w:line="265" w:lineRule="auto"/></w:pPr>'
            f'{self._format_rich_runs(runs_spec, default_size_pt=10.0, default_color="1E293B")}</w:p>'
        )
        tbl = (
            '<w:tbl><w:tblPr><w:tblW w:w="10080" w:type="dxa"/>'
            '<w:tblBorders>'
            '<w:top w:val="single" w:sz="4" w:space="0" w:color="BFDBFE"/>'
            '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="BFDBFE"/>'
            '<w:right w:val="single" w:sz="4" w:space="0" w:color="BFDBFE"/>'
            '<w:left w:val="single" w:sz="24" w:space="0" w:color="2563EB"/>'
            '</w:tblBorders>'
            '<w:tblCellMar><w:top w:w="120" w:type="dxa"/><w:left w:w="180" w:type="dxa"/>'
            '<w:bottom w:w="120" w:type="dxa"/><w:right w:w="180" w:type="dxa"/></w:tblCellMar>'
            '</w:tblPr>'
            '<w:tblGrid><w:gridCol w:w="10080"/></w:tblGrid>'
            f'<w:tr><w:tc><w:tcPr><w:tcW w:w="10080" w:type="dxa"/>'
            f'<w:shd w:val="clear" w:color="auto" w:fill="EFF6FF"/></w:tcPr>{inner}</w:tc></w:tr></w:tbl>'
            '<w:p><w:pPr><w:spacing w:before="0" w:after="120"/></w:pPr></w:p>'
        )
        self.body_xml.append(tbl)

    def add_h1(self, text: str):
        self.body_xml.append(
            f'<w:p><w:pPr><w:keepNext/>'
            f'<w:pBdr><w:bottom w:val="single" w:sz="6" w:space="3" w:color="CBD5E1"/></w:pBdr>'
            f'<w:spacing w:before="240" w:after="100"/></w:pPr>'
            f'{self._run_xml(text, bold=True, color="0F172A", size_pt=14)}</w:p>'
        )

    def add_h2(self, text: str):
        self.body_xml.append(
            f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="160" w:after="60"/></w:pPr>'
            f'{self._run_xml(text, bold=True, color="1E3A8A", size_pt=11.5)}</w:p>'
        )

    def add_para(self, runs_spec, space_after=100):
        self.body_xml.append(
            f'<w:p><w:pPr><w:spacing w:before="0" w:after="{space_after}" w:line="270" w:lineRule="auto"/></w:pPr>'
            f'{self._format_rich_runs(runs_spec, default_size_pt=10.5)}</w:p>'
        )

    def add_equation(self, eq_text: str):
        self.body_xml.append(
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="80" w:after="100"/></w:pPr>'
            f'{self._run_xml(eq_text, bold=True, mono=True, color="0F172A", size_pt=10.0)}</w:p>'
        )

    def add_bullet(self, lead_bold: str, rest_runs):
        runs = [(f"•  {lead_bold} ", "b")] + (rest_runs if isinstance(rest_runs, list) else [rest_runs])
        self.body_xml.append(
            f'<w:p><w:pPr><w:ind w:left="320" w:hanging="200"/>'
            f'<w:spacing w:before="20" w:after="65" w:line="260" w:lineRule="auto"/></w:pPr>'
            f'{self._format_rich_runs(runs, default_size_pt=10.2)}</w:p>'
        )

    def add_table(self, headers: list, rows: list, col_widths_pct: list, right_align_cols=()):
        total_dxa = 10080  # 7.0 inches printable width (8.5 - 2*0.75)
        col_dxa = [int(round(total_dxa * p / 100.0)) for p in col_widths_pct]
        col_dxa[-1] += total_dxa - sum(col_dxa)

        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_dxa)
        trs = []

        # Header row
        h_cells = []
        for idx, h_txt in enumerate(headers):
            jc = "right" if idx in right_align_cols else "left"
            h_cells.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{col_dxa[idx]}" w:type="dxa"/>'
                f'<w:shd w:val="clear" w:color="auto" w:fill="1E293B"/>'
                f'<w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:jc w:val="{jc}"/><w:spacing w:before="30" w:after="30"/></w:pPr>'
                f'{self._run_xml(h_txt, bold=True, color="FFFFFF", size_pt=9.0)}</w:p></w:tc>'
            )
        trs.append(f"<w:tr><w:trPr><w:tblHeader/></w:trPr>{''.join(h_cells)}</w:tr>")

        # Body rows
        for r_idx, row in enumerate(rows):
            fill = "F8FAFC" if (r_idx % 2 == 1) else "FFFFFF"
            b_cells = []
            for c_idx, cell_spec in enumerate(row):
                jc = "right" if c_idx in right_align_cols else "left"
                b_cells.append(
                    f'<w:tc><w:tcPr><w:tcW w:w="{col_dxa[c_idx]}" w:type="dxa"/>'
                    f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>'
                    f'<w:vAlign w:val="center"/></w:tcPr>'
                    f'<w:p><w:pPr><w:jc w:val="{jc}"/><w:spacing w:before="25" w:after="25" w:line="235" w:lineRule="auto"/></w:pPr>'
                    f'{self._format_rich_runs(cell_spec, default_size_pt=9.0, default_color="1E293B")}</w:p></w:tc>'
                )
            trs.append(f"<w:tr><w:trPr><w:cantSplit/></w:trPr>{''.join(b_cells)}</w:tr>")

        tbl_xml = (
            f'<w:tbl><w:tblPr><w:tblW w:w="{total_dxa}" w:type="dxa"/>'
            '<w:tblBorders>'
            '<w:top w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>'
            '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="475569"/>'
            '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
            '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
            '<w:tblCellMar><w:top w:w="70" w:type="dxa"/><w:left w:w="100" w:type="dxa"/>'
            '<w:bottom w:w="70" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tblCellMar>'
            f'</w:tblPr><w:tblGrid>{grid}</w:tblGrid>{"".join(trs)}</w:tbl>'
            '<w:p><w:pPr><w:spacing w:before="0" w:after="110"/></w:pPr></w:p>'
        )
        self.body_xml.append(tbl_xml)

    def add_figure(self, img_path: Path, caption: str, width_inches: float = 6.9):
        im = Image.open(img_path)
        w_px, h_px = im.size
        cx = int(round(width_inches * 914400))
        cy = int(round(cx * (h_px / float(w_px))))

        idx = len(self.images) + 1
        rel_id = f"rIdImg{idx}"
        media_name = f"image{idx}.png"
        self.images.append((rel_id, media_name, img_path))
        doc_id = self._doc_pr_id
        self._doc_pr_id += 1

        drawing = (
            f'<w:p><w:pPr><w:jc w:val="center"/><w:keepNext/><w:spacing w:before="100" w:after="50"/></w:pPr>'
            f'<w:r><w:drawing>'
            f'<wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{doc_id}" name="Figure {doc_id}"/>'
            f'<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic>'
            f'<pic:nvPicPr><pic:cNvPr id="{doc_id}" name="{media_name}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            f'</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'
        )
        cap_p = (
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="140" w:line="240" w:lineRule="auto"/></w:pPr>'
            f'{self._run_xml(caption, italic=True, color="475569", size_pt=9.0)}</w:p>'
        )
        self.body_xml.append(drawing + cap_p)

    def save(self, out_path: Path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sect_pr = (
            '<w:sectPr>'
            '<w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080" w:header="720" w:footer="720" w:gutter="0"/>'
            '</w:sectPr>'
        )
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document '
            'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<w:body>{"".join(self.body_xml)}{sect_pr}</w:body></w:document>'
        )

        styles_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:docDefaults>'
            '<w:rPrDefault><w:rPr>'
            '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
            '<w:sz w:val="21"/><w:szCs w:val="21"/><w:color w:val="1E293B"/>'
            '</w:rPr></w:rPrDefault>'
            '</w:docDefaults>'
            '</w:styles>'
        )

        content_types = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '</Types>'
        )

        root_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>'
        )

        img_rels = "".join(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{mname}"/>'
            for rid, mname, _ in self.images
        )
        doc_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
            f'{img_rels}'
            '</Relationships>'
        )

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", root_rels)
            zf.writestr("word/document.xml", doc_xml)
            zf.writestr("word/styles.xml", styles_xml)
            zf.writestr("word/_rels/document.xml.rels", doc_rels)
            for _, mname, ipath in self.images:
                zf.write(ipath, f"word/media/{mname}")


def build_document():
    render_clean_architecture_diagram(ARCH_PNG)
    doc = CleanDocxBuilder()

    doc.add_title_block(
        title="Volumetric Data Reduction and Object-Centric Serialization for Digital Cytopathology Z-Stacks",
        subtitle="Technical Architecture, Bounded-Error Compression Proofs, and Machine Learning Ingestion Scaling",
        meta_line="Technical Specification & Empirical Benchmark Report  |  Datasets: ISBI 2015, UCL Bone Marrow Aspirates, CCCID (n = 1,159 stacks)",
    )

    doc.add_callout_box(
        heading="Executive Summary",
        runs_spec=[
            "Whole-slide 3D cytopathology remains largely absent from modern foundation-model training due to severe storage and I/O overhead: a single multi-plane smear generates ",
            ("210–576 GB", "b"),
            " of uncompressed sensor data (",
            ("15–35 GB", "b"),
            " on disk in legacy tiled JPEG), turning a 10,000-slide cohort into ",
            ("250+ TB", "b"),
            " of storage and ~780 million Vision Transformer tokens per slide. Replacing independent per-slice JPEG coding with a ",
            ("3-Tier Bounded-Error Container (.czs)", "b"),
            " paired with pre-cut ",
            (".safetensors", "m"),
            " Cell-Packs reduces multi-FOV smear storage ",
            ("24.6x below clinical 20-layer WSI JPEG (1,525x below raw bytes)", "b"),
            " at 44.1 dB PSNR, retains ",
            ("314 / 314 (100.0%)", "b"),
            " human-annotated ground-truth nuclei without loss, and accelerates end-to-end GPU training steps ",
            ("75.8x", "b"),
            " (2,933 ms to 38.7 ms per slide; 6.5 minutes per 10,000 slides on a single 24 GB GPU).",
        ],
    )

    # Section 1
    doc.add_h1("1. Problem Analysis: Why Cytology Z-Stacks Scale Poorly")
    doc.add_para([
        "Unlike solid surgical histology biopsies (4 µm paraffin tissue sections captured in one flat focal plane at ~0.8 GB per slide), cytology preparations—Papanicolaou smears, fine-needle aspirates (FNAs), serous effusions, urine cytology, and bone marrow aspirates—deposit intact cells and three-dimensional cell clusters spanning ",
        ("10–20 µm of vertical depth", "b"),
        ". High-numerical-aperture 40x objectives (NA 0.75–0.95, optical depth of field ~0.8–1.0 µm) must therefore step across 14 to 21 focal planes (a Z-stack) so crowded clusters and tilted glass remain resolvable.",
    ])

    doc.add_h2("1.1 Raw Sensor Stream and Legacy Scanner Compression")
    doc.add_para("For a standard 20 mm x 30 mm smear scanned at 40x (0.25 µm/pixel) across 20 focal planes:")
    doc.add_equation("80,000 px × 120,000 px = 9.6 × 10⁹ pixels/plane   →   9.6B px × 3 B (RGB) × 20 planes = 576 GB raw/slide")
    doc.add_para([
        "Liquid-based 20 mm circular preparations (e.g., ThinPrep across 14 focal planes) similarly produce ",
        ("~210 GB", "b"),
        " of uncompressed RGB data per slide. Commercial scanners (.svs, .ndpi, .mrxs, DICOM Supplement 145) compress this stream using an architecture designed strictly for 1990s 2D tile viewing:",
    ])
    doc.add_bullet(
        "Independent per-plane 2D JPEG tiling:",
        "Every Z-plane is sliced into isolated 256x256 squares encoded with 1992 baseline JPEG (Q=70–85, 4:2:0 chroma subsampling). Plane z has zero knowledge of planes z−1 or z+1.",
    )
    doc.add_bullet(
        "20x duplicated mipmap pyramids:",
        "Downsampled 2x, 4x, and 8x zoom layers are stored separately for all 20 Z-planes (+33% byte overhead).",
    )
    doc.add_bullet(
        "Resulting storage & training bottleneck:",
        "Finished clinical Z-stack files still weigh 5–15 GB (ThinPrep) to 15–35 GB (conventional/FNA smears)—60x to 140x heavier than a 500-slice 3D chest CT (~250 MB). During PyTorch training, decompressing tiled JPEG inflates each slide back toward hundreds of gigabytes (~300M–780M 16x16 tokens for a single slide label).",
    )

    doc.add_h2("1.2 Physical Sparsity vs. Existing Clinical Workarounds")
    doc.add_para("Inside those gigabytes, three physical redundancies compound:")
    doc.add_bullet(
        "Lateral (XY) sparsity (70%–90%):",
        "Cytology smears consist of scattered cellular islands separated by bare glass, plasma, mucus, or anucleate red blood cells.",
    )
    doc.add_bullet(
        "Axial (Z) sparsity on monolayers (90%+ of nucleated cells):",
        "Isolated monolayer cells sit on a single focal plane z*. The other 13–19 slices record deterministic optical point-spread-function (PSF) lens blur of that exact same 2D cell.",
    )
    doc.add_bullet(
        "Localized 3D thickness (1%–5% of slide area):",
        "Only thick papillary/glandular cell balls, marrow spicules, and stacked overlapping nuclei carry independent multi-plane 3D structure.",
    )
    doc.add_para([
        "Existing workarounds sacrifice either storage or diagnostic depth: ",
        ("Vendor 2D EDOF", "b"),
        " (e.g., Hologic Genius) fuses Z-slices in scanner RAM into one flat ~1 GB image and deletes the Z-stack—eliminating fine-focus rolling on 3D clusters and summing Beer-Lambert optical densities (D_total = D_A + D_B) when benign nuclei stack vertically. Conversely, hematology's ",
        ("CellaVision (DM96 / DM9600)", "b"),
        " proved that saving 100–200 pre-cropped leukocyte patches (~3–5 MB/patient) solves storage and AI training for peripheral blood differentials, but peripheral blood is a flat 2D monolayer evaluated by cell percentages rather than rare-event cancer screening across 20,000+ cells and 3D clumps.",
    ])

    # Section 2
    doc.add_h1("2. System Architecture: Bounded-Error .czs Container & ML Cell-Packs")
    doc.add_para([
        "To serve both human review and high-throughput ML training without loss of diagnostic structure, incoming Z-stacks are processed tile-by-tile (128x128 x Z) in memory into two synchronized outputs: a bounded-error ",
        (".czs", "m"),
        " slide archive and a pre-cut ",
        (".safetensors", "m"),
        " Whole-Slide 3D Cell-Pack.",
    ])

    doc.add_figure(
        ARCH_PNG,
        "Figure 1. Dual-output Z-stack ingestion architecture: per-plane radiometric calibration and in-loop bounded-error routing emit both a compact random-access .czs archive and a pre-cut .safetensors Cell-Pack.",
        width_inches=6.9,
    )

    doc.add_h2("2.1 Three-Tier Optical Routing with Hard Pixel-Error Locks")
    doc.add_bullet(
        "Per-plane white-point & LUT conversion:",
        "A 3Z-byte header vector I₀(z) normalizes stage-step lamp flicker. Converting uint8 intensities to Beer-Lambert optical density D = −ln(I / I₀) via a 256-entry lookup table eliminates billions of per-pixel logarithm calls.",
    )
    doc.add_bullet(
        "Layer 0 (10x Context Overview):",
        "One 4x-downsampled WebP focal composite covers the full smear, preserving mucus/blood patterns and replacing 20 redundant mipmap pyramids.",
    )
    doc.add_bullet(
        "Tier 0 — Empty Glass (0 bytes at 40x):",
        "Assigned only if 3x3-smoothed optical density D₉₉ < 0.14 AND bicubic upsampling of Layer 0 matches all Z planes within RMSE ≤ 6.5 / 255. Any unstained crystal, organism, or faint cell ghost exceeding 6.5 / 255 contrast is automatically promoted.",
    )
    doc.add_bullet(
        "Tier 1 — Monolayer + Optical PSF (~0.6 KB/tile):",
        "Stores one sharp focal-surface slice S(y, x) (WebP) plus an 8x8 zlib-compressed height map z*(y, x). Off-peak slices are synthesized in OD space via σ(z, y, x) = κ|z − z*(y, x)|Δz. Committed IF AND ONLY IF in-loop reconstruction satisfies worst-case 32x32 block RMSE ≤ 9.0 / 255 on every individual Z-plane.",
    )
    doc.add_bullet(
        "Tier 2 — True 3D Volumetric Brick (~5.8 KB/tile):",
        "Whenever multi-layer cell overlap or 3D cluster geometry violates the Tier-1 bound (RMSE > 9.0 / 255 on any Z-plane), the encoder promotes the tile to a closed-GOP HEVC 4:4:4 (yuv444p, CRF=20, SEI-stripped) brick. Full 4:4:4 chroma preserves nuclear membrane color transitions with zero generative hallucination.",
    )
    doc.add_bullet(
        "Footer Nucleated-Object Index & Pre-Cut Cell-Pack:",
        "A deterministic chromatin optical-density peak detector writes every nucleated cell and 3D cluster's coordinates, focal plane z*, axial FWHM, and tile IDs to the .czs footer, while exporting pre-cut candidate + reference crops directly to a .safetensors training shard.",
    )

    # Section 3
    doc.add_h1("3. Empirical Compression, Safety, and Throughput Proofs")
    doc.add_para(
        "All benchmarks below were measured on real public Z-stack cohorts serialized to disk as standalone .czs files, decoded from raw bytes via CZSReader with zero source leakage, and evaluated against ground-truth pixels and human annotations."
    )

    doc.add_figure(
        PROOF_PNG,
        "Figure 2. Empirical verification on ISBI 2015 (20 planes), UCL Bone Marrow Non-Hodgkin Lymphoma (464.5 MB multi-page TIFF), and a 2.01 GB 32-FOV smear: (A) spatial Tier 0/1/2 routing vs. human NucleusGT annotations; (B) 1:1 clump zoom and 5x error residual; (C) hypercellular marrow reconstruction; (D) storage and RX 7900 XTX training latency.",
        width_inches=6.95,
    )

    doc.add_h2("3.1 Multi-Cohort Storage Reduction and Reconstruction Fidelity")
    doc.add_table(
        headers=[
            "Cohort & Volume Geometry",
            "Raw Size",
            "Clinical WSI JPEG",
            ".czs File",
            "vs. WSI",
            "vs. Raw",
            "PSNR / Z-MAE",
        ],
        col_widths_pct=[30, 12, 13, 11, 10, 10, 14],
        right_align_cols=(1, 2, 3, 4, 5, 6),
        rows=[
            [
                [("Multi-FOV Smear (19% cell FOVs)", "b"), "\n4096×8192 × 20 (32 FOVs)"],
                "2,013.3 MB", "32.52 MB", [("1.32 MB", "b")], [("24.6x", "b")], [("1,525x", "b")], "44.1 dB / <1.0 µm",
            ],
            [
                [("Multi-FOV Dense (95% cell FOVs)", "b"), "\n4096×8192 × 20 (32 FOVs)"],
                "2,013.3 MB", "80.56 MB", [("9.08 MB", "b")], [("8.9x", "b")], [("222x", "b")], "41.1 dB / <1.0 µm",
            ],
            [
                [("ISBI 2015 Clump Cohort (n = 17)", "b"), "\n1024×1024 × 20 @ 1.0 µm"],
                "62.91 MB", "2,126.6 KB", [("221.5 KB", "b")], [("9.6x", "b")], [("277x", "b")], "40.8 dB / 0.98 µm",
            ],
            [
                [("ISBI frame004 (33-cell clump)", "b"), "\n1024×1024 × 20 @ 1.0 µm"],
                "62.91 MB", "1,828.7 KB", [("157.6 KB", "b")], [("11.6x", "b")], [("390x", "b")], "41.8 dB nuc / 0.86 µm",
            ],
            [
                [("UCL Bone Marrow — AML", "b"), "\n2560×2160 × 14 @ 0.5 µm"],
                "464.5 MB (16b)", "9.58 MB", [("1.45 MB", "b")], [("6.6x", "b")], [("320x", "b")], "39.2 dB / 0.35 µm",
            ],
            [
                [("UCL Bone Marrow — NHL", "b"), "\n2560×2160 × 14 @ 0.5 µm"],
                "464.5 MB (16b)", "10.13 MB", [("1.49 MB", "b")], [("6.8x", "b")], [("311x", "b")], "40.7 dB / 0.53 µm",
            ],
        ],
    )

    if STRIP_PNG.exists():
        doc.add_figure(
            STRIP_PNG,
            "Figure 3. Through-focus optical sectioning across unseen depths (z = 4, 10, 16 µm) on an overlapping cervical clump (ISBI 2015): volumetric/tomographic Z-retention preserves true plane-by-plane nuclear focus transitions, whereas vendor 2D EDOF remains static across depth.",
            width_inches=6.9,
        )

    doc.add_h2("3.2 Ground-Truth Biological Safety Audit (8 Annotated ISBI Volumes)")
    doc.add_table(
        headers=["Biological Safety Criterion", "Verified Metric", "Technical Significance"],
        col_widths_pct=[36, 20, 44],
        right_align_cols=(1,),
        rows=[
            [
                [("GT Nuclei Retained in Tier 1 / Tier 2", "b")],
                [("314 / 314 (100.0%)", "b")],
                "Zero human-annotated nuclei misclassified into Tier-0 empty glass.",
            ],
            [
                [("GT Nuclei Indexed in .czs Footer", "b")],
                [("314 / 314 (100.0%)", "b")],
                "Deterministic Beer-Lambert chromatin detector captured all 314 nuclei.",
            ],
            [
                [("Overlapping Nuclei in Tier-2 3D Bricks", "b")],
                "148 / 176 (84.1%)",
                "Remaining 15.9% shared one focal plane z* and satisfied RMSE ≤ 9.0 in Tier 1.",
            ],
            [
                [("5-Fold Out-of-Slide Crop vs. Full-FOV AI", "b")],
                [("77.0% → 84.6%", "b")],
                "CCCID (1,159 stacks, 169 slides): +7.7% accuracy (p = 6.28e-9) removing glass bloat.",
            ],
        ],
    )

    doc.add_h2("3.3 End-to-End NVMe-to-GPU Training Latency (AMD Radeon RX 7900 XTX)")
    doc.add_para([
        "A key architectural lesson emerged when benchmarking inner-loop PyTorch training on the 2.01 GB smear (BF16 ResNet-18 Attention-MIL: disk read + decode + forward + backward + AdamW step). While ",
        (".czs", "m"),
        " HEVC bricks are fast for interactive viewing (1–4 tiles per scroll), spinning up 160 separate ",
        ("libavcodec", "m"),
        " HEVC decoder instances per slide inside a training loop incurs severe CPU thread-pool initialization overhead (26.6 s/slide). Decoupling training into the pre-cut ",
        (".safetensors", "m"),
        " Cell-Pack eliminates runtime codec setup completely:",
    ])
    doc.add_table(
        headers=[
            "Training Input Format",
            "Disk / Slide",
            "Read / Step",
            "GPU Step Time",
            "Speedup",
            "10,000-Slide Epoch",
        ],
        col_widths_pct=[28, 14, 13, 15, 11, 19],
        right_align_cols=(1, 2, 3, 4, 5),
        rows=[
            [
                "Clinical 20-Layer Tiled JPEG WSI",
                "32.5–80.6 MB", "56.79 MB", "2,933.1 ms", "1.0x", "8.15 hours",
            ],
            [
                ".czs On-the-Fly HEVC Tile Seek",
                "1.32–9.08 MB", "4.37 MB", "26,622.1 ms", "0.11x", "73.9 hours (CPU init bound)",
            ],
            [
                [("Pre-Cut .safetensors Cell-Pack", "b")],
                [("4.42 MB", "b")], [("4.42 MB", "b")], [("38.7 ms", "b")], [("75.8x", "b")], [("6.45 minutes", "b")],
            ],
        ],
    )

    # Section 4
    doc.add_h1("4. Research-Use-Only (RUO) Sidecar Deployment & Cohort Sizing")
    doc.add_para([
        "Clinical whole-slide scanners run locked software for patient sign-out, preventing internal modifications under clinical service contracts. However, every major scanner (Leica Aperio, Hamamatsu NanoZoomer, 3DHISTECH, Grundium) exports slides over standard ",
        ("external USB 3.x ports or 1GbE / 10GbE SMB network shares", "b"),
        ". For retrospective Research-Use-Only (RUO) dataset harvesting on already-signed-out archival glass slides under a de-identified IRB protocol, an inexpensive mini-PC sidecar attached to the scanner's USB or SMB export folder ingests raw WSI dumps at local wire speed, strips label/barcode PHI in memory before disk write, emits both the ",
        (".czs", "m"),
        " archive (~50–120 MB) and ",
        (".safetensors", "m"),
        " Cell-Pack (~3–4.5 MB), and purges the 25 GB raw file. A single 4 TB external SSD shifts from holding ",
        ("~150 raw Z-stack slides to ~35,000 .czs archives or ~900,000 ML slide bags", "b"),
        ".",
    ])

    doc.add_h2("4.1 Dataset Scale and Compute Budgets for Cytology Models")
    doc.add_table(
        headers=[
            "Target Model Tier",
            "Slide Bags Needed",
            "Cell-Pack Storage",
            "Raw WSI Storage",
            "Training Compute Budget",
        ],
        col_widths_pct=[28, 16, 16, 16, 24],
        right_align_cols=(1, 2, 3),
        rows=[
            [
                [("1. Bootstrapped Organ Triage", "b"), "\n(Pretrained backbone + ~3k cell labels)"],
                "1,000 – 2,500", [("4 – 10 GB", "b")], "25 – 60 TB", "< 10 min on 1x 24 GB GPU",
            ],
            [
                [("2. Clinical Slide-Label MIL", "b"), "\n(Zero cell boxes; sign-out labels only)"],
                "8,000 – 15,000", [("35 – 65 GB", "b")], "200 – 375 TB", "~35 min on 24 GB GPU (<8 min 1x H200)",
            ],
            [
                [("3. Pan-Cytology Foundation", "b"), "\n(Self-supervised DINOv2, 30M–50M cells)"],
                "30,000 – 50,000", [("130 – 220 GB", "b")], [("0.75 – 1.25 PB", "b")], "~15–24 hrs on 8x H200 (~$400–$600)",
            ],
        ],
    )

    doc.add_h2("4.2 Downstream Clinical Application and Practical Boundary")
    doc.add_bullet(
        "Clinical triage workflow ('Whole-Slide 3D CellaVision'):",
        "Instead of a 10-minute manual microscope search across 30,000 benign cells, inference presents the top 20–24 highest-risk candidate cells and interactive multi-plane 3D clusters on screen in under 1 second alongside a calibrated negative rule-out score—reducing human verification to ~20 seconds while keeping final sign-out with the pathologist.",
    )
    doc.add_bullet(
        "Data availability boundary:",
        "Publicly hosted whole-slide Z-stack repositories barely exist today precisely because legacy 15–35 GB file sizes prevented academic departments from storing or sharing them. Unlocking multi-thousand-slide model training therefore requires pairing this sidecar ingestion pipeline with physical scanner access on an archival slide cohort.",
    )

    doc.add_h1("5. CPU-Only Sidecar Line-Rate & Wild Hospital Firmware Verification")
    doc.add_para([
        "On a 16-thread CPU-only mini-PC (",
        ("use_gpu=False", "m"),
        ", <150 MB RAM on smears), ATen OpenMP AVX2 focus/PSF routing, 1-byte boolean SIMD morphology, 2-plane bare-glass scouting, and sub-atlas ",
        ("libx265", "m"),
        " waves reach ",
        ("265.3 MB/s raw RGB (~6.9 min per 15×15 mm × 11 slide)", "b"),
        ", matching continuous Leica Aperio GT 450 scanner throughput (~6.5 min/slide) without a GPU. Break-testing against ",
        ("13 genuine manufacturer-firmware WSI/Z-stack binaries", "b"),
        " resolved real hardware quirks including Aperio Tag 262=2 raw-RGB JPEG streams (14-byte Adobe APP14 transform=0 splice; 0.01/255 channel match vs. JP2K), Hamamatsu Tag 65426 single-strip restart-marker splicing & >4 GB NDPI-64 hi_ext IFDs, Olympus 64-bit SIS v3 headers, Zeiss Gray16 subblocks, DICOM O(1) Basic Offset Table indexing, and a strict 48 MB byte-capped cache (<260 MB RAM even on >10^6-cell solid biopsies):",
    ])
    doc.add_table(
        headers=["Wild Manufacturer Fixture", "Scope & Geometry", "Raw RGB", ".czs", "Ratio", "Tier 0/1/2", "PSNR (Cell)"],
        col_widths_pct=[25, 22, 11, 10, 9, 12, 11],
        right_align_cols=(2, 3, 4, 5, 6),
        rows=[
            [["Argos 5-Plane (.avs)"], "12288×12288 × 5 ROI", "2,264.9 MB", [("19.58 MB", "b")], [("115.7x", "b")], "33/54/14%", "44.2 dB"],
            [["Ventana DP 200 (.bif)"], "24576×21504 × 1 Full", "1,585.4 MB", "54.86 MB", "28.9x", "66/34/0%", "37.6 dB"],
            [["3DHISTECH MIRAX (.mrxs)"], "7480×15616 × 1 Full", "350.4 MB", [("3.21 MB", "b")], [("109.2x", "b")], "93/7/0%", "38.3 dB"],
            [["3DHISTECH WG26 (.dcm)"], "12288×12288 × 1 ROI", "453.0 MB", "13.65 MB", "33.2x", "44/56/0%", "39.4 dB"],
            [["Hamamatsu (.ndpi)"], "12288×12288 × 1 ROI", "453.0 MB", "36.96 MB", "12.3x", "37/63/0%", "34.0 dB"],
            [["Aperio AT2 (.svs RGB)"], "12288×12288 × 1 ROI", "453.0 MB", "41.20 MB", "11.0x", "39/61/0%", "32.7 dB"],
            [["Philips UFS (.isyntax)"], "8192×8192 × 1 ROI", "201.3 MB", "7.74 MB", "26.0x", "36/64/0%", "39.0 dB"],
            [["Olympus VS200 (.vsi)"], "260×216 × 18 Full", "3.0 MB", [("0.03 MB", "b")], [("110.2x", "b")], "0/67/33%", "34.5 dB"],
            [["Zeiss ZEN (.czi)"], "512×512 × 16 Full", "12.6 MB", "0.78 MB", "16.2x", "0/0/100%", "31.7 dB"],
        ],
    )

    doc.save(OUT_DOCX)
    print(f"Created Word document: {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_document()
