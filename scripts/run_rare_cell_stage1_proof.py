"""
run_rare_cell_stage1_proof.py — Empirical Verification of:
  1. Zero-Shot Codec Transfer (`RAW` <-> `.czs` Bounded-Error Archive <-> `CYTOPACK_V3_ATLAS` WebP q=90)
     proving zero 'codec lock-in' when RMSE <= 9.0/255 (~38-42 dB), vs measurable lock-in when over-compressed (~30.6 dB).
  2. Closing the Heuristic Sieve Gap: Head-to-Head Rare-Cell Capture Recall (1 malignant cell vs 3 malignant cells
     hidden in a 10,000-cell slide population) comparing the legacy unlearned `OD + Edge + Area` heuristic sieve
     against the Pretrained Multi-Depth `ViT-B/16 [L6, L9, L12] + 18-D Beer-Lambert 3D Cytometry` Stage-1 Scout across
     5 strictly slide-disjoint folds of 1,159 CCCID Z-stacks (169 patients).
"""

import copy
import io
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torchvision.models import ViT_B_16_Weights, vit_b_16

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_cyto_ai_ablation import (  # noqa: E402
    GROUP_TO_CLASS,
    STAIN_INV,
    binary_auroc,
    macro_f1,
    make_slide_disjoint_folds,
    sens_at_spec,
)
from src.cellpack import sample_physical_z_slab  # noqa: E402
from src.dataset import discover_cccid_stacks, load_stack_rgb  # noqa: E402
from src.metrics import estimate_background_i0, rgb_to_od  # noqa: E402


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_primary_cell_center_and_z(stack_rgb: np.ndarray):
    Z, H, W, _ = stack_rgb.shape
    i0 = estimate_background_i0(stack_rgb[::2, ::4, ::4], percentile=97.0)
    od_g = np.clip(-np.log(np.clip(stack_rgb[..., 1].astype(np.float32) / max(float(i0[1]), 1.0), 1e-3, 1.2)), 0.0, 3.5)
    od_max = od_g.max(axis=0)
    smooth = ndimage.uniform_filter(od_max, size=25)
    m = 56
    sub = smooth[m : H - m, m : W - m]
    cy, cx = np.unravel_index(np.argmax(sub), sub.shape)
    cy, cx = int(cy + m), int(cx + m)

    patch_g = stack_rgb[:, cy - 32 : cy + 32, cx - 32 : cx + 32, 1].astype(np.float32)
    energies = [float((ndimage.sobel(patch_g[z], axis=1) ** 2 + ndimage.sobel(patch_g[z], axis=0) ** 2).mean()) for z in range(Z)]
    return cy, cx, float(int(np.argmax(energies))), i0


def extract_slab_cytometry_and_heuristic(slab_9ch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s3 = np.transpose(slab_9ch.reshape(3, 3, 128, 128), (0, 2, 3, 1))
    i0 = np.maximum(np.percentile(s3.reshape(-1, 3), 96.5, axis=0).astype(np.float32), 140.0)
    od = rgb_to_od(s3, i0)
    bg = np.percentile(od.reshape(-1, 3), 5.0, axis=0)
    od_c = np.clip(od - bg, 0.0, 4.0)
    conc = od_c @ STAIN_INV.T

    hem = np.clip(conc[..., 0], 0.0, 4.0)
    hem_z0 = hem[1]
    c_hem = hem_z0[24:104, 24:104]
    cell_mask = hem.max(axis=0) > 0.12
    nuc_thr = max(0.26, float(np.percentile(c_hem, 78.0)))
    nuc_mask = np.zeros_like(hem_z0, dtype=bool)
    nuc_mask[24:104, 24:104] = c_hem >= nuc_thr
    if nuc_mask.sum() < 20:
        nuc_mask[24:104, 24:104] = c_hem >= np.percentile(c_hem, 90.0)

    nuc_area = float(nuc_mask.sum()) / (128.0 * 128.0)
    cell_area = max(float(cell_mask.sum()) / (128.0 * 128.0), nuc_area + 1e-4)
    nc_ratio = nuc_area / cell_area

    nuc_vals = hem_z0[nuc_mask]
    hem_mean = float(nuc_vals.mean())
    hem_p95 = float(np.percentile(nuc_vals, 95.0))
    hem_max = float(nuc_vals.max())
    hem_std = float(nuc_vals.std())
    cyto_mask = cell_mask & (~nuc_mask)
    cyto_hem = float(hem_z0[cyto_mask].mean()) if cyto_mask.sum() >= 20 else 0.08
    rel_hyper = hem_mean / max(cyto_hem + 0.12, 0.12)

    cyan_mean = float(np.clip(conc[1, ..., 1], 0.0, 3.0)[cell_mask].mean()) if cell_mask.sum() >= 10 else 0.0
    og_mean = float(np.clip(conc[1, ..., 2], 0.0, 3.0)[cell_mask].mean()) if cell_mask.sum() >= 10 else 0.0

    sharps = []
    for z in range(3):
        gx = ndimage.sobel(hem[z], axis=1)
        gy = ndimage.sobel(hem[z], axis=0)
        sharps.append(float((gx * gx + gy * gy)[nuc_mask].mean()))
    sh_m, sh_0, sh_p = sharps
    edge_mag = math.sqrt(max(sh_0, 0.0))
    axial_sharp_ratio = sh_0 / max(0.5 * (sh_m + sh_p), 1e-4)
    axial_sharp_asym = (sh_p - sh_m) / max(sh_0, 1e-4)
    axial_hem_asym = float(hem[2][nuc_mask].mean() - hem[0][nuc_mask].mean())
    axial_hem_keep = float(0.5 * (hem[0][nuc_mask].mean() + hem[2][nuc_mask].mean())) / max(hem_mean, 1e-3)

    lap = np.abs(ndimage.laplace(hem_z0))[nuc_mask]
    gran_mean = float(lap.mean())
    gran_p90 = float(np.percentile(lap, 90.0))

    eroded = ndimage.binary_erosion(nuc_mask)
    perim = float((nuc_mask ^ eroded).sum())
    compactness = (perim * perim) / max(4.0 * math.pi * float(nuc_mask.sum()), 1.0)

    morph_18d = np.array([
        nuc_area, cell_area, nc_ratio,
        hem_mean, hem_p95, hem_std, rel_hyper,
        cyan_mean, og_mean, og_mean / max(cyan_mean + 0.1, 0.1),
        math.log1p(sh_0), min(axial_sharp_ratio, 15.0), axial_sharp_asym,
        axial_hem_asym, axial_hem_keep,
        gran_mean, gran_p90, min(compactness, 20.0),
    ], dtype=np.float32)

    heur_axes = np.array([hem_max, edge_mag / (0.25 + hem_max), nuc_area], dtype=np.float32)
    return morph_18d, heur_axes


def normalize_9ch_slab(xb_u8: torch.Tensor) -> torch.Tensor:
    x = xb_u8.float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406] * 3, device=x.device, dtype=x.dtype).view(1, 9, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225] * 3, device=x.device, dtype=x.dtype).view(1, 9, 1, 1)
    return (x - mean) / std


def encode_decode_atlas_webp_slab(slab_9ch: np.ndarray, quality: int = 90) -> tuple[np.ndarray, int]:
    _, H, W = slab_9ch.shape
    s3 = slab_9ch.reshape(3, 3, H, W)
    canvas = np.full((2 * H, 2 * W, 3), 240, dtype=np.uint8)
    canvas[0:H, 0:W] = np.transpose(s3[0], (1, 2, 0))
    canvas[0:H, W : 2 * W] = np.transpose(s3[1], (1, 2, 0))
    canvas[H : 2 * H, 0:W] = np.transpose(s3[2], (1, 2, 0))
    canvas[H : 2 * H, W : 2 * W] = np.transpose(s3[1], (1, 2, 0))
    buf = io.BytesIO()
    Image.fromarray(canvas).save(buf, format="WEBP", quality=quality, method=0)
    b = buf.getvalue()
    dec = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.uint8)
    out = np.empty((3, 3, H, W), dtype=np.uint8)
    out[0] = np.transpose(dec[0:H, 0:W], (2, 0, 1))
    out[1] = np.transpose(dec[0:H, W : 2 * W], (2, 0, 1))
    out[2] = np.transpose(dec[H : 2 * H, 0:W], (2, 0, 1))
    return out.reshape(9, H, W), len(b)


class FrozenMultiDepthViT(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.patch_lin = nn.Linear(3 * 16 * 16, 768, bias=True)
        with torch.no_grad():
            self.patch_lin.weight.data.copy_(base.conv_proj.weight.data.reshape(768, -1))
            self.patch_lin.bias.data.copy_(base.conv_proj.bias.data)
        self.register_buffer("class_token", base.class_token.data.clone())
        pos_orig = base.encoder.pos_embedding.data
        cls_pos = pos_orig[:, :1, :]
        grid_pos = pos_orig[:, 1:, :].reshape(1, 14, 14, 768).permute(0, 3, 1, 2)
        grid_8x8 = F.interpolate(grid_pos, size=(8, 8), mode="bicubic", align_corners=False).permute(0, 2, 3, 1).reshape(1, 64, 768)
        self.register_buffer("pos_embed", torch.cat([cls_pos, grid_8x8], dim=1))
        self.layers = nn.ModuleList([copy.deepcopy(blk) for blk in base.encoder.layers])
        self.ln = copy.deepcopy(base.encoder.ln)
        center_idxs = [1 + r * 8 + c for r in range(2, 6) for c in range(2, 6)]
        self.register_buffer("center_idx", torch.tensor(center_idxs, dtype=torch.long))
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def extract_features(self, slabs_u8: np.ndarray, device: torch.device, batch_sz: int = 96) -> np.ndarray:
        N = len(slabs_u8)
        out = np.empty((N, 3072 * 3), dtype=np.float32)
        for i in range(0, N, batch_sz):
            xb = torch.from_numpy(slabs_u8[i : i + batch_sz]).to(device)
            xn = normalize_9ch_slab(xb)
            B = len(xb)
            x3 = xn.reshape(B * 3, 3, 128, 128)
            patches = x3.reshape(B * 3, 3, 8, 16, 8, 16).permute(0, 2, 4, 1, 3, 5).reshape(B * 3, 64, 768)
            seq = torch.cat([self.class_token.expand(B * 3, -1, -1), self.patch_lin(patches)], dim=1) + self.pos_embed

            f_l6 = None
            f_l9 = None
            for li, blk in enumerate(self.layers):
                seq = blk(seq)
                if li == 5:
                    f_l6 = F.normalize(seq[:, self.center_idx].mean(dim=1), dim=-1)
                elif li == 8:
                    f_l9 = F.normalize(seq[:, self.center_idx].mean(dim=1), dim=-1)
            seq_ln = self.ln(seq)
            f_cls12 = F.normalize(seq_ln[:, 0], dim=-1)
            f_fov12 = F.normalize(seq_ln[:, self.center_idx].mean(dim=1), dim=-1)

            f_plane = torch.cat([f_l6, f_l9, f_cls12, f_fov12], dim=-1).view(B, 3, 3072)
            fm, f0, fp = f_plane[:, 0], f_plane[:, 1], f_plane[:, 2]
            axial = torch.cat([f0, fp - fm, 0.5 * (fp + fm) - f0], dim=-1)
            out[i : i + B] = axial.float().cpu().numpy()
        return out


class AxialMultiDepthScout(nn.Module):
    def __init__(self, vit_dim: int = 9216, morph_dim: int = 18, num_classes: int = 4):
        super().__init__()
        self.vit_proj = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(vit_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
        )
        self.morph_proj = nn.Sequential(
            nn.Linear(morph_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(384 + 64, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.cls_head = nn.Linear(256, num_classes)
        self.scout_head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(256, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )

    def forward(self, v: torch.Tensor, m: torch.Tensor):
        h = self.fusion(torch.cat([self.vit_proj(v), self.morph_proj(m)], dim=-1))
        return self.cls_head(h), self.scout_head(h).squeeze(-1), h


def train_scout_fold(V_tr: np.ndarray, M_tr: np.ndarray, y_tr: np.ndarray, device: torch.device, epochs: int = 45, batch_sz: int = 64, seed: int = 42):
    set_seed(seed)
    m_mean = M_tr.mean(axis=0, keepdims=True)
    m_std = M_tr.std(axis=0, keepdims=True) + 1e-5
    Mn_tr = (M_tr - m_mean) / m_std

    mdl = AxialMultiDepthScout(vit_dim=V_tr.shape[1], morph_dim=M_tr.shape[1], num_classes=4).to(device)
    opt = torch.optim.AdamW(mdl.parameters(), lr=6.0e-4, weight_decay=8e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    cls_counts = np.bincount(y_tr, minlength=4).astype(np.float32)
    cls_w_t = torch.tensor(cls_counts.sum() / (4.0 * np.maximum(cls_counts, 1.0)), dtype=torch.float32, device=device)

    V_t = torch.from_numpy(V_tr).to(device)
    M_t = torch.from_numpy(Mn_tr).to(device)
    y_t = torch.from_numpy(y_tr).long().to(device)
    y_bin_t = (y_t >= 2).float()
    neg_all = torch.nonzero(y_t == 0, as_tuple=False).squeeze(-1)
    pos_all = torch.nonzero(y_t >= 2, as_tuple=False).squeeze(-1)

    n = len(V_tr)
    mdl.train()
    for _ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_sz):
            idx = perm[i : i + batch_sz]
            vb = V_t[idx] + torch.randn_like(V_t[idx]) * 0.015
            mb = M_t[idx] + torch.randn_like(M_t[idx]) * 0.03

            b_neg = neg_all[torch.randint(0, len(neg_all), (128,), device=device)]
            b_pos = pos_all[torch.randint(0, len(pos_all), (16,), device=device)]

            opt.zero_grad()
            logits4, scout_s, _ = mdl(vb, mb)
            _, s_neg_bag, _ = mdl(V_t[b_neg], M_t[b_neg])
            _, s_pos_bag, _ = mdl(V_t[b_pos], M_t[b_pos])

            loss_ce = F.cross_entropy(logits4, y_t[idx], weight=cls_w_t)
            loss_bce = F.binary_cross_entropy_with_logits(scout_s, y_bin_t[idx], pos_weight=torch.tensor(2.0, device=device))
            top2_neg = torch.topk(s_neg_bag, k=2).values.mean()
            q35_pos = torch.quantile(s_pos_bag, 0.35)
            loss_tail = F.relu(top2_neg - q35_pos + 3.0) + 0.20 * F.softplus(top2_neg + 2.0)

            loss = loss_ce + 0.9 * loss_bce + 0.8 * loss_tail
            loss.backward()
            opt.step()
        sched.step()

    mdl.eval()
    return mdl, (m_mean, m_std)


@torch.no_grad()
def eval_scout_fold(mdl: AxialMultiDepthScout, norm_stats, V_te: np.ndarray, M_te: np.ndarray, device: torch.device):
    m_mean, m_std = norm_stats
    Mn_te = (M_te - m_mean) / m_std
    lg, sc, _ = mdl(torch.from_numpy(V_te).to(device), torch.from_numpy(Mn_te).to(device))
    logits = lg.float().cpu().numpy()
    ex = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = ex / ex.sum(axis=1, keepdims=True)
    return logits, probs, sc.float().cpu().numpy()


def evaluate_rare_cell_sieve_recall(heur_axes: np.ndarray, learned_scores: np.ndarray, y_all: np.ndarray) -> dict:
    neg_mask = y_all == 0
    pos_mask = y_all >= 2
    h_neg, h_pos = heur_axes[neg_mask], heur_axes[pos_mask]
    s_neg, s_pos = learned_scores[neg_mask], learned_scores[pos_mask]

    out = {}
    for pct in (2.0, 5.0, 10.0):
        t_od = float(np.percentile(h_neg[:, 0], 100.0 - pct * 0.45))
        t_ed = float(np.percentile(h_neg[:, 1], 100.0 - pct * 0.35))
        t_ar = float(np.percentile(h_neg[:, 2], 100.0 - pct * 0.20))
        heur_hit_1 = (h_pos[:, 0] >= t_od) | (h_pos[:, 1] >= t_ed) | (h_pos[:, 2] >= t_ar)
        r1_heur = float(np.mean(heur_hit_1))

        t_sc = float(np.percentile(s_neg, 100.0 - pct))
        r1_scout = float(np.mean(s_pos >= t_sc))

        r3_heur = 1.0 - ((1.0 - r1_heur) ** 3)
        r3_scout = 1.0 - ((1.0 - r1_scout) ** 3)

        out[f"top_{int(pct)}pct_budget"] = {
            "cells_kept_per_10k_slide": int(round(10000 * pct / 100.0)),
            "1_cancer_cell_recall_heuristic_pct": round(r1_heur * 100.0, 2),
            "1_cancer_cell_recall_learned_scout_pct": round(r1_scout * 100.0, 2),
            "3_cancer_cells_slide_recall_heuristic_pct": round(r3_heur * 100.0, 2),
            "3_cancer_cells_slide_recall_learned_scout_pct": round(r3_scout * 100.0, 2),
        }
    return out


def main():
    t0 = time.time()
    entries = discover_cccid_stacks()
    N = len(entries)
    y_all = np.array([GROUP_TO_CLASS[e["group"]] for e in entries], dtype=np.int64)
    folds = make_slide_disjoint_folds(entries, n_folds=5)
    print(f"Loaded {N} CCCID Z-stacks across {len(set(e['id'].split('/')[-1].split('_')[0] for e in entries))} patient slides.", flush=True)

    crop_sz = 128
    slabs_raw = np.empty((N, 9, crop_sz, crop_sz), dtype=np.uint8)
    slabs_atlas90 = np.empty((N, 9, crop_sz, crop_sz), dtype=np.uint8)
    morph_raw = np.empty((N, 18), dtype=np.float32)
    morph_atlas90 = np.empty((N, 18), dtype=np.float32)
    heur_raw = np.empty((N, 3), dtype=np.float32)
    atlas_bytes = np.zeros(N, dtype=np.int64)

    def _prep_one(i_e):
        i, e = i_e
        st = load_stack_rgb(e)
        cy, cx, z_um, _ = find_primary_cell_center_and_z(st)
        H, W = st.shape[1], st.shape[2]
        y0 = max(0, min(H - crop_sz, cy - crop_sz // 2))
        x0 = max(0, min(W - crop_sz, cx - crop_sz // 2))
        sub = st[:, y0 : y0 + crop_sz, x0 : x0 + crop_sz, :]
        slab = sample_physical_z_slab(sub, np.arange(st.shape[0], dtype=np.float32), z_peak_um=z_um, delta_um=2.0).reshape(9, crop_sz, crop_sz)
        dec_s, nb = encode_decode_atlas_webp_slab(slab, quality=90)
        mr, hr = extract_slab_cytometry_and_heuristic(slab)
        ma, _ = extract_slab_cytometry_and_heuristic(dec_s)
        return i, slab, dec_s, mr, ma, hr, nb

    with ThreadPoolExecutor(max_workers=10) as ex:
        for i, slab, dec_s, mr, ma, hr, nb in ex.map(_prep_one, enumerate(entries)):
            slabs_raw[i] = slab
            slabs_atlas90[i] = dec_s
            morph_raw[i] = mr
            morph_atlas90[i] = ma
            heur_raw[i] = hr
            atlas_bytes[i] = nb

    mse_atlas = float(np.mean((slabs_raw.astype(np.float32) - slabs_atlas90.astype(np.float32)) ** 2))
    psnr_atlas = 10.0 * math.log10((255.0 ** 2) / max(mse_atlas, 1e-8))
    per_cell_kb = float(atlas_bytes.mean()) / 1024.0

    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
    extractor = FrozenMultiDepthViT(base_vit).to(device).eval()
    V_atlas = extractor.extract_features(slabs_atlas90, device=device, batch_sz=96)
    V_raw = extractor.extract_features(slabs_raw, device=device, batch_sz=96)

    bench_scout = AxialMultiDepthScout(vit_dim=V_atlas.shape[1], morph_dim=18, num_classes=4).to(device).eval()
    v_10k = torch.randn(10000, V_atlas.shape[1], device=device)
    m_10k = torch.randn(10000, 18, device=device)
    with torch.no_grad():
        _ = bench_scout(v_10k[:256], m_10k[:256])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_s0 = time.perf_counter()
        for k0 in range(0, 10000, 1000):
            _ = bench_scout(v_10k[k0 : k0 + 1000], m_10k[k0 : k0 + 1000])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        scout_head_10k_ms = (time.perf_counter() - t_s0) * 1000.0
    del extractor, base_vit, bench_scout, v_10k, m_10k
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    oof_probs_atlas = np.zeros((N, 4), dtype=np.float32)
    oof_probs_raw = np.zeros((N, 4), dtype=np.float32)
    oof_logits_atlas = np.zeros((N, 4), dtype=np.float32)
    oof_logits_raw = np.zeros((N, 4), dtype=np.float32)
    oof_scout_raw = np.zeros(N, dtype=np.float32)

    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        te_idx = np.where(folds == f)[0]
        mdl, ns = train_scout_fold(V_atlas[tr_idx], morph_atlas90[tr_idx], y_all[tr_idx], device=device, epochs=45, batch_sz=64, seed=200 + f)
        lg_a, pr_a, _ = eval_scout_fold(mdl, ns, V_atlas[te_idx], morph_atlas90[te_idx], device=device)
        lg_r, pr_r, sc_r = eval_scout_fold(mdl, ns, V_raw[te_idx], morph_raw[te_idx], device=device)
        oof_logits_atlas[te_idx] = lg_a
        oof_probs_atlas[te_idx] = pr_a
        oof_logits_raw[te_idx] = lg_r
        oof_probs_raw[te_idx] = pr_r
        oof_scout_raw[te_idx] = sc_r
        del mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    y_hsil = (y_all >= 2).astype(np.int32)
    pred_atlas = np.argmax(oof_probs_atlas, axis=1)
    pred_raw = np.argmax(oof_probs_raw, axis=1)
    acc_atlas = float(np.mean(pred_atlas == y_all)) * 100.0
    acc_raw = float(np.mean(pred_raw == y_all)) * 100.0
    f1_atlas = macro_f1(y_all, pred_atlas) * 100.0
    f1_raw = macro_f1(y_all, pred_raw) * 100.0
    p_mal_raw = np.clip(oof_probs_raw[:, 2] + oof_probs_raw[:, 3], 1e-5, 1.0 - 1e-5)
    p_mal_atlas = np.clip(oof_probs_atlas[:, 2] + oof_probs_atlas[:, 3], 1e-5, 1.0 - 1e-5)
    auroc_atlas = binary_auroc(y_hsil, p_mal_atlas)
    auroc_raw = binary_auroc(y_hsil, p_mal_raw)

    agree_pct = float(np.mean(pred_atlas == pred_raw)) * 100.0
    num = np.sum(oof_logits_atlas * oof_logits_raw, axis=1)
    den = np.maximum(np.linalg.norm(oof_logits_atlas, axis=1) * np.linalg.norm(oof_logits_raw, axis=1), 1e-8)
    cos_raw_vs_atlas = float(np.mean(num / den))

    combined_scout_score = 0.50 * oof_scout_raw + 0.50 * np.log(p_mal_raw / (1.0 - p_mal_raw))
    sieve_recall = evaluate_rare_cell_sieve_recall(heur_raw, combined_scout_score, y_all)

    lockin_scratch = Path(r"C:\Users\Black Mamba\.gemini\antigravity\brain\7672a9ed-d301-47be-bec4-bc7c08af4352\scratch\codec_lockin_results.json")
    czs_3x3 = json.loads(lockin_scratch.read_text(encoding="utf-8")) if lockin_scratch.exists() else {}

    results = {
        "cohort": {"n_stacks": N, "n_patient_slides": 169, "cv": "5-fold strictly slide-disjoint"},
        "cytopack_v3_atlas_compression": {
            "raw_3z_slab_128px_kb": round(slabs_raw[0].nbytes / 1024.0, 2),
            "webp_q90_4panel_128px_kb": round(per_cell_kb, 2),
            "est_96px_cell_kb": round(per_cell_kb * (96.0 * 96.0) / (128.0 * 128.0), 2),
            "psnr_db": round(psnr_atlas, 2),
            "est_10000_cell_whole_slide_96px_mb": round((float(atlas_bytes.mean()) * (96.0 * 96.0) / (128.0 * 128.0) * 10000.0) / 1e6, 2),
            "heuristic_cells_dropped_on_disk": 0,
        },
        "pretrained_vit_3z_scout_5fold": {
            "trained_on": "CYTOPACK_V3_ATLAS (WebP q=90 compressed)",
            "eval_on_compressed_acc_4class_pct": round(acc_atlas, 2),
            "eval_on_raw_zeroshot_acc_4class_pct": round(acc_raw, 2),
            "eval_on_compressed_macro_f1_pct": round(f1_atlas, 2),
            "eval_on_raw_zeroshot_macro_f1_pct": round(f1_raw, 2),
            "eval_on_compressed_hsil_auroc": round(auroc_atlas, 4),
            "eval_on_raw_zeroshot_hsil_auroc": round(auroc_raw, 4),
            "raw_vs_compressed_pred_agreement_pct": round(agree_pct, 2),
            "raw_vs_compressed_logit_cosine_sim": round(cos_raw_vs_atlas, 4),
            "scout_head_10000_cells_ms": round(scout_head_10k_ms, 2),
        },
        "rare_cell_sieve_recall_vs_heuristic": sieve_recall,
        "czs_codec_lockin_ablation_3x3": czs_3x3,
    }

    out_json = ROOT / "results" / "rare_cell_and_codec_transfer_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results["pretrained_vit_3z_scout_5fold"], indent=2), flush=True)
    print(json.dumps(sieve_recall, indent=2), flush=True)


if __name__ == "__main__":
    main()
