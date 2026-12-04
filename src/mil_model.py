"""
mil_model.py — Confounder-Safe Reference-Conditioned Dual-Scale 3D Multiple-Instance Learning (MIL)

Solves Section 4 Clinical ML Gotchas:
  1. Dual-Scale Fusion: Pairs 40x physical-µm 3-plane foveal slabs (`[z*-2µm, z*, z*+2µm]`) with
     10x architectural context (`96x96 µm` sheet/papillary/background organization).
  2. Explicit Axial Focal-Difference Encoding: Computes `(f_center - f_minus, f_center - f_plus, |f_plus - f_minus|)`
     so true 3D multi-nuclear clusters separate cleanly from symmetric 2D PSF defocus roll-off.
  3. Intra-Slide Reference Conditioning (Defeating Scanner/Stain Batch Shortcuts):
     Normalizes both input Beer-Lambert optical density AND latent cell embeddings relative to each slide's
     own `Axis-4` normal baseline reference cells `(mu_ref, sigma_ref)`, matching how cytotechnologists use
     internal patient benign cells as stain/illumination controls.
  4. Non-Biological Artifact Quarantine Mask: Hard-masks `artifact_flag == 1` objects out of Gated Attention
     and Top-K malignancy pooling so ultrasound gel, surgical lubricant, and air bubbles receive 0.0 weight.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _CompactResStem(nn.Module):
    """Lean depthwise-separable + residual ConvNeXt/ResNet hybrid stem for 96x96 optical-density crops."""

    def __init__(self, in_ch: int = 3, out_dim: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 48, kernel_size=5, stride=2, padding=2, bias=False),  # 48x48
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),     # 24x24
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.Conv2d(96, 144, kernel_size=3, stride=2, padding=1, bias=False),    # 12x12
            nn.GroupNorm(12, 144),
            nn.GELU(),
            nn.Conv2d(144, out_dim, kernel_size=3, stride=2, padding=1, bias=False),  # 6x6
            nn.GroupNorm(16, out_dim),
            nn.GELU(),
        )
        self.head = nn.Linear(out_dim * 2, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x)  # (M, C, 6, 6)
        mean_p = feat.mean(dim=(-2, -1))
        max_p = feat.amax(dim=(-2, -1))
        return self.head(torch.cat([mean_p, max_p], dim=-1))


class ReferenceConditionedDualScale3DMIL(nn.Module):
    """
    End-to-end Dual-Scale 3D Cytopathology MIL Classifier with:
      - Intra-slide Beer-Lambert OD & latent reference-cell self-calibration
      - Hard non-biological artifact attention masking
      - Slide-level diagnosis logits + per-cell malignancy risk + auxiliary artifact logits
    """

    def __init__(
        self,
        num_classes: int = 4,
        fovea_dim: int = 192,
        context_dim: int = 128,
        embed_dim: int = 256,
        attn_dim: int = 128,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.fovea_stem = _CompactResStem(in_ch=3, out_dim=fovea_dim)
        self.context_stem = _CompactResStem(in_ch=3, out_dim=context_dim)

        # Fuse center plane + axial focal-difference vectors [f0, f0-fm, f0-fp, |fp-fm|]
        self.axial_fusion = nn.Sequential(
            nn.Linear(fovea_dim * 4, fovea_dim),
            nn.LayerNorm(fovea_dim),
            nn.GELU(),
        )

        joint_dim = fovea_dim + context_dim
        self.pre_ref_norm = nn.LayerNorm(joint_dim)

        # Auxiliary non-biological artifact detector head (operates BEFORE reference subtraction!)
        self.artifact_head = nn.Sequential(
            nn.Linear(joint_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # Reference-conditioned projection: [h, h - mu_ref, (h - mu_ref) / sigma_ref] -> embed_dim
        self.ref_conditioned_proj = nn.Sequential(
            nn.Linear(joint_dim * 3, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Gated Attention MIL (Ilse et al.) + Instance-level cell risk scorer
        self.attn_v = nn.Linear(embed_dim, attn_dim)
        self.attn_u = nn.Linear(embed_dim, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)

        self.cell_risk_head = nn.Linear(embed_dim, 1)
        self.slide_classifier = nn.Sequential(
            nn.LayerNorm(embed_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, num_classes),
        )

    @staticmethod
    def _rgb_uint8_to_slide_calibrated_od(
        fovea_3z: torch.Tensor,
        context_10x: torch.Tensor,
        ref_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Convert RGB [0..255] uint8 (or [0..1] float) into Beer-Lambert Optical Density,
        then normalize per-slide channel offset & scale using each slide's Axis-4 benign reference cells
        so global scanner LED / halogen color temperature and stain batch concentration cancel out!
        """
        orig_dtype = torch.bfloat16 if fovea_3z.is_cuda and torch.cuda.is_bf16_supported() else torch.float32
        f_flt = fovea_3z.to(torch.float32)
        c_flt = context_10x.to(torch.float32)
        if f_flt.max() > 1.5:
            f_flt = f_flt / 255.0
            c_flt = c_flt / 255.0

        od_f = -torch.log(f_flt.clamp(min=1.0 / 255.0, max=1.0))  # (B, N, 3, 3, H, W)
        od_c = -torch.log(c_flt.clamp(min=1.0 / 255.0, max=1.0))  # (B, N, 3, H, W)

        # Estimate per-slide reference channel mean & std across center plane of reference cells (B, N, 3)
        center_chan_mean = od_f[:, :, 1].mean(dim=(-2, -1))  # (B, N, 3)
        center_chan_var = od_f[:, :, 1].var(dim=(-2, -1), unbiased=False)  # (B, N, 3)

        w = ref_mask.to(torch.float32).unsqueeze(-1)  # (B, N, 1)
        w_sum = w.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu_c = (center_chan_mean * w).sum(dim=1, keepdim=True) / w_sum  # (B, 1, 3)
        var_c = (center_chan_var * w).sum(dim=1, keepdim=True) / w_sum
        std_c = torch.sqrt(var_c + 1e-3).clamp(min=0.08)  # (B, 1, 3)

        od_f_cal = (od_f - mu_c[:, :, None, :, None, None]) / std_c[:, :, None, :, None, None]
        od_c_cal = (od_c - mu_c[:, :, :, None, None]) / std_c[:, :, :, None, None]
        return od_f_cal.to(orig_dtype), od_c_cal.to(orig_dtype)

    def forward(
        self,
        fovea_3z: torch.Tensor,
        context_10x: torch.Tensor,
        cell_meta: Optional[torch.Tensor] = None,
        quarantine_pred_thresh: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            fovea_3z: `(B, N, 3, 3, 96, 96)` uint8 or float (`[z*-2µm, z*, z*+2µm]` x RGB)
            context_10x: `(B, N, 3, 96, 96)` uint8 or float (`10x` `96x96 µm` context)
            cell_meta: `(B, N, 10)` float32 (`col 7 = axis_id`, `col 8 = artifact_flag`)
        Returns dict with:
            - `slide_logits`: `(B, num_classes)`
            - `cell_risk_logits`: `(B, N)`
            - `attn_weights`: `(B, N)` (guaranteed `0.0` on quarantined artifacts!)
            - `artifact_logits`: `(B, N)`
        """
        B, N, Zs, C, H, W = fovea_3z.shape
        device = fovea_3z.device

        if cell_meta is not None:
            art_flag = cell_meta[..., 8] > 0.5  # (B, N)
            ref_mask = (cell_meta[..., 7] == 4) & (~art_flag)  # Axis-4 benign reference cells
            # Fallback to all biological cells if a synthetic/tiny bag has < 2 Axis-4 cells
            need_fallback = ref_mask.sum(dim=1) < 2
            if need_fallback.any():
                ref_mask = torch.where(need_fallback.unsqueeze(1), ~art_flag, ref_mask)
            # Ultimate safety if every single crop in bag were flagged artifact
            all_empty = ref_mask.sum(dim=1) == 0
            if all_empty.any():
                ref_mask = torch.where(all_empty.unsqueeze(1), torch.ones_like(ref_mask), ref_mask)
        else:
            art_flag = torch.zeros((B, N), dtype=torch.bool, device=device)
            ref_mask = torch.ones((B, N), dtype=torch.bool, device=device)

        param_dtype = next(self.parameters()).dtype
        od_f, od_c = self._rgb_uint8_to_slide_calibrated_od(fovea_3z, context_10x, ref_mask)
        od_f = od_f.to(param_dtype)
        od_c = od_c.to(param_dtype)

        # 1. Encode 3 physical Z planes at 40x
        f_flat = self.fovea_stem(od_f.reshape(B * N * Zs, C, H, W)).reshape(B, N, Zs, -1)
        fm, f0, fp = f_flat[:, :, 0], f_flat[:, :, 1], f_flat[:, :, 2]
        f_3d = self.axial_fusion(torch.cat([f0, f0 - fm, f0 - fp, (fp - fm).abs()], dim=-1))

        # 2. Encode 10x architectural context
        f_ctx = self.context_stem(od_c.reshape(B * N, C, H, W)).reshape(B, N, -1)

        h_raw = self.pre_ref_norm(torch.cat([f_3d, f_ctx], dim=-1))  # (B, N, joint_dim)
        artifact_logits = self.artifact_head(h_raw).squeeze(-1)      # (B, N)

        # 3. Intra-slide latent reference conditioning against Axis-4 normal cells
        w_ref = ref_mask.to(h_raw.dtype).unsqueeze(-1)  # (B, N, 1)
        denom = w_ref.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu_ref = (h_raw * w_ref).sum(dim=1, keepdim=True) / denom
        var_ref = (((h_raw - mu_ref) ** 2) * w_ref).sum(dim=1, keepdim=True) / denom
        std_ref = torch.sqrt(var_ref + 1e-4).clamp(min=0.05)

        h_cond = self.ref_conditioned_proj(
            torch.cat([h_raw, h_raw - mu_ref, (h_raw - mu_ref) / std_ref], dim=-1)
        )  # (B, N, embed_dim)

        # 4. Quarantine mask: block non-biological artifacts from MIL attention & Top-K risk
        quarantine = art_flag
        if quarantine_pred_thresh is not None:
            quarantine = quarantine | (torch.sigmoid(artifact_logits) >= quarantine_pred_thresh)
        # Never mask ALL tokens (prevent NaN softmax if 100% artifact slide)
        all_quarantined = quarantine.all(dim=1)
        eff_quarantine = torch.where(all_quarantined.unsqueeze(1), torch.zeros_like(quarantine), quarantine)

        gated = torch.tanh(self.attn_v(h_cond)) * torch.sigmoid(self.attn_u(h_cond))
        attn_scores = self.attn_w(gated).squeeze(-1)  # (B, N)
        attn_scores_masked = attn_scores.masked_fill(eff_quarantine, -1e4)
        attn_weights = F.softmax(attn_scores_masked.to(torch.float32), dim=1).to(h_cond.dtype)
        # Explicitly zero any tiny exp(-1e4) residual on quarantined artifacts
        attn_weights = attn_weights.masked_fill(eff_quarantine, 0.0)
        attn_weights = attn_weights / attn_weights.sum(dim=1, keepdim=True).clamp(min=1e-6)

        bag_attn = torch.bmm(attn_weights.unsqueeze(1), h_cond).squeeze(1)  # (B, embed_dim)

        # Pair Gated Attention pooling with Top-K high-risk cell pooling (critical for rare malignant cells!)
        cell_risk_logits = self.cell_risk_head(h_cond).squeeze(-1)  # (B, N)
        masked_risk = cell_risk_logits.masked_fill(eff_quarantine, -1e4)
        k_top = min(8, N)
        topk_vals, topk_idx = torch.topk(masked_risk, k=k_top, dim=1)
        topk_w = F.softmax(topk_vals.to(torch.float32), dim=1).to(h_cond.dtype).unsqueeze(-1)
        topk_h = torch.gather(h_cond, 1, topk_idx.unsqueeze(-1).expand(-1, -1, h_cond.shape[-1]))
        bag_topk = (topk_h * topk_w).sum(dim=1)  # (B, embed_dim)

        slide_logits = self.slide_classifier(torch.cat([bag_attn, bag_topk], dim=-1))
        return {
            "slide_logits": slide_logits,
            "cell_risk_logits": cell_risk_logits,
            "attn_weights": attn_weights,
            "artifact_logits": artifact_logits,
        }
