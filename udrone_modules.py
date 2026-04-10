"""
udrone_modules.py  —  μDroneYOLO v2  (640px edition)

Custom modules:
━━━━━━━━━━━━━━

1. DSABlock  (Dual-Scale Asymmetric Block)                           [NOVEL]
   Asymmetric DW (1×5 + 5×1) + 3×3 DW + strip-pool SE gate.
   Designed for UAV top-down object shapes (tall pedestrians, wide vehicles).

2. DSABlockD  (Dilated variant)                                      [NOVEL]
   Same as DSABlock but Branch B uses dilated DW (1×5 d=2 + 5×1 d=2)
   giving effective receptive field of (1×9)+(9×1) at zero extra params.
   Used at P3 backbone — critical for 4-8px objects at 640px.

3. ContextBridge                                                     [NOVEL]
   Direct P5→P2 semantic injection to overcome FPN context dilution at 640px.
   Takes P5 SPPF (global semantics) and broadcasts onto P2 neck features.
   Gated addition (not concat) — saves params.

4. WIoU v3 loss  (Tong et al. arXiv:2301.10051)
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _ul():
    from ultralytics.nn.modules.conv import Conv, DWConv
    return Conv, DWConv


# ─── DSABlock ────────────────────────────────────────────────────────────────
class DSABlock(nn.Module):
    """c_in == c_out → parse_model `else: c2 = ch[f]` compatible."""
    def __init__(self, c: int):
        super().__init__()
        Conv, DWConv = _ul()
        r = max(c // 4, 8)
        self.dw_iso = DWConv(c, c, 3)
        self.dw_h   = nn.Conv2d(c, c, (1, 5), padding=(0, 2), groups=c, bias=False)
        self.dw_v   = nn.Conv2d(c, c, (5, 1), padding=(2, 0), groups=c, bias=False)
        self.bn_b   = nn.BatchNorm2d(c)
        self.act    = nn.SiLU(inplace=True)
        self.pool_h = nn.AdaptiveAvgPool2d((1, None))
        self.pool_v = nn.AdaptiveAvgPool2d((None, 1))
        self.se1    = nn.Conv2d(c, r, 1, bias=False)
        self.se2    = nn.Conv2d(r, c, 1, bias=False)

    def forward(self, x):
        fa = self.dw_iso(x)
        fb = self.act(self.bn_b(self.dw_v(self.dw_h(x))))
        g  = (self.pool_h(x).mean(-1, keepdim=True)
              + self.pool_v(x).mean(-2, keepdim=True)) / 2
        g  = torch.sigmoid(self.se2(self.act(self.se1(g))))
        return x + g * (fa + fb)


# ─── DSABlockD  (dilated asymmetric) ─────────────────────────────────────────
class DSABlockD(nn.Module):
    """
    Dilated variant of DSABlock.  Branches use dilation=2 on asymmetric DW
    kernels → effective receptive field (1×9)+(9×1) with same param count.
    Placed at P3 backbone stage where 640px objects are only 6-12px wide.
    """
    def __init__(self, c: int, dilation: int = 2):
        super().__init__()
        Conv, DWConv = _ul()
        r, d = max(c // 4, 8), dilation
        self.dw_iso = DWConv(c, c, 3)
        self.dw_h   = nn.Conv2d(c, c, (1, 5), padding=(0, 2*d), dilation=(1, d), groups=c, bias=False)
        self.dw_v   = nn.Conv2d(c, c, (5, 1), padding=(2*d, 0), dilation=(d, 1), groups=c, bias=False)
        self.bn_b   = nn.BatchNorm2d(c)
        self.act    = nn.SiLU(inplace=True)
        self.pool_h = nn.AdaptiveAvgPool2d((1, None))
        self.pool_v = nn.AdaptiveAvgPool2d((None, 1))
        self.se1    = nn.Conv2d(c, r, 1, bias=False)
        self.se2    = nn.Conv2d(r, c, 1, bias=False)

    def forward(self, x):
        fa = self.dw_iso(x)
        fb = self.act(self.bn_b(self.dw_v(self.dw_h(x))))
        g  = (self.pool_h(x).mean(-1, keepdim=True)
              + self.pool_v(x).mean(-2, keepdim=True)) / 2
        g  = torch.sigmoid(self.se2(self.act(self.se1(g))))
        return x + g * (fa + fb)


# ─── ContextBridge  (P5 → P2 direct injection) ───────────────────────────────
class ContextBridge(nn.Module):
    """
    Injects P5 global semantics into P2 features via bilinear upsample + gate.

    At 640px the FPN chain P5→P4→P3→P2 degrades context through repeated
    concat-dilution.  This module shortcuts that with a single 1×1 proj + upsample.

    YAML usage (two inputs):
      - [[p5_sppf_idx, p2_neck_idx], 1, ContextBridge, [c_p5, c_p2]]
    Output channel count = c_p2  (unchanged).
    """
    def __init__(self, c_high: int, c_low: int):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv
        self.proj = Conv(c_high, c_low, 1)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_low, c_low, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, inputs):
        p5, p2 = inputs
        ctx = F.interpolate(self.proj(p5), size=p2.shape[2:],
                            mode='bilinear', align_corners=False)
        return p2 + self.gate(ctx) * ctx


# ─── WIoU v3 ─────────────────────────────────────────────────────────────────
def wise_iou_loss(pred, target, eps=1e-7, delta=3.0):
    b1x1,b1y1,b1x2,b1y2 = pred.unbind(-1)
    b2x1,b2y1,b2x2,b2y2 = target.unbind(-1)
    w1,h1 = (b1x2-b1x1).clamp(0),(b1y2-b1y1).clamp(0)
    w2,h2 = (b2x2-b2x1).clamp(0),(b2y2-b2y1).clamp(0)
    ix = (torch.min(b1x2,b2x2)-torch.max(b1x1,b2x1)).clamp(0)
    iy = (torch.min(b1y2,b2y2)-torch.max(b1y1,b2y1)).clamp(0)
    inter = ix*iy; union = w1*h1+w2*h2-inter+eps; iou = inter/union
    cw = torch.max(b1x2,b2x2)-torch.min(b1x1,b2x1)
    ch = torch.max(b1y2,b2y2)-torch.min(b1y1,b2y1)
    c2 = cw**2+ch**2+eps
    cx1=(b1x1+b1x2)/2; cx2=(b2x1+b2x2)/2
    cy1=(b1y1+b1y2)/2; cy2=(b2y1+b2y2)/2
    rho2=(cx1-cx2)**2+(cy1-cy2)**2
    v=(4/math.pi**2)*((torch.atan(w2/(h2+eps))-torch.atan(w1/(h1+eps)))**2)
    with torch.no_grad(): alpha=v/(v-iou+1+eps)
    ciou = iou-(rho2/c2+v*alpha)
    with torch.no_grad():
        rel=(w1*h1)/((w1*h1+w2*h2)/2+eps)
        q=(iou*rel).clamp(1e-6,1.0)
        r=(q/q.mean().clamp(eps)).clamp(1e-4)
        ww=torch.exp(r**delta-delta)
    return ciou, ww


class WIoUBboxLoss(nn.Module):
    def __init__(self, reg_max, use_dfl=True):
        super().__init__()
        self.reg_max=reg_max; self.use_dfl=use_dfl

    def forward(self, pred_dist, pred_bboxes, anchor_points,
                target_bboxes, target_scores, target_scores_sum, fg_mask):
        from ultralytics.utils.tal import bbox2dist
        w = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        ciou, ww = wise_iou_loss(pred_bboxes[fg_mask], target_bboxes[fg_mask])
        loss_iou = ((1.0-ciou)*ww.unsqueeze(-1)*w).sum()/target_scores_sum
        if self.use_dfl:
            tl = bbox2dist(anchor_points, target_bboxes, self.reg_max-1)
            loss_dfl = self._df_loss(
                pred_dist[fg_mask].view(-1,self.reg_max), tl[fg_mask]
            )*w
            loss_dfl = loss_dfl.sum()/target_scores_sum
        else:
            loss_dfl = torch.zeros(1, device=pred_dist.device)
        return loss_iou, loss_dfl

    @staticmethod
    def _df_loss(pred, target):
        tl=target.long(); tr=tl+1; wl=tr.float()-target; wr=1.-wl; n=pred.size(-1)-1
        return (F.cross_entropy(pred,tl.clamp(0,n),reduction="none")*wl
               +F.cross_entropy(pred,tr.clamp(0,n),reduction="none")*wr).mean(-1,keepdim=True)


# ─── Patcher ──────────────────────────────────────────────────────────────────
def patch_ultralytics():
    import ultralytics.nn.modules as _nm
    import ultralytics.nn.tasks   as _tk

    for cls in (DSABlock, DSABlockD, ContextBridge):
        for ns in (_nm, _tk):
            setattr(ns, cls.__name__, cls)
        _tk.parse_model.__globals__[cls.__name__] = cls

    _orig = _tk.DetectionModel.init_criterion
    def _wiou(self):
        loss = _orig(self)
        try:
            dev = next(self.parameters()).device
            loss.bboxloss = WIoUBboxLoss(loss.bboxloss.reg_max, loss.bboxloss.use_dfl).to(dev)
        except Exception: pass
        return loss
    _tk.DetectionModel.init_criterion = _wiou


# ─── Self-test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    for Cls in (DSABlock, DSABlockD):
        for c in (32, 64, 128):
            b = Cls(c); x = torch.randn(1,c,80,80); o = b(x)
            assert o.shape == x.shape
            print(f"{Cls.__name__}(c={c:3d})  params={sum(p.numel() for p in b.parameters()):,}")
    cb = ContextBridge(192, 32)
    out = cb([torch.randn(1,192,20,20), torch.randn(1,32,160,160)])
    assert out.shape == (1,32,160,160)
    print(f"ContextBridge  params={sum(p.numel() for p in cb.parameters()):,}")
    ciou, w = wise_iou_loss(torch.tensor([[10.,10.,50.,50.]]), torch.tensor([[12.,12.,48.,48.]]))
    print(f"WIoU v3: ciou={ciou.item():.4f}  w={w.item():.4f}")
    print("Self-test PASSED ✓")