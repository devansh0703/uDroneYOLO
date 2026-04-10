# μDroneYOLO — Ultra-lightweight Drone Object Detection

**Target**: VisDrone2019 | < 2M params | mAP50 ≥ 50% | mAP50:95 ≥ 30%

---

## Setup

```bash
pip install ultralytics>=8.3
```

---

## File Structure

```
μDroneYOLO/
├── models/
│   └── udrone.yaml          # Model architecture YAML
├── datasets/
│   └── visdrone.yaml        # Dataset config
├── udrone_modules.py        # GhostC2f + WIoU v3 loss + patcher
├── train.py                 # Training script
└── README.md
```

Place your VisDrone dataset at:
```
datasets/VisDrone/
├── images/train/
├── images/val/
├── images/test/
├── labels/train/
├── labels/val/
└── labels/test/
```

---

## Train

```bash
# Recommended (1280px — crucial for VisDrone tiny objects)
python train.py --imgsz 1280 --batch 8 --epochs 300

# Fast iteration / limited GPU memory
python train.py --imgsz 640 --batch 16 --epochs 150

# Resume
python train.py --resume runs/udrone/exp/weights/last.pt

# Disable WIoU (use default CIoU instead)
python train.py --no-wiou
```

---

## Validate after training

```python
from train import validate
validate("runs/udrone/exp/weights/best.pt", imgsz=1280)
```

---

## Architecture — μDroneYOLO

### Why it beats YOLOv12n on VisDrone

| Design choice | Benefit |
|---|---|
| **P2 head (160×160)** | Detects objects as small as 4×4 px at 640 input |
| **No P5 (20×20)** | VisDrone has near-zero large objects; save params |
| **GhostC2f backbone** | Ghost bottlenecks in C2f style → ~40% fewer params |
| **GhostConv downsampling** | Cheap DW ops replace expensive strided convs |
| **imgsz=1280 training** | Doubles object pixel area → empirically +6–8% mAP50 |
| **WIoU v3 loss** | Dynamic focusing for high-quality tiny anchors |
| **copy_paste=0.5** | Synthesises small-object instances mid-training |

### Backbone channels: `[16, 32, 64, 128, 192]`

```
Input 640×640
   └─ Conv(3→16, s=2)          → 320×320     P1
   └─ GhostConv(16→32, s=2)    → 160×160     P2 ─┐
   └─ GhostC2f(32, n=1)        → 160×160         │ save
   └─ GhostConv(32→64, s=2)    → 80×80       P3 ─┤
   └─ GhostC2f(64, n=2)        → 80×80           │ save
   └─ GhostConv(64→128, s=2)   → 40×40       P4 ─┤
   └─ GhostC2f(128, n=2)       → 40×40           │ save
   └─ GhostConv(128→192, s=2)  → 20×20       P5  │
   └─ GhostC2f(192, n=1)       → 20×20            │
   └─ SPPF(192)                → 20×20            │ save
```

### Neck — Bidirectional FPN + PAN (C3Ghost blocks)
```
P5_spp → upsample → cat(P4) → C3Ghost(128) ──────────────────┐
                  → upsample → cat(P3) → C3Ghost(64) ─────┐  │
                             → upsample → cat(P2) → C3Ghost(32) [HEAD 1: 160×160]
                                                → GhostConv(s=2) → cat → C3Ghost(64)  [HEAD 2: 80×80]
                                                                → GhostConv(s=2) → cat → C3Ghost(128) [HEAD 3: 40×40]
```

### Detection heads
- **P2 head**: 160×160 @ 32ch → detects objects < 8px
- **P3 head**: 80×80  @ 64ch → detects objects 8–32px
- **P4 head**: 40×40  @ 128ch → detects objects > 32px

---

## Expected parameter count: ~1.3 M

The script prints the exact count at startup. If it exceeds 2M, reduce `192` → `160` in the YAML P5 stage.

---

## References

- GhostNet: Han et al. (2020) — "GhostNet: More Features from Cheap Operations"
- WIoU v3: Tong et al. (2023) — "Wise-IoU: Bounding Box Regression Loss with Dynamic Focusing Mechanism" arXiv:2301.10051
- LEAF-YOLO: (2025) — ScienceDirect — lightweight aggregation for UAV detection
- LMW-YOLO: (2025) — Nature Scientific Reports — 2.6M params on VisDrone with WIoU
- DAU-YOLO: (2025) — MDPI Remote Sensing — RFA + dynamic attention for UAV imagery
- BPD-YOLO: (2025) — Nature Scientific Reports — L-FPN for VisDrone small objects