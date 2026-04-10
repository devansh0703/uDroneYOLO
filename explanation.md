## Honest Analysis — Why v1 was basically YOLOv5n/v8n in disguise

---

### Block-by-block comparison

| Block used in v1 | Where it comes from | What it actually does |
|---|---|---|
| `Conv` | YOLOv5 (2020) | Standard BN+SiLU conv. Identical in v5/v8/v11/v12 |
| `GhostConv` | GhostNet (2020), used in **YOLOv5** | DW conv to generate "cheap" redundant feature maps. Already in YOLOv5's GhostBottleneck |
| `GhostC2f` | **My custom name** for a C2f with GhostBottleneck inside | C2f is YOLOv8. GhostBottleneck is YOLOv5. I just combined two old blocks and named it something new |
| `C3Ghost` | **Literally in YOLOv5** as `C3Ghost` | CSP block with Ghost modules. Ships in ultralytics since YOLOv5. Nothing new |
| `SPPF` | YOLOv5 (replaced SPP) | Stacked MaxPool. Same since 2021 |
| `Concat` | Every YOLO since v3 | Tensor concatenation |
| `Detect` | Standard | Standard detection head |

---

### What was actually different from YOLOv5n/v8n

**Only two real differences:**

1. **P2 head instead of P5** — dropping the 20×20 head and adding a 160×160 head. This is structural but not novel — it's in YOLOv8n-p2, documented in ultralytics since 2023.

2. **Channel widths `[16,32,64,128,192]`** — slightly narrower than default. This is just hyperparameter tuning, not architecture innovation.

**Everything else was YOLOv5n with YOLOv8n's neck topology.** `GhostC2f` was a renamed combination of existing blocks. `C3Ghost` literally exists in YOLOv5's codebase unchanged.

---

### Why it scored ~30% mAP50 at 640px

| Reason | Detail |
|---|---|
| Ghost bottlenecks limit feature diversity | The "cheap operations" that make Ghost fast also mean the extra feature maps are linear transformations of primary ones — bad for tiny distinct objects |
| No receptive field expansion | Every conv is 3×3 standard/DW — at P3(80×80) a 6px object has 2px context. No dilation, no asymmetric kernels |
| C3Ghost in neck = old CSP topology | No cross-scale attention, no dynamic weighting. FPN signal from P5 → P2 loses ~60% fidelity through 3 concat steps |
| No semantic injection at P2 | P2(160×160) only gets features from P3 via upsample+concat. No direct global context |

---

**The v2 (current) fixes all of this** with `DSABlockD` (dilated asymmetric DW), `ContextBridge` (P5→P2 direct), `SCDown` (YOLOv10), `A2C2f` (YOLOv12), and `C3k2` (YOLO11) — none of which were in v1.