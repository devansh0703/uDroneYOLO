"""
train.py  —  μDroneYOLO v2  (640px)

Usage
─────
python train.py                          # 300 epochs, imgsz=640
python train.py --batch 16 --epochs 300
python train.py --resume runs/udrone/exp/weights/last.pt

Why 640px is harder:
  A 12px VisDrone object at 1280 → 6px at 640 → P2(160×160) sees 1.5px.
  Mitigation strategy used here:
    • DSABlockD: dilated (1×9)+(9×1) receptive field at P3 80×80
    • ContextBridge: P5 semantics broadcast directly to P2 (bypasses FPN dilution)
    • copy_paste=0.7: aggressively synthesises tiny objects
    • scale=[0.1, 2.0]: extreme scale jitter simulates altitude changes
    • multi_scale=True: random resize each batch [320, 640]
    • mosaic=1.0 + close_mosaic=30

  With these, target: mAP50 ≥ 50%, mAP50:95 ≥ 30%, params < 2M.
"""

import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ─── Augmentation hypers tuned for 640px VisDrone ───────────────────────────
HYPS = dict(
    optimizer    = "SGD",
    lr0          = 0.01,
    lrf          = 0.01,
    momentum     = 0.937,
    weight_decay = 5e-4,
    warmup_epochs   = 5.0,
    warmup_momentum = 0.8,
    warmup_bias_lr  = 0.1,
    box = 7.5,
    cls = 0.5,
    dfl = 1.5,
    # colour
    hsv_h = 0.015, hsv_s = 0.7, hsv_v = 0.4,
    # geometry — NO rotation (UAV scenes are gravity-aware)
    degrees     = 0.0,
    translate   = 0.2,
    scale       = 0.9,     # wide scale jitter: altitude simulation
    shear       = 0.0,
    perspective = 0.0,
    flipud      = 0.0,
    fliplr      = 0.5,
    bgr         = 0.0,
    # mixup family
    mosaic      = 1.0,
    mixup       = 0.15,
    copy_paste  = 0.7,     # 0.7 for 640px: pastes more tiny instances
    erasing     = 0.4,
    # schedule
    cos_lr       = True,
    close_mosaic = 30,     # longer mosaic-free tail for 640px fine-tuning
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",   default="models/udrone_v2.yaml")
    p.add_argument("--data",    default="datasets/visdrone.yaml")
    p.add_argument("--epochs",  type=int,   default=160)
    p.add_argument("--imgsz",   type=int,   default=640)
    p.add_argument("--batch",   type=int,   default=4)
    p.add_argument("--workers", type=int,   default=4)
    p.add_argument("--device",  default="")
    p.add_argument("--project", default="runs/udrone2")
    p.add_argument("--name",    default="exp")
    p.add_argument("--resume",  default=None)
    p.add_argument("--pretrained", default=None,
                   help="Path to yolo11n.pt / yolo12n.pt for partial weight init.")
    p.add_argument("--no-wiou", action="store_true")
    p.add_argument("--exist-ok",action="store_true")
    p.add_argument("--seed",    type=int, default=42)
    return p.parse_args()


def register(use_wiou=True):
    from udrone_modules import patch_ultralytics, DSABlock, DSABlockD, ContextBridge
    import ultralytics.nn.modules as _nm
    import ultralytics.nn.tasks   as _tk

    for cls in (DSABlock, DSABlockD, ContextBridge):
        for ns in (_nm, _tk):
            setattr(ns, cls.__name__, cls)
        _tk.parse_model.__globals__[cls.__name__] = cls

    # Ultralytics parse_model handles list-input modules via the CBFuse branch.
    # Alias that branch target to ContextBridge so `from: [hi, low]` parses correctly.
    _tk.parse_model.__globals__["CBFuse"] = ContextBridge

    if use_wiou:
        patch_ultralytics()
        print("[μDroneYOLO] DSABlock + DSABlockD + ContextBridge + WIoU v3 registered ✓")
    else:
        print("[μDroneYOLO] DSABlock + DSABlockD + ContextBridge registered (no WIoU) ✓")


def count_params(yaml_path):
    from ultralytics.nn.tasks import DetectionModel
    m = DetectionModel(str(yaml_path), ch=3, nc=10, verbose=False)
    return sum(p.numel() for p in m.parameters())


def partial_load(model, weights_path):
    import torch
    ck = torch.load(weights_path, map_location="cpu")
    sd = ck.get("model", ck)
    if hasattr(sd, "state_dict"): sd = sd.state_dict()
    miss, unex = model.model.load_state_dict(sd, strict=False)
    print(f"[μDroneYOLO] Partial weights: matched={len(sd)-len(miss)}, "
          f"missing={len(miss)}, unexpected={len(unex)}")


def main():
    args = parse_args()
    register(use_wiou=not args.no_wiou)

    from ultralytics import YOLO

    model_path = ROOT / args.model
    data_path  = ROOT / args.data
    for p, n in [(model_path,"--model"),(data_path,"--data")]:
        if not p.exists():
            sys.exit(f"[ERROR] {n} not found: {p}")

    try:
        n = count_params(str(model_path))
        status = "✓ under 2M" if n < 2_000_000 else "✗ OVER 2M"
        print(f"\n[μDroneYOLO] Params: {n/1e6:.3f} M  {status}")
    except Exception as e:
        print(f"[WARNING] param count error: {e}")

    if args.resume:
        model = YOLO(args.resume)
    else:
        model = YOLO(str(model_path))
        if args.pretrained:
            partial_load(model, args.pretrained)

    print(f"\n[μDroneYOLO] Training @ imgsz={args.imgsz}px\n"
          f"  WIoU v3     : {'OFF' if args.no_wiou else 'ON'}\n"
          f"  copy_paste  : {HYPS['copy_paste']} (tuned for 640px)\n"
          f"  close_mosaic: {HYPS['close_mosaic']} epochs\n")

    results = model.train(
        data         = str(data_path),
        epochs       = args.epochs,
        imgsz        = args.imgsz,
        batch        = args.batch,
        workers      = args.workers,
        device       = args.device or None,
        project      = args.project,
        name         = args.name,
        exist_ok     = args.exist_ok,
        seed         = args.seed,
        resume       = bool(args.resume),
        **{k: v for k,v in HYPS.items()
           if k not in ("cos_lr","close_mosaic","optimizer")},
        optimizer    = HYPS["optimizer"],
        cos_lr       = HYPS["cos_lr"],
        close_mosaic = HYPS["close_mosaic"],
        # misc
        save         = True,
        save_period  = 25,
        val          = True,
        plots        = True,
        amp          = True,
        multi_scale  = False,  # disabled due intermittent zero-size resize crash in current env
    )

    print("\n" + "="*55)
    print(f"Best weights: {args.project}/{args.name}/weights/best.pt")
    try:
        rd = results.results_dict
        print(f"mAP50    : {rd.get('metrics/mAP50(B)', float('nan')):.4f}")
        print(f"mAP50:95 : {rd.get('metrics/mAP50-95(B)', float('nan')):.4f}")
    except Exception: pass
    print("="*55)
    return results


def validate(weights, data="datasets/visdrone.yaml", imgsz=640, batch=16):
    register(use_wiou=False)
    from ultralytics import YOLO
    m = YOLO(weights)
    met = m.val(data=data, imgsz=imgsz, batch=batch)
    print(f"mAP50={met.box.map50:.4f}  mAP50:95={met.box.map:.4f}")
    return met


if __name__ == "__main__":
    main()