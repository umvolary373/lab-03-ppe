from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "dataset"
OUT_DIR = ROOT / "reports" / "e0_pretrained"
FIG_DIR = ROOT / "reports" / "figures"
SEED = 42
N_IMAGES = 10
CONF = 0.25
IMGSZ = 640


def main() -> None:
    manifest_path = DATASET / "split_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("Не найден data/dataset/split_manifest.csv")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_path, encoding="utf-8")
    pool = df[(df["split"] == "train") & (df["n_boxes"] > 0)].copy()
    sample = pool.sample(n=min(N_IMAGES, len(pool)), random_state=SEED).reset_index(drop=True)

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO("yolov8n.pt")
    coco_names = model.names

    rows = []
    coco_counter: Counter[str] = Counter()
    gt_counter: Counter[str] = Counter()
    tiles: list[tuple[str, Image.Image]] = []

    for idx, r_meta in sample.iterrows():
        img_path = DATASET / r_meta["split"] / "images" / r_meta["filename"]
        res = model.predict(
            source=str(img_path),
            imgsz=IMGSZ,
            conf=CONF,
            device=device,
            verbose=False,
        )[0]

        det_classes = []
        if res.boxes is not None and len(res.boxes) > 0:
            cls_ids = res.boxes.cls.int().cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            for cid, cf in zip(cls_ids, confs):
                cname = coco_names[int(cid)]
                det_classes.append(f"{cname}({cf:.2f})")
                coco_counter[cname] += 1

        gt_str = str(r_meta["classes"]) if pd.notna(r_meta["classes"]) else ""
        for g in [x.strip() for x in gt_str.split(",") if x.strip()]:
            gt_counter[g] += 1

        annotated_rgb = res.plot()[:, :, ::-1]
        pil_img = Image.fromarray(annotated_rgb)
        pil_img.save(OUT_DIR / f"e0_{idx + 1:02d}_{r_meta['filename']}")
        tiles.append((f"#{idx + 1:02d} {r_meta['filename'][:26]}", pil_img))

        rows.append(
            {
                "id": idx + 1,
                "filename": r_meta["filename"],
                "group_id": r_meta["group_id"],
                "gt_boxes": int(r_meta["n_boxes"]),
                "gt_classes": gt_str,
                "coco_n_det": len(det_classes),
                "coco_detections": "; ".join(det_classes),
            }
        )

    summary_df = pd.DataFrame(rows)
    summary_csv = ROOT / "reports" / "e0_pretrained_summary.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    cols, nrows = 5, 2
    cw, ch, pad, hdr = 420, 300, 10, 36
    canvas = Image.new(
        "RGB",
        (cols * cw + (cols + 1) * pad, hdr + nrows * ch + (nrows + 1) * pad),
        (28, 30, 36),
    )
    dr = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    dr.text(
        (pad, 10),
        f"E0: pretrained yolov8n.pt (COCO, conf={CONF}, imgsz={IMGSZ}) on 10 train frames",
        fill=(240, 240, 240),
        font=font,
    )

    for i, (cap, im) in enumerate(tiles):
        gx, gy = i % cols, i // cols
        x0 = pad + gx * (cw + pad)
        y0 = hdr + pad + gy * (ch + pad)
        iw, ih = im.size
        scale = min((cw - 8) / iw, (ch - 30) / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        im_r = im.resize((nw, nh), Image.Resampling.BILINEAR)
        dr.rectangle([x0, y0, x0 + cw, y0 + ch], fill=(42, 45, 54), outline=(90, 95, 110))
        canvas.paste(im_r, (x0 + (cw - nw) // 2, y0 + 24 + (ch - 28 - nh) // 2))
        dr.text((x0 + 6, y0 + 6), cap, fill=(255, 255, 255), font=font)

    grid_path = FIG_DIR / "e0_pretrained_grid.png"
    canvas.save(grid_path)

    print(f"Устройство инференса: {device} | conf={CONF} | imgsz={IMGSZ}")
    print(f"Сохранено кадров: {len(rows)} в {OUT_DIR}")
    print(f"Сетка: {grid_path}")
    print("Найденные классы COCO (всего рамок):", dict(coco_counter.most_common()))
    print("Целевые классы СИЗ на этих 10 кадрах (число кадров):", dict(gt_counter.most_common()))
    print("\n" + summary_df[["id", "filename", "gt_boxes", "coco_n_det", "coco_detections"]].to_string(index=False))


if __name__ == "__main__":
    main()
