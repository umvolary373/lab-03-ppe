from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "configs" / "ppe.yaml"
DATASET_DIR = ROOT / "data" / "dataset"
REPORTS = ROOT / "reports"
FIG_DIR = REPORTS / "figures"
GAL_DIR = REPORTS / "galleries"
RUNS_DIR = ROOT / "runs" / "ppe"
EVAL_DIR = ROOT / "runs" / "eval"

EXPS = [
    {"name": "e1-opora", "imgsz": 640, "label": "E1 (yolov8n, 640)"},
    {"name": "e2-imgsz960", "imgsz": 960, "label": "E2 (yolov8n, 960)"},
]
SIZE_BUCKETS = [
    ("tiny (<0.05%)", 0.0, 0.05),
    ("small (0.05-0.5%)", 0.05, 0.50),
    ("medium (0.5-2.0%)", 0.50, 2.00),
    ("large (>=2.0%)", 2.00, 101.0),
]


def load_font(size: int = 13):
    for fp in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/DejaVuSans.ttf"):
        if Path(fp).exists():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def read_gt_boxes(lbl_path: Path, w: int, h: int) -> list[dict]:
    if not lbl_path.exists():
        return []
    txt = lbl_path.read_text(encoding="utf-8", errors="replace").strip()
    if not txt:
        return []
    out = []
    for ln in txt.splitlines():
        parts = ln.split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:])
        x1 = max(0.0, (xc - bw / 2.0) * w)
        y1 = max(0.0, (yc - bh / 2.0) * h)
        x2 = min(float(w), (xc + bw / 2.0) * w)
        y2 = min(float(h), (yc + bh / 2.0) * h)
        if x2 > x1 and y2 > y1:
            out.append({
                "cls": cid,
                "xyxy": (x1, y1, x2, y2),
                "area_pct": (bw * bh) * 100.0,
            })
    return out


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = aa + bb - inter
    return inter / denom if denom > 0.0 else 0.0


def match_predictions(
    gts: list[dict],
    preds: list[dict],
    conf_thr: float = 0.25,
    iou_thr: float = 0.50,
    loc_iou_min: float = 0.10,
) -> dict:
    fp_list = [p for p in preds if p["conf"] >= conf_thr]
    fp_list.sort(key=lambda x: -x["conf"])

    matched_gt = set()
    pred_tags = []
    tps, fps, clss, locs = [], [], [], []
    conf_pairs = []

    for p in fp_list:
        best_same_iou, best_same_idx = -1.0, -1
        for gi, g in enumerate(gts):
            if gi in matched_gt or g["cls"] != p["cls"]:
                continue
            ov = box_iou(p["xyxy"], g["xyxy"])
            if ov > best_same_iou:
                best_same_iou, best_same_idx = ov, gi

        if best_same_idx >= 0 and best_same_iou >= iou_thr:
            matched_gt.add(best_same_idx)
            rec = {**p, "tag": "TP", "iou": best_same_iou, "gt_idx": best_same_idx}
            tps.append(rec)
            pred_tags.append(rec)
            continue

        best_any_iou, best_any_idx = -1.0, -1
        for gi, g in enumerate(gts):
            ov = box_iou(p["xyxy"], g["xyxy"])
            if ov > best_any_iou:
                best_any_iou, best_any_idx = ov, gi

        if best_any_idx >= 0 and best_any_iou >= iou_thr:
            gt_cls = gts[best_any_idx]["cls"]
            if gt_cls != p["cls"]:
                rec = {**p, "tag": "CLS", "iou": best_any_iou, "gt_cls": gt_cls}
                clss.append(rec)
                conf_pairs.append((gt_cls, p["cls"]))
                pred_tags.append(rec)
            else:
                rec = {**p, "tag": "DUP", "iou": best_any_iou}
                fps.append(rec)
                pred_tags.append(rec)
        elif best_any_idx >= 0 and best_any_iou >= loc_iou_min and gts[best_any_idx]["cls"] == p["cls"]:
            rec = {**p, "tag": "LOC", "iou": best_any_iou}
            locs.append(rec)
            pred_tags.append(rec)
        else:
            rec = {**p, "tag": "FP", "iou": max(0.0, best_any_iou)}
            fps.append(rec)
            pred_tags.append(rec)

    fns = [gts[gi] for gi in range(len(gts)) if gi not in matched_gt]
    return {
        "tp": tps,
        "fp": fps,
        "cls_err": clss,
        "loc_err": locs,
        "fn": fns,
        "pred_tags": pred_tags,
        "conf_pairs": conf_pairs,
        "n_tp": len(tps),
        "n_fp": len(fps) + len(clss) + len(locs),
        "n_spurious_fp": len(fps),
        "n_cls_err": len(clss),
        "n_loc_err": len(locs),
        "n_fn": len(fns),
        "matched_gt": matched_gt,
    }


def predict_split_raw(model: YOLO, split_df: pd.DataFrame, imgsz: int, device) -> list[dict]:
    records = []
    for _, row in split_df.iterrows():
        split = row["split"]
        fname = row["filename"]
        img_path = DATASET_DIR / split / "images" / fname
        lbl_path = DATASET_DIR / split / "labels" / f"{Path(fname).stem}.txt"
        w, h = int(row["width"]), int(row["height"])
        gts = read_gt_boxes(lbl_path, w, h)

        res = model.predict(
            source=str(img_path),
            imgsz=imgsz,
            conf=0.05,
            iou=0.60,
            device=device,
            verbose=False,
        )[0]

        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy_arr = res.boxes.xyxy.cpu().numpy()
            cls_arr = res.boxes.cls.int().cpu().numpy()
            conf_arr = res.boxes.conf.cpu().numpy()
            for xy, cid, cf in zip(xyxy_arr, cls_arr, conf_arr):
                preds.append({
                    "cls": int(cid),
                    "conf": float(cf),
                    "xyxy": (float(xy[0]), float(xy[1]), float(xy[2]), float(xy[3])),
                })
        records.append({
            "filename": fname,
            "split": split,
            "img_path": img_path,
            "w": w,
            "h": h,
            "gts": gts,
            "preds": preds,
        })
    return records


def pick_best_conf_on_val(val_recs: list[dict]) -> tuple[float, float]:
    best_c, best_f1 = 0.25, -1.0
    for c_thr in [round(0.10 + 0.05 * i, 2) for i in range(12)]:
        tp = fp = fn = 0
        for r in val_recs:
            m = match_predictions(r["gts"], r["preds"], conf_thr=c_thr, iou_thr=0.50)
            tp += m["n_tp"]
            fp += m["n_fp"]
            fn += m["n_fn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_c = c_thr
    return best_c, best_f1


def letterbox_cv2(img_bgr: np.ndarray, imgsz: int) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    scale = min(imgsz / w, imgsz / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    if (w, h) != (nw, nh):
        img_r = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:
        img_r = img_bgr
    dw, dh = (imgsz - nw) / 2.0, (imgsz - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(img_r, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out


def benchmark_latency(model: YOLO, img_paths: list[Path], imgsz: int, device) -> dict:
    use_cuda = device != "cpu" and torch.cuda.is_available()
    torch_dev = torch.device(f"cuda:{device}" if use_cuda else "cpu")
    net = model.model.to(torch_dev).eval()

    # Warmup
    dummy = torch.zeros((1, 3, imgsz, imgsz), device=torch_dev, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(10):
            o = net(dummy)
            p0 = o[0] if isinstance(o, (list, tuple)) else o
            _ = non_max_suppression(p0, conf_thres=0.25, iou_thres=0.45)
    if use_cuda:
        torch.cuda.synchronize()

    t_dec, t_pre, t_inf, t_post, t_tot = [], [], [], [], []
    for p in img_paths:
        t0 = time.perf_counter()
        img_bgr = cv2.imread(str(p))
        t1 = time.perf_counter()

        lb = letterbox_cv2(img_bgr, imgsz)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        chw = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
        x = torch.from_numpy(chw).unsqueeze(0).to(torch_dev)
        if use_cuda:
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        with torch.no_grad():
            o = net(x)
            p0 = o[0] if isinstance(o, (list, tuple)) else o
        if use_cuda:
            torch.cuda.synchronize()
        t3 = time.perf_counter()

        _ = non_max_suppression(p0, conf_thres=0.25, iou_thres=0.45)
        if use_cuda:
            torch.cuda.synchronize()
        t4 = time.perf_counter()

        t_dec.append((t1 - t0) * 1000.0)
        t_pre.append((t2 - t1) * 1000.0)
        t_inf.append((t3 - t2) * 1000.0)
        t_post.append((t4 - t3) * 1000.0)
        t_tot.append((t4 - t0) * 1000.0)

    def stats(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean_ms": round(float(a.mean()), 3),
            "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
        }

    tot_s = stats(t_tot)
    return {
        "n_images": len(img_paths),
        "imgsz": imgsz,
        "device": torch.cuda.get_device_name(0) if use_cuda else "CPU",
        "decode": stats(t_dec),
        "resize_preprocess": stats(t_pre),
        "inference": stats(t_inf),
        "postprocess": stats(t_post),
        "total": tot_s,
        "fps_p50": round(1000.0 / tot_s["p50_ms"], 2) if tot_s["p50_ms"] > 0 else 0.0,
    }


def draw_annotated_panel(
    rec: dict,
    match: dict,
    names: list[str],
    panel_w: int = 620,
    panel_h: int = 420,
    title: str = "",
) -> Image.Image:
    font_s = load_font(12)
    font_t = load_font(13)
    with Image.open(rec["img_path"]) as im:
        im = im.convert("RGB")
        iw, ih = im.size
        scale = min((panel_w - 10) / iw, (panel_h - 46) / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        im_r = im.resize((nw, nh), Image.Resampling.BILINEAR)
        dr = ImageDraw.Draw(im_r)

        # Draw GT boxes (green; yellow if missed FN)
        for gi, g in enumerate(rec["gts"]):
            x1, y1, x2, y2 = [v * scale for v in g["xyxy"]]
            missed = gi not in match["matched_gt"]
            col = "#facc15" if missed else "#22c55e"
            dr.rectangle([x1, y1, x2, y2], outline=col, width=2)
            lbl = f"{'FN:' if missed else 'GT:'}{names[g['cls']][:7]}"
            dr.text((max(1, x1 + 2), max(1, y1 + 1)), lbl, fill=col, font=font_s)

        # Draw Pred boxes
        tag_color = {"TP": "#38bdf8", "FP": "#ef4444", "DUP": "#f97316", "CLS": "#e879f9", "LOC": "#fb923c"}
        for p in match["pred_tags"]:
            x1, y1, x2, y2 = [v * scale for v in p["xyxy"]]
            col = tag_color.get(p["tag"], "#ef4444")
            dr.rectangle([x1, y1, x2, y2], outline=col, width=2)
            lbl = f"{p['tag']}:{names[p['cls']][:6]} {p['conf']:.2f}"
            dr.text((max(1, x1 + 2), max(1, y2 - 14)), lbl, fill=col, font=font_s)

    canvas = Image.new("RGB", (panel_w, panel_h), (28, 30, 36))
    dc = ImageDraw.Draw(canvas)
    dc.rectangle([0, 0, panel_w - 1, panel_h - 1], outline=(85, 90, 105), width=1)
    dc.text((6, 5), title, fill=(245, 245, 245), font=font_t)
    sub = f"TP={match['n_tp']} FN={match['n_fn']} FP={match['n_spurious_fp']} CLS={match['n_cls_err']} LOC={match['n_loc_err']}"
    dc.text((6, 22), sub, fill=(195, 205, 220), font=font_s)
    canvas.paste(im_r, ((panel_w - nw) // 2, 40 + (panel_h - 44 - nh) // 2))
    return canvas


def save_gallery_grid(panels: list[Image.Image], title: str, out_path: Path, cols: int = 3) -> None:
    if not panels:
        return
    pw, ph = panels[0].size
    pad, hdr = 12, 44
    nrows = math.ceil(len(panels) / cols)
    canvas = Image.new("RGB", (cols * pw + (cols + 1) * pad, hdr + nrows * ph + (nrows + 1) * pad), (18, 20, 25))
    dr = ImageDraw.Draw(canvas)
    dr.text((pad, 12), f"{title}   |   GT=green, FN=yellow, TP=cyan, FP=red, CLS=magenta, LOC=orange", fill=(240, 240, 245), font=load_font(15))
    for i, pan in enumerate(panels):
        gx, gy = i % cols, i // cols
        x0 = pad + gx * (pw + pad)
        y0 = hdr + pad + gy * (ph + pad)
        canvas.paste(pan, (x0, y0))
    canvas.save(out_path)


def plot_training_curves() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=130)
    specs = [
        ("train/box_loss", "Train Box Loss"),
        ("train/cls_loss", "Train Cls Loss"),
        ("val/box_loss", "Val Box Loss"),
        ("metrics/precision(B)", "Val Precision"),
        ("metrics/recall(B)", "Val Recall"),
        ("metrics/mAP50-95(B)", "Val mAP@50-95"),
    ]
    colors = {"e1-opora": "#2563eb", "e2-imgsz960": "#dc2626"}
    for ax, (col, title) in zip(axes.flat, specs):
        for exp in EXPS:
            csv_p = RUNS_DIR / exp["name"] / "results.csv"
            if not csv_p.exists():
                continue
            df = pd.read_csv(csv_p)
            df.columns = [c.strip() for c in df.columns]
            if col in df.columns:
                ax.plot(df["epoch"], df[col], label=exp["label"], color=colors[exp["name"]], linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Training & Validation Curves: E1 (640) vs E2 (960)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "training_curves_e1_e2.png")
    plt.close(fig)


def plot_test_comparison(per_class_df: pd.DataFrame, summary: dict) -> None:
    names = [r["class"] for r in per_class_df[per_class_df["exp"] == "e1-opora"].to_dict("records")]
    e1_ap = per_class_df[per_class_df["exp"] == "e1-opora"]["ap50"].tolist()
    e2_ap = per_class_df[per_class_df["exp"] == "e2-imgsz960"]["ap50"].tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=130)
    x = np.arange(len(names))
    bw = 0.38
    ax1.bar(x - bw / 2, e1_ap, width=bw, label="E1 (640)", color="#2563eb")
    ax1.bar(x + bw / 2, e2_ap, width=bw, label="E2 (960)", color="#dc2626")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=28, ha="right")
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("AP@50")
    ax1.set_title("Test AP@50 by Class")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend()

    keys = ["precision", "recall", "mAP50", "mAP50_95"]
    lbls = ["Precision", "Recall", "mAP@50", "mAP@50-95"]
    v1 = [summary["e1-opora"]["test_ultralytics"][k] for k in keys]
    v2 = [summary["e2-imgsz960"]["test_ultralytics"][k] for k in keys]
    x2 = np.arange(len(keys))
    ax2.bar(x2 - bw / 2, v1, width=bw, label="E1 (640)", color="#2563eb")
    ax2.bar(x2 + bw / 2, v2, width=bw, label="E2 (960)", color="#dc2626")
    for i, (a, b) in enumerate(zip(v1, v2)):
        ax2.text(i - bw / 2, a + 0.015, f"{a:.3f}", ha="center", fontsize=8)
        ax2.text(i + bw / 2, b + 0.015, f"{b:.3f}", ha="center", fontsize=8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lbls)
    ax2.set_ylim(0, 1.0)
    ax2.set_title("Test Overall Metrics (E1 vs E2)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "test_comparison_metrics.png")
    plt.close(fig)


def plot_size_recall(size_df: pd.DataFrame) -> None:
    buckets = [b[0] for b in SIZE_BUCKETS]
    sub1 = size_df[(size_df["exp"] == "e1-opora") & (size_df["conf_mode"] == "0.25")].set_index("bucket")
    sub2 = size_df[(size_df["exp"] == "e2-imgsz960") & (size_df["conf_mode"] == "0.25")].set_index("bucket")
    r1 = [sub1.loc[b, "recall"] if b in sub1.index else 0.0 for b in buckets]
    r2 = [sub2.loc[b, "recall"] if b in sub2.index else 0.0 for b in buckets]
    cnts = [int(sub1.loc[b, "gt_count"]) if b in sub1.index else 0 for b in buckets]

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=130)
    x = np.arange(len(buckets))
    bw = 0.36
    ax.bar(x - bw / 2, r1, width=bw, label="E1 (640)", color="#2563eb")
    ax.bar(x + bw / 2, r2, width=bw, label="E2 (960)", color="#dc2626")
    for i, (a, b) in enumerate(zip(r1, r2)):
        ax.text(i - bw / 2, a + 0.02, f"{a:.2f}", ha="center", fontsize=9)
        ax.text(i + bw / 2, b + 0.02, f"{b:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={c})" for b, c in zip(buckets, cnts)])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall @ IoU=0.50, conf=0.25")
    ax.set_title("Test Recall by GT Box Area Bucket (E1 vs E2)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "size_recall_e1_e2.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    GAL_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    names = list(cfg["names"])
    manifest = pd.read_csv(DATASET_DIR / "split_manifest.csv", encoding="utf-8")
    val_df = manifest[manifest["split"] == "val"].reset_index(drop=True)
    test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)
    test_paths = [DATASET_DIR / "test" / "images" / fn for fn in test_df["filename"].tolist()]

    device = 0 if torch.cuda.is_available() else "cpu"
    summary: dict = {"names": names, "val_count": len(val_df), "test_count": len(test_df)}
    per_class_rows = []
    size_rows = []
    latency_rows = []
    confusion_rows = []
    all_test_recs = {}
    all_test_matches = {}

    for exp in EXPS:
        name = exp["name"]
        imgsz = exp["imgsz"]
        best_pt = RUNS_DIR / name / "weights" / "best.pt"
        if not best_pt.exists():
            raise FileNotFoundError(f"Не найден {best_pt}")
        meta = json.loads((RUNS_DIR / name / "train_meta.json").read_text(encoding="utf-8"))
        model = YOLO(str(best_pt))

        print(f"\n=== ОЦЕНКА {name} (imgsz={imgsz}, device={device}) ===")
        m_test = model.val(
            data=str(DATA_YAML),
            split="test",
            imgsz=imgsz,
            batch=8,
            workers=0,
            device=device,
            project=str(EVAL_DIR),
            name=f"{name}_test",
            exist_ok=True,
            plots=True,
            verbose=False,
        )
        ultra_test = {
            "precision": round(float(m_test.box.mp), 5),
            "recall": round(float(m_test.box.mr), 5),
            "mAP50": round(float(m_test.box.map50), 5),
            "mAP50_95": round(float(m_test.box.map), 5),
        }
        print("Test (Ultralytics):", ultra_test)

        # Per-class test AP
        ap_idxs = list(map(int, m_test.box.ap_class_index))
        for pos, cid in enumerate(ap_idxs):
            per_class_rows.append({
                "exp": name,
                "class_id": cid,
                "class": names[cid],
                "precision": round(float(m_test.box.p[pos]), 5),
                "recall": round(float(m_test.box.r[pos]), 5),
                "ap50": round(float(m_test.box.ap50[pos]), 5),
                "ap50_95": round(float(m_test.box.ap[pos]), 5),
            })

        # Select optimal conf strictly on VAL (never on test!)
        val_recs = predict_split_raw(model, val_df, imgsz=imgsz, device=device)
        conf_opt, val_f1_opt = pick_best_conf_on_val(val_recs)
        print(f"Optimal conf on VAL: {conf_opt:.2f} (VAL micro-F1={val_f1_opt:.4f})")

        # Raw predictions on TEST
        test_recs = predict_split_raw(model, test_df, imgsz=imgsz, device=device)
        all_test_recs[name] = test_recs

        op_stats = {}
        for mode_label, c_thr in [("0.25", 0.25), ("val_opt", conf_opt)]:
            tot_tp = tot_fp = tot_fn = tot_spur = tot_cls = tot_loc = 0
            empty_imgs = empty_fp = 0
            bucket_tot = Counter()
            bucket_tp = Counter()
            pair_cnt = Counter()
            matches_list = []

            for r in test_recs:
                m = match_predictions(r["gts"], r["preds"], conf_thr=c_thr, iou_thr=0.50)
                matches_list.append(m)
                tot_tp += m["n_tp"]
                tot_fp += m["n_fp"]
                tot_fn += m["n_fn"]
                tot_spur += m["n_spurious_fp"]
                tot_cls += m["n_cls_err"]
                tot_loc += m["n_loc_err"]
                if len(r["gts"]) == 0:
                    empty_imgs += 1
                    empty_fp += m["n_spurious_fp"]
                for gi, g in enumerate(r["gts"]):
                    apct = g["area_pct"]
                    for bname, lo, hi in SIZE_BUCKETS:
                        if lo <= apct < hi:
                            bucket_tot[bname] += 1
                            if gi in m["matched_gt"]:
                                bucket_tp[bname] += 1
                            break
                for gc, pc in m["conf_pairs"]:
                    pair_cnt[(names[gc], names[pc])] += 1

            prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
            rec_v = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
            f1_v = 2 * prec * rec_v / (prec + rec_v) if (prec + rec_v) > 0 else 0.0
            op_stats[mode_label] = {
                "conf_thr": c_thr,
                "tp": tot_tp,
                "fp_total": tot_fp,
                "spurious_fp": tot_spur,
                "cls_err": tot_cls,
                "loc_err": tot_loc,
                "fn": tot_fn,
                "empty_imgs": empty_imgs,
                "empty_fp": empty_fp,
                "precision": round(prec, 4),
                "recall": round(rec_v, 4),
                "f1": round(f1_v, 4),
            }
            for bname, _, _ in SIZE_BUCKETS:
                gt_c = bucket_tot[bname]
                tp_c = bucket_tp[bname]
                size_rows.append({
                    "exp": name,
                    "conf_mode": mode_label,
                    "conf_thr": c_thr,
                    "bucket": bname,
                    "gt_count": gt_c,
                    "tp_count": tp_c,
                    "recall": round(tp_c / gt_c, 4) if gt_c > 0 else 0.0,
                })
            if mode_label == "0.25":
                all_test_matches[name] = matches_list
                for (gc, pc), cnt in pair_cnt.most_common():
                    confusion_rows.append({"exp": name, "gt_class": gc, "pred_class": pc, "count": cnt})

        # Latency benchmark (GPU FP32, batch=1, staged)
        lat = benchmark_latency(model, test_paths, imgsz=imgsz, device=device)
        print(f"Latency ({lat['device']}, n={lat['n_images']}): total p50={lat['total']['p50_ms']} ms (p95={lat['total']['p95_ms']} ms), FPS={lat['fps_p50']}")
        for stage in ("decode", "resize_preprocess", "inference", "postprocess", "total"):
            latency_rows.append({
                "exp": name,
                "imgsz": imgsz,
                "device": lat["device"],
                "stage": stage,
                **lat[stage],
            })

        summary[name] = {
            "imgsz": imgsz,
            "best_pt": str(best_pt),
            "weights_mb": round(best_pt.stat().st_size / (1024 * 1024), 2),
            "train_seconds": meta.get("train_seconds"),
            "best_val": meta.get("best_val"),
            "val_opt_conf": conf_opt,
            "val_opt_f1": round(val_f1_opt, 4),
            "test_ultralytics": ultra_test,
            "test_operating": op_stats,
            "latency": lat,
        }

    # Winner strictly by VAL mAP50-95
    winner = max(EXPS, key=lambda e: summary[e["name"]]["best_val"]["mAP50_95"])["name"]
    summary["winner_by_val"] = winner

    # Save CSVs & JSON
    per_class_df = pd.DataFrame(per_class_rows)
    size_df = pd.DataFrame(size_rows)
    lat_df = pd.DataFrame(latency_rows)
    conf_df = pd.DataFrame(confusion_rows)

    per_class_df.to_csv(REPORTS / "test_per_class.csv", index=False, encoding="utf-8-sig")
    size_df.to_csv(REPORTS / "size_bucket_metrics.csv", index=False, encoding="utf-8-sig")
    lat_df.to_csv(REPORTS / "latency_benchmark.csv", index=False, encoding="utf-8-sig")
    conf_df.to_csv(REPORTS / "confusion_pairs_test.csv", index=False, encoding="utf-8-sig")
    (REPORTS / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build 6 error galleries for winner (and comparison for #6)
    w_recs = all_test_recs[winner]
    w_matches = all_test_matches[winner]
    e1_recs, e1_m = all_test_recs["e1-opora"], all_test_matches["e1-opora"]
    e2_recs, e2_m = all_test_recs["e2-imgsz960"], all_test_matches["e2-imgsz960"]

    idx_range = list(range(len(w_recs)))
    fn_top = sorted(
        [i for i in idx_range if w_matches[i]["n_fn"] > 0],
        key=lambda i: (-w_matches[i]["n_fn"], -len(w_recs[i]["gts"])),
    )[:6]
    fp_top = sorted(
        [i for i in idx_range if w_matches[i]["n_spurious_fp"] > 0],
        key=lambda i: (len(w_recs[i]["gts"]) > 0, -w_matches[i]["n_spurious_fp"], -max((p["conf"] for p in w_matches[i]["fp"]), default=0.0)),
    )[:6]
    cls_top = sorted(
        [i for i in idx_range if w_matches[i]["n_cls_err"] > 0],
        key=lambda i: (-w_matches[i]["n_cls_err"], -max((p["conf"] for p in w_matches[i]["cls_err"]), default=0.0)),
    )[:6]
    loc_top = sorted(
        [i for i in idx_range if w_matches[i]["n_loc_err"] > 0],
        key=lambda i: (-w_matches[i]["n_loc_err"], min((p["iou"] for p in w_matches[i]["loc_err"]), default=1.0)),
    )[:6]
    small_top = sorted(
        [i for i in idx_range if any(g["area_pct"] < 0.25 for g in w_matches[i]["fn"])],
        key=lambda i: (-sum(1 for g in w_matches[i]["fn"] if g["area_pct"] < 0.25), min((g["area_pct"] for g in w_matches[i]["fn"]), default=99.0)),
    )[:6]

    error_index_rows = []
    galleries_spec = [
        ("01_fn_missed.png", f"01 False Negatives ({winner}, conf=0.25)", fn_top),
        ("02_fp_spurious.png", f"02 Spurious False Positives ({winner}, conf=0.25)", fp_top),
        ("03_class_confusion.png", f"03 Class Confusion ({winner}, conf=0.25)", cls_top),
        ("04_localization_iou.png", f"04 Localization Errors 0.1<=IoU<0.5 ({winner}, conf=0.25)", loc_top),
        ("05_small_objects.png", f"05 Missed Small Objects <0.25% ({winner}, conf=0.25)", small_top),
    ]
    for fname_g, gtitle, idxs in galleries_spec:
        panels = []
        for rank, i in enumerate(idxs, start=1):
            r, m = w_recs[i], w_matches[i]
            panels.append(draw_annotated_panel(r, m, names, title=f"#{rank} {r['filename'][:38]}"))
            conf_str = "; ".join(f"{names[g]}->{names[p]}" for g, p in m["conf_pairs"])
            min_fn_a = min((g["area_pct"] for g in m["fn"]), default=None)
            error_index_rows.append({
                "gallery": fname_g,
                "rank": rank,
                "model": winner,
                "filename": r["filename"],
                "n_gt": len(r["gts"]),
                "tp": m["n_tp"],
                "fn": m["n_fn"],
                "spurious_fp": m["n_spurious_fp"],
                "cls_err": m["n_cls_err"],
                "loc_err": m["n_loc_err"],
                "confusion_pairs": conf_str,
                "min_fn_area_pct": round(min_fn_a, 4) if min_fn_a is not None else "",
            })
        save_gallery_grid(panels, gtitle, GAL_DIR / fname_g, cols=3)

    # Gallery 6: E1 vs E2 side-by-side (2 biggest E2 wins + 2 biggest E1 wins)
    diffs = []
    for i in idx_range:
        score1 = e1_m[i]["n_tp"] - e1_m[i]["n_fp"] - e1_m[i]["n_fn"]
        score2 = e2_m[i]["n_tp"] - e2_m[i]["n_fp"] - e2_m[i]["n_fn"]
        diffs.append((score2 - score1, i))
    e2_wins = [i for d, i in sorted(diffs, reverse=True) if d > 0][:2]
    e1_wins = [i for d, i in sorted(diffs) if d < 0][:2]
    pair_idxs = e2_wins + e1_wins
    if pair_idxs:
        pair_panels = []
        for i in pair_idxs:
            tag = "E2 BETTER" if i in e2_wins else "E1 BETTER"
            pair_panels.append(draw_annotated_panel(e1_recs[i], e1_m[i], names, title=f"[{tag}] E1(640) {e1_recs[i]['filename'][:26]}"))
            pair_panels.append(draw_annotated_panel(e2_recs[i], e2_m[i], names, title=f"[{tag}] E2(960) {e2_recs[i]['filename'][:26]}"))
            error_index_rows.append({
                "gallery": "06_e1_vs_e2_diff.png",
                "rank": len(pair_panels) // 2,
                "model": f"compare ({tag})",
                "filename": e1_recs[i]["filename"],
                "n_gt": len(e1_recs[i]["gts"]),
                "tp": f"E1={e1_m[i]['n_tp']}/E2={e2_m[i]['n_tp']}",
                "fn": f"E1={e1_m[i]['n_fn']}/E2={e2_m[i]['n_fn']}",
                "spurious_fp": f"E1={e1_m[i]['n_spurious_fp']}/E2={e2_m[i]['n_spurious_fp']}",
                "cls_err": f"E1={e1_m[i]['n_cls_err']}/E2={e2_m[i]['n_cls_err']}",
                "loc_err": f"E1={e1_m[i]['n_loc_err']}/E2={e2_m[i]['n_loc_err']}",
                "confusion_pairs": "",
                "min_fn_area_pct": "",
            })
        save_gallery_grid(pair_panels, "06 E1 (640) vs E2 (960) Side-by-Side", GAL_DIR / "06_e1_vs_e2_diff.png", cols=2)

    pd.DataFrame(error_index_rows).to_csv(REPORTS / "error_cases_index.csv", index=False, encoding="utf-8-sig")

    # Figures
    plot_training_curves()
    plot_test_comparison(per_class_df, summary)
    plot_size_recall(size_df)

    # Print crisp summary tables
    print("\n================ ИТОГОВАЯ СВОДКА ================")
    print(f"Победитель по VAL mAP@50-95: {winner}")
    print("\n--- TEST (Ultralytics, стандартный расчёт AP) ---")
    for e in EXPS:
        n = e["name"]
        u = summary[n]["test_ultralytics"]
        o25 = summary[n]["test_operating"]["0.25"]
        oopt = summary[n]["test_operating"]["val_opt"]
        print(f"  {n:12s} | P={u['precision']:.4f} R={u['recall']:.4f} mAP50={u['mAP50']:.4f} mAP50-95={u['mAP50_95']:.4f} | weights={summary[n]['weights_mb']} MB")
        print(f"    @conf=0.25: TP={o25['tp']} FP={o25['fp_total']} (spur={o25['spurious_fp']}, cls={o25['cls_err']}, loc={o25['loc_err']}) FN={o25['fn']} F1={o25['f1']:.4f} | empty_FP={o25['empty_fp']}/{o25['empty_imgs']}")
        print(f"    @val_opt={oopt['conf_thr']:.2f}: TP={oopt['tp']} FP={oopt['fp_total']} FN={oopt['fn']} P={oopt['precision']:.4f} R={oopt['recall']:.4f} F1={oopt['f1']:.4f} | empty_FP={oopt['empty_fp']}/{oopt['empty_imgs']}")

    print("\n--- TEST ПО КЛАССАМ (AP@50 / AP@50-95) ---")
    piv50 = per_class_df.pivot(index="class", columns="exp", values="ap50")
    piv95 = per_class_df.pivot(index="class", columns="exp", values="ap50_95")
    for cname in names:
        a1, a2 = piv50.loc[cname, "e1-opora"], piv50.loc[cname, "e2-imgsz960"]
        b1, b2 = piv95.loc[cname, "e1-opora"], piv95.loc[cname, "e2-imgsz960"]
        print(f"  {cname:16s} | AP50: {a1:.3f} -> {a2:.3f} ({a2-a1:+.3f}) | AP50-95: {b1:.3f} -> {b2:.3f} ({b2-b1:+.3f})")

    print("\n--- RECALL ПО РАЗМЕРУ ОБЪЕКТОВ (conf=0.25, IoU=0.50) ---")
    for bname, _, _ in SIZE_BUCKETS:
        r1 = size_df[(size_df["exp"] == "e1-opora") & (size_df["conf_mode"] == "0.25") & (size_df["bucket"] == bname)].iloc[0]
        r2 = size_df[(size_df["exp"] == "e2-imgsz960") & (size_df["conf_mode"] == "0.25") & (size_df["bucket"] == bname)].iloc[0]
        print(f"  {bname:18s} (n={int(r1['gt_count']):3d}): E1={r1['recall']:.3f} -> E2={r2['recall']:.3f} ({r2['recall']-r1['recall']:+.3f})")

    print("\n--- ПОЭТАПНАЯ ЗАДЕРЖКА (GPU, batch=1, ms) ---")
    print(lat_df.to_string(index=False))

    print("\n--- ТОП ПАР ПЕРЕПУТАННЫХ КЛАССОВ (conf=0.25, IoU>=0.50) ---")
    if not conf_df.empty:
        print(conf_df.head(12).to_string(index=False))
    else:
        print("  Нет пар перепутывания при IoU>=0.50.")

    print(f"\nГалереи ({len(list(GAL_DIR.glob('*.png')))}): {sorted(p.name for p in GAL_DIR.glob('*.png'))}")
    print(f"Графики: {sorted(p.name for p in FIG_DIR.glob('*.png'))}")


if __name__ == "__main__":
    main()
