from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import pandas as pd
import torch
import ultralytics
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def check_dataset_stats() -> None:
    stats_path = ROOT / "data" / "dataset" / "dataset_stats.json"
    if not stats_path.exists():
        raise FileNotFoundError("Не найден data/dataset/dataset_stats.json")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    print("=== ПРОВЕРКА БАЛАНСА ДАТАСЕТА ===")
    print("Splits:", stats["splits"], "| Empty:", stats["empty_labels"], "| Groups:", stats["total_groups"])
    print(f"{'ID':>2s} {'Class':16s} {'TrBox':>6s} {'VaBox':>6s} {'TeBox':>6s} {'TrImg':>6s} {'VaImg':>6s} {'TeImg':>6s}")
    low_train = []
    for c in stats["classes"]:
        print(
            f"{c['id']:2d} {c['name']:16s} {c['train_boxes']:6d} {c['val_boxes']:6d} {c['test_boxes']:6d} "
            f"{c['train_imgs']:6d} {c['val_imgs']:6d} {c['test_imgs']:6d}"
        )
        if c["train_imgs"] < 15:
            low_train.append((c["name"], c["train_imgs"]))
    if stats["splits"]["train"] < 450 or low_train:
        raise RuntimeError(
            f"Сплит всё ещё несбалансирован! train={stats['splits']['train']}, low_train={low_train}. "
            "Сначала пересобери датасет исправленным prepare_dataset.py."
        )
    print("Баланс сплитов ОК!\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Путь к YAML-конфигу эксперимента")
    parser.add_argument("--skip-check", action="store_true")
    args = parser.parse_args()

    if not args.skip_check:
        check_dataset_stats()

    cfg_path = (ROOT / args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    device = 0 if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor()
    project_dir = str((ROOT / "runs" / "ppe").resolve())
    data_path = str((ROOT / cfg["data"]).resolve())

    print(f"=== ЗАПУСК {cfg['name']} ===")
    print(f"model={cfg['model']} | imgsz={cfg['imgsz']} | batch={cfg['batch']} | epochs={cfg['epochs']} | seed={cfg['seed']} | device={device} ({device_name})")

    model = YOLO(cfg["model"])
    t0 = time.perf_counter()
    try:
        res = model.train(
            data=data_path,
            epochs=int(cfg["epochs"]),
            imgsz=int(cfg["imgsz"]),
            batch=int(cfg["batch"]),
            seed=int(cfg["seed"]),
            deterministic=bool(cfg.get("deterministic", True)),
            workers=int(cfg.get("workers", 0)),
            device=device,
            project=project_dir,
            name=cfg["name"],
            exist_ok=True,
            plots=True,
        )
    except torch.cuda.OutOfMemoryError as exc:
        print("\n[CUDA OOM] Не хватило VRAM для этой конфигурации.")
        print("Для E2 при 6 ГБ VRAM уменьши batch в configs/e2_imgsz960.yaml до 8 (и зафиксируй это в отчёте) либо используй yolov8s.pt при imgsz=640, batch=16.")
        raise exc

    elapsed = time.perf_counter() - t0
    save_dir = Path(res.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    results_csv = save_dir / "results.csv"

    best_val = {}
    if results_csv.exists():
        df_r = pd.read_csv(results_csv)
        df_r.columns = [c.strip() for c in df_r.columns]
        if "metrics/mAP50-95(B)" in df_r.columns:
            idx_b = df_r["metrics/mAP50-95(B)"].idxmax()
            row = df_r.loc[idx_b]
            best_val = {
                "best_epoch": int(row.get("epoch", idx_b + 1)),
                "precision": float(row.get("metrics/precision(B)", 0.0)),
                "recall": float(row.get("metrics/recall(B)", 0.0)),
                "mAP50": float(row.get("metrics/mAP50(B)", 0.0)),
                "mAP50_95": float(row.get("metrics/mAP50-95(B)", 0.0)),
            }

    meta = {
        "name": cfg["name"],
        "config": cfg,
        "train_seconds": round(elapsed, 2),
        "device": str(device),
        "device_name": device_name,
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "python": platform.python_version(),
        "best_pt": str(best_pt),
        "best_val": best_val,
    }
    (save_dir / "train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== ГОТОВО {cfg['name']} за {elapsed/60:.2f} мин ===")
    print(f"best.pt: {best_pt}")
    print(f"Лучший val: {best_val}\n")


if __name__ == "__main__":
    main()
