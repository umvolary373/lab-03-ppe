from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "configs" / "ppe.yaml"
DATASET_DIR = ROOT / "data" / "dataset"
REPORTS = ROOT / "reports"


def test_dataset_yaml_and_stats():
    assert DATA_YAML.exists()
    cfg = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    assert cfg["nc"] == 8
    assert len(cfg["names"]) == 8
    stats = json.loads((DATASET_DIR / "dataset_stats.json").read_text(encoding="utf-8"))
    manifest = pd.read_csv(DATASET_DIR / "split_manifest.csv", encoding="utf-8")
    for sp in ("train", "val", "test"):
        assert (DATASET_DIR / sp / "images").is_dir()
        assert len(manifest[manifest["split"] == sp]) == stats["splits"][sp]


def test_zero_leakage_across_splits():
    manifest = pd.read_csv(DATASET_DIR / "split_manifest.csv", encoding="utf-8")
    splits = {sp: manifest[manifest["split"] == sp] for sp in ("train", "val", "test")}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert set(splits[a]["sha256"]).isdisjoint(set(splits[b]["sha256"]))
        assert set(splits[a]["group_id"]).isdisjoint(set(splits[b]["group_id"]))
        assert set(splits[a]["prefix"].str.lower()).isdisjoint(set(splits[b]["prefix"].str.lower()))
        assert set(splits[a]["filename"]).isdisjoint(set(splits[b]["filename"]))


def test_labels_valid_and_all_classes_present():
    for sp in ("train", "val", "test"):
        seen = set()
        img_files = list((DATASET_DIR / sp / "images").iterdir())
        assert len(img_files) > 0
        for img_p in img_files:
            lbl_p = DATASET_DIR / sp / "labels" / f"{img_p.stem}.txt"
            assert lbl_p.exists(), f"Missing label: {lbl_p}"
            txt = lbl_p.read_text(encoding="utf-8").strip()
            if not txt:
                continue
            for ln in txt.splitlines():
                parts = ln.split()
                assert len(parts) == 5
                cid = int(parts[0])
                assert 0 <= cid <= 7
                xc, yc, bw, bh = map(float, parts[1:])
                assert 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0
                assert 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0
                seen.add(cid)
        assert seen == set(range(8)), f"Missing classes in {sp}: {set(range(8)) - seen}"


def test_e1_e2_training_artifacts():
    for name in ("e1-opora", "e2-imgsz960"):
        rdir = ROOT / "runs" / "ppe" / name
        assert (rdir / "weights" / "best.pt").exists()
        assert (rdir / "results.csv").exists()
        meta = json.loads((rdir / "train_meta.json").read_text(encoding="utf-8"))
        assert meta["config"]["seed"] == 42
        assert meta["train_seconds"] > 0


def test_eval_reports_and_six_galleries():
    assert (REPORTS / "eval_summary.json").exists()
    assert (REPORTS / "test_per_class.csv").exists()
    assert (REPORTS / "latency_benchmark.csv").exists()
    assert (REPORTS / "size_bucket_metrics.csv").exists()
    err_df = pd.read_csv(REPORTS / "error_cases_index.csv", encoding="utf-8-sig")
    assert len(err_df) >= 10
    gal_files = list((REPORTS / "galleries").glob("*.png"))
    assert len(gal_files) >= 6


def test_smoke_inference_postprocess():
    best_pt = ROOT / "runs" / "ppe" / "e1-opora" / "weights" / "best.pt"
    sample_img = next((DATASET_DIR / "train" / "images").iterdir())
    model = YOLO(str(best_pt))
    res = model.predict(source=str(sample_img), imgsz=640, conf=0.1, verbose=False)[0]
    if res.boxes is not None and len(res.boxes) > 0:
        xyxy = res.boxes.xyxy.cpu().numpy()
        cls_ids = res.boxes.cls.int().cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        assert xyxy.shape[1] == 4
        assert (xyxy[:, 2] > xyxy[:, 0]).all()
        assert (xyxy[:, 3] > xyxy[:, 1]).all()
        assert ((cls_ids >= 0) & (cls_ids <= 7)).all()
        assert ((confs >= 0.0) & (confs <= 1.0)).all()


def test_onnx_parity_if_exported():
    bench_p = REPORTS / "onnx_benchmark.json"
    if not bench_p.exists():
        pytest.skip("ONNX benchmark JSON not present")
    data = json.loads(bench_p.read_text(encoding="utf-8"))
    assert Path(data["onnx_path"]).exists()
    assert data["onnx_size_mb"] > 0
    assert data["max_abs_diff"] < 1e-2
