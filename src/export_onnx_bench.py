from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
DATASET_DIR = ROOT / "data" / "dataset"


def letterbox_cv2(img_bgr: np.ndarray, imgsz: int) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    scale = min(imgsz / w, imgsz / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    img_r = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (w, h) != (nw, nh) else img_bgr
    dw, dh = (imgsz - nw) / 2.0, (imgsz - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return cv2.copyMakeBorder(img_r, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))


def bench(fn, xs: list[np.ndarray], sync_cuda: bool = False) -> dict:
    for _ in range(5):
        _ = fn(xs[0])
    if sync_cuda:
        torch.cuda.synchronize()
    times = []
    for x in xs:
        t0 = time.perf_counter()
        _ = fn(x)
        if sync_cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    a = np.asarray(times, dtype=np.float64)
    p50 = float(np.percentile(a, 50))
    return {
        "mean_ms": round(float(a.mean()), 3),
        "p50_ms": round(p50, 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "fps_p50": round(1000.0 / p50, 2) if p50 > 0 else 0.0,
    }


def main() -> None:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        print(f"[SKIP] onnxruntime не установлен: {exc}")
        return

    eval_summary = json.loads((REPORTS / "eval_summary.json").read_text(encoding="utf-8"))
    winner = eval_summary["winner_by_val"]
    info = eval_summary[winner]
    best_pt = Path(info["best_pt"])
    imgsz = int(info["imgsz"])

    print(f"=== ЭКСПОРТ ONNX ДЛЯ {winner} (imgsz={imgsz}) ===")
    model = YOLO(str(best_pt))
    exported = model.export(format="onnx", imgsz=imgsz, opset=17, simplify=False, dynamic=False)
    onnx_path = Path(exported)
    print(f"Экспортировано: {onnx_path} ({onnx_path.stat().st_size / (1024*1024):.2f} MB)")

    manifest = pd.read_csv(DATASET_DIR / "split_manifest.csv", encoding="utf-8")
    test_imgs = sorted(manifest[manifest["split"] == "test"]["filename"].tolist())[:30]
    inputs_np = []
    for fn in test_imgs:
        im = cv2.imread(str(DATASET_DIR / "test" / "images" / fn))
        lb = letterbox_cv2(im, imgsz)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        chw = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
        inputs_np.append(chw[None, ...])

    # PyTorch CPU
    pt_cpu_model = YOLO(str(best_pt)).model.to("cpu").eval()

    def run_pt_cpu(x_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            o = pt_cpu_model(torch.from_numpy(x_np))
            p0 = o[0] if isinstance(o, (list, tuple)) else o
            return p0.numpy()

    # ONNX Runtime CPU
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    def run_ort_cpu(x_np: np.ndarray) -> np.ndarray:
        return sess.run(None, {in_name: x_np})[0]

    # Numerical parity check
    max_diffs, mean_diffs = [], []
    for x_np in inputs_np:
        y_pt = run_pt_cpu(x_np)
        y_ox = run_ort_cpu(x_np)
        diff = np.abs(y_pt - y_ox)
        max_diffs.append(float(diff.max()))
        mean_diffs.append(float(diff.mean()))

    res_pt_cpu = bench(run_pt_cpu, inputs_np, sync_cuda=False)
    res_ort_cpu = bench(run_ort_cpu, inputs_np, sync_cuda=False)

    res_pt_gpu = None
    if torch.cuda.is_available():
        pt_gpu_model = YOLO(str(best_pt)).model.to("cuda:0").eval()

        def run_pt_gpu(x_np: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                xt = torch.from_numpy(x_np).to("cuda:0")
                o = pt_gpu_model(xt)
                p0 = o[0] if isinstance(o, (list, tuple)) else o
                return p0.detach().cpu().numpy()

        res_pt_gpu = bench(run_pt_gpu, inputs_np, sync_cuda=True)

    speedup_cpu = round(res_pt_cpu["p50_ms"] / res_ort_cpu["p50_ms"], 2) if res_ort_cpu["p50_ms"] > 0 else 0.0
    out = {
        "model_exp": winner,
        "imgsz": imgsz,
        "n_test_images": len(inputs_np),
        "pt_path": str(best_pt),
        "pt_size_mb": round(best_pt.stat().st_size / (1024 * 1024), 2),
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "max_abs_diff": round(float(max(max_diffs)), 6),
        "mean_abs_diff": round(float(np.mean(mean_diffs)), 7),
        "pt_cpu_fp32": res_pt_cpu,
        "onnx_cpu_fp32": res_ort_cpu,
        "cpu_speedup_x": speedup_cpu,
        "pt_gpu_fp32": res_pt_gpu,
    }
    (REPORTS / "onnx_benchmark.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
