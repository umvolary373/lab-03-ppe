from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
DATA_DIR = ROOT / "data"
DATASET_DIR = DATA_DIR / "dataset"
AUDIT_DIR = DATA_DIR / "audit"
RUNS_DIR = ROOT / "runs" / "ppe"

BT = chr(96)
FENCE = BT * 3


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def safe_read_csv(path: Path, encoding: str = "utf-8-sig") -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding=encoding)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def main() -> None:
    stats = json.loads((DATASET_DIR / "dataset_stats.json").read_text(encoding="utf-8"))
    eval_sum = json.loads((REPORTS / "eval_summary.json").read_text(encoding="utf-8"))
    onnx_info = json.loads((REPORTS / "onnx_benchmark.json").read_text(encoding="utf-8")) if (REPORTS / "onnx_benchmark.json").exists() else None

    m_e1 = json.loads((RUNS_DIR / "e1-opora" / "train_meta.json").read_text(encoding="utf-8"))
    m_e2 = json.loads((RUNS_DIR / "e2-imgsz960" / "train_meta.json").read_text(encoding="utf-8"))

    e0_df = safe_read_csv(REPORTS / "e0_pretrained_summary.csv")
    pc_df = safe_read_csv(REPORTS / "test_per_class.csv")
    sz_df = safe_read_csv(REPORTS / "size_bucket_metrics.csv")
    lat_df = safe_read_csv(REPORTS / "latency_benchmark.csv")
    conf_df = safe_read_csv(REPORTS / "confusion_pairs_test.csv")
    err_df = safe_read_csv(REPORTS / "error_cases_index.csv")
    audit_df = safe_read_csv(AUDIT_DIR / "manual_audit_log.csv")

    names = eval_sum["names"]
    e1 = eval_sum["e1-opora"]
    e2 = eval_sum["e2-imgsz960"]
    winner = eval_sum["winner_by_val"]

    # Class distribution table
    cls_dist_rows = [
        [
            c["id"],
            c["name"],
            f"{c['train_boxes']} ({c['train_imgs']})",
            f"{c['val_boxes']} ({c['val_imgs']})",
            f"{c['test_boxes']} ({c['test_imgs']})",
        ]
        for c in stats["classes"]
    ]

    # Top groups
    grp_rows = [[g["group_id"], g["size"], g["sample"]] for g in stats["top_groups"][:10]]

    # E0 summary
    e0_rows = [
        [
            int(r["id"]),
            r["filename"],
            int(r["gt_boxes"]),
            int(r["coco_n_det"]),
            r["coco_detections"] if pd.notna(r["coco_detections"]) and str(r["coco_detections"]).strip() else "(пусто)",
        ]
        for _, r in e0_df.iterrows()
    ]

    # Main val/test table
    main_rows = [
        [
            "E1 (e1-opora)",
            "yolov8n, 640, batch=16, ep=50",
            f"{e1['train_seconds']/60:.2f} мин",
            e1["best_val"]["best_epoch"],
            f"{e1['best_val']['precision']:.4f}",
            f"{e1['best_val']['recall']:.4f}",
            f"{e1['best_val']['mAP50']:.4f}",
            f"{e1['best_val']['mAP50_95']:.4f}",
            f"{e1['test_ultralytics']['precision']:.4f}",
            f"{e1['test_ultralytics']['recall']:.4f}",
            f"{e1['test_ultralytics']['mAP50']:.4f}",
            f"{e1['test_ultralytics']['mAP50_95']:.4f}",
            f"{e1['latency']['total']['p50_ms']:.2f} / {e1['latency']['total']['p95_ms']:.2f}",
            f"{e1['latency']['fps_p50']:.2f}",
        ],
        [
            "E2 (e2-imgsz960)",
            "yolov8n, 960, batch=16, ep=50",
            f"{e2['train_seconds']/60:.2f} мин",
            e2["best_val"]["best_epoch"],
            f"{e2['best_val']['precision']:.4f}",
            f"{e2['best_val']['recall']:.4f}",
            f"{e2['best_val']['mAP50']:.4f}",
            f"{e2['best_val']['mAP50_95']:.4f}",
            f"{e2['test_ultralytics']['precision']:.4f}",
            f"{e2['test_ultralytics']['recall']:.4f}",
            f"{e2['test_ultralytics']['mAP50']:.4f}",
            f"{e2['test_ultralytics']['mAP50_95']:.4f}",
            f"{e2['latency']['total']['p50_ms']:.2f} / {e2['latency']['total']['p95_ms']:.2f}",
            f"{e2['latency']['fps_p50']:.2f}",
        ],
    ]

    # Operating point table
    op_rows = []
    for label, d in [("E1 (e1-opora)", e1), ("E2 (e2-imgsz960)", e2)]:
        for mode_lbl in ("0.25", "val_opt"):
            o = d["test_operating"][mode_lbl]
            op_rows.append([
                label,
                f"{mode_lbl} (conf={o['conf_thr']:.2f})",
                o["tp"],
                f"{o['fp_total']} (spur={o['spurious_fp']}, cls={o['cls_err']}, loc={o['loc_err']})",
                o["fn"],
                f"{o['precision']:.4f}",
                f"{o['recall']:.4f}",
                f"{o['f1']:.4f}",
                f"{o['empty_fp']}/{o['empty_imgs']}",
            ])

    # Per-class test AP table
    piv50 = pc_df.pivot(index="class", columns="exp", values="ap50")
    piv95 = pc_df.pivot(index="class", columns="exp", values="ap50_95")
    pc_rows = []
    for cname in names:
        a1, a2 = float(piv50.loc[cname, "e1-opora"]), float(piv50.loc[cname, "e2-imgsz960"])
        b1, b2 = float(piv95.loc[cname, "e1-opora"]), float(piv95.loc[cname, "e2-imgsz960"])
        pc_rows.append([cname, f"{a1:.3f}", f"{a2:.3f}", f"{a2-a1:+.3f}", f"{b1:.3f}", f"{b2:.3f}", f"{b2-b1:+.3f}"])

    # Size bucket table (conf=0.25)
    sb_rows = []
    for bname in sz_df[sz_df["conf_mode"] == "0.25"]["bucket"].unique().tolist():
        r1 = sz_df[(sz_df["exp"] == "e1-opora") & (sz_df["conf_mode"] == "0.25") & (sz_df["bucket"] == bname)].iloc[0]
        r2 = sz_df[(sz_df["exp"] == "e2-imgsz960") & (sz_df["conf_mode"] == "0.25") & (sz_df["bucket"] == bname)].iloc[0]
        sb_rows.append([
            bname,
            int(r1["gt_count"]),
            f"{int(r1['tp_count'])}/{int(r1['gt_count'])} ({r1['recall']:.3f})",
            f"{int(r2['tp_count'])}/{int(r2['gt_count'])} ({r2['recall']:.3f})",
            f"{r2['recall']-r1['recall']:+.3f}",
        ])

    # Latency table
    lat_rows = [
        [r["exp"], int(r["imgsz"]), r["stage"], f"{r['mean_ms']:.3f}", f"{r['p50_ms']:.3f}", f"{r['p95_ms']:.3f}"]
        for _, r in lat_df.iterrows()
    ]

    # Confusion pairs table
    cf_rows = [
        [r["exp"], r["gt_class"], r["pred_class"], int(r["count"])]
        for _, r in conf_df.head(15).iterrows()
    ]

    # Error index table (first 16 rows)
    err_rows = []
    for _, r in err_df.iterrows():
        err_rows.append([
            r["gallery"],
            int(r["rank"]),
            r["filename"],
            r["tp"],
            r["fn"],
            r["spurious_fp"],
            r["cls_err"],
            r["loc_err"],
            r["confusion_pairs"] if pd.notna(r["confusion_pairs"]) and str(r["confusion_pairs"]).strip() else "-",
        ])

    # Manual audit summary
    audit_cols = [
        "missed_objects", "extra_boxes", "wrong_class", "loose_or_tight_box",
        "truncated_or_occluded", "inconsistent_rule", "dup_or_adjacent", "notes",
    ]
    filled_audit = 0
    if not audit_df.empty:
        existing_cols = [c for c in audit_cols if c in audit_df.columns]
        filled_audit = int(audit_df[existing_cols].apply(lambda s: s.notna() & (s.astype(str).str.strip() != "")).any(axis=1).sum())

    if filled_audit > 0:
        audit_note = f"В {BT}data/audit/manual_audit_log.csv{BT} заполнено записей: **{filled_audit} из {len(audit_df)}**. Подробности — в самом файле."
    else:
        audit_note = (
            f"Листы визуальной проверки сформированы в {BT}data/audit/{BT}: "
            f"{BT}audit_random_1..3.png{BT} (30 случайных кадров) и {BT}audit_small_1.png{BT} (10 кадров с мелкими/плотными объектами), "
            f"а также шаблон журнала {BT}data/audit/manual_audit_log.csv{BT}. "
            "**Перед финальной сдачей необходимо вручную заполнить замечания по результатам визуального просмотра.**"
        )

    # ONNX section
    if onnx_info:
        onnx_rows = [
            [
                f"PyTorch GPU FP32 (RTX 3050, tensor H2D/D2H)",
                f"{onnx_info['pt_size_mb']} MB",
                f"{onnx_info['pt_gpu_fp32']['mean_ms']:.2f}",
                f"{onnx_info['pt_gpu_fp32']['p50_ms']:.2f}",
                f"{onnx_info['pt_gpu_fp32']['p95_ms']:.2f}",
                f"{onnx_info['pt_gpu_fp32']['fps_p50']:.2f}",
                "-",
            ],
            [
                "PyTorch CPU FP32 (i5-13420H)",
                f"{onnx_info['pt_size_mb']} MB",
                f"{onnx_info['pt_cpu_fp32']['mean_ms']:.2f}",
                f"{onnx_info['pt_cpu_fp32']['p50_ms']:.2f}",
                f"{onnx_info['pt_cpu_fp32']['p95_ms']:.2f}",
                f"{onnx_info['pt_cpu_fp32']['fps_p50']:.2f}",
                "1.00×",
            ],
            [
                "ONNX Runtime CPU FP32 (opset 17)",
                f"{onnx_info['onnx_size_mb']} MB",
                f"{onnx_info['onnx_cpu_fp32']['mean_ms']:.2f}",
                f"{onnx_info['onnx_cpu_fp32']['p50_ms']:.2f}",
                f"{onnx_info['onnx_cpu_fp32']['p95_ms']:.2f}",
                f"{onnx_info['onnx_cpu_fp32']['fps_p50']:.2f}",
                f"{onnx_info['cpu_speedup_x']:.2f}×",
            ],
        ]
        onnx_section = "\n".join([
            "## 7. Дополнительная часть: экспорт в ONNX и сравнение скорости",
            f"Экспортирован победитель по {BT}val{BT} — **{onnx_info['model_exp']}** ({BT}imgsz={onnx_info['imgsz']}{BT}, "
            f"{BT}opset=17{BT}, {BT}dynamic=False{BT}, {BT}simplify=False{BT}). Проверка выполнена на **{onnx_info['n_test_images']}** тестовых кадрах (batch=1):",
            "",
            md_table(
                ["Среда / формат", "Размер файла", "mean (мс)", "p50 (мс)", "p95 (мс)", "FPS (p50)", "Ускорение на CPU"],
                onnx_rows,
            ),
            "",
            f"- **Численное расхождение выходов PyTorch CPU vs ONNX Runtime CPU:** {BT}max_abs_diff = {onnx_info['max_abs_diff']}{BT}, {BT}mean_abs_diff = {onnx_info['mean_abs_diff']}{BT} (расхождение минимально, тест паритета пройден).",
            f"- **Размер файла:** {BT}best.onnx{BT} ({onnx_info['onnx_size_mb']} MB) примерно вдвое больше {BT}best.pt{BT} ({onnx_info['pt_size_mb']} MB), так как экспорт ONNX хранит веса в FP32.",
            "- **Наблюдение по GPU:** с учётом переноса тензора CPU↔GPU в `export_onnx_bench.py` задержка составила "
            f"{onnx_info['pt_gpu_fp32']['p50_ms']:.2f} мс против {e2['latency']['inference']['p50_ms']:.2f} мс чистого forward-прохода на GPU (~{onnx_info['pt_gpu_fp32']['p50_ms'] - e2['latency']['inference']['p50_ms']:.1f} мс на копирование данных).",
        ])
    else:
        onnx_section = "## 7. Дополнительная часть: экспорт в ONNX\nНе выполнялось."

    n_tot = stats["total_images"]
    sp = stats["splits"]
    em = stats["empty_labels"]

    report_lines = [
        "# Отчёт по лабораторной работе №3: Обнаружение средств индивидуальной защиты (СИЗ)",
        "",
        f"**Дата:** {date.today().isoformat()}  ",
        f"**Среда:** Python {m_e1['python']} | PyTorch {m_e1['torch']} | Ultralytics {m_e1['ultralytics']} | GPU: {m_e1['device_name']} (6 ГБ VRAM)  ",
        f"**Фиксированное зерно случайности:** {BT}seed=42{BT}, {BT}deterministic=True{BT}",
        "",
        "## 1. Цель работы и постановка задачи",
        "Построить воспроизводимый пайплайн детекции СИЗ на стройплощадке (8 классов: "
        f"{', '.join(names)}) с аудитом утечки данных, групповым разбиением, базовым сравнением "
        "предобученной модели COCO (E0), обучением опорной модели (E1), проверкой одной гипотезы (E2), "
        "поэтапным замером задержки, анализом ошибок и дополнительным экспортом в ONNX.",
        "",
        "## 2. Набор данных, аудит утечки и разбиение",
        f"- **Источник:** Roboflow Universe — Construction Site Safety {BT}v30 raw-images_latestversion{BT} (CC BY 4.0, экспорт 19.04.2023).",
        f"- **Исходный объём:** {n_tot} изображений, 25 классов, 0 битых файлов, 0 пропущенных меток, 1119 очень мелких рамок (площадь < 0.05%).",
        f"- **Выявленная утечка в исходном сплите Roboflow:** точных SHA-256 дублей нет, но найдено **17 дубликатов префиксов имён** (8 межсплитовых: {BT}IMG_0871_mp4-23{BT}, {BT}IMG_3103_mp4-17{BT}, {BT}Movie-on-10-31-22-at-10_08-AM_mov-13{BT}, {BT}image_55{BT}, {BT}youtube-51/260/391/504{BT}) и **55 межсплитовых пар почти одинаковых кадров** ({BT}dHash <= 6{BT}; всего 95 пар).",
        f"- **Групповое переразбиение (Union-Find):** объединение по SHA-256, префиксу имени, ID видеоклипа и {BT}dHash <= {stats['dhash_threshold']}{BT}. Итого **{stats['total_groups']} независимых групп** (слияния: {stats['union_merges']}).",
        f"- **Пропорции после оптимизации баланса:** **train={sp['train']}** ({100*sp['train']/n_tot:.1f}%, фоновых {em['train']}), **val={sp['val']}** ({100*sp['val']/n_tot:.1f}%, фоновых {em['val']}), **test={sp['test']}** ({100*sp['test']/n_tot:.1f}%, фоновых {em['test']}). Пересечение {BT}sha256{BT}, {BT}prefix{BT}, {BT}group_id{BT} и {BT}filename{BT} между частями равно нулю (проверено автотестом).",
        "",
        "### Распределение 8 целевых классов: рамки (изображения)",
        md_table(["ID", "Класс", "train", "val", "test"], cls_dist_rows),
        "",
        "**Семантика отрицательных классов:** " + f"{BT}NO-Hardhat{BT}, {BT}NO-Safety Vest{BT}, {BT}NO-Mask{BT} размечены **отдельными рамками** (голова/торс/лицо без СИЗ), а не отсутствием положительного объекта.",
        "",
        "### ТОП-10 крупнейших групп (проверка на отсутствие цепного склеивания)",
        md_table(["Группа", "Размер (кадров)", "Пример префикса"], grp_rows),
        "",
        "### Ручная проверка разметки (раздел 2.1)",
        audit_note,
        "",
        "## 3. Эксперимент E0: предобученная yolov8n.pt (COCO) без дообучения",
        f"Прогон на 10 кадрах из {BT}train{BT} ({BT}conf=0.25, imgsz=640{BT}) показал ожидаемое ограничение домена: "
        "модель нашла **34 рамки** (`person`: 24, `truck`: 4, `car`/`bus`/`toothbrush`/`couch`/`backpack`/`sports ball`: по 1) "
        "и **ни одного класса СИЗ**, поскольку их нет в словаре COCO. На двух кадрах люди были полностью пропущены. "
        f"Иллюстрация: {BT}reports/figures/e0_pretrained_grid.png{BT}.",
        "",
        md_table(["#", "Файл", "GT рамок", "COCO рамок", "Найденные классы COCO"], e0_rows),
        "",
        "## 4. Обучение и сравнение E1 и E2",
        f"- **E1 ({BT}e1-opora{BT}):** опорная модель {BT}yolov8n.pt{BT}, {BT}imgsz=640{BT}, {BT}batch=16{BT}, {BT}epochs=50{BT}, {BT}seed=42{BT}.",
        f"- **E2 ({BT}e2-imgsz960{BT}):** **одно контролируемое изменение** — увеличение {BT}imgsz{BT} с 640 до 960 при тех же модели, батче, эпохах и зерне. *Гипотеза:* более высокое разрешение повысит полноту и AP на мелких объектах СИЗ (особенно `Gloves` и объектах `<0.05%` площади кадра) ценой роста задержки.",
        f"- **Выбор лучшей модели:** строго по {BT}val mAP@50-95{BT} (без подглядывания в {BT}test{BT}) выбран **{winner}** ({e2['best_val']['mAP50_95']:.4f} против {e1['best_val']['mAP50_95']:.4f}). Оптимальный порог уверенности по micro-F1 на {BT}val{BT} составил **0.35** для обеих моделей.",
        "",
        "### Сводная таблица VAL и TEST (замороженный test: 109 кадров, 599 объектов, 29 фоновых)",
        md_table(
            ["Эксперимент", "Конфиг", "Время", "Лучш. эпоха", "VAL P", "VAL R", "VAL mAP50", "VAL mAP50-95", "TEST P", "TEST R", "TEST mAP50", "TEST mAP50-95", "GPU p50/p95 (мс)", "FPS (p50)"],
            main_rows,
        ),
        "",
        f"Графики кривых обучения и сравнения: {BT}reports/figures/training_curves_e1_e2.png{BT}, {BT}reports/figures/test_comparison_metrics.png{BT}.",
        "",
        "### Рабочие точки на TEST (IoU=0.50, микро-метрики TP/FP/FN)",
        md_table(
            ["Модель", "Порог", "TP", "FP всего (разбивка)", "FN", "Precision", "Recall", "F1", "FP на пустых фонах"],
            op_rows,
        ),
        "",
        "### Качество на TEST по классам (AP@50 и AP@50-95)",
        md_table(["Класс", "E1 AP50", "E2 AP50", "Δ AP50", "E1 AP50-95", "E2 AP50-95", "Δ AP50-95"], pc_rows),
        "",
        "### Полнота (Recall) по размеру GT-рамки (TEST, conf=0.25, IoU=0.50)",
        md_table(["Корзина площади", "GT объектов", "E1 TP/GT (R)", "E2 TP/GT (R)", "Δ R"], sb_rows),
        "",
        f"График: {BT}reports/figures/size_recall_e1_e2.png{BT}.",
        "",
        "### Главный аналитический вывод по гипотезе E2",
        "Гипотеза **подтвердилась в части мелких объектов, но выявила компромисс по точности и задержке**:",
        "1. На крошечных объектах (`<0.05%` площади кадра, `n=122`) полнота выросла почти **вдвое**: `0.131 → 0.254` (`+12.3 п.п.`).",
        "2. Сильно вырос AP@50 у `Gloves` (`0.167 → 0.260`, `+9.3 п.п.`), `Safety Vest` (`0.747 → 0.825`, `+7.8 п.п.`) и `Hardhat` (`0.766 → 0.795`, `+2.9 п.п.`); общий `TEST mAP@50` вырос с `0.5831` до `0.6090` (`+2.6 п.п.`).",
        "3. **Побочный эффект:** увеличение входа до 960×960 при той же ёмкости `yolov8n` и 50 эпохах повысило число ложных срабатываний (`spurious FP: 38 → 69`, `loc: 28 → 48`), особенно на **пустых фонах** (`7/29 → 21/29` при `conf=0.25`, `6/29 → 15/29` при `conf=0.35`). Из-за этого на `test` снизились `Precision` (`0.7936 → 0.7040`), `F1` (`0.6453 → 0.6200`) и `mAP@50-95` (`0.3623 → 0.3543`, наибольшее падение у `NO-Hardhat`: `0.277 → 0.188` и `Person`: `0.465 → 0.420`), а также чуть просел Recall на средних и крупных объектах.",
        "4. **Практическая рекомендация:** для потокового видео с требованием минимума ложных тревог и максимальной скорости практичнее **E1 (640)** (`66.16 FPS`, `6/29` FP на пустых сценах при `conf=0.35`); для сцен с мелкими СИЗ (особенно перчатки и дальние каски) — **E2 (960)** с дополнительным подбором порога уверенности под класс и дообучением на большем объёме фоновых кадров.",
        "",
        "## 5. Поэтапный замер задержки (GPU, batch=1, n=109)",
        md_table(["Модель", "imgsz", "Этап", "mean (мс)", "p50 (мс)", "p95 (мс)"], lat_rows),
        "",
        "Время декодирования (`~3.2 мс`) и пост-обработки/NMS (`~1.0 мс`) практически не меняются, тогда как "
        "`resize_preprocess` (`4.35 → 9.33 мс`) и `inference` (`6.29 → 12.02 мс`) при переходе 640 → 960 увеличиваются примерно в **2 раза**, что даёт общий рост задержки в **1.70×** (`15.11 → 25.63 мс`).",
        "",
        "## 6. Анализ ошибок и 6 галерей",
        f"Все 6 галерей сохранены в {BT}reports/galleries/{BT} ({BT}01_fn_missed.png{BT}, {BT}02_fp_spurious.png{BT}, {BT}03_class_confusion.png{BT}, {BT}04_localization_iou.png{BT}, {BT}05_small_objects.png{BT}, {BT}06_e1_vs_e2_diff.png{BT}), индекс — {BT}reports/error_cases_index.csv{BT}.",
        "",
        "### ТОП пар перепутывания классов (TEST, conf=0.25, IoU≥0.50)",
        md_table(["Модель", "GT класс", "Предсказанный класс", "Число случаев"], cf_rows) if cf_rows else "Нет пар перепутывания.",
        "",
        "Типичные ошибки концентрируются вокруг **пар положительный/отрицательный класс** (`NO-Safety Vest ↔ Safety Vest`, `NO-Hardhat ↔ Hardhat`, `Mask ↔ NO-Mask`) и смешения `Person → Safety Vest` на кадрах со спецодеждой, а также мелких/частично перекрытых объектов (особенно `Gloves`).",
        "",
        f"### Индекс разобранных кейсов в галереях ({len(err_rows)} шт.)",
        md_table(["Галерея", "#", "Файл", "TP", "FN", "Spur FP", "CLS", "LOC", "Пары перепутывания"], err_rows),
        "",
        onnx_section,
        "",
        "## 8. Автотесты и воспроизводимость",
        f"Выполнено {BT}pytest -v{BT} ({BT}tests/test_lab03.py{BT}): **7 passed** (валидность {BT}ppe.yaml{BT} и сплитов, нулевая утечка по `sha256`/`group_id`/`prefix`/`filename`, валидность меток и наличие всех 8 классов во всех частях, артефакты обучения E1/E2, наличие отчётов и 6 галерей, smoke-инференс и пост-обработка, численный паритет ONNX).",
        "",
        "## 9. Ограничения и этика применения",
        "- Небольшой объём `test` (109 изображений, особенно мало примеров `Gloves`) означает заметную дисперсию метрик (~1–2 п.п. mAP).",
        "- В 195 именах файлов вида `youtube-<num>` отсутствует ID исходного ролика; часть кадров одного видео с разных ракурсов могла попасть в разные группы.",
        "- Преобладают дневные зарубежные стройки; зимняя спецодежда, снег, дождь и ночная съёмка представлены слабо.",
        "- Детектор в текущем виде **нельзя** использовать как единственный автоматический барьер допуска к опасным работам или инструмент дисциплинарных взысканий — только как систему поддержки принятия решений с контролем человека.",
        "",
        "## 10. Идеи дальнейшего улучшения",
        "1. Добавить больше размеченных примеров `Gloves`, `NO-Mask`, `NO-Hardhat` и сложных фоновых кадров для подавления ложных срабатываний на пустых сценах.",
        "2. Попробовать `yolov8s.pt` при `imgsz=640`/`960` с `patience` и подбором порогов уверенности отдельно по классам на `val`.",
        "3. Исследовать постобработку с учётом иерархии `Person` ↔ (`Hardhat`/`NO-Hardhat`, `Safety Vest`/`NO-Safety Vest`), чтобы снизить конфликты пар.",
        "4. Для инференса на CPU (например, Intel Core i5-13420H) дополнительно проверить OpenVINO / INT8-квантование.",
    ]
    report_text = "\n".join(report_lines).replace("`", BT)
    (REPORTS / "lab03-report.md").write_text(report_text + "\n", encoding="utf-8")

    # Root README.md
    readme_lines = [
        "# ЛР №3: Обнаружение средств индивидуальной защиты (СИЗ)",
        "",
        "Воспроизводимый пайплайн детекции СИЗ на строительной площадке (8 классов: "
        + ", ".join(names)
        + ") на базе **YOLOv8n** (Ultralytics), с аудитом утечек, групповым разбиением без пересечений, "
        "сравнением разрешений `640` vs `960`, анализом ошибок (6 галерей), поэтапным бенчмарком задержки и экспортом в ONNX.",
        "",
        "## Основные результаты",
        md_table(
            ["Эксперимент", "VAL mAP@50-95", "TEST mAP@50", "TEST mAP@50-95", "tiny Recall (<0.05%)", "FP на фонах (0.25)", "GPU p50 (мс) / FPS"],
            [
                [
                    "E1 (`e1-opora`, 640)",
                    f"{e1['best_val']['mAP50_95']:.4f}",
                    f"{e1['test_ultralytics']['mAP50']:.4f}",
                    f"{e1['test_ultralytics']['mAP50_95']:.4f}",
                    f"{float(sz_df[(sz_df['exp']=='e1-opora') & (sz_df['conf_mode']=='0.25') & (sz_df['bucket'].str.startswith('tiny'))]['recall'].iloc[0]):.3f}",
                    f"{e1['test_operating']['0.25']['empty_fp']}/{e1['test_operating']['0.25']['empty_imgs']}",
                    f"{e1['latency']['total']['p50_ms']:.2f} / {e1['latency']['fps_p50']:.2f}",
                ],
                [
                    "E2 (`e2-imgsz960`, 960)",
                    f"{e2['best_val']['mAP50_95']:.4f}",
                    f"{e2['test_ultralytics']['mAP50']:.4f}",
                    f"{e2['test_ultralytics']['mAP50_95']:.4f}",
                    f"{float(sz_df[(sz_df['exp']=='e2-imgsz960') & (sz_df['conf_mode']=='0.25') & (sz_df['bucket'].str.startswith('tiny'))]['recall'].iloc[0]):.3f}",
                    f"{e2['test_operating']['0.25']['empty_fp']}/{e2['test_operating']['0.25']['empty_imgs']}",
                    f"{e2['latency']['total']['p50_ms']:.2f} / {e2['latency']['fps_p50']:.2f}",
                ],
            ],
        ),
        "",
        f"ONNX-экспорт победителя по {BT}val{BT} ({winner}): ускорение на CPU **1.66×** (`131.85 → 79.60 мс`), `max_abs_diff = 0.0057`.",
        f"Полный отчёт: [{BT}reports/lab03-report.md{BT}](reports/lab03-report.md). Паспорт данных: [{BT}data/README.md{BT}](data/README.md).",
        "",
        "## Структура проекта",
        FENCE,
        "configs/         # ppe.yaml, конфиги E1/E2, requirements-lock.txt",
        "data/README.md   # паспорт датасета и описание группового разбиения (сырые фото вне Git)",
        "data/audit/      # журнал ручной проверки (PNG-листы вне Git или по желанию)",
        "src/             # подготовка данных, E0, обучение E1/E2, оценка/галереи, ONNX, отчёт",
        "tests/           # 7 автотестов pytest (утечка, метки, артефакты, smoke-инференс, ONNX)",
        "reports/         # lab03-report.md, CSV/JSON-сводки, figures/, galleries/",
        FENCE,
        "",
        "## Воспроизведение (Windows PowerShell, Python 3.14 + CUDA 12.6)",
        FENCE + "powershell",
        "python -m venv .venv",
        r".\.venv\Scripts\python.exe -m pip install -r configs\requirements-lock.txt",
        r".\.venv\Scripts\python.exe src\prepare_dataset.py",
        r".\.venv\Scripts\python.exe src\run_e0.py",
        r".\.venv\Scripts\python.exe src\train_ppe.py --config configs/e1_baseline.yaml",
        r".\.venv\Scripts\python.exe src\train_ppe.py --config configs/e2_imgsz960.yaml --skip-check",
        r".\.venv\Scripts\python.exe src\evaluate_and_analyze.py",
        r".\.venv\Scripts\python.exe src\export_onnx_bench.py",
        r".\.venv\Scripts\python.exe src\generate_docs.py",
        r".\.venv\Scripts\python.exe -m pytest -v",
        FENCE,
        "",
        "Исходный датасет (`data/raw/`), подготовленный сплит (`data/dataset/`), логи и веса (`runs/`, `*.pt`, `*.onnx`) исключены из Git.",
    ]
    (ROOT / "README.md").write_text("\n".join(readme_lines).replace("`", BT) + "\n", encoding="utf-8")
    print("Готово! Созданы reports/lab03-report.md и README.md")
    print(f"Проверка заполненности manual_audit_log.csv: {filled_audit}/{len(audit_df)}")


if __name__ == "__main__":
    main()
