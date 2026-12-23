# ЛР №3: Обнаружение средств индивидуальной защиты (СИЗ)

Воспроизводимый пайплайн детекции СИЗ на строительной площадке (8 классов: Hardhat, NO-Hardhat, Safety Vest, NO-Safety Vest, Mask, NO-Mask, Gloves, Person) на базе **YOLOv8n** (Ultralytics), с аудитом утечек, групповым разбиением без пересечений, сравнением разрешений `640` vs `960`, анализом ошибок (6 галерей), поэтапным бенчмарком задержки и экспортом в ONNX.

## Основные результаты
| Эксперимент | VAL mAP@50-95 | TEST mAP@50 | TEST mAP@50-95 | tiny Recall (<0.05%) | FP на фонах (0.25) | GPU p50 (мс) / FPS |
| --- | --- | --- | --- | --- | --- | --- |
| E1 (`e1-opora`, 640) | 0.3664 | 0.5831 | 0.3623 | 0.131 | 7/29 | 15.11 / 66.16 |
| E2 (`e2-imgsz960`, 960) | 0.3741 | 0.6090 | 0.3543 | 0.254 | 21/29 | 25.63 / 39.02 |

ONNX-экспорт победителя по `val` (e2-imgsz960): ускорение на CPU **1.66×** (`131.85 → 79.60 мс`), `max_abs_diff = 0.0057`.
Полный отчёт: [`reports/lab03-report.md`](reports/lab03-report.md). Паспорт данных: [`data/README.md`](data/README.md).

## Структура проекта
```
configs/         # ppe.yaml, конфиги E1/E2, requirements-lock.txt
data/README.md   # паспорт датасета и описание группового разбиения (сырые фото вне Git)
data/audit/      # журнал ручной проверки (PNG-листы вне Git или по желанию)
src/             # подготовка данных, E0, обучение E1/E2, оценка/галереи, ONNX, отчёт
tests/           # 7 автотестов pytest (утечка, метки, артефакты, smoke-инференс, ONNX)
reports/         # lab03-report.md, CSV/JSON-сводки, figures/, galleries/
```

## Воспроизведение (Windows PowerShell, Python 3.14 + CUDA 12.6)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r configs\requirements-lock.txt
.\.venv\Scripts\python.exe src\prepare_dataset.py
.\.venv\Scripts\python.exe src\run_e0.py
.\.venv\Scripts\python.exe src\train_ppe.py --config configs/e1_baseline.yaml
.\.venv\Scripts\python.exe src\train_ppe.py --config configs/e2_imgsz960.yaml --skip-check
.\.venv\Scripts\python.exe src\evaluate_and_analyze.py
.\.venv\Scripts\python.exe src\export_onnx_bench.py
.\.venv\Scripts\python.exe src\generate_docs.py
.\.venv\Scripts\python.exe -m pytest -v
```

Исходный датасет (`data/raw/`), подготовленный сплит (`data/dataset/`), логи и веса (`runs/`, `*.pt`, `*.onnx`) исключены из Git.
