import hashlib
import json
import math
import random
import re
import shutil
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "dataset"
AUDIT = ROOT / "data" / "audit"
SEED = 42
DHASH_THRESH = 6
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

KEEP_CLASSES = [
    "Hardhat",         # 0
    "NO-Hardhat",      # 1
    "Safety Vest",     # 2
    "NO-Safety Vest",  # 3
    "Mask",            # 4
    "NO-Mask",         # 5
    "Gloves",          # 6
    "Person",          # 7
]
CLASS_COLORS = [
    "#2ca02c", "#d62728", "#ff7f0e", "#9467bd",
    "#17becf", "#e377c2", "#bcbd22", "#1f77b4",
]


class DSU:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def extract_prefix(stem: str) -> str:
    return re.split(r"_(?:jpg|jpeg|png|webp|bmp)\.rf\.", stem, flags=re.I)[0]


def extract_video_key(prefix: str) -> str | None:
    m = re.match(r"^(.+?)[-_](?:mp4|mov|avi|mkv|webm)[-_]\d+$", prefix, flags=re.I)
    if m:
        return "vid:" + m.group(1).rstrip("-_").lower()
    return None


def safe_slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return s[:80] if s else "img"


def compute_dhash(img_path: Path) -> np.ndarray:
    with Image.open(img_path) as im:
        im.load()
        small = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
        return (small[:, 1:] > small[:, :-1]).reshape(-1)


def load_filtered_boxes(lbl_path: Path, raw_to_new: dict[int, int]) -> list[tuple[int, float, float, float, float]]:
    if not lbl_path.exists():
        return []
    boxes = []
    for ln in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) != 5:
            continue
        old_id = int(parts[0])
        if old_id not in raw_to_new:
            continue
        xc, yc, bw, bh = map(float, parts[1:])
        xc = min(max(xc, 0.0), 1.0)
        yc = min(max(yc, 0.0), 1.0)
        bw = min(max(bw, 0.0), 1.0)
        bh = min(max(bh, 0.0), 1.0)
        if bw > 0.0 and bh > 0.0:
            boxes.append((raw_to_new[old_id], xc, yc, bw, bh))
    return boxes


def make_contact_sheets(rows: list[dict], out_prefix: str, title: str, cols: int = 5, per_sheet: int = 10) -> list[str]:
    AUDIT.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h, pad, hdr_h = 460, 320, 12, 42
    font = ImageFont.load_default()
    created = []
    for s_idx in range(0, len(rows), per_sheet):
        chunk = rows[s_idx:s_idx + per_sheet]
        n_rows = math.ceil(len(chunk) / cols)
        canvas = Image.new(
            "RGB",
            (cols * cell_w + (cols + 1) * pad, hdr_h + n_rows * cell_h + (n_rows + 1) * pad),
            (28, 30, 36),
        )
        draw_c = ImageDraw.Draw(canvas)
        sheet_num = s_idx // per_sheet + 1
        draw_c.text((pad, 12), f"{title} - sheet {sheet_num}", fill=(240, 240, 240), font=font)

        for i, r in enumerate(chunk):
            gx, gy = i % cols, i // cols
            x0 = pad + gx * (cell_w + pad)
            y0 = hdr_h + pad + gy * (cell_h + pad)
            img_path = OUT / r["split"] / "images" / r["filename"]
            lbl_path = OUT / r["split"] / "labels" / f"{Path(r['filename']).stem}.txt"

            with Image.open(img_path) as im:
                im = im.convert("RGB")
                iw, ih = im.size
                scale = min((cell_w - 8) / iw, (cell_h - 46) / ih)
                nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
                im_r = im.resize((nw, nh), Image.Resampling.BILINEAR)
                dr = ImageDraw.Draw(im_r)
                if lbl_path.exists():
                    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                        p = ln.split()
                        if len(p) != 5:
                            continue
                        cid = int(p[0])
                        xc, yc, bw, bh = map(float, p[1:])
                        col = CLASS_COLORS[cid % len(CLASS_COLORS)]
                        bx1 = (xc - bw / 2) * nw
                        by1 = (yc - bh / 2) * nh
                        bx2 = (xc + bw / 2) * nw
                        by2 = (yc + bh / 2) * nh
                        dr.rectangle([bx1, by1, bx2, by2], outline=col, width=2)
                        dr.text((max(1, bx1 + 2), max(1, by1 + 1)), KEEP_CLASSES[cid][:6], fill=col, font=font)

            draw_c.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=(42, 45, 54), outline=(90, 95, 110))
            px = x0 + (cell_w - nw) // 2
            py = y0 + 38 + (cell_h - 42 - nh) // 2
            canvas.paste(im_r, (px, py))
            cap1 = f"#{r['audit_id']:02d} [{r['split']}] {r['filename'][:34]}"
            cap2 = f"grp={r['group_id']} boxes={r['n_boxes']} minA={r['min_box_area_pct']:.3f}%"
            draw_c.text((x0 + 6, y0 + 5), cap1, fill=(255, 255, 255), font=font)
            draw_c.text((x0 + 6, y0 + 20), cap2, fill=(200, 210, 225), font=font)

        out_path = AUDIT / f"{out_prefix}_{sheet_num}.png"
        canvas.save(out_path)
        created.append(out_path.name)
    return created


def main():
    raw_cfg = yaml.safe_load((RAW / "data.yaml").read_text(encoding="utf-8"))
    raw_names = list(raw_cfg["names"])
    raw_to_new = {}
    for new_id, cname in enumerate(KEEP_CLASSES):
        assert cname in raw_names, f"Class {cname} not found in raw data.yaml!"
        raw_to_new[raw_names.index(cname)] = new_id

    records = []
    dhashes = []
    for raw_split in ("train", "valid", "test"):
        img_dir = RAW / raw_split / "images"
        lbl_dir = RAW / raw_split / "labels"
        for img_path in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
            sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
            with Image.open(img_path) as im:
                im.load()
                w, h = im.size
            dh = compute_dhash(img_path)
            pref = extract_prefix(img_path.stem)
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes = load_filtered_boxes(lbl_path, raw_to_new)
            min_area = min((b[3] * b[4] * 100.0 for b in boxes), default=999.0)
            records.append({
                "raw_split": raw_split,
                "src_img": img_path,
                "ext": img_path.suffix.lower(),
                "prefix": pref,
                "prefix_low": pref.lower(),
                "video_key": extract_video_key(pref),
                "sha256": sha,
                "w": w,
                "h": h,
                "boxes": boxes,
                "n_boxes": len(boxes),
                "classes": sorted({b[0] for b in boxes}),
                "min_box_area_pct": round(min_area, 4) if boxes else None,
            })
            dhashes.append(dh)

    seen_sha = {}
    dedup_records = []
    dedup_dhashes = []
    dropped_exact = 0
    for r, dh in zip(records, dhashes):
        if r["sha256"] in seen_sha:
            dropped_exact += 1
            continue
        seen_sha[r["sha256"]] = r["src_img"].name
        dedup_records.append(r)
        dedup_dhashes.append(dh)
    records, dhashes = dedup_records, dedup_dhashes
    n = len(records)

    dsu = DSU(n)
    reasons = Counter()

    by_pref = defaultdict(list)
    by_vid = defaultdict(list)
    for i, r in enumerate(records):
        by_pref[r["prefix_low"]].append(i)
        if r["video_key"]:
            by_vid[r["video_key"]].append(i)

    for idxs in by_pref.values():
        for j in idxs[1:]:
            if dsu.union(idxs[0], j):
                reasons["prefix"] += 1

    for idxs in by_vid.values():
        for j in idxs[1:]:
            if dsu.union(idxs[0], j):
                reasons["video_clip"] += 1

    dh_mat = np.asarray(dhashes, dtype=np.float32)
    pm = 2.0 * dh_mat - 1.0
    dist_mat = np.rint((64.0 - (pm @ pm.T)) / 2.0).astype(int)
    dhash_pairs_merged = 0
    for i in range(n):
        for j in range(i + 1, n):
            if dist_mat[i, j] <= DHASH_THRESH:
                dhash_pairs_merged += 1
                if dsu.union(i, j):
                    reasons[f"dhash<={DHASH_THRESH}"] += 1

    comp_map = defaultdict(list)
    for i in range(n):
        comp_map[dsu.find(i)].append(i)

    sorted_comps = sorted(comp_map.values(), key=lambda idxs: (-len(idxs), records[idxs[0]]["prefix_low"]))
    groups = []
    for g_num, idxs in enumerate(sorted_comps, start=1):
        gid = f"G{g_num:03d}"
        cls_img_cnt = Counter()
        for i in idxs:
            records[i]["group_id"] = gid
            for c in records[i]["classes"]:
                cls_img_cnt[c] += 1
        groups.append({"group_id": gid, "idxs": idxs, "size": len(idxs), "cls_img_cnt": cls_img_cnt})

    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    splits = ("train", "val", "test")
    nc = len(KEEP_CLASSES)

    total_empty = 0
    total_cls_imgs = Counter()
    total_cls_boxes = Counter()
    for g in groups:
        emp = 0
        cbox = Counter()
        for i in g["idxs"]:
            if records[i]["n_boxes"] == 0:
                emp += 1
            for b in records[i]["boxes"]:
                cbox[b[0]] += 1
        g["empty_cnt"] = emp
        g["cls_box_cnt"] = cbox
        total_empty += emp
        total_cls_imgs.update(g["cls_img_cnt"])
        total_cls_boxes.update(cbox)

    t_img = {s: ratios[s] * n for s in splits}
    t_emp = {s: ratios[s] * total_empty for s in splits}
    t_cimg = {s: [ratios[s] * total_cls_imgs[c] for c in range(nc)] for s in splits}
    t_cbox = {s: [ratios[s] * total_cls_boxes[c] for c in range(nc)] for s in splits}

    def split_cost(s: str, n_s: int, e_s: int, ci_s: list[int], cb_s: list[int]) -> float:
        cost = 4.0 * ((n_s - t_img[s]) / max(t_img[s], 1.0)) ** 2
        if total_empty > 0:
            cost += 1.5 * ((e_s - t_emp[s]) / max(t_emp[s], 1.0)) ** 2
        for c in range(nc):
            if total_cls_imgs[c] > 0:
                cost += 2.0 * ((ci_s[c] - t_cimg[s][c]) / max(t_cimg[s][c], 1.0)) ** 2
            if total_cls_boxes[c] > 0:
                cost += 0.3 * ((cb_s[c] - t_cbox[s][c]) / max(t_cbox[s][c], 1.0)) ** 2
        return cost

    n_s = {s: 0 for s in splits}
    e_s = {s: 0 for s in splits}
    ci_s = {s: [0] * nc for s in splits}
    cb_s = {s: [0] * nc for s in splits}

    rng = random.Random(SEED)
    order = list(groups)
    rng.shuffle(order)
    order.sort(key=lambda g: -g["size"])

    group_to_split = {}
    for g in order:
        best_s, best_delta = None, float("inf")
        for s in splits:
            old_c = split_cost(s, n_s[s], e_s[s], ci_s[s], cb_s[s])
            ci_new = [ci_s[s][c] + g["cls_img_cnt"][c] for c in range(nc)]
            cb_new = [cb_s[s][c] + g["cls_box_cnt"][c] for c in range(nc)]
            new_c = split_cost(s, n_s[s] + g["size"], e_s[s] + g["empty_cnt"], ci_new, cb_new)
            delta = new_c - old_c + (1e-8 * rng.random())
            if delta < best_delta:
                best_delta = delta
                best_s = s
        group_to_split[g["group_id"]] = best_s
        n_s[best_s] += g["size"]
        e_s[best_s] += g["empty_cnt"]
        for c in range(nc):
            ci_s[best_s][c] += g["cls_img_cnt"][c]
            cb_s[best_s][c] += g["cls_box_cnt"][c]

    # Local search refinement (single-group moves)
    for _ in range(25):
        improved = False
        for g in order:
            s_from = group_to_split[g["group_id"]]
            leaves_empty_cls = any(
                total_cls_imgs[c] >= 3 and g["cls_img_cnt"][c] > 0 and ci_s[s_from][c] - g["cls_img_cnt"][c] <= 0
                for c in range(nc)
            )
            if leaves_empty_cls:
                continue
            ci_from_new = [ci_s[s_from][c] - g["cls_img_cnt"][c] for c in range(nc)]
            cb_from_new = [cb_s[s_from][c] - g["cls_box_cnt"][c] for c in range(nc)]
            old_from = split_cost(s_from, n_s[s_from], e_s[s_from], ci_s[s_from], cb_s[s_from])
            new_from = split_cost(s_from, n_s[s_from] - g["size"], e_s[s_from] - g["empty_cnt"], ci_from_new, cb_from_new)

            best_to, best_gain = None, -1e-9
            for s_to in splits:
                if s_to == s_from:
                    continue
                ci_to_new = [ci_s[s_to][c] + g["cls_img_cnt"][c] for c in range(nc)]
                cb_to_new = [cb_s[s_to][c] + g["cls_box_cnt"][c] for c in range(nc)]
                old_to = split_cost(s_to, n_s[s_to], e_s[s_to], ci_s[s_to], cb_s[s_to])
                new_to = split_cost(s_to, n_s[s_to] + g["size"], e_s[s_to] + g["empty_cnt"], ci_to_new, cb_to_new)
                gain = (new_from - old_from) + (new_to - old_to)
                if gain < best_gain:
                    best_gain = gain
                    best_to = s_to

            if best_to is not None:
                group_to_split[g["group_id"]] = best_to
                n_s[s_from] -= g["size"]
                e_s[s_from] -= g["empty_cnt"]
                n_s[best_to] += g["size"]
                e_s[best_to] += g["empty_cnt"]
                for c in range(nc):
                    ci_s[s_from][c] -= g["cls_img_cnt"][c]
                    cb_s[s_from][c] -= g["cls_box_cnt"][c]
                    ci_s[best_to][c] += g["cls_img_cnt"][c]
                    cb_s[best_to][c] += g["cls_box_cnt"][c]
                improved = True
        if not improved:
            break

    for r in records:
        r["split"] = group_to_split[r["group_id"]]

    by_split = {s: [r for r in records if r["split"] == s] for s in ("train", "val", "test")}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert {r["group_id"] for r in by_split[a]}.isdisjoint({r["group_id"] for r in by_split[b]})
        assert {r["sha256"] for r in by_split[a]}.isdisjoint({r["sha256"] for r in by_split[b]})
        assert {r["prefix_low"] for r in by_split[a]}.isdisjoint({r["prefix_low"] for r in by_split[b]})

    if OUT.exists():
        shutil.rmtree(OUT)
    for s in ("train", "val", "test"):
        (OUT / s / "images").mkdir(parents=True, exist_ok=True)
        (OUT / s / "labels").mkdir(parents=True, exist_ok=True)

    used_names = set()
    manifest_rows = []
    class_box_stats = {s: Counter() for s in ("train", "val", "test")}
    class_img_stats = {s: Counter() for s in ("train", "val", "test")}
    empty_stats = Counter()

    for r in sorted(records, key=lambda x: (x["split"], x["group_id"], x["prefix_low"], x["sha256"])):
        fname = f"{safe_slug(r['prefix'])}__{r['sha256'][:8]}{r['ext']}"
        assert fname not in used_names, f"Filename collision: {fname}"
        used_names.add(fname)
        r["filename"] = fname

        dst_img = OUT / r["split"] / "images" / fname
        dst_lbl = OUT / r["split"] / "labels" / f"{Path(fname).stem}.txt"
        shutil.copy2(r["src_img"], dst_img)

        lines = [f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for c, xc, yc, bw, bh in r["boxes"]]
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        if not lines:
            empty_stats[r["split"]] += 1
        for c, *_ in r["boxes"]:
            class_box_stats[r["split"]][c] += 1
        for c in r["classes"]:
            class_img_stats[r["split"]][c] += 1

        manifest_rows.append({
            "filename": fname,
            "split": r["split"],
            "raw_split": r["raw_split"],
            "group_id": r["group_id"],
            "prefix": r["prefix"],
            "video_key": r["video_key"] or "",
            "sha256": r["sha256"],
            "width": r["w"],
            "height": r["h"],
            "n_boxes": r["n_boxes"],
            "min_box_area_pct": r["min_box_area_pct"] if r["min_box_area_pct"] is not None else "",
            "classes": ",".join(KEEP_CLASSES[c] for c in r["classes"]),
        })

    pd.DataFrame(manifest_rows).to_csv(OUT / "split_manifest.csv", index=False, encoding="utf-8")

    for s in ("train", "val", "test"):
        for cid, cname in enumerate(KEEP_CLASSES):
            assert class_img_stats[s][cid] > 0, f"Class {cname} missing in {s}!"

    ppe_yaml = {
        "path": OUT.resolve().as_posix(),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(KEEP_CLASSES),
        "names": KEEP_CLASSES,
    }
    (ROOT / "configs" / "ppe.yaml").write_text(
        yaml.safe_dump(ppe_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    top_groups = [
        {"group_id": g["group_id"], "size": g["size"], "sample": records[g["idxs"][0]]["prefix"]}
        for g in groups[:10]
    ]
    stats = {
        "source_url": raw_cfg.get("roboflow", {}).get("url", ""),
        "version": 30,
        "license": "CC BY 4.0",
        "date_prepared": str(date.today()),
        "seed": SEED,
        "dhash_threshold": DHASH_THRESH,
        "total_images": n,
        "dropped_exact_sha256": dropped_exact,
        "total_groups": len(groups),
        "union_merges": dict(reasons),
        "dhash_pairs_le_thresh": dhash_pairs_merged,
        "splits": {s: len(by_split[s]) for s in ("train", "val", "test")},
        "empty_labels": {s: empty_stats[s] for s in ("train", "val", "test")},
        "classes": [
            {
                "id": cid,
                "name": cname,
                "train_boxes": class_box_stats["train"][cid],
                "val_boxes": class_box_stats["val"][cid],
                "test_boxes": class_box_stats["test"][cid],
                "train_imgs": class_img_stats["train"][cid],
                "val_imgs": class_img_stats["val"][cid],
                "test_imgs": class_img_stats["test"][cid],
            }
            for cid, cname in enumerate(KEEP_CLASSES)
        ],
        "top_groups": top_groups,
    }
    (OUT / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    AUDIT.mkdir(parents=True, exist_ok=True)
    pos_rows = [r for r in manifest_rows if r["n_boxes"] > 0]
    rng_a = random.Random(SEED)
    random_30 = rng_a.sample(pos_rows, k=30)
    used_fn = {r["filename"] for r in random_30}

    remaining = [r for r in pos_rows if r["filename"] not in used_fn]
    remaining.sort(key=lambda r: (float(r["min_box_area_pct"]), -int(r["n_boxes"])))
    small_10 = remaining[:10]

    for idx_a, r in enumerate(random_30, start=1):
        r["audit_id"] = idx_a
        r["audit_pool"] = "random_30"
    for idx_a, r in enumerate(small_10, start=31):
        r["audit_id"] = idx_a
        r["audit_pool"] = "small_or_crowded_10"

    sheets_rnd = make_contact_sheets(random_30, "audit_random", "Manual audit: 30 random frames")
    sheets_sml = make_contact_sheets(small_10, "audit_small", "Manual audit: 10 small/crowded frames")

    audit_log_rows = [
        {
            "audit_id": r["audit_id"],
            "pool": r["audit_pool"],
            "split": r["split"],
            "group_id": r["group_id"],
            "filename": r["filename"],
            "n_boxes": r["n_boxes"],
            "min_box_area_pct": r["min_box_area_pct"],
            "classes": r["classes"],
            "missed_objects": "",
            "extra_boxes": "",
            "wrong_class": "",
            "loose_or_tight_box": "",
            "truncated_or_occluded": "",
            "inconsistent_rule": "",
            "dup_or_adjacent": "",
            "notes": "",
        }
        for r in random_30 + small_10
    ]
    pd.DataFrame(audit_log_rows).to_csv(AUDIT / "manual_audit_log.csv", index=False, encoding="utf-8-sig")

    cls_lines = [
        "| ID | Класс | train рамки (фото) | val рамки (фото) | test рамки (фото) | Семантика |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    sem_map = {
        "Hardhat": "Надетая защитная каска (положительный объект)",
        "NO-Hardhat": "Голова работника без каски (отдельная рамка)",
        "Safety Vest": "Надетый сигнальный жилет (положительный объект)",
        "NO-Safety Vest": "Торс работника без жилета (отдельная рамка)",
        "Mask": "Надетая защитная маска (положительный объект)",
        "NO-Mask": "Лицо работника без маски (отдельная рамка)",
        "Gloves": "Защитные перчатки (положительный объект)",
        "Person": "Человек в кадре (общий класс)",
    }
    for row_s in stats["classes"]:
        cls_lines.append(
            f"| {row_s['id']} | {row_s['name']} | {row_s['train_boxes']} ({row_s['train_imgs']}) | "
            f"{row_s['val_boxes']} ({row_s['val_imgs']}) | {row_s['test_boxes']} ({row_s['test_imgs']}) | "
            f"{sem_map[row_s['name']]} |"
        )
    bt = chr(96)
    readme_txt = "\n".join([
        "# Паспорт набора данных (ЛР №3: обнаружение СИЗ)",
        "",
        "## Источник и версия",
        "- **URL:** https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/30",
        f"- **Автор / workspace:** {bt}roboflow-universe-projects{bt} (Construction Site Safety)",
        "- **Лицензия:** CC BY 4.0 (разрешено учебное и открытое использование с указанием авторства)",
        f"- **Версия / ID:** {bt}v30 raw-images_latestversion{bt} (экспорт Roboflow: April 19, 2023; без аугментаций, только Auto-Orient)",
        f"- **Дата получения и подготовки:** {date.today().isoformat()}",
        "- **Исходный объём:** 717 изображений, 25 классов (включая технику и транспорт)",
        f"- **Рабочий объём:** {n} изображений (удалено точных SHA-256 дубликатов: {dropped_exact}), **8 классов СИЗ + Person**",
        f"- **Пустые (фоновые) кадры после фильтрации классов:** train={empty_stats['train']}, val={empty_stats['val']}, test={empty_stats['test']} (оставлены для проверки ложных тревог на сценах без людей/СИЗ).",
        "",
        "## Словарь классов и семантика отрицательных меток",
        "Из 25 исходных классов исключены нецелевые (техника, транспорт, конусы, лестницы, гидрант) и редкие классы с нулём примеров в test. Оставлены 8 классов:",
        "",
        *cls_lines,
        "",
        "**Важно про пары положительный/отрицательный класс:** в этом наборе классы "
        f"{bt}NO-Hardhat{bt}, {bt}NO-Mask{bt}, {bt}NO-Safety Vest{bt} являются **отдельными размеченными объектами с собственной рамкой** "
        "(голова/лицо/торс работника без СИЗ), а **не** отсутствием положительного объекта в кадре. "
        "Поэтому они оцениваются независимо по AP/IoU как самостоятельные классы; при интерпретации нарушений "
        f"нужна аккуратная логика сопоставления с рамкой {bt}Person{bt}.",
        "",
        "## Аудит утечки и групповое разбиение без утечки",
        "Исходное разбиение Roboflow содержало утечку: **17 дубликатов префиксов** (включая 8 межсплитовых, например "
        f"{bt}IMG_0871_mp4-23{bt}, {bt}IMG_3103_mp4-17{bt}, {bt}Movie-on-10-31-22-at-10_08-AM_mov-13{bt}, {bt}youtube-51/260/391/504{bt}) "
        f"и **55 межсплитовых пар почти одинаковых кадров** ({bt}dHash <= 6{bt}).",
        "",
        "Выполнено переразбиение через Union-Find (DSU) с объединением по:",
        "1. Точному хэшу SHA-256.",
        "2. Совпадению очищенного префикса имени файла (без суффикса Roboflow).",
        f"3. Идентификатору видеоролика ({bt}IMG_0871{bt}, {bt}IMG_3103{bt}, {bt}Movie-on-10-31-22-at-10_08-AM{bt}, {bt}RPReplay_Final1667001201{bt}, {bt}construction-1{bt}).",
        f"4. Перцептивному сходству {bt}dHash <= {DHASH_THRESH}{bt}.",
        "",
        f"Итого получено **{len(groups)} независимых групп**, слияния: {dict(reasons)}.",
        f"Пропорции ({bt}seed={SEED}{bt}): **train={len(by_split['train'])}** ({100*len(by_split['train'])/n:.1f}%), "
        f"**val={len(by_split['val'])}** ({100*len(by_split['val'])/n:.1f}%), "
        f"**test={len(by_split['test'])}** ({100*len(by_split['test'])/n:.1f}%).",
        "Проверено нулевое пересечение имён, префиксов, SHA-256 и group_id между частями; все 8 классов присутствуют в каждой части. "
        "Тестовая выборка заморожена до запуска E1/E2.",
        "",
        "## Ограничения набора данных",
        f"- **Неизвестные ID YouTube-роликов:** 195 файлов имеют вид {bt}youtube-<номер>{bt} без ID источника; сходные кадры ловит dHash, но разные ракурсы одного видео могли попасть в разные группы.",
        f"- **Смешанные источники:** присутствуют кадры из YouTube, мобильных видео, Pascal VOC ({bt}2008_*{bt}, {bt}2009_*{bt}), а также постановочные и стоковые фото; возможны несовместимые правила разметки (например, мелкие/дальние объекты).",
        "- **География и условия съёмки:** преобладают дневные зарубежные стройки; мало ночных кадров, дождя, снега, зимней спецодежды.",
        "- **Масштаб объектов:** в исходном наборе 1119 очень мелких рамок (площадь < 0.05% кадра); разрешения сильно различаются (от 175x183 до 4793x4032).",
        "- **Небольшой тест:** для отдельных классов (особенно Gloves) в test немного примеров - разницу в несколько п.п. mAP нужно интерпретировать осторожно.",
        "- **Правило этичного применения:** учебный детектор не может быть единственным механизмом допуска к опасным работам или автоматического наказания сотрудников.",
        "",
        "## Ручная проверка разметки (раздел 2.1 методички)",
        f"В папке {bt}data/audit/{bt} сгенерированы листы визуальной проверки:",
        f"- {', '.join(sheets_rnd)} - 30 случайных кадров;",
        f"- {', '.join(sheets_sml)} - 10 кадров с самыми мелкими/плотными объектами;",
        f"- {bt}data/audit/manual_audit_log.csv{bt} - журнал для фиксации замечаний (пропуски, лишние рамки, неверный класс, тесная/свободная рамка, перекрытие, несовместимые правила, дубли).",
        "",
        "Исходные изображения в Git не коммитятся (исключены в .gitignore).",
    ])
    (ROOT / "data" / "README.md").write_text(readme_txt + "\n", encoding="utf-8")

    print(f"ГОТОВО! Изображений: {n} (отброшено точных SHA-256 дублей: {dropped_exact})")
    print(f"Групп: {len(groups)} | Слияния: {dict(reasons)} | dHash<={DHASH_THRESH} пар: {dhash_pairs_merged}")
    print(f"Сплиты: train={len(by_split['train'])}, val={len(by_split['val'])}, test={len(by_split['test'])}")
    print(f"Фоновые (пустые после фильтра 8 классов): train={empty_stats['train']}, val={empty_stats['val']}, test={empty_stats['test']}")
    print("\nТОП-10 крупнейших групп (проверка на цепное склеивание):")
    for g in top_groups:
        print(f"  {g['group_id']}: {g['size']:3d} imgs (пример: {g['sample']})")
    print("\n=== РАСПРЕДЕЛЕНИЕ 8 КЛАССОВ ===")
    print(f"{'ID':>2s} {'Class':16s} {'TrBox':>6s} {'VaBox':>6s} {'TeBox':>6s} {'TrImg':>6s} {'VaImg':>6s} {'TeImg':>6s}")
    for rs in stats["classes"]:
        print(f"{rs['id']:2d} {rs['name']:16s} {rs['train_boxes']:6d} {rs['val_boxes']:6d} {rs['test_boxes']:6d} "
              f"{rs['train_imgs']:6d} {rs['val_imgs']:6d} {rs['test_imgs']:6d}")
    print("\nЛисты аудита:", sheets_rnd + sheets_sml)


if __name__ == "__main__":
    main()
