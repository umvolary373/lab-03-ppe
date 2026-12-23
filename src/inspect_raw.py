import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

RAW = Path("data/raw")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for name in ("README.dataset.txt", "README.roboflow.txt"):
    p = RAW / name
    if p.exists():
        print(f"=== {name} ===")
        print(p.read_text(encoding="utf-8", errors="replace").strip())
        print()

cfg = yaml.safe_load((RAW / "data.yaml").read_text(encoding="utf-8"))
names = cfg["names"]
nc = int(cfg["nc"])
print(f"Classes (nc={nc}): {names}\n")

splits = ["train", "valid", "test"]
records = []
missing_labels = defaultdict(int)
empty_labels = defaultdict(int)
corrupt_images = []
anomalies = Counter()
bad_samples = defaultdict(list)

box_counts = Counter()
img_counts_total = Counter()
img_counts_split = {s: Counter() for s in splits}
sizes = []
dhashes = []
dup_boxes_imgs = 0
tiny_boxes = 0

for split in splits:
    img_dir = RAW / split / "images"
    lbl_dir = RAW / split / "labels"
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS) if img_dir.exists() else []
    print(f"Split {split:5s}: {len(imgs)} images")

    for img_path in imgs:
        sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
        try:
            with Image.open(img_path) as im:
                im.load()
                w, h = im.size
                small = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
                dh = (small[:, 1:] > small[:, :-1]).reshape(-1)
        except Exception as e:
            corrupt_images.append((str(img_path), str(e)))
            continue

        sizes.append((w, h))
        dhashes.append(dh)

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        classes_in_img = set()
        n_boxes = 0
        seen_boxes = set()
        has_dup_box = False

        if not lbl_path.exists():
            missing_labels[split] += 1
        else:
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            if not lines:
                empty_labels[split] += 1
            for ln in lines:
                parts = ln.split()
                if len(parts) != 5:
                    anomalies["bad_columns"] += 1
                    if len(bad_samples["bad_columns"]) < 5:
                        bad_samples["bad_columns"].append(f"{split}/{lbl_path.name}: {ln}")
                    continue
                try:
                    cid = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:])
                except ValueError:
                    anomalies["parse_error"] += 1
                    continue

                if not (0 <= cid < nc):
                    anomalies["bad_class_id"] += 1
                    continue
                vals = [xc, yc, bw, bh]
                if not all(np.isfinite(vals)):
                    anomalies["non_finite"] += 1
                    continue
                if any(v < 0.0 or v > 1.0 for v in vals) or bw <= 0.0 or bh <= 0.0:
                    anomalies["out_of_bounds_01"] += 1
                    if len(bad_samples["out_of_bounds_01"]) < 5:
                        bad_samples["out_of_bounds_01"].append(f"{split}/{lbl_path.name}: {ln}")
                if (xc - bw / 2 < -1e-4) or (xc + bw / 2 > 1 + 1e-4) or (yc - bh / 2 < -1e-4) or (yc + bh / 2 > 1 + 1e-4):
                    anomalies["box_exceeds_edge"] += 1
                if bw * bh < 0.0005:
                    tiny_boxes += 1

                sig = (cid, round(xc, 4), round(yc, 4), round(bw, 4), round(bh, 4))
                if sig in seen_boxes:
                    has_dup_box = True
                    anomalies["dup_exact_box"] += 1
                seen_boxes.add(sig)

                box_counts[cid] += 1
                classes_in_img.add(cid)
                n_boxes += 1

        if has_dup_box:
            dup_boxes_imgs += 1
        for cid in classes_in_img:
            img_counts_total[cid] += 1
            img_counts_split[split][cid] += 1

        stem = img_path.stem
        prefix = re.split(r"_(?:jpg|jpeg|png)\.rf\.", stem)[0]
        records.append({
            "split": split,
            "name": img_path.name,
            "prefix": prefix,
            "sha256": sha,
            "w": w,
            "h": h,
            "n_boxes": n_boxes,
            "classes": sorted(classes_in_img),
        })

print(f"\nTotal valid images: {len(records)} | Corrupt: {len(corrupt_images)}")
print("Missing labels:", dict(missing_labels))
print("Empty labels:", dict(empty_labels))
print("Anomalies:", dict(anomalies))
print(f"Tiny boxes (area < 0.05%): {tiny_boxes} | Images with exact dup box: {dup_boxes_imgs}")
for k, v in bad_samples.items():
    print(f"  Samples [{k}]:", v)

if sizes:
    ws, hs = zip(*sizes)
    print(f"Image size W: min={min(ws)}, median={int(np.median(ws))}, max={max(ws)}")
    print(f"Image size H: min={min(hs)}, median={int(np.median(hs))}, max={max(hs)}")
    print("Top-5 resolutions:", Counter(sizes).most_common(5))

print("\n=== CLASS DISTRIBUTION (all 25) ===")
print(f"{'ID':>2s} {'Class':20s} {'Boxes':>6s} {'Imgs':>5s} {'Train':>5s} {'Valid':>5s} {'Test':>5s}")
for cid, cname in enumerate(names):
    print(f"{cid:2d} {cname:20s} {box_counts[cid]:6d} {img_counts_total[cid]:5d} "
          f"{img_counts_split['train'][cid]:5d} {img_counts_split['valid'][cid]:5d} {img_counts_split['test'][cid]:5d}")

by_sha = defaultdict(list)
for r in records:
    by_sha[r["sha256"]].append(r)
sha_dups = [grp for grp in by_sha.values() if len(grp) > 1]
sha_cross = [grp for grp in sha_dups if len({r["split"] for r in grp}) > 1]
print(f"\nExact SHA-256 duplicate groups: {len(sha_dups)} (cross-split: {len(sha_cross)})")
for grp in sha_dups[:5]:
    print("  DUP:", [(r["split"], r["name"]) for r in grp])

dh_mat = np.asarray(dhashes, dtype=np.float32)
pm = 2.0 * dh_mat - 1.0
dist_mat = np.rint((64.0 - (pm @ pm.T)) / 2.0).astype(int)
near_6, near_6_cross = 0, 0
near_10, near_10_cross = 0, 0
sample_near = []
n = len(records)
for i in range(n):
    for j in range(i + 1, n):
        d = dist_mat[i, j]
        if d <= 10:
            near_10 += 1
            cross = records[i]["split"] != records[j]["split"]
            if cross:
                near_10_cross += 1
            if d <= 6:
                near_6 += 1
                if cross:
                    near_6_cross += 1
                if len(sample_near) < 8:
                    sample_near.append((int(d), records[i]["split"], records[i]["prefix"], records[j]["split"], records[j]["prefix"]))
print(f"Near-dup dHash<=6 pairs: {near_6} (cross-split: {near_6_cross})")
print(f"Near-dup dHash<=10 pairs: {near_10} (cross-split: {near_10_cross})")
for item in sample_near:
    print("  NEAR:", item)

by_pref = defaultdict(list)
for r in records:
    by_pref[r["prefix"]].append(r)
pref_dups = [g for g in by_pref.values() if len(g) > 1]
print(f"\nDuplicate filename prefixes: {len(pref_dups)}")
print("\nSample 15 filename prefixes:")
for r in records[:15]:
    print(f"  [{r['split']}] {r['name']} -> {r['prefix']}")

tok_counts = Counter(re.split(r"[-_.\s]+", r["prefix"])[0].lower() for r in records)
print("\nTop-15 first tokens in filenames:", tok_counts.most_common(15))
