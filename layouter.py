import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# ═══════════════════════════════════════════════════════════════
# STEP 1 — Detect all rectangles (kernel=15, deduplicated)
# ═══════════════════════════════════════════════════════════════
MIN_BOX_W   = 30    # ← raised from 15: ignore thin slivers
MIN_BOX_H   = 20    # ← raised from 10: ignore thin slivers
MIN_BOX_AREA = 800  # ← new: minimum pixel area to keep a box

def detect_rectangles(image_path):
    img  = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    img_h, img_w = img.shape[:2]
    seen  = set()
    boxes = []

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
    h_lines  = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, h_kernel)
    v_lines  = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, v_kernel)
    grid     = cv2.add(h_lines, v_lines)

    contours, _ = cv2.findContours(grid, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # ── Noise gate: too small in any dimension or area ────
        if w < MIN_BOX_W or h < MIN_BOX_H:
            continue
        if w * h < MIN_BOX_AREA:
            continue
        # Skip outer border
        if x <= 5 and y <= 5 and w >= img_w - 10 and h >= img_h - 10:
            continue
        key = (x, y, w, h)
        if key not in seen:
            seen.add(key)
            boxes.append(key)

    # Deduplicate near-identical boxes (within 6 px)
    keep = [True] * len(boxes)
    for i in range(len(boxes)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(boxes)):
            if not keep[j]:
                continue
            if all(abs(boxes[i][k] - boxes[j][k]) <= 6 for k in range(4)):
                keep[j] = False
    boxes = [b for i, b in enumerate(boxes) if keep[i]]

    print(f"  Detected {len(boxes)} unique rectangles")
    return img, boxes


# ═══════════════════════════════════════════════════════════════
# STEP 2 — Group all boxes by X coordinate
# ═══════════════════════════════════════════════════════════════
def group_by_x(boxes, x_tol=10):
    x_groups = []
    for idx, (x, y, w, h) in enumerate(boxes):
        placed = False
        for grp in x_groups:
            if abs(x - grp['x']) <= x_tol:
                grp['indices'].append(idx)
                placed = True
                break
        if not placed:
            x_groups.append({'x': x, 'indices': [idx]})
    x_groups.sort(key=lambda g: g['x'])
    return x_groups


# ═══════════════════════════════════════════════════════════════
# STEP 3 — Find all boxes inside x→x+w of a parent box
# ═══════════════════════════════════════════════════════════════
def find_boxes_in_range(boxes, x_start, x_end, parent_idx, x_tol=10):
    result = []
    px, py, pw, ph = boxes[parent_idx]
    for idx, (x, y, w, h) in enumerate(boxes):
        if idx == parent_idx:
            continue
        if (x >= x_start - x_tol and
                (x + w) <= (x_end + x_tol) and
                h < ph):
            result.append(idx)
    return result


# ═══════════════════════════════════════════════════════════════
# STEP 4 — Cluster boxes by same H and W (at same X)
# ═══════════════════════════════════════════════════════════════
def cluster_by_hw(boxes, indices, x_tol=10, hw_tol=0.10):
    if not indices:
        return []

    x_subgroups = []
    for idx in sorted(indices, key=lambda i: boxes[i][0]):
        placed = False
        for grp in x_subgroups:
            if abs(boxes[idx][0] - boxes[grp[0]][0]) <= x_tol:
                grp.append(idx)
                placed = True
                break
        if not placed:
            x_subgroups.append([idx])

    final_clusters = []
    for xgrp in x_subgroups:
        used = [False] * len(xgrp)
        for i, idx_i in enumerate(xgrp):
            if used[i]:
                continue
            wi, hi = boxes[idx_i][2], boxes[idx_i][3]
            cluster = [idx_i]
            used[i] = True
            for j, idx_j in enumerate(xgrp):
                if used[j] or i == j:
                    continue
                wj, hj = boxes[idx_j][2], boxes[idx_j][3]
                if (abs(hi - hj) / max(hi, 1) <= hw_tol and
                        abs(wi - wj) / max(wi, 1) <= hw_tol):
                    cluster.append(idx_j)
                    used[j] = True
            final_clusters.append(cluster)

    return final_clusters


# ═══════════════════════════════════════════════════════════════
# STEP 5 — Concatenate vertically and save
# ═══════════════════════════════════════════════════════════════
MIN_CONCAT_H = 60   # ← new: skip concatenation if total height < this
MIN_CONCAT_W = 40   # ← new: skip concatenation if width < this

def save_concat(img_clean, boxes, cluster_indices, out_path):
    sorted_idx = sorted(cluster_indices, key=lambda i: boxes[i][1])
    crops = []
    for i in sorted_idx:
        x, y, w, h = boxes[i]
        crop = img_clean[y:y+h, x:x+w]
        if crop.size > 0:
            crops.append(crop)
    if not crops:
        return None

    max_w = max(c.shape[1] for c in crops)

    # ── Noise gate: result would be too narrow ────────────────
    if max_w < MIN_CONCAT_W:
        return None

    padded = []
    for c in crops:
        if c.shape[1] < max_w:
            pad = np.ones((c.shape[0], max_w - c.shape[1], 3), dtype=np.uint8) * 255
            c   = np.hstack([c, pad])
        padded.append(c)

    result = np.vstack(padded)

    # ── Noise gate: result is too short to be meaningful ──────
    if result.shape[0] < MIN_CONCAT_H:
        return None

    cv2.imwrite(out_path, result)
    return result


# ═══════════════════════════════════════════════════════════════
# FULL PIPELINE
# ═══════════════════════════════════════════════════════════════
MIN_CLUSTER_SIZE   = 2   # ← new: skip clusters with fewer boxes than this
MIN_L1_GROUP_BOXES = 2   # ← new: skip Level-1 groups that are just 1 lone box

def process_table(image_path, table_name, base_out, x_tol=10, hw_tol=0.10):
    print(f"\n{'='*60}")
    print(f"  Table: {table_name}")
    print(f"{'='*60}")
    os.makedirs(base_out, exist_ok=True)

    img, boxes = detect_rectangles(image_path)
    img_clean  = cv2.imread(image_path)
    if not boxes:
        print("  No rectangles found.")
        return

    # ── STEP 2: Group all boxes by X → Level-1 columns ───────
    x_groups = group_by_x(boxes, x_tol=x_tol)
    print(f"  Level-1 X groups: {len(x_groups)}")

    img_ann = img_clean.copy()
    colors  = [
        (220, 20,  60), (0, 180,   0), (0,   0, 220), (210, 120,   0),
        (120,  0, 210), (0, 190, 190), (190,  0, 120), (100, 100, 240),
        (240, 120,  0), (0, 240, 120), (120,  0, 240), (240,   0, 120),
    ]
    for idx, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(img_ann, (x, y), (x+w, y+h), (180, 180, 180), 1)
        cv2.putText(img_ann, f"[{idx}]", (x+2, y+13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (80, 80, 80), 1)

    ann_dir    = os.path.join(base_out, "00_annotated")
    concat_dir = os.path.join(base_out, "concatenated")
    os.makedirs(ann_dir, exist_ok=True)
    os.makedirs(concat_dir, exist_ok=True)

    all_results = []

    # ── STEP 3+4+5: Process each Level-1 X group ─────────────
    for grp_i, grp in enumerate(x_groups):
        grp_x       = grp['x']
        grp_indices = grp['indices']
        color       = colors[grp_i % len(colors)]

        boundary_idx = max(grp_indices, key=lambda i: boxes[i][2] * boxes[i][3])
        bx, by, bw, bh = boxes[boundary_idx]

        print(f"\n  L1 Group {grp_i+1}: x≈{grp_x} | "
              f"{len(grp_indices)} boxes | boundary [{boundary_idx}] "
              f"x={bx} y={by} w={bw} h={bh}")

        grp_dir = os.path.join(base_out, "01_columns",
                               f"col{grp_i+1:02d}_x{grp_x}")
        os.makedirs(grp_dir, exist_ok=True)

        for bi, idx in enumerate(sorted(grp_indices, key=lambda i: boxes[i][1])):
            x, y, w, h = boxes[idx]
            cv2.imwrite(os.path.join(grp_dir, f"L1_box{bi+1:02d}_{idx}.png"),
                        img_clean[y:y+h, x:x+w])
            cv2.rectangle(img_ann, (x, y), (x+w, y+h), color, 2)
            cv2.putText(img_ann, f"L1-G{grp_i+1}",
                        (x+2, y+18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        # ── Noise gate: only concatenate L1 groups with enough boxes ──
        if len(grp_indices) >= MIN_L1_GROUP_BOXES:
            res = save_concat(img_clean, boxes, grp_indices,
                              os.path.join(concat_dir,
                                           f"col{grp_i+1:02d}_L1_concatenated.png"))
            if res is not None:
                all_results.append((f"L1-Col{grp_i+1}_x{grp_x}", res))
        else:
            print(f"    Skipping L1 concat — only {len(grp_indices)} box(es)")

        # ── STEP 3: Find all boxes inside x→x+w of boundary ──
        inner_indices = find_boxes_in_range(
            boxes, bx, bx + bw, boundary_idx, x_tol=x_tol
        )
        inner_indices = [i for i in inner_indices if i not in grp_indices]
        print(f"    Inner boxes (x={bx}→{bx+bw}): {len(inner_indices)}")
        if not inner_indices:
            continue

        # ── STEP 4: Cluster inner boxes by same H and W ───────
        clusters = cluster_by_hw(boxes, inner_indices,
                                  x_tol=x_tol, hw_tol=hw_tol)
        print(f"    Clusters found: {len(clusters)}")

        inner_dir = os.path.join(grp_dir, "L2_inner_clusters")
        os.makedirs(inner_dir, exist_ok=True)

        for ci, cluster in enumerate(clusters):
            # ── Noise gate: skip single-box or micro clusters ──
            if len(cluster) < MIN_CLUSTER_SIZE:
                print(f"      Cluster {ci+1}: skipped (only {len(cluster)} box)")
                continue

            rep = boxes[sorted(cluster, key=lambda i: boxes[i][1])[0]]
            rx, ry, rw, rh = rep
            label = f"cls{ci+1:02d}_x{rx}_h{rh}_w{rw}_n{len(cluster)}"
            print(f"      Cluster {ci+1}: {len(cluster)} boxes | "
                  f"x={rx} h={rh} w={rw}")

            for bi, idx in enumerate(sorted(cluster, key=lambda i: boxes[i][1])):
                x, y, w, h = boxes[idx]
                cv2.imwrite(
                    os.path.join(inner_dir, f"{label}_box{bi+1:02d}.png"),
                    img_clean[y:y+h, x:x+w]
                )

            concat_path = os.path.join(inner_dir, f"{label}_concat.png")
            res = save_concat(img_clean, boxes, cluster, concat_path)
            if res is not None:
                all_results.append((f"L2-G{grp_i+1}-C{ci+1}", res))
                print(f"      Saved → {concat_path}")
            else:
                print(f"      Cluster {ci+1}: concat skipped (too small)")

    # ── Save annotated overview ───────────────────────────────
    cv2.imwrite(os.path.join(ann_dir, f"annotated_{table_name}.png"), img_ann)
    plt.figure(figsize=(16, 10))
    plt.imshow(cv2.cvtColor(img_ann, cv2.COLOR_BGR2RGB))
    plt.title(f"{table_name} — All detected boxes (Level-1 groups colored)", fontsize=11)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(ann_dir, f"overview_{table_name}.png"), dpi=150)
    plt.show()

    if all_results:
        cols = 4
        rows = (len(all_results) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 4))
        axes = np.array(axes).flatten()
        for ax in axes:
            ax.axis("off")
        for pi, (lbl, cimg) in enumerate(all_results):
            axes[pi].imshow(cv2.cvtColor(cimg, cv2.COLOR_BGR2RGB))
            axes[pi].set_title(lbl, fontsize=6)
            axes[pi].axis("off")
        plt.suptitle(f"{table_name} — All Clusters", fontsize=13)
        plt.tight_layout()
        gpath = os.path.join(base_out, f"grid_{table_name}.png")
        plt.savefig(gpath, dpi=150)
        plt.show()
        print(f"\n  Grid → {gpath}")

    print(f"\n  Done: {base_out}/")
    print(f"  ├── 00_annotated/")
    print(f"  ├── 01_columns/")
    print(f"  │   ├── col01_x.../")
    print(f"  │   │   ├── L1_box01.png")
    print(f"  │   │   └── L2_inner_clusters/")
    print(f"  │   │       ├── cls01_..._concat.png")
    print(f"  │   │       └── cls01_..._box01.png")
    print(f"  └── grid_{table_name}.png")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
img       = cv2.imread("test_1.png")
img_clean = cv2.imread("test_1.png")
gray      = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
img_h, img_w = img_clean.shape[:2]
_, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
h_lines  = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, h_kernel)
v_lines  = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, v_kernel)
grid     = cv2.add(h_lines, v_lines)

contours, _ = cv2.findContours(grid, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
seen, all_boxes = set(), []
for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)
    # ── Noise gate: same stricter thresholds as detect_rectangles ──
    if w < MIN_BOX_W or h < MIN_BOX_H or w * h < MIN_BOX_AREA:
        continue
    if not (x <= 5 and y <= 5 and w >= img_w - 10 and h >= img_h - 10):
        key = (x, y, w, h, w * h)
        if key not in seen:
            seen.add(key)
            all_boxes.append(key)

# Deduplicate
keep = [True] * len(all_boxes)
for i in range(len(all_boxes)):
    if not keep[i]:
        continue
    for j in range(i + 1, len(all_boxes)):
        if not keep[j]:
            continue
        if all(abs(all_boxes[i][k] - all_boxes[j][k]) <= 6 for k in range(4)):
            keep[j] = False
all_boxes = [b for i, b in enumerate(all_boxes) if keep[i]]
all_boxes.sort(key=lambda b: b[4], reverse=True)

if len(all_boxes) >= 2:
    mains = sorted(all_boxes[:2], key=lambda b: b[1])
    for idx, (x, y, w, h, area) in enumerate(mains):
        label = f"LOT-{idx+2}"
        path  = f"cluster_{label}.png"
        cv2.imwrite(path, img_clean[y:y+h, x:x+w])
        print(f"Saved table: {path} | {w}x{h}")
        process_table(path, label, f"output_{label}", x_tol=10, hw_tol=0.10)
else:
    print("Could not find 2 distinct table regions.")