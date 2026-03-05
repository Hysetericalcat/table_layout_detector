"""
Table Structure Extractor using OpenCV
=======================================
Phase 1: Image Preprocessing + Rectangle Detection
Phase 2: Hierarchical Table Structure Extraction (per table)
Phase 3: Crop & Stitch Export
         - Per level-1 box  → dedicated folder
         - Single leaf box  → saved as individual crop
         - Subarray of boxes → stitched into one image (vertically)
"""

import cv2
import numpy as np
import json
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1 — Preprocessing & Detection
# ─────────────────────────────────────────────────────────────────────────────

def load_and_grayscale(image_path: str):
    """Step 1: Load image and convert to grayscale."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, gray


def invert_image(gray: np.ndarray) -> np.ndarray:
    """Step 2: Invert the grayscale image."""
    return cv2.bitwise_not(gray)


def horizontal_masking(inverted: np.ndarray, scale: int = 40) -> np.ndarray:
    """
    Step 3: Detect horizontal lines.
    `scale` controls minimum line length relative to image width.
    """
    width = inverted.shape[1]
    h_len = max(width // scale, 10)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    h_mask = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, kernel, iterations=2)
    return h_mask


def vertical_masking(inverted: np.ndarray, scale: int = 40) -> np.ndarray:
    """
    Step 4: Detect vertical lines.
    `scale` controls minimum line length relative to image height.
    """
    height = inverted.shape[0]
    v_len = max(height // scale, 10)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    v_mask = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, kernel, iterations=2)
    return v_mask


def extract_contours(h_mask: np.ndarray, v_mask: np.ndarray):
    """
    Step 5: Combine horizontal + vertical masks and extract contours.
    Returns (contours, combined_mask).
    """
    combined = cv2.add(h_mask, v_mask)
    # Small dilation to close gaps at line intersections
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    combined = cv2.dilate(combined, kernel, iterations=1)
    contours, _ = cv2.findContours(combined, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    return contours, combined


def get_all_rectangles(
    contours,
    min_area: int = 500,
    min_w: int = 20,
    min_h: int = 10,
) -> list[tuple]:
    """
    Step 6: Convert contours → bounding rectangles (x, y, w, h).

    Noise filters applied in order:
      1. min_w   – drop anything narrower  than `min_w`  pixels
      2. min_h   – drop anything shorter   than `min_h`  pixels
      3. min_area– drop anything with area below `min_area` px²
      4. dedup   – collapse near-identical rectangles (±5 px)
    """
    rects = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < min_w:
            continue          # too narrow  → noise
        if h < min_h:
            continue          # too short   → noise
        if w * h < min_area:
            continue          # too small   → noise
        rects.append((x, y, w, h))

    rects = _deduplicate_rects(rects, tol=5)
    return rects


def _deduplicate_rects(rects: list, tol: int = 5) -> list:
    """Remove near-duplicate rectangles."""
    unique = []
    for r in rects:
        is_dup = False
        for u in unique:
            if (abs(r[0] - u[0]) <= tol and abs(r[1] - u[1]) <= tol and
                    abs(r[2] - u[2]) <= tol and abs(r[3] - u[3]) <= tol):
                is_dup = True
                break
        if not is_dup:
            unique.append(r)
    return unique


def get_n_biggest_rectangles(rects: list, n_tables: int) -> list:
    """Step 7: Return the n largest rectangles by area."""
    return sorted(rects, key=lambda r: r[2] * r[3], reverse=True)[:n_tables]


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2 — Hierarchical Structure Extraction
# ─────────────────────────────────────────────────────────────────────────────

def _approx_eq(a: int, b: int, tol: int) -> bool:
    return abs(a - b) <= tol


def _rects_inside_table(all_rects: list, table: tuple, tol: int = 3) -> list:
    """Return all rectangles geometrically inside `table`."""
    tx, ty, tw, th = table
    return [
        r for r in all_rects
        if r[0] >= tx - tol
        and r[1] >= ty - tol
        and r[0] + r[2] <= tx + tw + tol
        and r[1] + r[3] <= ty + th + tol
    ]


def _group_by_y(rects: list, tol: int) -> list[list]:
    """
    Group rectangles into rows by approximate y-coordinate.
    Returns list of rows sorted by y (ascending = top to bottom).
    """
    if not rects:
        return []

    sorted_rects = sorted(rects, key=lambda r: r[1])
    rows = []
    current_row = [sorted_rects[0]]

    for r in sorted_rects[1:]:
        if _approx_eq(r[1], current_row[0][1], tol):
            current_row.append(r)
        else:
            rows.append(sorted(current_row, key=lambda r: r[0]))  # sort row left→right
            current_row = [r]
    rows.append(sorted(current_row, key=lambda r: r[0]))

    return rows


def _group_by_x(rects: list, tol: int) -> list[list]:
    """
    Group rectangles into columns by approximate x-coordinate.
    Returns list of column-groups sorted by x (ascending = left→right).
    """
    if not rects:
        return []

    sorted_rects = sorted(rects, key=lambda r: r[0])
    cols = []
    current_col = [sorted_rects[0]]

    for r in sorted_rects[1:]:
        if _approx_eq(r[0], current_col[0][0], tol):
            current_col.append(r)
        else:
            cols.append(current_col)
            current_col = [r]
    cols.append(current_col)

    return cols


def _filter_within_x_range(rects: list, x_start: int, x_end: int, tol: int) -> list:
    """Keep only rectangles whose x-span falls within [x_start, x_end]."""
    return [
        r for r in rects
        if r[0] >= x_start - tol and r[0] + r[2] <= x_end + tol
    ]


def _filter_below_y(rects: list, y_ref: int, tol: int) -> list:
    """Keep only rectangles strictly below y_ref."""
    return [r for r in rects if r[1] > y_ref + tol]


def _similar_w(r1: tuple, r2: tuple, pct: float = 0.25) -> bool:
    """Return True if r1 and r2 have approximately the same width."""
    w_tol = max(r1[2], r2[2]) * pct
    return abs(r1[2] - r2[2]) <= w_tol


# ─────────────────────────────────────────────────────────────────────────────
# Core recursive builder
# ─────────────────────────────────────────────────────────────────────────────

def _build_cluster_hierarchy(cluster: list, coord_tol: int, wh_pct: float) -> list:
    """
    Recursively build a hierarchical list from a cluster of rectangles.

    Each element of the returned list is either:
      - (x, y, w, h)                  → single leaf box
      - { "box": (x,y,w,h), "children": [...] }  → box with sub-hierarchy

    Logic per y-level:
      * n_boxes == 1  → store directly
      * n_boxes  > 1  → for each unique x-column:
            collect boxes below it with similar w×h → recurse
    """
    if not cluster:
        return []

    rows = _group_by_y(cluster, coord_tol)
    result = []
    processed_ids = set()          # track rect ids to avoid double-processing

    for row in rows:
        # Unique x-columns in this row
        x_cols = _group_by_x(row, coord_tol)
        n_boxes = len(x_cols)

        if n_boxes == 1:
            # ── Single box at this y ──────────────────────────────────────
            box = x_cols[0][0]   # representative (first in column group)
            bid = id(box) if box in cluster else box
            if box not in processed_ids:
                result.append(box)
                processed_ids.add(box)

        else:
            # ── Multiple boxes at this y ──────────────────────────────────
            for col_group in x_cols:
                box = col_group[0]   # representative for this x-column
                if box in processed_ids:
                    continue
                processed_ids.add(box)

                bx, by, bw, bh = box

                # Cluster boxes below `box` within its x-range AND similar w×h
                sub_cluster = [
                    r for r in cluster
                    if r not in processed_ids
                    and r[1] > by + coord_tol                     # below box
                    and r[0] >= bx - coord_tol                    # within x range
                    and r[0] + r[2] <= bx + bw + coord_tol       # within x range
                    and _similar_w(box, r, wh_pct)                # similar width
                ]

                children = _build_cluster_hierarchy(sub_cluster, coord_tol, wh_pct)
                result.append({"box": box, "children": children})

    return result


def extract_table_structure(
    all_rects: list,
    table_rect: tuple,
    coord_tol: int = 6,
    wh_pct: float = 0.25
) -> dict:
    """
    Extract the full hierarchical cell structure of one table.

    Returns:
    {
      "table_rect": (x,y,w,h),
      "columns": [
        {
          "level1_box": (x,y,w,h),
          "children": [...]           ← recursive hierarchy
        },
        ...
      ]
    }
    """
    # Step 1: All rects inside this table
    inner = _rects_inside_table(all_rects, table_rect, tol=coord_tol)

    # Step 2: Sort by area descending, skip the largest (= table border)
    inner_sorted = sorted(inner, key=lambda r: r[2] * r[3], reverse=True)
    if len(inner_sorted) <= 1:
        return {"table_rect": table_rect, "columns": []}

    cells = inner_sorted[1:]   # drop the table outline itself

    # Step 3: Level-1 boxes — minimum y (closest to top)
    min_y = min(r[1] for r in cells)
    level1_boxes = [r for r in cells if _approx_eq(r[1], min_y, coord_tol)]
    level1_boxes = sorted(level1_boxes, key=lambda r: r[0])   # left → right

    # Step 4 & 5: Per level-1 box → cluster + build hierarchy
    columns = []
    for l1_box in level1_boxes:
        lx, ly, lw, lh = l1_box

        # All cells within the x-range of this level-1 box AND below it
        cluster = _filter_within_x_range(
            _filter_below_y(cells, ly, coord_tol),
            lx, lx + lw, coord_tol
        )

        hierarchy = _build_cluster_hierarchy(cluster, coord_tol, wh_pct)
        columns.append({
            "level1_box": l1_box,
            "children": hierarchy
        })

    return {"table_rect": table_rect, "columns": columns}


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3 — Crop & Stitch Export
# ─────────────────────────────────────────────────────────────────────────────

def _safe_crop(img: np.ndarray, rect: tuple, pad: int = 2) -> np.ndarray:
    """
    Crop `rect` (x, y, w, h) from `img` with an optional padding.
    Clamps to image boundaries so it never raises an index error.
    """
    x, y, w, h = rect
    ih, iw = img.shape[:2]
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, iw)
    y2 = min(y + h + pad, ih)
    return img[y1:y2, x1:x2].copy()


def _stitch_vertical(crops: list[np.ndarray], gap: int = 4) -> np.ndarray:
    """
    Stack a list of BGR crops top-to-bottom.
    All crops are padded to the same width; a thin white separator is added
    between each crop so the stitch boundaries are visible.
    """
    if not crops:
        return np.ones((10, 10, 3), dtype=np.uint8) * 255

    target_w = max(c.shape[1] for c in crops)
    padded = []
    for c in crops:
        h, w = c.shape[:2]
        if w < target_w:
            # right-pad with white
            pad_img = np.ones((h, target_w - w, 3), dtype=np.uint8) * 255
            c = np.hstack([c, pad_img])
        padded.append(c)
        # white separator row
        padded.append(np.ones((gap, target_w, 3), dtype=np.uint8) * 255)

    padded.pop()   # remove trailing separator
    return np.vstack(padded)


def _stitch_horizontal(crops: list[np.ndarray], gap: int = 4) -> np.ndarray:
    """
    Stack a list of BGR crops left-to-right.
    All crops are padded to the same height.
    """
    if not crops:
        return np.ones((10, 10, 3), dtype=np.uint8) * 255

    target_h = max(c.shape[0] for c in crops)
    padded = []
    for c in crops:
        h, w = c.shape[:2]
        if h < target_h:
            pad_img = np.ones((target_h - h, w, 3), dtype=np.uint8) * 255
            c = np.vstack([c, pad_img])
        padded.append(c)
        padded.append(np.ones((target_h, gap, 3), dtype=np.uint8) * 255)

    padded.pop()
    return np.hstack(padded)


def _collect_all_rects_from_item(item) -> list:
    """
    Recursively collect every (x,y,w,h) tuple inside a hierarchy item.
    Used to stitch all descendants of a branching node together.
    """
    rects = []
    if isinstance(item, tuple):
        rects.append(item)
    elif isinstance(item, dict):
        rects.append(item["box"])
        for child in item.get("children", []):
            rects.extend(_collect_all_rects_from_item(child))
    return rects


def _stitch_item(img: np.ndarray, item, pad: int, gap: int) -> np.ndarray:
    """
    Produce the single final image for any hierarchy item:
      - leaf tuple          → just crop it
      - node with children  → collect ALL leaf descendants, stitch into one image
    Rows at the same y are stitched horizontally first, then stacked vertically.
    """
    all_rects = _collect_all_rects_from_item(item)
    all_rects_sorted = sorted(all_rects, key=lambda r: (r[1], r[0]))

    crops = [_safe_crop(img, r, pad) for r in all_rects_sorted]

    # Group into rows by approximate y-bucket
    row_groups: dict[int, list] = {}
    for r, c in zip(all_rects_sorted, crops):
        key = r[1] // max(1, r[3] // 2)
        row_groups.setdefault(key, []).append(c)

    rows_stitched = [_stitch_horizontal(row_crops, gap)
                     for row_crops in row_groups.values()]
    return _stitch_vertical(rows_stitched, gap)


def _export_level1_folder(
    img: np.ndarray,
    col_idx: int,
    level1_box: tuple,
    children: list,
    table_dir: Path,
    pad: int = 2,
    gap: int = 4,
) -> None:
    """
    Create one folder per level-1 box and populate it.

    Folder name:
        col_{col_idx:02d}_x{x}_y{y}/

    Contents:
        00_level1_header.jpg   ← the level-1 header cell cropped
        item_NNN.jpg           ← leaf   → individual crop of that single box
        item_NNN.jpg           ← node   → ONE stitched image of all its descendants
                                          (no individual child crops saved)
    """
    lx, ly, lw, lh = level1_box
    folder_name = f"col_{col_idx:02d}_x{lx}_y{ly}"
    folder = table_dir / folder_name
    folder.mkdir(parents=True, exist_ok=True)

    # ── 0) Level-1 header crop ────────────────────────────────────────────────
    header_crop = _safe_crop(img, level1_box, pad)
    cv2.imwrite(str(folder / "00_level1_header.jpg"), header_crop)

    # ── Walk top-level children only ──────────────────────────────────────────
    for item_idx, item in enumerate(children, start=1):
        # Always produce exactly ONE image per item regardless of depth
        stitched = _stitch_item(img, item, pad, gap)
        out_path  = folder / f"item_{item_idx:03d}.jpg"
        cv2.imwrite(str(out_path), stitched)

        n = len(_collect_all_rects_from_item(item))
        kind = "leaf" if isinstance(item, tuple) else f"stitched × {n}"
        print(f"      [{kind}]  {out_path.relative_to(table_dir.parent.parent)}")


def export_crops_and_stitches(
    result: dict,
    output_dir: str = "output",
    pad: int = 2,
    gap: int = 4,
) -> None:
    """
    Phase 3 entry point.

    Directory layout
    ────────────────
    output/
     ├── table_01/
     │    ├── col_01_x{x}_y{y}/
     │    │    ├── 00_level1_header.jpg
     │    │    ├── item_001_leaf.jpg
     │    │    ├── item_002_stitched.jpg   ← subarray stitched vertically
     │    │    └── ...
     │    └── col_02_x{x}_y{y}/
     │         └── ...
     └── table_02/
          └── ...

    Parameters
    ----------
    result     : dict returned by process_image()
    output_dir : root output directory
    pad        : pixel padding added around each crop
    gap        : pixel gap between stitched crops
    """
    root = Path(output_dir)
    img  = result["original_image"]

    print(f"\n{'='*60}")
    print(f" PHASE 3 — Crop & Stitch Export  →  {output_dir}/")
    print(f"{'='*60}")

    for t_idx, struct in enumerate(result["table_structures"], start=1):
        table_dir = root / f"table_{t_idx:02d}"
        table_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n  Table {t_idx}  →  {table_dir}")

        for c_idx, col in enumerate(struct["columns"], start=1):
            print(f"\n    Level-1 col {c_idx}: {col['level1_box']}")
            _export_level1_folder(
                img        = img,
                col_idx    = c_idx,
                level1_box = col["level1_box"],
                children   = col["children"],
                table_dir  = table_dir,
                pad        = pad,
                gap        = gap,
            )

    print(f"\n  Export complete.")


# ─────────────────────────────────────────────────────────────────────────────
# Serialisation helpers  (used by both public functions)
# ─────────────────────────────────────────────────────────────────────────────

def _rect_to_dict(r: tuple) -> dict:
    """(x, y, w, h)  →  {"x":…, "y":…, "w":…, "h":…}"""
    return {"x": r[0], "y": r[1], "w": r[2], "h": r[3]}


def _dict_to_rect(d: dict) -> tuple:
    """{"x":…, "y":…, "w":…, "h":…}  →  (x, y, w, h)"""
    return (d["x"], d["y"], d["w"], d["h"])


def _serialize_item(item) -> dict:
    """
    Recursively turn a hierarchy item into a JSON-safe dict.
      leaf tuple → {"type": "leaf", "box": {x,y,w,h}}
      node dict  → {"type": "node", "box": {x,y,w,h}, "children": [...]}
    """
    if isinstance(item, tuple):
        return {"type": "leaf", "box": _rect_to_dict(item)}
    elif isinstance(item, dict):
        return {
            "type"    : "node",
            "box"     : _rect_to_dict(item["box"]),
            "children": [_serialize_item(c) for c in item.get("children", [])],
        }
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC FUNCTION 1 — detect → build hierarchy → save & return JSON
# ─────────────────────────────────────────────────────────────────────────────

def extract_to_json(
    image_path : str,
    json_path  : str,
    n_tables   : int   = 1,
    min_area   : int   = 500,
    min_w      : int   = 20,
    min_h      : int   = 10,
    h_scale    : int   = 40,
    v_scale    : int   = 40,
    coord_tol  : int   = 6,
    wh_pct     : float = 0.25,
) -> list:
    """
    Phase 1 + 2 pipeline.
    Runs image preprocessing, detects rectangles, builds the full
    hierarchical table structure, writes it to `json_path`, and
    returns the parsed list so the caller can inspect it if needed.

    Parameters
    ----------
    image_path : path to the input image
    json_path  : where to write structure.json
    n_tables   : number of tables (biggest rectangles) to extract
    min_area   : minimum contour area  (px²) — noise filter
    min_w      : minimum contour width (px)  — noise filter
    min_h      : minimum contour height(px)  — noise filter
    h_scale    : horizontal line kernel  = image_width  // h_scale
    v_scale    : vertical   line kernel  = image_height // v_scale
    coord_tol  : pixel snap tolerance for y/x row-grouping
    wh_pct     : fractional tolerance for w×h similarity (0–1)

    Returns
    -------
    list  — the parsed JSON structure (same as json.loads of the saved file)
    """
    print(f"\n{'='*60}")
    print(f" [1/2] extract_to_json")
    print(f"       image  : {image_path}")
    print(f"       output : {json_path}")
    print(f"{'='*60}")

    # ── Preprocessing ─────────────────────────────────────────────
    img, gray       = load_and_grayscale(image_path)
    inverted        = invert_image(gray)
    h_mask          = horizontal_masking(inverted, h_scale)
    v_mask          = vertical_masking(inverted, v_scale)
    contours, _     = extract_contours(h_mask, v_mask)

    raw_count       = len(contours)
    all_rects       = get_all_rectangles(contours, min_area, min_w, min_h)
    table_rects     = get_n_biggest_rectangles(all_rects, n_tables)

    print(f" Contours found      : {raw_count}")
    print(f" After noise filter  : {len(all_rects)}  (removed {raw_count - len(all_rects)})")
    print(f" Tables selected     : {len(table_rects)}")

    # ── Build hierarchy ───────────────────────────────────────────
    output = []
    for t_idx, tr in enumerate(table_rects, start=1):
        print(f"\n  Table {t_idx}: {tr}")
        struct   = extract_table_structure(all_rects, tr, coord_tol, wh_pct)
        columns  = []
        for c_idx, col in enumerate(struct["columns"], start=1):
            columns.append({
                "col_index"  : c_idx,
                "level1_box" : _rect_to_dict(col["level1_box"]),
                "array"      : [_serialize_item(item) for item in col["children"]],
            })
            print(f"   col {c_idx}  level1={col['level1_box']}  "
                  f"children={len(col['children'])}")
        output.append({
            "table_index" : t_idx,
            "image_path"  : str(Path(image_path).resolve()),   # stored for Phase 2
            "table_rect"  : _rect_to_dict(tr),
            "columns"     : columns,
        })

    # ── Write JSON ────────────────────────────────────────────────
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(json.dumps(output, indent=2))
    print(f"\n JSON saved → {json_path}")

    return output


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC FUNCTION 2 — load JSON → crop & stitch every cell
# ─────────────────────────────────────────────────────────────────────────────

def _dict_to_rect(d: dict) -> tuple:
    """Inverse of _rect_to_dict: {x,y,w,h} → (x,y,w,h)."""
    return (d["x"], d["y"], d["w"], d["h"])


def _collect_rects_from_json_item(item: dict) -> list:
    """
    Recursively collect all leaf (x,y,w,h) tuples from a JSON hierarchy node.
    Works on the serialised format: {"type":"leaf"/"node", "box":{…}, "children":[…]}
    """
    rects = [_dict_to_rect(item["box"])]
    for child in item.get("children", []):
        rects.extend(_collect_rects_from_json_item(child))
    return rects


def _stitch_from_json_item(img: np.ndarray, item: dict,
                           pad: int, gap: int) -> np.ndarray:
    """
    Produce ONE image from a JSON hierarchy item:
      leaf → single crop
      node → all descendant rects stitched (rows horizontal, then stacked vertical)
    """
    all_rects = _collect_rects_from_json_item(item)
    all_rects_sorted = sorted(all_rects, key=lambda r: (r[1], r[0]))
    crops = [_safe_crop(img, r, pad) for r in all_rects_sorted]

    row_groups: dict[int, list] = {}
    for r, c in zip(all_rects_sorted, crops):
        key = r[1] // max(1, r[3] // 2)
        row_groups.setdefault(key, []).append(c)

    rows_stitched = [_stitch_horizontal(row_crops, gap)
                     for row_crops in row_groups.values()]
    return _stitch_vertical(rows_stitched, gap)


def crop_from_json(
    json_path  : str,
    output_dir : str,
    image_path : str  = None,   # optional override; falls back to path stored in JSON
    pad        : int  = 2,
    gap        : int  = 4,
) -> None:
    """
    Phase 3 — reads `json_path`, crops and stitches every cell, writes to disk.

    For each table → for each level-1 column:
      • creates  output_dir/table_NN/col_MM_xX_yY/
      • saves    00_level1_header.jpg  (the header cell)
      • saves    item_NNN.jpg          per array entry:
                   leaf  → individual crop of that single box
                   node  → ONE stitched image of all its descendants

    Parameters
    ----------
    json_path  : path to the structure.json produced by extract_to_json()
    output_dir : root folder for all cropped images
    image_path : override the source image (useful if you moved files);
                 if None the path stored inside the JSON is used
    pad        : pixel padding added around every crop
    gap        : pixel gap between stitched crops
    """
    print(f"\n{'='*60}")
    print(f" [2/2] crop_from_json")
    print(f"       json   : {json_path}")
    print(f"       output : {output_dir}")
    print(f"{'='*60}")

    structure = json.loads(Path(json_path).read_text())

    for table in structure:
        t_idx      = table["table_index"]
        src_image  = image_path or table.get("image_path")
        if not src_image:
            raise ValueError(f"No image_path for table {t_idx}. "
                             "Pass image_path= to crop_from_json().")

        img = cv2.imread(src_image)
        if img is None:
            raise FileNotFoundError(f"Image not found: {src_image}")

        table_dir = Path(output_dir) / f"table_{t_idx:02d}"
        table_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n  Table {t_idx}  ({src_image})")

        for col in table["columns"]:
            c_idx      = col["col_index"]
            l1_box     = _dict_to_rect(col["level1_box"])
            lx, ly, lw, lh = l1_box

            folder = table_dir / f"col_{c_idx:02d}_x{lx}_y{ly}"
            folder.mkdir(parents=True, exist_ok=True)

            # ── 0) Level-1 header ──────────────────────────────────────────
            header_crop = _safe_crop(img, l1_box, pad)
            cv2.imwrite(str(folder / "00_level1_header.jpg"), header_crop)

            print(f"    col {c_idx}  →  {folder.name}  "
                  f"({len(col['array'])} items)")

            # ── Walk array entries ─────────────────────────────────────────
            for item_idx, item in enumerate(col["array"], start=1):
                stitched  = _stitch_from_json_item(img, item, pad, gap)
                out_path  = folder / f"item_{item_idx:03d}.jpg"
                cv2.imwrite(str(out_path), stitched)

                n    = len(_collect_rects_from_json_item(item))
                kind = "leaf" if item["type"] == "leaf" else f"stitched ×{n}"
                print(f"      [{kind:>12}]  {out_path.name}")

    print(f"\n  Crop export complete  →  {output_dir}/")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import argparse

    # ── No CLI args → use hardcoded constants ─────────────────────────────────
    if len(sys.argv) == 1:

        # ✏️  Edit these, then run:  python3 cropper.py
        IMAGE_PATH = "test_1.png"
        N_TABLES   = 1
        OUTPUT_DIR = "output"
        JSON_PATH  = f"{OUTPUT_DIR}/structure.json"

        # Step 1 — detect + build hierarchy + save JSON
        extract_to_json(
            image_path = IMAGE_PATH,
            json_path  = JSON_PATH,
            n_tables   = N_TABLES,
        )

        # Step 2 — crop & stitch from that JSON
        crop_from_json(
            json_path  = JSON_PATH,
            output_dir = OUTPUT_DIR,
        )

    # ── CLI mode ──────────────────────────────────────────────────────────────
    else:
        parser = argparse.ArgumentParser(description="Table Structure Extractor")
        parser.add_argument("image",          type=str,                    help="Path to input image")
        parser.add_argument("--n_tables",     type=int,   default=1,       help="Number of tables to detect")
        parser.add_argument("--min_area",     type=int,   default=500,     help="Min contour area (px²)  — noise filter")
        parser.add_argument("--min_w",        type=int,   default=20,      help="Min contour width  (px) — noise filter")
        parser.add_argument("--min_h",        type=int,   default=10,      help="Min contour height (px) — noise filter")
        parser.add_argument("--h_scale",      type=int,   default=40,      help="Horizontal line kernel scale")
        parser.add_argument("--v_scale",      type=int,   default=40,      help="Vertical line kernel scale")
        parser.add_argument("--coord_tol",    type=int,   default=6,       help="Coordinate grouping tolerance (px)")
        parser.add_argument("--wh_pct",       type=float, default=0.25,    help="w×h similarity tolerance (0–1)")
        parser.add_argument("--output_dir",   type=str,   default="output",help="Root output directory")
        parser.add_argument("--json_path",    type=str,   default=None,    help="Override JSON save path (default: output_dir/structure.json)")
        parser.add_argument("--pad",          type=int,   default=2,       help="Pixel padding around each crop")
        parser.add_argument("--gap",          type=int,   default=4,       help="Pixel gap between stitched crops")
        parser.add_argument("--json_only",    action="store_true",          help="Run Step 1 only (no cropping)")
        parser.add_argument("--crop_only",    action="store_true",          help="Run Step 2 only (needs --json_path)")
        args = parser.parse_args()

        json_path = args.json_path or f"{args.output_dir}/structure.json"

        if not args.crop_only:
            extract_to_json(
                image_path = args.image,
                json_path  = json_path,
                n_tables   = args.n_tables,
                min_area   = args.min_area,
                min_w      = args.min_w,
                min_h      = args.min_h,
                h_scale    = args.h_scale,
                v_scale    = args.v_scale,
                coord_tol  = args.coord_tol,
                wh_pct     = args.wh_pct,
            )

        if not args.json_only:
            crop_from_json(
                json_path  = json_path,
                output_dir = args.output_dir,
                pad        = args.pad,
                gap        = args.gap,
            )