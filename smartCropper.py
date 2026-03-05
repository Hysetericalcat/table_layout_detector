"""
Table Structure Extractor v2
==============================
Phase 1 : Preprocessing → grayscale, invert, h-mask, v-mask, grid, contours, rectangles
Phase 2 : Table Extraction → n biggest rectangles, each cropped
Phase 3 : Level-based hierarchy per cropped table:

    STEP 1 — Group all boxes by unique y-band → assign level numbers
             level_map = { 1: [boxes sorted by x], 2: [...], ... }

    STEP 2 — For each level-1 box, build its array by walking DOWN:

        current_level = 2
        while levels remain:
            find boxes in level[current_level] that lie within x→x+w of level-1 box

            if 0 boxes  → current_level += 1, continue

            if 1 box    → append {x,y,w,h} directly to level-1 array
                          current_level += 1

            if >1 boxes → for each box, build a sub-array:
                              sub = [{x,y,w,h} of box]
                              walk DOWN from next level, find box with same x & same w
                              append each match to sub, keep going until no match
                          append all sub-arrays to level-1 array
                          resume from the level where columns ran dry

Two public functions
─────────────────────
  extract_to_json(image_path, json_path, ...)  →  runs all phases, writes JSON
  crop_from_json(json_path, output_dir, ...)   →  crops & stitches from JSON
"""

import cv2
import numpy as np
import json
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1 — Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def _load_and_grayscale(path: str):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    return img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _invert(gray):
    return cv2.bitwise_not(gray)


def _h_mask(inv, scale=40):
    k = max(inv.shape[1] // scale, 10)
    return cv2.morphologyEx(inv, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)),
                            iterations=2)


def _v_mask(inv, scale=40):
    k = max(inv.shape[0] // scale, 10)
    return cv2.morphologyEx(inv, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)),
                            iterations=2)


def _grid(hm, vm):
    combined = cv2.add(hm, vm)
    return cv2.dilate(combined,
                      cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
                      iterations=1)


def _dedupe(rects, tol=5):
    unique = []
    for r in rects:
        if not any(abs(r[0]-u[0])<=tol and abs(r[1]-u[1])<=tol and
                   abs(r[2]-u[2])<=tol and abs(r[3]-u[3])<=tol for u in unique):
            unique.append(r)
    return unique


def _detect_rects(img, min_area=500, min_w=20, min_h=10, h_scale=40, v_scale=40):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    inv  = _invert(gray)
    g    = _grid(_h_mask(inv, h_scale), _v_mask(inv, v_scale))
    cnts, _ = cv2.findContours(g, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w >= min_w and h >= min_h and w*h >= min_area:
            rects.append((x, y, w, h))
    return _dedupe(rects)


def _safe_crop(img, rect, pad=2):
    x, y, w, h = rect
    ih, iw = img.shape[:2]
    return img[max(y-pad,0):min(y+h+pad,ih),
               max(x-pad,0):min(x+w+pad,iw)].copy()


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2 — Table Extraction
# ─────────────────────────────────────────────────────────────────────────────

def _n_biggest(rects, n):
    return sorted(rects, key=lambda r: r[2]*r[3], reverse=True)[:n]


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3 — Level-based hierarchy
# ─────────────────────────────────────────────────────────────────────────────

def _approx(a, b, tol):
    return abs(a - b) <= tol


# ── STEP 1: build level_map ───────────────────────────────────────────────────

def _build_level_map(cells: list, tol: int) -> dict:
    """
    Group cells into y-bands, assign level 1,2,3...
    Returns { level_int : [boxes sorted by x ascending] }
    """
    if not cells:
        return {}

    sorted_cells = sorted(cells, key=lambda r: r[1])
    bands = []

    for r in sorted_cells:
        if bands and _approx(r[1], bands[-1][0][1], tol):
            bands[-1].append(r)
        else:
            bands.append([r])

    return {
        i: sorted(band, key=lambda r: r[0])
        for i, band in enumerate(bands, start=1)
    }


# ── STEP 2: per-level-1-box array builder ────────────────────────────────────

def _in_x_range(boxes: list, x: int, xw: int, tol: int) -> list:
    """Boxes whose full width falls within [x, xw]."""
    return [r for r in boxes
            if r[0] >= x - tol and r[0] + r[2] <= xw + tol]


def _follow_same_column(box: tuple, level_map: dict,
                        from_level: int, tol: int) -> tuple:
    """
    Starting at `from_level`, walk DOWN finding boxes with
    same x AND same w as `box` (approx).

    Returns (items_list, resume_level) where resume_level is the
    first level where no column-match was found.
    """
    bx, _, bw, _ = box
    items = []
    lvl   = from_level
    max_l = max(level_map.keys())

    while lvl <= max_l:
        matches = [r for r in level_map.get(lvl, [])
                   if _approx(r[0], bx, tol)
                   and _approx(r[2], bw, tol * 2)]
        if matches:
            items.append(_b(matches[0]))
            lvl += 1
        else:
            break

    return items, lvl


def _build_column_array(l1: tuple, level_map: dict, tol: int) -> list:
    """
    Build the full array for one level-1 box.

    Returns a list where each element is either:
      {x,y,w,h}          — single box  (1 box found in range)
      [{x,y,w,h}, ...]   — sub-array   (>1 boxes found → column per box)
    """
    lx, _, lw, _ = l1
    result = []
    max_l  = max(level_map.keys())
    lvl    = 2              # level-1 is the header; start scanning from 2

    while lvl <= max_l:
        candidates = _in_x_range(level_map.get(lvl, []), lx, lx + lw, tol)

        if not candidates:
            lvl += 1
            continue

        if len(candidates) == 1:
            # ── 1 box → append directly ──────────────────────────────────
            result.append(_b(candidates[0]))
            lvl += 1

        else:
            # ── >1 boxes → one sub-array per box ─────────────────────────
            resume = lvl + 1        # furthest level reached across all columns

            for box in candidates:
                sub_items, ended = _follow_same_column(box, level_map, lvl + 1, tol)
                sub = [_b(box)] + sub_items
                result.append(sub)
                resume = max(resume, ended)

            lvl = resume            # jump past where columns ended

    return result


def _b(r: tuple) -> dict:
    return {"x": r[0], "y": r[1], "w": r[2], "h": r[3]}


# ── Full Phase 3 ──────────────────────────────────────────────────────────────

def _process_crop(img, tol, min_area, min_w, min_h, h_scale, v_scale) -> dict:
    rects = _detect_rects(img, min_area, min_w, min_h, h_scale, v_scale)
    if not rects:
        return {"level_map": {}, "columns": {}}

    # Drop the biggest rect (= table border)
    biggest = max(rects, key=lambda r: r[2]*r[3])
    cells   = [r for r in rects if r != biggest]

    print(f"      Cells (ex border) : {len(cells)}")

    level_map = _build_level_map(cells, tol)
    print(f"      Levels            : {len(level_map)}")

    if not level_map:
        return {"level_map": {}, "columns": {}}

    level1_boxes = level_map.get(1, [])
    print(f"      Level-1 boxes     : {len(level1_boxes)}")

    columns = {}
    for l1 in level1_boxes:
        key          = f"{l1[0]},{l1[1]},{l1[2]},{l1[3]}"
        columns[key] = _build_column_array(l1, level_map, tol)

    # Serialise level_map for JSON
    lm_serial = {
        str(lvl): [_b(r) for r in boxes]
        for lvl, boxes in level_map.items()
    }

    return {"level_map": lm_serial, "columns": columns}


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC FUNCTION 1 — extract_to_json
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
) -> list:
    """
    Runs all three phases and writes structure.json.

    JSON shape per table:
    {
      "table_index" : 1,
      "image_path"  : "...",
      "table_rect"  : {x,y,w,h},
      "level_map"   : {"1":[{x,y,w,h},...], "2":[...], ...},
      "columns"     : {
        "x,y,w,h" : [               ← level-1 box key
          {x,y,w,h},                ← single box (1 match)
          [{x,y,w,h},{x,y,w,h}],   ← sub-array col A (>1 matches)
          [{x,y,w,h},{x,y,w,h}],   ← sub-array col B
          {x,y,w,h},                ← next single box
          ...
        ]
      }
    }
    """
    print(f"\n{'='*60}")
    print(f" [1/2] extract_to_json")
    print(f"       image  : {image_path}")
    print(f"       output : {json_path}")
    print(f"{'='*60}")

    img, _      = _load_and_grayscale(image_path)
    all_rects   = _detect_rects(img, min_area, min_w, min_h, h_scale, v_scale)
    table_rects = _n_biggest(all_rects, n_tables)

    print(f" Rects found     : {len(all_rects)}")
    print(f" Tables selected : {len(table_rects)}")

    output = []
    for t_idx, tr in enumerate(table_rects, start=1):
        print(f"\n  Table {t_idx}: {tr}")
        crop   = _safe_crop(img, tr, pad=0)
        result = _process_crop(crop, coord_tol, min_area, min_w,
                               min_h, h_scale, v_scale)
        output.append({
            "table_index" : t_idx,
            "image_path"  : str(Path(image_path).resolve()),
            "table_rect"  : _b(tr),
            "level_map"   : result["level_map"],
            "columns"     : result["columns"],
        })

    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(json.dumps(output, indent=2))
    print(f"\n JSON saved → {json_path}")
    return output


# ─────────────────────────────────────────────────────────────────────────────
# Stitch helpers
# ─────────────────────────────────────────────────────────────────────────────

def _stitch_v(crops: list, gap: int = 4) -> np.ndarray:
    if not crops:
        return np.ones((10, 10, 3), dtype=np.uint8) * 255
    tw = max(c.shape[1] for c in crops)
    out = []
    for c in crops:
        if c.shape[1] < tw:
            c = np.hstack([c, np.ones((c.shape[0], tw-c.shape[1], 3),
                                       dtype=np.uint8)*255])
        out.append(c)
        out.append(np.ones((gap, tw, 3), dtype=np.uint8)*255)
    out.pop()
    return np.vstack(out)


def _crop_b(img, b: dict, pad: int) -> np.ndarray:
    return _safe_crop(img, (b["x"], b["y"], b["w"], b["h"]), pad)


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC FUNCTION 2 — crop_from_json
# ─────────────────────────────────────────────────────────────────────────────

def crop_from_json(
    json_path  : str,
    output_dir : str,
    image_path : str = None,
    pad        : int = 2,
    gap        : int = 4,
) -> None:
    """
    Reads structure.json → crops and saves every cell.

    Folder layout:
      output_dir/
        table_01/
          col_001_x_y_w_h/
            00_header.jpg          ← level-1 box crop
            item_001_single.jpg    ← single-box item
            item_002_col.jpg       ← stitched sub-array
            ...
    """
    print(f"\n{'='*60}")
    print(f" [2/2] crop_from_json")
    print(f"       json   : {json_path}")
    print(f"       output : {output_dir}")
    print(f"{'='*60}")

    structure = json.loads(Path(json_path).read_text())

    for table in structure:
        t_idx = table["table_index"]
        src   = image_path or table.get("image_path")
        if not src:
            raise ValueError(f"No image_path for table {t_idx}.")

        img = cv2.imread(src)
        if img is None:
            raise FileNotFoundError(f"Image not found: {src}")

        # Crop to table region so coordinates are local
        tr  = table["table_rect"]
        img = _safe_crop(img, (tr["x"], tr["y"], tr["w"], tr["h"]), pad=0)

        table_dir = Path(output_dir) / f"table_{t_idx:02d}"
        table_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n  Table {t_idx}")

        for col_idx, (col_key, col_array) in \
                enumerate(table["columns"].items(), start=1):

            parts  = col_key.split(",")
            l1_box = {"x":int(parts[0]),"y":int(parts[1]),
                      "w":int(parts[2]),"h":int(parts[3])}

            folder = table_dir / f"col_{col_idx:03d}_{col_key.replace(',','_')}"
            folder.mkdir(parents=True, exist_ok=True)
            print(f"\n  Col {col_idx} [{col_key}]")

            # Level-1 header
            cv2.imwrite(str(folder / "00_header.jpg"),
                        _crop_b(img, l1_box, pad))

            for i, item in enumerate(col_array, start=1):
                if isinstance(item, dict):
                    # Single box
                    cv2.imwrite(str(folder / f"item_{i:03d}_single.jpg"),
                                _crop_b(img, item, pad))
                    print(f"    [{i:03d}] single")

                elif isinstance(item, list):
                    # Sub-array → stitch vertically
                    crops    = [_crop_b(img, b, pad) for b in item
                                if isinstance(b, dict)]
                    stitched = _stitch_v(crops, gap)
                    cv2.imwrite(str(folder / f"item_{i:03d}_col.jpg"), stitched)
                    print(f"    [{i:03d}] col ×{len(crops)}")

    print(f"\n  Done → {output_dir}/")


# ─────────────────────────────────────────────────────────────────────────────
# Debug visualizer
# ─────────────────────────────────────────────────────────────────────────────

def debug_visualize(
    image_path  : str,
    output_path : str = "debug_rects.jpg",
    n_tables    : int = 1,
    min_area    : int = 500,
    min_w       : int = 20,
    min_h       : int = 10,
    h_scale     : int = 40,
    v_scale     : int = 40,
    coord_tol   : int = 6,
) -> None:
    """
    Saves annotated image: each rect labelled with level + coords.
    GREEN=L1  ORANGE=L2  BLUE=L3  MAGENTA=L4+
    """
    img, _      = _load_and_grayscale(image_path)
    all_rects   = _detect_rects(img, min_area, min_w, min_h, h_scale, v_scale)
    table_rects = _n_biggest(all_rects, n_tables)
    vis         = img.copy()
    COLORS      = [(0,200,0),(0,140,255),(200,80,0),(180,0,180),(0,180,180)]

    for tr in table_rects:
        tx, ty = tr[0], tr[1]
        crop   = _safe_crop(img, tr, pad=0)
        rects  = _detect_rects(crop, min_area, min_w, min_h, h_scale, v_scale)
        if rects:
            biggest = max(rects, key=lambda r: r[2]*r[3])
            cells   = [r for r in rects if r != biggest]
            lmap    = _build_level_map(cells, coord_tol)

            for lvl, boxes in lmap.items():
                col = COLORS[min(lvl-1, len(COLORS)-1)]
                for r in boxes:
                    rx, ry = r[0]+tx, r[1]+ty
                    cv2.rectangle(vis,(rx,ry),(rx+r[2],ry+r[3]),col,1)
                    cv2.putText(vis, f"L{lvl} {r[0]},{r[1]},{r[2]},{r[3]}",
                                (rx+2,ry+11), cv2.FONT_HERSHEY_SIMPLEX,
                                0.25, col, 1)

    cv2.imwrite(output_path, vis)
    print(f" Debug saved → {output_path}")
    print(f" GREEN=L1  ORANGE=L2  BLUE=L3  MAGENTA=L4+")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import argparse

    if len(sys.argv) == 1:

        # ✏️  Edit these, then run:  python3 table_extractor_v2.py
        IMAGE_PATH = "test_1.png"
        N_TABLES   = 1
        OUTPUT_DIR = "output"
        JSON_PATH  = f"{OUTPUT_DIR}/structure.json"

        extract_to_json(
            image_path = IMAGE_PATH,
            json_path  = JSON_PATH,
            n_tables   = N_TABLES,
        )

        debug_visualize(
            image_path  = IMAGE_PATH,
            output_path = f"{OUTPUT_DIR}/debug_rects.jpg",
            n_tables    = N_TABLES,
        )

        crop_from_json(
            json_path  = JSON_PATH,
            output_dir = OUTPUT_DIR,
        )

    else:
        parser = argparse.ArgumentParser(description="Table Extractor v2")
        parser.add_argument("image",         type=str)
        parser.add_argument("--n_tables",    type=int,   default=1)
        parser.add_argument("--min_area",    type=int,   default=500)
        parser.add_argument("--min_w",       type=int,   default=20)
        parser.add_argument("--min_h",       type=int,   default=10)
        parser.add_argument("--h_scale",     type=int,   default=40)
        parser.add_argument("--v_scale",     type=int,   default=40)
        parser.add_argument("--coord_tol",   type=int,   default=6)
        parser.add_argument("--output_dir",  type=str,   default="output")
        parser.add_argument("--json_path",   type=str,   default=None)
        parser.add_argument("--pad",         type=int,   default=2)
        parser.add_argument("--gap",         type=int,   default=4)
        parser.add_argument("--json_only",   action="store_true")
        parser.add_argument("--crop_only",   action="store_true")
        parser.add_argument("--debug",       action="store_true")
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
            )

        if args.debug:
            debug_visualize(
                image_path  = args.image,
                output_path = f"{args.output_dir}/debug_rects.jpg",
                n_tables    = args.n_tables,
            )

        if not args.json_only:
            crop_from_json(
                json_path  = json_path,
                output_dir = args.output_dir,
                pad        = args.pad,
                gap        = args.gap,
            )