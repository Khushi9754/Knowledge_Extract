from pathlib import Path
import re
import numpy as np
import cv2
from PIL import Image, ImageDraw

layout_folder = Path("data_in_boxes22")      # (layout) images
original_folder = Path("phy_2_pages")        # original pages 
output_folder = Path("merged_2_blockss")
output_folder.mkdir(exist_ok=True)

COLORS = {
    "doc_title": (255, 0, 0),
    "paragraph_title": (200, 0, 0),
    "text": (0, 128, 255),
    "image": (0, 200, 0),
    "aside_text": (160, 32, 240),
    "table": (255, 165, 0),
    "formula": (255, 0, 245),
    "figure_title": (0, 150, 150),
    "table_title": (150, 150, 0),
}

HEADINGS = {"doc_title", "paragraph_title"}
SKIP = {"aside_text"}
TOL = 10      
MIN_H = 40      
MIN_V = 20      


TABLE_COLOR = (0, 140, 110)
IMAGE_COLOR = (255, 70, 0)
RESERVED = [TABLE_COLOR, IMAGE_COLOR]


BLOCK_COLORS = [(255, 0, 0), (0, 90, 255), (0, 150, 0), (255, 140, 0),
                (120, 60, 200), (120, 80, 40), (0, 130, 130), (160, 0, 80)]


HEADING_COLORS = [(255, 0, 200), (0, 220, 220), (230, 200, 0), (150, 255, 0),
                  (255, 100, 150), (0, 200, 120), (180, 120, 255), (255, 170, 60)]


def too_close(c1, c2, gap=90):
    return sum(abs(a - b) for a, b in zip(c1, c2)) < gap



BLOCK_COLORS = [c for c in BLOCK_COLORS
                if not any(too_close(c, r) for r in RESERVED)]
HEADING_COLORS = [c for c in HEADING_COLORS
                  if not any(too_close(c, r) for r in RESERVED)]


def natural_key(p):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", p.stem)]


def find_boxes(rgb, color):
    """Image me is color ke saare rectangles [x1,y1,x2,y2]."""
    diff = np.abs(rgb.astype(int) - np.array(color)).sum(axis=2)
    mask = (diff <= TOL).astype(np.uint8) * 255
    if not mask.any():
        return []
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (MIN_H, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, MIN_V))
    lines = cv2.bitwise_or(cv2.morphologyEx(mask, cv2.MORPH_OPEN, hk),
                           cv2.morphologyEx(mask, cv2.MORPH_OPEN, vk))
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(lines, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w >= MIN_H and h >= 10:
            boxes.append([x, y, x + w, y + h])
    return boxes


def union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def find_original(stem):
    for p in original_folder.glob(stem + ".*"):
        return p
    return None


layout_files = sorted((p for p in layout_folder.iterdir()
                       if p.suffix.lower() == ".png"), key=natural_key)
print("layout images:", len(layout_files))


all_found = []
for pi, lf in enumerate(layout_files):
    rgb = np.array(Image.open(lf).convert("RGB"))
    for label, color in COLORS.items():
        if label in SKIP:
            continue
        for b in find_boxes(rgb, color):
            all_found.append((pi, label, b))


all_found.sort(key=lambda t: (t[0], t[2][1], t[2][0]))

blocks, cur = [], None
for pi, label, box in all_found:
    if label in HEADINGS:
        if cur:
            blocks.append(cur)
        cur = {"items": [(pi, label, box)]}
    else:
        if cur is None:                       
            cur = {"items": []}
        cur["items"].append((pi, label, box))
if cur and cur["items"]:
    blocks.append(cur)


images, draws = {}, {}
for pi, lf in enumerate(layout_files):
    orig = find_original(lf.stem)
    images[pi] = Image.open(orig if orig else lf).convert("RGB")
    draws[pi] = ImageDraw.Draw(images[pi])


table_image_boxes = []      # (page_idx, label, box)

for bi, blk in enumerate(blocks):
    block_color = BLOCK_COLORS[bi % len(BLOCK_COLORS)]
    heading_color = HEADING_COLORS[bi % len(HEADING_COLORS)]
    items = [(pi, l, b) for pi, l, b in blk["items"]
             if l not in ("figure_title", "table_title")]
    if not items:
        continue
    pages_in = sorted({pi for pi, _, _ in items})

    # block ka bada box
    for pi in pages_in:
        part_boxes = [b for p, _, b in items if p == pi]
        x1, y1, x2, y2 = union(part_boxes)
        draws[pi].rectangle((x1, y1, x2, y2), outline=block_color, width=5)

    # heading ka box, har block ka alag color
    for pi, label, box in items:
        if label in HEADINGS:
            draws[pi].rectangle(tuple(box), outline=heading_color, width=7)
        elif label in ("table", "image"):
            table_image_boxes.append((pi, label, box))

    has_heading = any(l in HEADINGS for _, l, _ in items)
    print(f"block {bi + 1}: pages {[pi + 1 for pi in pages_in]}"
          f"{'' if has_heading else ' (heading ke bina)'}")

# table aur image ke box sabse upar, taaki koi box unka color na dhake
for pi, label, box in table_image_boxes:
    color = TABLE_COLOR if label == "table" else IMAGE_COLOR
    draws[pi].rectangle(tuple(box), outline=color, width=6)

# 6. save
for pi, lf in enumerate(layout_files):
    images[pi].save(output_folder / (lf.stem + ".png"))

print("saved images ->", output_folder)



