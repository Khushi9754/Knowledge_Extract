from pathlib import Path
import re
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ===================== SETTINGS =====================
layout_folder = Path("data_in_boxes22")      # layout images (heading ke boxes yahin se milenge)
merged_folder = Path("merged_2_blockss")     # jo images Gemini ko jaani hain (block boxes wali)
output_folder = Path("combined_blur_22_pages")
output_folder.mkdir(exist_ok=True)

BLUR_RADIUS = 8        # zyada = zyada blur
PAD = 8                # heading box ke charo taraf extra saaf jagah (pixels)
BANNER = True          # dono pages ke beech ek patti
BANNER_HEIGHT = 60
GAP = 0

# detection ke liye wahi colors jo step 1 me draw kiye the
COLORS = {
    "doc_title": (255, 0, 0),
    "paragraph_title": (200, 0, 0),
}
HEADING_LABELS = ["doc_title", "paragraph_title"]
TOL = 10
MIN_H = 40
MIN_V = 20
# ====================================================

try:
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 28)
except OSError:
    font = ImageFont.load_default()


def natural_key(p):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", p.stem)]


def find_boxes(rgb, color):
    """Layout image me is color ke saare rectangles [x1,y1,x2,y2]."""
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


def heading_boxes(stem, target_size):
    """Is page ke heading boxes, merged image ki size ke hisaab se scale karke."""
    lp = layout_folder / (stem + ".png")
    if not lp.exists():
        print("  layout image nahi mili:", stem, "(poora page blur hoga)")
        return []
    layout = Image.open(lp).convert("RGB")
    rgb = np.array(layout)
    sx = target_size[0] / layout.width
    sy = target_size[1] / layout.height
    boxes = []
    for label in HEADING_LABELS:
        for x1, y1, x2, y2 in find_boxes(rgb, COLORS[label]):
            boxes.append([int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)])
    return boxes


def blur_keep_headings(clean, boxes):
    """Poora page blur, sirf heading wale hisse saaf."""
    blurred = clean.filter(ImageFilter.GaussianBlur(BLUR_RADIUS))
    for x1, y1, x2, y2 in boxes:
        x1, y1 = max(0, x1 - PAD), max(0, y1 - PAD)
        x2, y2 = min(clean.width, x2 + PAD), min(clean.height, y2 + PAD)
        blurred.paste(clean.crop((x1, y1, x2, y2)), (x1, y1))
    return blurred


def make_banner(width, text):
    bar = Image.new("RGB", (width, BANNER_HEIGHT), (255, 0, 255))
    ImageDraw.Draw(bar).text((12, 14), text, fill="white", font=font)
    return bar


def stack(top, bottom, banner_text):
    w = max(top.width, bottom.width)
    parts = [top]
    if BANNER:
        parts.append(make_banner(w, banner_text))
    parts.append(bottom)
    h = sum(p.height for p in parts) + GAP * (len(parts) - 1)
    canvas = Image.new("RGB", (w, h), "white")
    y = 0
    for p in parts:
        canvas.paste(p, (0, y))
        y += p.height + GAP
    return canvas


files = sorted((p for p in merged_folder.iterdir()
                if p.suffix.lower() == ".png"), key=natural_key)
print("images:", len(files))
if not files:
    raise SystemExit("merged_folder me koi image nahi mili")

# page 1: jaisa hai waisa, blur nahi
first = Image.open(files[0]).convert("RGB")
first.save(output_folder / f"{files[0].stem}_single.png")
print("saved single:", files[0].stem)

# pairs: (1,2), (2,3), (3,4) ...  upar wala blur, neeche wala current
for i in range(1, len(files)):
    prev_path, cur_path = files[i - 1], files[i]
    prev = Image.open(prev_path).convert("RGB")
    cur = Image.open(cur_path).convert("RGB")

    boxes = heading_boxes(prev_path.stem, prev.size)
    top = blur_keep_headings(prev, boxes)

    text = f"ABOVE = previous page (blurred, context only)  |  BELOW = current page {i + 1}"
    out = output_folder / f"{prev_path.stem}__{cur_path.stem}.png"
    stack(top, cur, text).save(out)
    print("saved", out.name, "| saaf headings:", len(boxes))

print("done")


# from pathlib import Path
# import re
# from PIL import Image

# input_folder = Path("merged_blockss")          # jin images ko jodna hai
# output_folder = Path("combined_pages")
# output_folder.mkdir(exist_ok=True)

# VERTICAL = True            # True = upar-neeche, False = side by side
# START_PAIRS_FROM = 1       # 1 = pair (1,2) se shuru, 2 = pair (2,3) se shuru
# GAP = 0                    # dono images ke beech ka khali gap (pixels)


# def natural_key(p):
#     return [int(t) if t.isdigit() else t.lower()
#             for t in re.split(r"(\d+)", p.stem)]


# def combine(a, b):
#     if VERTICAL:
#         w = max(a.width, b.width)
#         canvas = Image.new("RGB", (w, a.height + GAP + b.height), "white")
#         canvas.paste(a, (0, 0))
#         canvas.paste(b, (0, a.height + GAP))
#     else:
#         h = max(a.height, b.height)
#         canvas = Image.new("RGB", (a.width + GAP + b.width, h), "white")
#         canvas.paste(a, (0, 0))
#         canvas.paste(b, (a.width + GAP, 0))
#     return canvas


# files = sorted((p for p in input_folder.iterdir()
#                 if p.suffix.lower() in {".png", ".jpg", ".jpeg"}),
#                key=natural_key)
# print("images:", len(files))

# if not files:
#     raise SystemExit("input folder me koi image nahi mili")

# # page 1 akela, combine nahi
# first = Image.open(files[0]).convert("RGB")
# first.save(output_folder / f"{files[0].stem}.png")
# print("saved single:", files[0].stem)

# # pairs: (1,2), (2,3), (3,4) ...
# for i in range(START_PAIRS_FROM - 1, len(files) - 1):
#     a = Image.open(files[i]).convert("RGB")
#     b = Image.open(files[i + 1]).convert("RGB")
#     out = output_folder / f"{files[i].stem}__{files[i + 1].stem}.png"
#     combine(a, b).save(out)
#     print("saved", out.name)

# print("done")