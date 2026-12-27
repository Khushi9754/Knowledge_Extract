from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from paddleocr import PPStructureV3

input_path = Path("phy_2_pages")           # original pages

output_folder = Path("data_in_boxes22")    # annotated layout pages (boxes drawn)
fig_folder = Path("fig_2_folder")          # cropped figures
table_folder = Path("table_2_folder")      # cropped tables
for folder in (output_folder, fig_folder, table_folder):
    folder.mkdir(exist_ok=True)

# layout label -> crop folder
CROP_DIRS = {
    "image": fig_folder,
    "table": table_folder,
}

try:
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 20)
except OSError:
    font = ImageFont.load_default()

colors = {
    "doc_title": (255, 0, 0),
    "paragraph_title": (200, 0, 0),
    "text": (0, 128, 255),
    "image": (0, 200, 0),
    "aside_text": (160, 32, 240),
    "table": (255, 165, 0),
    "formula": (255, 0, 245),
}

TEXT_LABELS = ("text", "paragraph_title", "doc_title", "aside_text")

pipeline = PPStructureV3(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
)


def boxes_overlap_horizontally(box_a, ocr_box):
    ax1, _, ax2, _ = box_a
    ox1, _, ox2, _ = ocr_box
    return not (ox2 < ax1 or ox1 > ax2)


def extract_ocr_lines(overall_ocr_res):
    """OCR result -> [{'box': [x1,y1,x2,y2], 'text': str}]"""
    if not overall_ocr_res:
        return []
    raw_boxes = overall_ocr_res.get("rec_boxes")
    raw_texts = overall_ocr_res.get("rec_texts")
    raw_boxes = [] if raw_boxes is None else list(raw_boxes)
    raw_texts = [] if raw_texts is None else list(raw_texts)

    lines = []
    for idx, b in enumerate(raw_boxes):
        box_int = [int(v) for v in b]
        txt = str(raw_texts[idx]) if idx < len(raw_texts) else ""
        lines.append({"box": box_int, "text": txt})

    lines.sort(key=lambda item: (item["box"][1], item["box"][0]))
    return lines


page_files = sorted(
    p for p in input_path.iterdir()
    if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
)
print("pages found:", len(page_files))

for page_file in page_files:
    stem = page_file.stem

    res = pipeline.predict(str(page_file))[0]
    layout_boxes = res["layout_det_res"]["boxes"]
    ocr_lines = extract_ocr_lines(res.get("overall_ocr_res"))

    original = Image.open(page_file).convert("RGB")   # clean page, used for cropping
    W, H = original.size
    image = original.copy()                           # copy that gets boxes drawn on it
    draw = ImageDraw.Draw(image)
    counters = {}

    # reading order: top to bottom, then left to right
    layout_boxes = sorted(
        layout_boxes, key=lambda b: (b["coordinate"][1], b["coordinate"][0])
    )

    for box in layout_boxes:
        label = box["label"]
        color = colors.get(label, (128, 128, 128))
        x1, y1, x2, y2 = [int(v) for v in box["coordinate"]]

        # ---- crop figure / table from the ORIGINAL page ----
        if label in CROP_DIRS:
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(W, x2), min(H, y2)
            if cx2 > cx1 and cy2 > cy1:
                counters[label] = counters.get(label, 0) + 1
                out_path = CROP_DIRS[label] / f"{stem}_{label}_{counters[label]}.png"
                original.crop((cx1, cy1, cx2, cy2)).save(out_path)
                print("saved", out_path)

        # ---- tighten text boxes (only for the drawn layout page) ----
        if label in TEXT_LABELS:
            matched = [
                item for item in ocr_lines
                if boxes_overlap_horizontally((x1, y1, x2, y2), item["box"])
                and item["box"][1] >= y1 - 30 and item["box"][3] <= y2 + 30
            ]
            if matched:
                y1 = min(it["box"][1] for it in matched)
                y2 = max(it["box"][3] for it in matched)

        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        draw.text((x1, max(0, y1 - 22)), label, fill=color, font=font)

    image.save(output_folder / (stem + ".png"))
    print("done", stem)

print("task 1 completed")




