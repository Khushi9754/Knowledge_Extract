from pathlib import Path
from PIL import Image
import json

input_path = Path("phy_2_pages")            # original pages
# json_folder = Path("page_data_json")      # jahan JSON save hai
fig_folder = Path("fig_2_folder")
table_folder = Path("table_2_folder")
fig_folder.mkdir(exist_ok=True)
table_folder.mkdir(exist_ok=True)

# JSON label -> output folder
CROP_DIRS = {
    "image": fig_folder,
    "table": table_folder,
}


pages = {
    p.stem.replace("-", "_"): p
    for p in input_path.iterdir()
    if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
}


# combined = json_folder / "page_data.json"
records = []
# if combined.exists():
#     with combined.open(encoding="utf-8") as f:
#         records = json.load(f)
# else:
#     for jp in sorted(json_folder.glob("*.json")):
#         with jp.open(encoding="utf-8") as f:
#             records.extend(json.load(f))

print("records:", len(records), "| pages:", len(pages))


by_page = {}
for r in records:
    if r["label"] in CROP_DIRS:
        by_page.setdefault(r["page"], []).append(r)

for page_name, recs in by_page.items():
    page_file = pages.get(page_name)
    if page_file is None:
        print("original page nahi mila:", page_name)
        continue

    image = Image.open(page_file).convert("RGB")
    W, H = image.size
    counters = {}

    for r in recs:
        label = r["label"]
        x1, y1, x2, y2 = r["bbox"]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        counters[label] = counters.get(label, 0) + 1
        out_path = CROP_DIRS[label] / f"{page_file.stem}_{label}_{counters[label]}.png"
        image.crop((x1, y1, x2, y2)).save(out_path)
        print("saved", out_path)

print("crop done")