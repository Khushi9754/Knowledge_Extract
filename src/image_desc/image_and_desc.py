from pathlib import Path
import os
import re
import time
from PIL import Image, ImageDraw, ImageFont
from google import genai
from dotenv import load_dotenv

# ===================== SETTINGS =====================
FIG_FOLDER = Path("fig_folder")                       # figure ke crops
TABLE_FOLDER = Path("table_folder")                   # table ke crops
OUT_FOLDER = Path("images_with_description")          # description wali nayi images

MODEL = "gemini-2.5-flash"
WAIT_SECONDS = 2
MAX_RETRIES = 3
MIN_WIDTH = 560
# ====================================================

OUT_FOLDER.mkdir(exist_ok=True)
IMG_EXTS = {".png", ".jpg", ".jpeg"}

FIG_PROMPT = """This is a figure cropped from a science (physics) textbook page.

Write a description of it in one plain paragraph of 3 to 5 sentences, so that someone who cannot see it understands it and so that it can be found later by a text search. Cover: what is drawn, every label and symbol that is visible (like P, F, C, i, r), the direction of rays or arrows, and what concept the figure illustrates.

Rules: copy labels exactly as printed. Do not guess anything that is not visible; write "[unclear]" if something cannot be read. Return ONLY the paragraph, with no heading, no bullet points and no markdown."""

TABLE_PROMPT = """This is a table cropped from a science (physics) textbook page.

Write a description of it in one plain paragraph of 3 to 5 sentences, so that someone who cannot see it understands it and so that it can be found later by a text search. Cover: what the table is about, the name of each column, what the rows represent, and the main pattern or conclusion the table shows.

Rules: copy column names and values exactly as printed. Do not guess anything that is not visible; write "[unclear]" if something cannot be read. Return ONLY the paragraph, with no heading, no bullet points and no markdown."""

load_dotenv()
key = os.environ.get("GEMINI_API_KEY", "").strip().strip('"').strip("'")
if not key:
    raise SystemExit("GEMINI_API_KEY nahi mili (.env ya environment check karo)")
client = genai.Client(api_key=key)


def natural_key(p):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", p.stem)]


def list_images(folder):
    if not folder.exists():
        print("folder nahi mila:", folder)
        return []
    return sorted((p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS),
                  key=natural_key)


def ask_model(img, prompt):
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=[img, prompt],
                config={"temperature": 0},
            )
            return (response.text or "").strip()
        except Exception as e:
            last_error = e
            print(f"  error (try {attempt}/{MAX_RETRIES}):", e)
            time.sleep(WAIT_SECONDS * attempt * 3)
    raise last_error


# ---------- image ke neeche description panel ----------
def load_font(bold, size):
    names = ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]
    for n in names:
        for base in (r"C:\Windows\Fonts", ""):
            try:
                return ImageFont.truetype(str(Path(base) / n) if base else n, size)
            except OSError:
                continue
    return ImageFont.load_default()


def wrap_pixels(text, font, max_width):
    lines = []
    for para in text.split("\n"):
        cur = ""
        for w in para.split():
            test = (cur + " " + w).strip()
            if font.getlength(test) <= max_width:
                cur = test
            else:
                if cur:
                    lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def add_description(img, description):
    width = max(img.width, MIN_WIDTH)
    size = max(13, min(22, width // 70))
    font, bold = load_font(False, size), load_font(True, size)
    pad, line_h = max(10, size), int(size * 1.45)

    lines = wrap_pixels(description, font, width - 2 * pad)
    panel_h = pad * 2 + line_h * (len(lines) + 1)

    canvas = Image.new("RGB", (width, img.height + panel_h), "white")
    canvas.paste(img, ((width - img.width) // 2, 0))
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, img.height, width, img.height + panel_h), fill=(245, 245, 245))
    d.line((0, img.height, width, img.height), fill=(210, 210, 210), width=2)

    y = img.height + pad
    d.text((pad, y), "Description:", fill=(90, 90, 90), font=bold)
    y += line_h
    for line in lines:
        d.text((pad, y), line, fill=(50, 50, 50), font=font)
        y += line_h
    return canvas


# =====================================================
# har image: description lo -> neeche jodo -> save
# =====================================================
jobs = ([("figure", p, FIG_PROMPT) for p in list_images(FIG_FOLDER)] +
        [("table", p, TABLE_PROMPT) for p in list_images(TABLE_FOLDER)])
print("figures + tables:", len(jobs))

done = skipped = failed = 0
for kind, path, prompt in jobs:
    out = OUT_FOLDER / f"{path.stem}.png"
    if out.exists():                          # pehle ho chuka, skip
        skipped += 1
        print("skip", out.name)
        continue

    print("sending", kind, path.name)
    try:
        img = Image.open(path).convert("RGB")
        text = ask_model(img, prompt)         # jawab aane tak ruka rahega
        if not text:
            print("  khali jawab aaya, skip")
            failed += 1
        else:
            add_description(img, text).save(out)
            done += 1
            print("saved", out.name)
    except Exception as e:
        failed += 1
        print("failed", path.name, "->", e)

    time.sleep(WAIT_SECONDS)

print(f"\nbani: {done} | pehle se thi: {skipped} | fail: {failed}")
print("images ->", OUT_FOLDER)