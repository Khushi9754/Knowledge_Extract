from pathlib import Path
import hashlib
import json
import os
import re
import time
from PIL import Image
from google import genai
from dotenv import load_dotenv
from google.genai import types

# ===================== SETTINGS =====================
PAGES_FOLDER = Path("combined_blur_22_pages")    # combine_blurred.py ka output
OUTPUT_FOLDER = Path("gemini_ocr_22_output")
ALL_FILE = OUTPUT_FOLDER / "all_pages.json"   # saare pages ka ek hi output

MODEL = "gemini-2.5-flash"
WAIT_SECONDS = 2
MAX_RETRIES = 3

# book ke naam jo header/footer me aate hain (chhote letters me), apne hisaab se jodo
FOOTER_WORDS = {"science", "physics"}
# ====================================================

OUTPUT_FOLDER.mkdir(exist_ok=True)
IMG_EXTS = {".png", ".jpg", ".jpeg"}

PROMPT_TEMPLATE = """You are converting a science textbook page into structured JSON chunks.

<<LAYOUT>>
Coloured rectangles are drawn on the page: a rectangle around a group of content marks one block,
a separately coloured rectangle marks a heading, a teal-green rectangle marks a table and an
orange-red rectangle marks a figure. The page may also have its own coloured panels
(yellow heading labels, blue content frames, green side boxes such as "More to Know!").
Ignore "Reprint" lines and watermarks such as "not to be republished". The top page (if two pages
are stacked) is blurred, but the bottom (current) page is not. Every figure, diagram, photo, QR code
and table on the bottom page MUST be extracted as its own "image" or "table" chunk, with
image_description (3 to 5 sentences) or table_html and table_explanation filled in.
Also ignore the running header and footer of the page: the chapter or book name printed at the
top or bottom edge (for example "Light – Reflection and Refraction" or "Science"), and the page
number (for example "135" in a coloured oval). Never output them as a chunk and never put them
inside the content of another chunk. The real chapter heading at the start of a chapter is
different: it is a large title in the body of the page, so keep it as a heading chunk.

HEADING CONTEXT: <<CARRY>>
If content at the top of this page continues that section, use it for parent_heading and heading_path.

Return ONLY a valid JSON array (no markdown fences, no text outside the array), in reading order:
1. First element: {"page_marker": "start", "page": <<PAGE>>, "book_title_found": "yes" or "no"}
   ("yes" only if the book or subject title appears as a running header on this page).
2. Then one object per block (chunk).
3. Last element: {"page_marker": "end", "page": <<PAGE>>, "book_title_found": "yes" or "no"}

Every chunk object must contain ALL of these keys (use "" when not applicable):
{
  "chunk_id": "p<<PAGE>>_c1, p<<PAGE>>_c2, ... in order",
  "source_color": "colour of the rectangle or panel around this block, e.g. yellow, blue_content, green, teal, orange_red, none",
  "block_type": "heading | text | list | image | table | formula",
  "parent_heading": "text of the nearest heading above this block",
  "heading_path": "full path from chapter heading down to the current heading, joined with ' > '. For a heading chunk, include the heading itself as the last part",
  "content": "the text exactly as printed",
  "references": "comma separated chunk_ids this block points to, or None",
  "continues_previous_page": "true only if this block starts in the middle of a sentence, paragraph, list or table that began on the previous page, otherwise false",
  "table_html": "",
  "table_explanation": "",
  "image_description": "",
  "formula_latex": "",
  "formula_description": "",
  "page": <<PAGE>>
}
Extra keys:
- Image chunks also get "figure_index": 1, 2, 3 ... (counting figures on this page).

Rules:
1. Do not summarise, translate or invent anything. Copy text exactly as printed.
2. Join broken lines into normal paragraphs. Separate paragraphs and list items with real line breaks (a normal JSON \\n escape, never a literal backslash-n).
3. block_type "heading": chapter titles, section headings and short titles like "Activity 9.1". Put the heading text in content. In references list the chunk_ids of the blocks that sit directly under it on this page.
4. block_type "list": bulleted or numbered items, one item per line, keeping the printed bullet or number.
5. A box with its own title (like "More to Know!") is one text chunk with the title as the first line of content.
6. block_type "table": put the caption (e.g. "Table 9.1 ...") in content, the full table as clean HTML in table_html (all rows, columns and header cells), and 2 to 4 sentences on what the table shows in table_explanation.
7. block_type "image": put the printed caption (e.g. "Figure 9.3") in content, or "" if none. In image_description write 3 to 5 sentences covering what is drawn, every visible label and symbol, and what the figure illustrates.
8. block_type "formula": only for equations displayed on their own line. Put the LaTeX in formula_latex and a one-sentence meaning in formula_description. Formulas inside a sentence stay in the text.
9. If something is unreadable, write "[unclear]" instead of guessing.
10. References: use a chunk_id only if the block explicitly refers to that figure, table or block (e.g. "see Fig. 9.3"). Otherwise "None".
11. Never create a chunk for a running header, running footer, page number or "Reprint" line. If the only thing you see at the top or bottom edge is such text, output nothing for it. Use it only to set "book_title_found"."""

load_dotenv()

client = genai.Client()


def clean_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text


def make_hash(d):
    raw = "|".join(str(d.get(k, "")) for k in
                   ("page", "chunk_id", "block_type", "content", "table_html",
                    "image_description", "formula_latex"))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def is_junk(d):
    if d.get("block_type") in ("heading", "image", "table", "formula"):
        return False                         # asli heading aur figure/table kabhi nahi hatate

    text = (d.get("content") or "").replace("\\n", " ").strip()
    if not text:
        return True                          
    words = re.findall(r"\w+", text.lower())
    if len(words) > 12:
        return False                     

    if re.fullmatch(r"[\W\d_]*", text):      
        return True
    if "reprint" in text.lower():
        return True

    core = " ".join(w for w in words if not w.isdigit())     # number hata ke
    if core in FOOTER_WORDS:
        return True

    # chapter ke naam jaisa chhota text (footer)
    path = (d.get("heading_path") or "").replace("\\n", " ").replace("\n", " ")
    chapter = path.split(" > ")[0]
    chapter_core = " ".join(w for w in re.findall(r"\w+", chapter.lower()) if not w.isdigit())
    if len(core.split()) >= 2 and core in chapter_core:
        return True
    return False


def page_info(path):
    nums = re.findall(r"\d+", path.stem)
    if not nums:
        return None, False
    return int(nums[-1]), len(nums) >= 2


def build_prompt(page, stacked, carry):
    if stacked:
        layout = (
            "The image shows TWO consecutive pages stacked vertically, separated by a magenta bar. "
            f"The TOP page is page {page - 1}, the PREVIOUS page. It is given ONLY as context, so that "
            "you understand how the two pages are related: a section, paragraph, list, table or "
            "figure explanation can start on the top page and continue on the bottom page. "
            "The top page is deliberately blurred, except its headings, which stay sharp: use those "
            "headings to know which section was running. Do NOT extract anything from the TOP page. "
            f"The BOTTOM page is page {page}, the CURRENT page: extract ONLY this page. "
            "Use the top page as context to fill parent_heading and heading_path for blocks at the "
            "top of the bottom page, and to set continues_previous_page correctly. If the first "
            "block of the bottom page continues text from the top page, copy only the part that is "
            "visible on the bottom page and never invent the missing beginning.")
    else:
        layout = f"The image shows ONE page: page {page}. Extract it. There is no previous page."
    carry_text = (f'the last heading path on the previous page was "{carry}"'
                  if carry else "none (this is the first page)")
    return (PROMPT_TEMPLATE.replace("<<LAYOUT>>", layout)
            .replace("<<CARRY>>", carry_text)
            .replace("<<PAGE>>", str(page)))


# def ask_model(img_path, prompt):
#     img = Image.open(img_path).convert("RGB")
#     last_error = None
#     for attempt in range(1, MAX_RETRIES + 1):
#         try:
#             response = client.models.generate_content(
#                 model=MODEL,
#                 contents=[img, prompt],
#                 config={"temperature": 0, "response_mime_type": "application/json"},
#             )
#             return response.text or ""
#         except Exception as e:
#             last_error = e
#             print(f"  error (try {attempt}/{MAX_RETRIES}):", e)
#             time.sleep(WAIT_SECONDS * attempt * 3)
#     raise last_error

def ask_model(img_path, prompt):
    img = Image.open(img_path).convert("RGB")
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=[img, prompt],
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                    max_output_tokens=32768,
                    thinking_config=types.ThinkingConfig(thinking_budget=2048),
                ),
                # config=types.GenerateContentConfig(
                #     temperature=0,
                #     response_mime_type="application/json",
                #     max_output_tokens=32768,
                #     thinking_config=types.ThinkingConfig(thinking_budget=0),
                # ),
            )

            text = response.text or ""
            if not text.strip():
                reason = None
                if response.candidates:
                    reason = response.candidates[0].finish_reason
                feedback = getattr(response, "prompt_feedback", None)
                raise ValueError(f"empty response | finish_reason={reason} | prompt_feedback={feedback}")

            return text

        except Exception as e:
            last_error = e
            print(f"  error (try {attempt}/{MAX_RETRIES}):", e)
            time.sleep(WAIT_SECONDS * attempt * 3)
    raise last_error


def parse_page(raw, page):
    """Model ka jawab -> [start marker] + chunks (hash_id ke saath) + [end marker]."""
    data = json.loads(clean_json(raw))
    if isinstance(data, dict):                       # kabhi {"chunks": [...]} aata hai
        data = next((v for v in data.values() if isinstance(v, list)), [])
    if not isinstance(data, list):
        raise ValueError("list nahi mili")

    found = "no"
    raw_chunks = []
    for d in data:
        if not isinstance(d, dict):
            continue
        if "page_marker" in d:
            if d.get("page_marker") == "start":
                found = d.get("book_title_found", "no")
            continue
        raw_chunks.append(d)

    raw_chunks = [d for d in raw_chunks if not is_junk(d)]    # header/footer hatao

    chunks = []
    for i, d in enumerate(raw_chunks, 1):
        d["page"] = page
        d.setdefault("chunk_id", f"p{page}_c{i}")
        d.setdefault("continues_previous_page", False)
        # hash_id chunk_id ke theek baad aaye
        rest = {k: v for k, v in d.items() if k not in ("chunk_id", "hash_id")}
        chunks.append({"chunk_id": d["chunk_id"], "hash_id": make_hash(d), **rest})

    return ([{"page_marker": "start", "page": page, "book_title_found": found}]
            + chunks
            + [{"page_marker": "end", "page": page, "book_title_found": found}])


def last_heading_path(items):
    for d in reversed(items):
        if d.get("heading_path"):
            return d["heading_path"]
    return ""


def save_all():
    # page ke order me rakho (sort stable hai, ek page ke andar chunks ka order nahi badlega)
    all_items.sort(key=lambda d: d.get("page", 0))
    ALL_FILE.write_text(json.dumps(all_items, indent=2, ensure_ascii=False),
                        encoding="utf-8")


#pages ko page number ke order me lo 
by_page = {}
for p in PAGES_FOLDER.iterdir():
    if p.suffix.lower() in IMG_EXTS:
        n, stacked = page_info(p)
        if n is not None:
            by_page[n] = (p, stacked)
order = sorted(by_page)
print("pages:", len(order))

#pehle ka kaam ek hi file se padho
all_items = []
if ALL_FILE.exists():
    all_items = json.loads(ALL_FILE.read_text(encoding="utf-8"))

# purani file me bacha header/footer bhi hata do
all_items = [d for d in all_items if "page_marker" in d or not is_junk(d)]

# purane chunks me hash_id na ho to bhar do
for i, d in enumerate(all_items):
    if "page_marker" not in d and not d.get("hash_id"):
        rest = {k: v for k, v in d.items() if k != "chunk_id"}
        all_items[i] = {"chunk_id": d.get("chunk_id", ""), "hash_id": make_hash(d), **rest}

done_pages = {d["page"] for d in all_items if d.get("page_marker") == "start"}

carry = ""
for n in order:
    path, stacked = by_page[n]

    if n in done_pages:                                # pehle ho chuka, skip
        page_items = [d for d in all_items if d.get("page") == n]
        carry = last_heading_path(page_items) or carry
        print("skip page", n)
        continue

    print("sending page", n, f"({path.name})")
    raw = ""
    try:
        raw = ask_model(path, build_prompt(n, stacked, carry))   # jawab aane tak ruka rahega
        items = parse_page(raw, n)
        all_items.extend(items)                        # isi ek list me jodo
        save_all()                                     # har page ke baad save
        carry = last_heading_path(items) or carry
        print("done page", n, "| chunks:", len(items) - 2)
    except json.JSONDecodeError:
        (OUTPUT_FOLDER / f"failed_page_{n:04d}.txt").write_text(raw, encoding="utf-8")
        print("JSON galat aaya, failed_page file dekho: page", n)
    except Exception as e:
        print("failed page", n, "->", e)

    time.sleep(WAIT_SECONDS)

save_all()
print("finished ->", ALL_FILE, "| total items:", len(all_items))








