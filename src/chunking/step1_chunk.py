from pathlib import Path
import hashlib
import json
import re
import time
from google import genai
from dotenv import load_dotenv


#IN_FILE = Path("gemini_ocr_output/all_pages.json")       # gemini_pages.py ka output

IN_FILE = Path("gemini_ocr_22_output/all_pages.json")
OUT_FILE = Path("gemini_22_output/final_chunks.json")       # final chunks

OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

MODEL = "gemini-2.5-flash"
WAIT_SECONDS = 2
MAX_RETRIES = 3
MAX_INPUT_WORDS = 3000      #max words




CHUNK_PROMPT = """You are splitting a textbook section into chunks for a vector database that will be used to answer questions.

Below are numbered items in reading order, taken from consecutive textbook pages. Group them into chunks by listing item numbers. You only choose the grouping; you never rewrite text.

Rules:
1. Every item number must appear in exactly one chunk, and chunks must use consecutive items only, in order.
2. A good chunk covers ONE idea or topic and has about 100 to 400 words. Never go above 500 words.
3. A heading item must be in the same chunk as the text that follows it. Never leave a heading alone or at the end of a chunk.
4. Keep together: a definition with its explanation, a law with its formula, an activity with all its steps, a worked example with its solution, a list with the sentence that introduces it.
5. An item marked "continues previous page" belongs in the same chunk as the item before it.
6. A table item and an image (figure) item are each their own chunk. The only exception: a heading directly above one of them may join it.
7. Merge small neighbouring items on the same topic instead of leaving tiny chunks.

Return ONLY valid JSON, with no markdown fences, in this format:
{"chunks": [{"title": "short title, 3 to 8 words", "items": [1, 2, 3]}]}

ITEMS:
"""





load_dotenv()

client = genai.Client()







def clean_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text


def nl(s):
    return (s or "").replace("\\n", "\n").strip()


def item_hash(d):
    raw = "|".join(str(d.get(k, "")) for k in
                   ("page", "chunk_id", "block_type", "content", "table_html",
                    "image_description", "formula_latex"))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def item_text(d):
    #chunk ke text me is item ka kya hissa jayega
    bt = d.get("block_type")
    if bt == "table":
        parts = [nl(d.get("content")), nl(d.get("table_explanation"))]
    elif bt == "image":
        parts = [nl(d.get("content")), nl(d.get("image_description"))]
    elif bt == "formula":
        latex = nl(d.get("formula_latex")).strip("$ ")
        parts = [nl(d.get("content")),
                 f"$$ {latex} $$" if latex else "",
                 nl(d.get("formula_description"))]
    else:
        parts = [nl(d.get("content"))]
    return "\n".join(p for p in parts if p)


def wc(s):
    return len(s.split())


def section_key(d, last):
    parts = [p.strip() for p in (d.get("heading_path") or "").replace("\\n", " ").split(" > ")]
    return " > ".join(parts[:2]) or last


def ask_model(prompt):
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config={"temperature": 0, "response_mime_type": "application/json"},
            )
            return response.text or ""
        except Exception as e:
            last_error = e
            print(f"  error (try {attempt}/{MAX_RETRIES}):", e)
            time.sleep(WAIT_SECONDS * attempt * 3)
    raise last_error


def clean_groups(groups, n):
    seen, out = set(), []
    for g in groups:
        ids = [i for i in (g.get("items") or [])
               if isinstance(i, int) and 1 <= i <= n and i not in seen]
        if ids:
            seen.update(ids)
            out.append({"title": g.get("title", ""), "items": sorted(ids)})
    for i in range(1, n + 1):                      # model ne chhoda to alag chunk
        if i not in seen:
            out.append({"title": "", "items": [i]})
    out.sort(key=lambda g: g["items"][0])
    return out

#marker hta liye
all_items = json.loads(IN_FILE.read_text(encoding="utf-8"))
items = [d for d in all_items if "page_marker" not in d]
for d in items:
    if not d.get("hash_id"):
        d["hash_id"] = item_hash(d)

sections, last_key = [], ""
for d in items:
    k = section_key(d, last_key)
    last_key = k
    if sections and sections[-1][0] == k:
        sections[-1][1].append(d)
    else:
        sections.append((k, [d]))

# bade section ko item ki seema par batches me todo
batches = []
for k, its in sections:
    cur, words = [], 0
    for d in its:
        w = wc(item_text(d))
        if cur and words + w > MAX_INPUT_WORDS:
            batches.append((k, cur))
            cur, words = [], 0
        cur.append(d)
        words += w
    if cur:
        batches.append((k, cur))
print("items:", len(items), "| sections:", len(sections), "| requests:", len(batches))

#pehle ka kaam padho
chunks = []
if OUT_FILE.exists():
    chunks = json.loads(OUT_FILE.read_text(encoding="utf-8"))
done = {h for c in chunks for h in c.get("source_hash_ids", [])}


def save():
    for i, c in enumerate(chunks, 1):
        c["chunk_no"] = i
    OUT_FILE.write_text(json.dumps(chunks, indent=2, ensure_ascii=False),
                        encoding="utf-8")


#har batch Gemini ko, ek ke baad ek 
for bi, (k, batch) in enumerate(batches, 1):
    if all(d["hash_id"] in done for d in batch):
        print("skip", bi, "/", len(batches))
        continue

    lines = []
    for i, d in enumerate(batch, 1):
        flag = " | continues previous page" if str(d.get("continues_previous_page")).lower() == "true" else ""
        lines.append(f"[{i}] page {d.get('page')} | {d.get('block_type')}{flag} | "
                     f"{nl(d.get('heading_path'))}\n{item_text(d)}\n")
    prompt = CHUNK_PROMPT + "\n".join(lines)

    print(f"sending {bi}/{len(batches)} | {k or '(no heading)'} | items: {len(batch)}")
    
    raw = ask_model(prompt)
    parsed = json.loads(clean_json(raw))
    groups = parsed.get("chunks", []) if isinstance(parsed, dict) else parsed
    groups = clean_groups(groups, len(batch))
    
    for g in groups:
        its = [batch[i - 1] for i in g["items"]]
        body = "\n".join(t for t in (item_text(d) for d in its) if t)
        path = next((nl(d.get("heading_path")) for d in its if d.get("heading_path")), "")
        starts_with_heading = its[0].get("block_type") == "heading"
        text = body if (starts_with_heading or not path) else f"{path}\n{body}"
        src = [d["hash_id"] for d in its]
        chunks.append({
            "hash_id": hashlib.sha1("|".join(src).encode()).hexdigest()[:12],
            "title": g["title"],
            "heading_path": path,
            "pages": sorted({d.get("page") for d in its}),
            "block_types": sorted({d.get("block_type") for d in its}),
            "text": text,                                   # main text
            "word_count": wc(text),
            "table_html": [d["table_html"] for d in its if d.get("table_html")],
            "figures": [{"hash_id": d["hash_id"], "page": d.get("page"),
                         "figure_index": d.get("figure_index")}
                        for d in its if d.get("block_type") == "image"],
            "source_hash_ids": src,
        })
    save()                                                
    print("  chunks ab tak:", len(chunks))
    time.sleep(WAIT_SECONDS)

save()
print("finished ->", OUT_FILE, "| total chunks:", len(chunks))