from pathlib import Path
import hashlib
import json
import re

#gemini_22_output\final_chunks.json
IN_FILE = Path("gemini_22_output/final_chunks.json")

#IN_FILE = Path("gemini_output/final_chunks.json")              # gemini_chunks.py ka output
OUT_FILE = Path("gemini_22_output/final_chunks_processed.json")   # naya output

MAX_WORDS = 220            
TARGET_WORDS = 150         
OVERLAP_WORDS = 35         
MAX_OVERLAP_WORDS = 60     
DROP_HEADING_ONLY = True   



TEXT_TYPES = {"text", "list", "formula"}
LIST_START = re.compile(r"^\s*(?:[■•▪●◦]|[-–]\s|\(?[ivxIVX]+\)|\(?\d+[.)]\s|\(?[a-zA-Z][.)]\s)")
SENT_SPLIT = re.compile(
    r"(?:(?<=[.!?])|(?<=[.!?][”’\"']))\s+(?=[A-Z0-9“‘\"'(\[■•])")
ABBR = re.compile(r"\b(?:[A-Z]|Fig|Figs|Eq|No|Dr|Mr|Mrs|vs|i\.e|e\.g)\.$")


def nl(s):
    return (s or "").replace("\\n", "\n").strip()


def wc(s):
    return len(s.split())


def norm(s):
    return re.sub(r"\s+", " ", (s or "").replace("\\n", " ")).strip().lower()


def last_part(path):
    return path.split(" > ")[-1].strip() if path else ""


#heading hatana 
def strip_heading(text, path, heading):
    cands = {norm(path), norm(heading), norm(" ".join(path.split(" > ")))}
    cands |= {norm(p) for p in path.split(" > ")}
    cands.discard("")
    lines = [l for l in nl(text).split("\n")]
    changed = True
    while changed and lines:
        changed = False
        for n in (1, 2, 3):
            if n <= len(lines) and norm(" ".join(lines[:n])) in cands:
                lines = lines[n:]
                changed = True
                break
    return "\n".join(lines).strip()


#toote lines jodna
def title_like(l):
    return (len(l.split()) <= 6 and not re.search(r"[.,;:]$", l) and l[:1].isupper())


def reflow(text):
    lines = [l.strip() for l in nl(text).split("\n") if l.strip()]
    paras, cur = [], ""
    for l in lines:
        if LIST_START.match(l) or title_like(l) or not cur:
            if cur:
                paras.append(cur)
            cur = l
            if title_like(l):
                paras.append(cur)
                cur = ""
        else:
            cur += " " + l
    if cur:
        paras.append(cur)
    return paras


def to_sentences(text):
    """[(sentence, naya_paragraph_hai_kya)]"""
    sents = []
    for pi, para in enumerate(reflow(text)):
        pieces = SENT_SPLIT.split(para)
        merged = []
        for p in pieces:
            if merged and ABBR.search(merged[-1]):
                merged[-1] += " " + p
            else:
                merged.append(p)
        for k, p in enumerate(merged):
            sents.append((p.strip(), k == 0 and pi > 0))
    return sents


def render(sents):
    out = ""
    for i, (t, np_) in enumerate(sents):
        out = t if i == 0 else out + ("\n" if np_ else " ") + t
    return out


#bade chunk ko barabar hisson me todna
def pack(sents):
    total = sum(wc(s[0]) for s in sents)
    if total <= MAX_WORDS:
        return [sents]
    n = max(2, round(total / TARGET_WORDS))
    per = total / n
    out, cur, words = [], [], 0
    for s in sents:
        w = wc(s[0])
        too_big = words + w > MAX_WORDS
        closer_before = words + w > per and (words + w - per) > (per - words)
        if cur and len(out) < n - 1 and (too_big or closer_before):
            out.append(cur)
            cur, words = [], 0
        cur.append(s)
        words += w
    out.append(cur)
    return out


#overlap
def tail_sentences(sents):
    """Pichle chunk ke aakhri sentences (sentence ke shuru se)."""
    if not sents:
        return []
    ov, ow = [], 0
    pool = sents[1:] if len(sents) > 1 else sents      # poora pichla chunk overlap na bane
    for s in reversed(pool):
        w = wc(s[0])
        if ov and ow + w > MAX_OVERLAP_WORDS:
            break
        ov.insert(0, s)
        ow += w
        if ow >= OVERLAP_WORDS:
            break
    if ow > MAX_OVERLAP_WORDS and len(ov) == 1:         # ek hi bahut lamba sentence
        words = ov[0][0].split()
        ov = [(" ".join(words[-OVERLAP_WORDS:]), False)]
    return ov


# ---------- main ----------
chunks_in = json.loads(IN_FILE.read_text(encoding="utf-8"))

segments, dropped, split_count = [], 0, 0
for c in chunks_in:
    path = nl(c.get("heading_path")).replace("\n", " ")
    heading = c.get("heading") or last_part(path)
    types = set(c.get("block_types") or [])
    raw = c.get("body") or c.get("text") or ""
    text = strip_heading(raw, path, heading)

    if not text or (DROP_HEADING_ONLY and types == {"heading"}):
        dropped += 1
        continue

    if not types or types <= TEXT_TYPES:
        groups = pack(to_sentences(text))
        if len(groups) > 1:
            split_count += 1
        for k, g in enumerate(groups, 1):
            segments.append({"c": c, "path": path, "heading": heading,
                             "is_text": True, "sents": g,
                             "part": k, "parts": len(groups)})
    else:                                               # table / image: jaisa hai waisa
        segments.append({"c": c, "path": path, "heading": heading,
                         "is_text": False, "body": text, "part": 1, "parts": 1})

out, prev = [], None
for seg in segments:
    c = seg["c"]
    overlap = []
    if (seg["is_text"] and prev and prev["is_text"]
            and prev["path"] == seg["path"]):
        overlap = tail_sentences(prev["sents"])

    if seg["is_text"]:
        body = render(seg["sents"])
        ov_text = render(overlap) if overlap else ""
    else:
        body, ov_text = seg["body"], ""
    text = f"{ov_text}\n{body}" if ov_text else body     # overlap + content, heading ke bina

    out.append({
        "hash_id": hashlib.sha1(
            f"{seg['path']}|{seg['part']}|{text}".encode("utf-8")).hexdigest()[:12],
        "title": c.get("title", ""),
        "heading": seg["heading"],
        "heading_path": seg["path"],
        "pages": c.get("pages", []),
        "block_types": c.get("block_types", []),
        "part": seg["part"],
        "parts": seg["parts"],
        "text": text,
        "embed_text": f"{seg['path']}\n{text}" if seg["path"] else text,
        "word_count": wc(text),
        "table_html": c.get("table_html", []),
        "figures": c.get("figures", []),
    })
    prev = seg

OUT_FILE.parent.mkdir(exist_ok=True)
OUT_FILE.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

print("input chunks :", len(chunks_in))
print("heading-only hataye:", dropped)
print("bade chunk toote :", split_count)
print("output chunks:", len(out), "->", OUT_FILE)
sizes = [r["word_count"] for r in out]
print("words min/max:", min(sizes), "/", max(sizes))




