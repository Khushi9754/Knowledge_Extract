import json
from pathlib import Path
from google import genai
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
load_dotenv()

CHUNKS_FILE = Path("gemini_output/final_chunks_processed.json")
CHUNK_SEC = Path("images_with_description")

COLLECTION_FIRST = "physics_chunks_gemini"
COLLECTION_IMAGE = "phy_image_chunk"

GEMINI_MODEL = "gemini-embedding-2"
DIM = 1024         # text aur image dono ke liye same
BATCH = 20
MIME_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}

# 1. chunks first
chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
print("chunks len:", len(chunks))


# 2. gemini + vectors
gemini = genai.Client()

vectors = []
for i, c in enumerate(chunks, 1):
    resp = gemini.models.embed_content(
        model=GEMINI_MODEL,
        contents=c["text"],
        config={"output_dimensionality": DIM},
    )
    vectors.append(resp.embeddings[0].values)
    print(f"embedded: {i}/{len(chunks)}")

assert len(vectors) == len(chunks), "vectors and chunks count do not match"


# 3. connection
client = QdrantClient(url="http://localhost:6333")

# 4. collection
if not client.collection_exists(COLLECTION_FIRST):
    client.create_collection(
        collection_name=COLLECTION_FIRST,
        vectors_config=models.VectorParams(
            size=len(vectors[0]),      # 768
            distance=models.Distance.COSINE,
        ),
    )


def make_payload(c, idx):
    return {
        "chunk_no": idx,
        "hash_id": c["hash_id"],
        "title": c.get("title", ""),
        "heading": c.get("heading", ""),
        "heading_path": c.get("heading_path", ""),
        "pages": c.get("pages", []),
        "block_types": c.get("block_types", []),
        "part": c.get("part", 1),
        "parts": c.get("parts", 1),
        "text": c["text"],
        "table_html": c.get("table_html", []),
        "figures": c.get("figures", []),
        "word_count": c.get("word_count", 0),
    }


points = [
    models.PointStruct(
        id=int(c["hash_id"], 16),
        vector=v,
        payload=make_payload(c, idx),
    )
    for idx, (c, v) in enumerate(zip(chunks, vectors), 1)
]
client.upsert(collection_name=COLLECTION_FIRST, points=points)

print("stored:", client.count(COLLECTION_FIRST).count, "text points")




def embed_image(path):
    resp = gemini.models.embed_content(
        model="gemini-embedding-2",
        contents={
            "parts": [
                {
                    "inline_data": {
                        "mime_type": MIME_TYPES[path.suffix.lower()],
                        "data": path.read_bytes(),
                    }
                }
            ]
        },
        config={"output_dimensionality": DIM},
    )
    return resp.embeddings[0].values


image_files = sorted(p for p in CHUNK_SEC.iterdir() if p.suffix.lower() in MIME_TYPES)
print("images found:", len(image_files))

if not client.collection_exists(COLLECTION_IMAGE):
    client.create_collection(
        collection_name=COLLECTION_IMAGE,
        vectors_config=models.VectorParams(
            size=DIM,
            distance=models.Distance.COSINE,
        ),
    )

image_points = []
for i, img_path in enumerate(image_files, 1):
    image_points.append(
        models.PointStruct(
            id=i,
            vector=embed_image(img_path),
            payload={"image_name": img_path.name},
        )
    )
    print(f"embedded {i}/{len(image_files)}")

client.upsert(collection_name=COLLECTION_IMAGE, points=image_points)
print("stored:", client.count(COLLECTION_IMAGE).count, "image points")


