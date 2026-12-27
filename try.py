import os
from dotenv import load_dotenv
from google import genai
from qdrant_client import QdrantClient

load_dotenv()

print("Started...")
DIM = 1024
gemini = genai.Client()
client = QdrantClient(url="http://localhost:6333")

print("query given...")
query = input("Query: ")

print("embedding model...")
q_vec = gemini.models.embed_content(
    model="gemini-embedding-2",
    contents=query,
    config={"output_dimensionality": DIM},
).embeddings[0].values
print("embedding complete...")

print("\n=== TEXT ===")
for h in client.query_points("physics_chunks_gemini", query=q_vec, limit=3).points:
    print(f"{h.score:.4f} | {h.payload['heading']} | {h.payload['text'][:]}")
    print("+++++++++++++++===============++++++++++++++++")
    
print("===============") 
print(client.count("physics_chunks_gemini").count)

print("chunk len")
print("points in collection:", client.count("physics_chunks_gemini").count)
print("==============")

print("\n=== IMAGES ===")
for h in client.query_points("phy_image_chunk", query=q_vec, limit=3).points:
    print(f"{h.score:.4f} | {h.payload['image_name']}")