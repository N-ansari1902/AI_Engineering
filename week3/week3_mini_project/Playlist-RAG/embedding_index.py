import os
import json
import time
from pathlib import Path

from dotenv import load_dotenv

from sentence_transformers import SentenceTransformer

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from qdrant_client.http.exceptions import ResponseHandlingException

import httpx


load_dotenv()

qdrant_url = os.getenv("QDRANT_URL")

if not qdrant_url:
    raise ValueError("Qdrant Cluster Endpoint Error!")

qdrant_api_key = os.getenv("QDRANT_API_KEY")

if not qdrant_api_key:
    raise ValueError("Qdrant API Error!")


qdrant_client = QdrantClient(
    url=qdrant_url,
    api_key=qdrant_api_key,
    prefer_grpc=False,
    check_compatibility=False,
    timeout=180
)

print("Connected to Qdrant Cloud Successfully!")


collection_name = "syllablist"   # CHANGED

if not qdrant_client.collection_exists(collection_name):
    raise ValueError(
        f"Collection '{collection_name}' does not exist! Run qdrant_setup.py first."
    )

print(f"Using Collection : {collection_name}")


chunks_file = Path("data/chunks/chunks.json")

if not chunks_file.exists():
    raise FileNotFoundError("Chunks JSON file not found! Run chunking.py first.")

with open(chunks_file, "r", encoding="utf-8") as file:
    document = json.load(file)

print(f"Total chunks loaded: {len(document)}")


print("\nLoading Sentence Transformer Model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding Model Loaded Successfully!")
print("Embedding Dimension: 384")


print("\nStarting Embedding Generation and Indexing...")

batch_size = 100
max_retries = 5
total_chunks = len(document)

for start in range(0, total_chunks, batch_size):

    end = min(start + batch_size, total_chunks)
    current_batch = document[start:end]

    texts = [
        chunk["text"]
        for chunk in current_batch
    ]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False
    )

    print(
        f"\nGenerated embeddings for chunks "
        f"{start + 1} to {end}"
    )

    points = []

    for i in range(len(current_batch)):

        point = PointStruct(
            id=start + i + 1,
            vector=embeddings[i].tolist(),
            payload=current_batch[i]
        )

        points.append(point)

    upload_success = False

    for attempt in range(1, max_retries + 1):

        try:

            qdrant_client.upsert(
                collection_name=collection_name,
                points=points,
                wait=True
            )

            upload_success = True

            print(f"Uploaded {len(points)} points to Qdrant!")

            break

        except (ResponseHandlingException, httpx.TimeoutException) as error:

            print(f"Upload attempt {attempt}/{max_retries} failed!")
            print(f"Error: {error}")

            if attempt < max_retries:

                wait_time = 5 * attempt
                print(f"Retrying after {wait_time} seconds...")
                time.sleep(wait_time)

            else:
                print("\nMaximum retry attempts reached!")
                raise

    if not upload_success:
        raise RuntimeError(
            f"Upload failed for chunks {start + 1} to {end}"
        )

    print(f"Overall Progress: {end}/{total_chunks}")


collection_info = qdrant_client.get_collection(
    collection_name=collection_name
)

points_count = qdrant_client.count(
    collection_name=collection_name,
    exact=True
).count

print("\n" + "=" * 50)
print("SYLLABLIST INDEXING SUMMARY")
print("=" * 50)

print(f"Total Chunks Processed: {total_chunks}")
print(f"Points in Qdrant      : {points_count}")
print(f"Collection Status     : {collection_info.status}")

if points_count == total_chunks:
    print("\nAll chunks indexed successfully!")
else:
    print(
        f"\nWarning: Expected {total_chunks} points, "
        f"but found {points_count}."
    )

print("=" * 50)

qdrant_client.close()
print("\nQdrant Connection Closed Successfully!")