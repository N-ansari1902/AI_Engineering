import os
from dotenv import load_dotenv

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams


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
    check_compatibility=False
)

print("Connected to Qdrant Cloud Successfully!")


collection_name = "syllablist"   # CHANGED
embedding_size = 384
distance_metric = Distance.COSINE


# Delete existing collection if it exists.
if qdrant_client.collection_exists(collection_name):
    print(f"Collection '{collection_name}' already exists. Deleting it...")
    qdrant_client.delete_collection(collection_name)
    print(f"Collection '{collection_name}' deleted successfully!")

# Also delete the old collection if it's still sitting there.
old_collection = "recallist_chunks"
if qdrant_client.collection_exists(old_collection):
    print(f"Found old collection '{old_collection}'. Deleting it...")
    qdrant_client.delete_collection(old_collection)
    print(f"Old collection '{old_collection}' deleted successfully!")


qdrant_client.create_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(
        size=embedding_size,
        distance=distance_metric
    )
)

print(f"\nCollection '{collection_name}' created successfully!")
print(f"Vector Size : {embedding_size}")
print(f"Distance    : {distance_metric}")


collection_info = qdrant_client.get_collection(
    collection_name=collection_name
)

print("\nCollection Details:")
print(f"Collection Name : {collection_name}")
print(f"Points Count    : {collection_info.points_count}")
print(f"Status          : {collection_info.status}")

print("\nQdrant Setup Completed Successfully!")