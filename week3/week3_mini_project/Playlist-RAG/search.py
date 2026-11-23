import os

from dotenv import load_dotenv

from sentence_transformers import SentenceTransformer

from qdrant_client import QdrantClient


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
    timeout=120
)

collection_name = "syllablist"   # CHANGED

print("Connected to Qdrant Cloud Successfully!")


print("\nLoading Sentence Transformer Model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding Model Loaded Successfully!")


def search(query, top_k=5):

    query_embedding = model.encode(query).tolist()

    search_results = qdrant_client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=top_k,
        with_payload=True
    )

    results = search_results.points

    return results


def display_results(results):

    if not results:
        print("\nNo relevant results found!")
        return

    print("\n" + "=" * 60)
    print("SYLLABLIST SEARCH RESULTS")
    print("=" * 60)

    for i, result in enumerate(results, start=1):

        payload = result.payload or {}

        video_title = payload.get("video_title", "Unknown Video")
        video_url = payload.get("video_url", "")
        start_sec = payload.get("start_sec", 0)
        offset_seconds = payload.get("offset_seconds", 0)
        playlist_position = payload.get("playlist_position", "N/A")
        chunk_text = payload.get("text", "")
        score = result.score

        timestamp = int(offset_seconds + start_sec)
        minutes = timestamp // 60
        seconds = timestamp % 60
        timestamp_display = f"{minutes:02d}:{seconds:02d}"

        if video_url:
            separator = "&" if "?" in video_url else "?"
            timestamp_url = f"{video_url}{separator}t={timestamp}s"
        else:
            timestamp_url = "Video URL unavailable"

        print(f"\nResult {i}")
        print("-" * 60)
        print(f"Video Title       : {video_title}")
        print(f"Playlist Position : {playlist_position}")
        print(f"Relevance Score   : {score:.4f}")
        print(f"Timestamp         : {timestamp_display}")
        print(f"Video Link        : {timestamp_url}")
        print("\nRelevant Transcript:")
        print(chunk_text)

    print("\n" + "=" * 60)


print("\nSyllablist Semantic Search is Ready!")
print("Type 'exit' to stop searching.")

while True:

    user_query = input("\nEnter your question: ").strip()

    if user_query.lower() == "exit":
        print("\nExiting Syllablist Search...")
        break

    if not user_query:
        print("Please enter a valid question!")
        continue

    results = search(user_query, top_k=5)
    display_results(results)


qdrant_client.close()
print("\nQdrant Connection Closed Successfully!")