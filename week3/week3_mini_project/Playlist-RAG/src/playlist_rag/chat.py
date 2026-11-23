# ===================================
# Part-1 : Importing all the necessary libraries and dependencies
# ===================================

import os
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient


# ===================================
# Part-2 : Loading the env file and initializing API keys
# ===================================

load_dotenv()

qdrant_url = os.getenv("QDRANT_URL")
if not qdrant_url:
    raise ValueError("Qdrant Cluster Endpoint Error!")

qdrant_api_key = os.getenv("QDRANT_API_KEY")
if not qdrant_api_key:
    raise ValueError("Qdrant API Key Error!")

groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise ValueError("Groq API Key Error!")


# ===================================
# Part-3 : Connecting to Qdrant Cloud
# ===================================

qdrant_client = QdrantClient(
    url=qdrant_url,
    api_key=qdrant_api_key,
    prefer_grpc=False,
    check_compatibility=False,
    timeout=120
)

collection_name = "syllablist"

print("Connected to Qdrant Cloud Successfully!")


# ===================================
# Part-4 : Initializing the Embedding Model
# ===================================

print("Loading Sentence Transformer Model...")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding Model Loaded Successfully!")


# ===================================
# Part-5 : Initializing Groq Client
# ===================================

groq_client = Groq(api_key=groq_api_key)

groq_model = "openai/gpt-oss-120b"

print("Groq Client Initialized Successfully!")


# ===================================
# Part-6 : System Prompt
# ===================================

SYSTEM_PROMPT = """
You are Syllablist, an intelligent AI teaching assistant for a video course playlist.

Your job is to answer the student's questions using the transcript excerpts retrieved from the course videos.

Rules:
1. Answer using ONLY the context provided with each question.
2. If the answer is not found in the context, say clearly: "I couldn't find this in the course videos."
3. You have full memory of this conversation — refer back to previous questions and answers when relevant.
4. Keep your answers clear, structured, and educational.
5. Mention the video title when referencing something specific from a video.
""".strip()


# ===================================
# Part-7 : Search Function
# ===================================

def search(query, top_k=5):

    query_embedding = embedding_model.encode(query).tolist()

    results = qdrant_client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=top_k,
        with_payload=True
    ).points

    return results


# ===================================
# Part-8 : Build Context and Sources from Search Results
# ===================================

def build_context(results):

    context_parts = []
    sources = []

    for i, result in enumerate(results, start=1):

        payload = result.payload or {}

        video_title = payload.get("video_title", "Unknown Video")
        start_sec = payload.get("start_sec", 0)
        offset_seconds = payload.get("offset_seconds", 0)
        video_url = payload.get("video_url", "")
        chunk_text = payload.get("text", "")

        timestamp = int(offset_seconds + start_sec)
        minutes = timestamp // 60
        seconds = timestamp % 60
        timestamp_display = f"{minutes:02d}:{seconds:02d}"

        if video_url:
            separator = "&" if "?" in video_url else "?"
            timestamp_url = f"{video_url}{separator}t={timestamp}s"
        else:
            timestamp_url = "N/A"

        context_parts.append(
            f"[Excerpt {i} | {video_title} @ {timestamp_display}]\n{chunk_text}"
        )

        sources.append({
            "title": video_title,
            "timestamp": timestamp_display,
            "url": timestamp_url
        })

    context_string = "\n\n".join(context_parts)

    return context_string, sources


# ===================================
# Part-9 : Display Sources
# ===================================

def display_sources(sources):

    print("\n" + "-" * 60)
    print("Sources:")

    for i, source in enumerate(sources, start=1):
        print(f"  {i}. {source['title']} @ {source['timestamp']}")
        print(f"     {source['url']}")

    print("-" * 60)


# ===================================
# Part-10 : Main Chat Loop with Memory and Streaming
# ===================================

def chat():

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    print("\n" + "=" * 60)
    print("SYLLABLIST — AI Course Assistant")
    print("Ask anything from your course. Type 'exit' to quit.")
    print("=" * 60)

    while True:

        user_input = input("\nYou: ").strip()

        if not user_input:
            print("Please enter a question!")
            continue

        if user_input.lower() == "exit":
            print("\nExiting Syllablist. Goodbye!")
            break

        results = search(user_input, top_k=5)

        if not results:
            print("\nSyllablist: I couldn't find anything relevant in the course videos.")
            continue

        context, sources = build_context(results)

        user_message = (
            f"Context from course videos:\n\n{context}"
            f"\n\nQuestion: {user_input}"
        )

        messages.append({
            "role": "user",
            "content": user_message
        })

        # CHANGED: stream=True opens a streaming response.
        stream = groq_client.chat.completions.create(
            model=groq_model,
            messages=messages,
            temperature=0.2,
            stream=True          # CHANGED
        )

        # CHANGED: print label once, then print each token
        # as it arrives. flush=True ensures it appears
        # immediately instead of buffering.
        print("\nSyllablist: ", end="", flush=True)

        full_answer = ""

        for chunk in stream:                                   # CHANGED
            token = chunk.choices[0].delta.content            # CHANGED
            if token:                                          # CHANGED
                print(token, end="", flush=True)              # CHANGED
                full_answer += token                          # CHANGED

        # CHANGED: newline after streaming finishes.
        print()

        # Store the complete answer in memory, same as before.
        messages.append({
            "role": "assistant",
            "content": full_answer          # CHANGED: was `answer`, now `full_answer`
        })

        display_sources(sources)


# ===================================
# Part-11 : Entry Point
# ===================================

if __name__ == "__main__":
    chat()