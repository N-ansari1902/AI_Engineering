import json
import re
from pathlib import Path
from collections import Counter


# Chunking configuration
CHUNK_SECONDS = 75
CHUNK_OVERLAP_SECONDS = 15
MIN_CHUNK_WORDS = 15


def is_repetitive(text, threshold=0.6):
    """Detect chunks dominated by repeated sentences."""

    sentences = [
        sentence.strip().lower()
        for sentence in re.split(r"[.!?\n]+", text)
        if sentence.strip()
    ]

    if len(sentences) < 3:
        return False

    most_common = Counter(sentences).most_common(1)[0][1]

    return most_common / len(sentences) >= threshold


def chunk_segments(video, segments):
    """Merge timestamped Whisper segments into overlapping chunks."""

    segments = [
        segment for segment in segments
        if segment["text"].strip()
    ]

    if not segments:
        return []

    chunks = []
    i = 0

    while i < len(segments):

        window_start = segments[i]["start"]
        target_end = window_start + CHUNK_SECONDS

        j = i

        while (
            j < len(segments)
            and (
                j == i
                or segments[j]["end"] - window_start <= CHUNK_SECONDS
            )
        ):
            j += 1

        body_segments = segments[i:j]

        body = " ".join(
            segment["text"].strip()
            for segment in body_segments
        ).strip()

        start_sec = int(body_segments[0]["start"])
        end_sec = int(body_segments[-1]["end"])

        enough_words = len(body.split()) >= MIN_CHUNK_WORDS

        if enough_words and not is_repetitive(body):

            chunks.append({
                "chunk_id": f"{video['video_id']}:{start_sec}",
                "video_id": video["video_id"],
                "video_title": video["video_title"],
                "playlist_name": video["playlist_name"],
                "playlist_position": video["playlist_position"],
                "video_url": video["video_url"],
                "offset_seconds": video["offset_seconds"],
                "start_sec": start_sec,
                "end_sec": end_sec,
                "text": f"{video['video_title']}\n\n{body}"
            })

        if j >= len(segments):
            break

        overlap_start = (
            body_segments[-1]["end"] - CHUNK_OVERLAP_SECONDS
        )

        next_i = j

        for k in range(i + 1, j):
            if segments[k]["end"] > overlap_start:
                next_i = k
                break

        i = max(next_i, i + 1)

    return chunks


def main():

    manifest_file = Path("data/video_manifest.json")
    transcript_dir = Path("data/transcripts")
    output_dir = Path("data/chunks")

    output_dir.mkdir(parents=True, exist_ok=True)

    with open(manifest_file, "r", encoding="utf-8") as file:
        videos = json.load(file)

    all_chunks = []

    for video in videos:

        audio_stem = Path(video["audio_file"]).stem

        transcript_file = (
            transcript_dir / f"{audio_stem}_en.json"  # CHANGED: _hi → _en
        )

        if not transcript_file.exists():
            print(f"Transcript not found: {audio_stem}")
            continue

        with open(transcript_file, "r", encoding="utf-8") as file:
            transcript = json.load(file)

        print(f"\nChunking: {video['video_title']}")

        video_chunks = chunk_segments(
            video,
            transcript["segments"]
        )

        all_chunks.extend(video_chunks)

        print(f"Chunks created: {len(video_chunks)}")

    output_file = output_dir / "chunks.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            all_chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 50)
    print(f"Total chunks created: {len(all_chunks)}")
    print(f"Chunks saved to: {output_file}")
    print("=" * 50)


if __name__ == "__main__":
    main()