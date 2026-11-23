import json
from pathlib import Path

from faster_whisper import WhisperModel, BatchedInferencePipeline


class AudioTranscriber:

    def __init__(self):
        print("Loading Whisper large-v3 on NVIDIA GPU...")

        self.model = WhisperModel(
            "large-v3",
            device="cuda",
            compute_type="int8_float16"
        )

        self.pipeline = BatchedInferencePipeline(
            model=self.model
        )

        print("Whisper model loaded successfully!")

    def transcribe_audio(self, audio_path, language="en"):  # CHANGED: "hi" → "en"

        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        output_dir = Path("data/transcripts")
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = (
            output_dir / f"{audio_path.stem}_{language}.json"
        )

        # Reuse an existing transcript.
        if output_file.exists():
            print(f"Using cached transcript: {output_file}")

            with open(output_file, "r", encoding="utf-8") as file:
                return json.load(file)

        print(f"\nTranscribing: {audio_path.name}")
        print(f"Language: {language}")

        segments, info = self.pipeline.transcribe(
            str(audio_path),
            language=language,
            task="transcribe",
            beam_size=5,
            batch_size=8,      # CHANGED: 1 → 8 (8x faster, same quality)
            vad_filter=True
        )

        transcript_segments = []

        for segment in segments:

            segment_data = {
                "start": round(segment.start, 2),
                "end": round(segment.end, 2),
                "text": segment.text.strip()
            }

            transcript_segments.append(segment_data)

            print(
                f"[{segment.start:.2f}s - {segment.end:.2f}s] "
                f"{segment.text}"
            )

        transcript_data = {
            "audio_file": audio_path.name,
            "model": "large-v3",
            "requested_language": language,
            "detected_language": info.language,
            "duration": info.duration,
            "segments": transcript_segments
        }

        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(
                transcript_data,
                file,
                ensure_ascii=False,
                indent=4
            )

        print(f"Transcript saved: {output_file}")

        return transcript_data


def main():

    manifest_file = Path("data/video_manifest.json")
    audio_dir = Path("audio")

    with open(manifest_file, "r", encoding="utf-8") as file:
        videos = json.load(file)

    print("=" * 60)
    print("PLAYLIST TRANSCRIPTION")
    print(f"Total videos in playlist: {len(videos)}")
    print("=" * 60)

    transcriber = AudioTranscriber()

    completed = 0
    skipped = 0
    failed = []

    for index, video in enumerate(videos, start=1):

        audio_path = audio_dir / video["audio_file"]

        transcript_file = (
            Path("data/transcripts")
            / f"{audio_path.stem}_en.json"  # CHANGED: _hi → _en
        )

        print("\n" + "=" * 60)
        print(f"VIDEO {index}/{len(videos)}")
        print(f"Title: {video['video_title']}")
        print("=" * 60)

        if transcript_file.exists():
            print(f"Transcript already exists: {transcript_file}")
            print("Skipping transcription.")

            skipped += 1
            continue

        try:
            transcriber.transcribe_audio(
                audio_path,
                language="en"   # CHANGED: "hi" → "en"
            )

            completed += 1

        except Exception as error:

            print(f"ERROR: Could not transcribe {video['audio_file']}")
            print(f"Reason: {error}")

            failed.append(video["audio_file"])

    print("\n" + "=" * 60)
    print("TRANSCRIPTION SUMMARY")
    print("=" * 60)

    print(f"Total videos: {len(videos)}")
    print(f"Newly transcribed: {completed}")
    print(f"Already transcribed: {skipped}")
    print(f"Failed: {len(failed)}")

    if failed:
        print("\nVideos that failed:")

        for filename in failed:
            print(f"- {filename}")

    print("=" * 60)


if __name__ == "__main__":
    main()