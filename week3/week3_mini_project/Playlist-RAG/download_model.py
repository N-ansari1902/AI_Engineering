from faster_whisper import WhisperModel

print("Loading Whisper large-v3 on NVIDIA GPU...")

model = WhisperModel(
    "large-v3",
    device="cuda",
    compute_type="int8_float16"
)

print("\nSUCCESS!")
print("Whisper large-v3 is downloaded and loaded.")
print("GPU initialization completed.")