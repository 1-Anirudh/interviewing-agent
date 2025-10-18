import whisper
import sounddevice as sd
import numpy as np
import tempfile
import scipy.io.wavfile as wav
import os

# Load the Whisper model once
model = whisper.load_model("base")

def listen(duration=5):
    """
    Records audio from the microphone for a given duration and transcribes it.

    Args:
        duration (int): The duration in seconds to record audio.

    Returns:
        str: The transcribed text.
    """
    print(f"🎙️ Speak now for {duration} seconds...")
    samplerate = 16000
    recording = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='int16')
    sd.wait()

    # Save to temp file
    temp_audio_file = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wav.write(f.name, samplerate, recording)
            temp_audio_file = f.name

        print("Transcribing...")
        result = model.transcribe(temp_audio_file)
        return result["text"]
    finally:
        if temp_audio_file and os.path.exists(temp_audio_file):
            os.remove(temp_audio_file)

if __name__ == "__main__":
    transcribed_text = listen(duration=5)
    print("You said:", transcribed_text)