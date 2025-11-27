#!/usr/bin/env python3
"""
Push-to-Talk Speech-to-Text for Linux (GPU accelerated)
Press F7 to start recording, F7 again to stop and transcribe.
"""

import subprocess
import tempfile
import wave
import os
import signal
import sys
from pathlib import Path
from threading import Thread, Event, Lock

import pyaudio
from pynput import keyboard

# Configuration
WHISPER_CLI = Path(__file__).parent / "whisper.cpp" / "build" / "bin" / "whisper-cli"
WHISPER_MODEL = Path(__file__).parent / "whisper.cpp" / "models" / "ggml-medium.en.bin"
HOTKEY = keyboard.Key.f7

# Audio settings
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK = 1024
FORMAT = pyaudio.paInt16


class PushToTalk:
    def __init__(self):
        self.is_recording = False
        self.audio_frames = []
        self.stop_event = Event()
        self.record_thread = None
        self.audio = pyaudio.PyAudio()
        self.last_toggle_time = 0
        self.stream = None
        self.stream_lock = Lock()

        if not WHISPER_CLI.exists():
            print(f"Error: whisper-cli not found at {WHISPER_CLI}")
            sys.exit(1)
        if not WHISPER_MODEL.exists():
            print(f"Error: Model not found at {WHISPER_MODEL}")
            sys.exit(1)

    def record_audio(self):
        """Record audio from microphone."""
        try:
            # Wait BEFORE opening the stream to avoid capturing old audio
            import time
            print("⏱️  Get ready...")
            time.sleep(0.8)

            # NOW open the stream - fresh audio only
            self.stream = self.audio.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK
            )

            print("🎤 Recording NOW - speak! (press F7 to stop)")
            self.audio_frames = []

            while not self.stop_event.is_set():
                try:
                    data = self.stream.read(CHUNK, exception_on_overflow=False)
                    self.audio_frames.append(data)
                except:
                    break  # Stream was closed externally

            # Clean up stream (thread-safe)
            with self.stream_lock:
                if self.stream:
                    try:
                        self.stream.stop_stream()
                        self.stream.close()
                    except:
                        pass
                    self.stream = None

        except Exception as e:
            print(f"Error: {e}")
            self.is_recording = False

    def save_audio(self, filename):
        """Save recorded audio to WAV file."""
        with wave.open(filename, 'wb') as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(self.audio.get_sample_size(FORMAT))
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(b''.join(self.audio_frames))

    def transcribe(self, audio_file):
        """Run whisper.cpp on the audio file."""
        try:
            result = subprocess.run(
                [
                    str(WHISPER_CLI),
                    "-m", str(WHISPER_MODEL),
                    "-f", audio_file,
                    "-nt",  # no timestamps
                    "-fa",  # flash attention
                ],
                capture_output=True,
                text=True,
                timeout=30
            )

            # Extract transcription (skip whisper info lines)
            lines = result.stdout.strip().split('\n')
            text_lines = [
                line.strip() for line in lines
                if line.strip() and not any(line.startswith(p) for p in
                    ['whisper_', 'main:', 'ggml_', 'system_info', 'Device'])
            ]
            return ' '.join(text_lines).strip()

        except Exception as e:
            print(f"Transcription error: {e}")
            return ""

    def type_text(self, text):
        """Type the text into the active window."""
        if not text:
            print("⚠️  No text to type (empty)")
            return

        print(f"⌨️  Typing: '{text}'")
        try:
            # Use ydotool for Wayland with 0ms delay for instant typing
            result = subprocess.run(
                ['ydotool', 'type', '--key-delay', '0', text],
                check=True,
                capture_output=True,
                text=True
            )
            print("✅ Typed successfully")
        except Exception as e:
            print(f"❌ Error typing: {e}")
            if hasattr(e, 'stderr'):
                print(f"   stderr: {e.stderr}")

    def toggle_recording(self):
        """Toggle recording on/off."""
        import time

        # Debounce - ignore if pressed within 0.3 seconds
        now = time.time()
        if now - self.last_toggle_time < 0.3:
            return
        self.last_toggle_time = now

        if not self.is_recording:
            # Start recording
            print("▶️  Starting recording...")
            self.is_recording = True
            self.stop_event.clear()
            self.record_thread = Thread(target=self.record_audio)
            self.record_thread.start()
        else:
            # Stop recording and transcribe
            print("⏹️  Stopping recording...")
            self.is_recording = False
            self.stop_event.set()

            # Let the recording thread close the stream naturally to avoid segfault
            self.record_thread.join(timeout=2)

            if not self.audio_frames:
                print("No audio recorded")
                return

            print("⏳ Transcribing...")

            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
                temp_file = f.name

            try:
                self.save_audio(temp_file)
                text = self.transcribe(temp_file)
                if text:
                    print(f"✅ {text}")
                    self.type_text(text)
                else:
                    print("❌ No transcription")
            finally:
                os.unlink(temp_file)

    def on_press(self, key):
        if key == HOTKEY:
            self.toggle_recording()

    def run(self):
        print("=" * 50)
        print("  Push-to-Talk STT (GPU: RTX 4090)")
        print("=" * 50)
        print(f"  F7 = Start recording")
        print(f"  F7 = Stop & transcribe")
        print("  Ctrl+C = Exit")
        print("=" * 50)

        signal.signal(signal.SIGINT, lambda s, f: sys.exit(0))

        with keyboard.Listener(on_press=self.on_press) as listener:
            listener.join()

    def cleanup(self):
        self.audio.terminate()


if __name__ == "__main__":
    ptt = PushToTalk()
    try:
        ptt.run()
    finally:
        ptt.cleanup()
