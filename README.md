# Push-to-Talk Speech-to-Text

A simple, fast push-to-talk speech-to-text app for Linux using whisper.cpp with GPU acceleration.

Press F7 to start recording, F7 again to stop. The transcribed text is automatically typed into your active window.

## Features

- Global hotkey (F7) works system-wide
- GPU accelerated (CUDA) for fast transcription
- Uses OpenAI's Whisper model via whisper.cpp
- Types directly into any active text field

## Requirements

- Linux (tested on Arch/Garuda)
- NVIDIA GPU with CUDA support
- Python 3.8+
- SDL2, xdotool

## Installation

### 1. Install system dependencies

```bash
# Arch/Garuda
sudo pacman -S sdl2 xdotool

# Ubuntu/Debian
sudo apt install libsdl2-dev xdotool
```

### 2. Clone and build whisper.cpp

```bash
cd /path/to/this/repo
git clone https://github.com/ggerganov/whisper.cpp.git
cd whisper.cpp

# Build with CUDA and SDL2 support
cmake -B build -DGGML_CUDA=ON -DWHISPER_SDL2=ON
cmake --build build --config Release -j$(nproc)

# Download a model (medium.en recommended for accuracy)
bash ./models/download-ggml-model.sh medium.en
```

### 3. Install Python dependencies

```bash
pip install pyaudio pynput
```

## Usage

```bash
python3 push_to_talk.py
```

- **F7** - Start recording
- **F7** - Stop recording & transcribe (text is typed into active window)
- **Ctrl+C** - Exit

## Models

Available models (in `whisper.cpp/models/`):

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| tiny.en | 75 MB | Fastest | Lower |
| base.en | 142 MB | Fast | Good |
| small.en | 466 MB | Medium | Better |
| medium.en | 1.5 GB | Slower | High |
| large | 3 GB | Slowest | Highest |

To change models, edit `WHISPER_MODEL` in `push_to_talk.py`.

## License

MIT
