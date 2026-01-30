# STT-BG-diar-whisper

![App Screenshot](audio-diar.png)

 🎙️ Local Audio Transcription with Speaker Separation

A powerful web-based application for transcribing audio files with speaker diarization using OpenAI's Whisper model and PyAnnote. This application supports local file uploads, YouTube videos, and direct media URLs with real-time processing statistics.

## Platform Support

**This project is developed and tested on Debian 13 (Trixie)**. While it may work on other Linux distributions, macOS, and Windows, some dependencies and installation steps might vary.

## Features

- **Audio Transcription**: High-quality speech-to-text using OpenAI's Whisper model
- **Speaker Diarization**: Automatic speaker identification and segmentation
- **Multi-language Support**: Support for multiple languages with auto-detection
- **Multiple Input Methods**: Unified drag & drop, file browse, and URL support
- **Web Interface**: Clean, responsive web UI with single media input area
- **GPU/CPU Support**: Automatic detection and utilization of GPU when available
- **Chunk Processing**: Handles large audio files by processing in chunks
- **YouTube Support**: Direct processing of YouTube videos with optimized audio extraction
- **Video File Support**: Automatic audio extraction from video files
- **Processing Statistics**: Real-time timing and performance metrics
- **Export Functionality**: Export transcriptions with speaker labels and timestamps

## Requirements

- Python 3.11
- **FFmpeg** (required for audio processing and YouTube video handling)
- CUDA (optional, for GPU acceleration)
- Hugging Face token (for diarization model)

## FFmpeg Installation

**FFmpeg is essential** for this application as it handles:
- Audio format conversion
- YouTube video audio extraction
- Audio processing for transcription

### Debian 13 Installation
```bash
sudo apt update
sudo apt install ffmpeg
```

### Ubuntu/Debian (other versions):
```bash
sudo apt update
sudo apt install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

**Windows:**
Download from [FFmpeg official website](https://ffmpeg.org/download.html) and add to PATH.

**Verification:**
```bash
ffmpeg -version
```

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd STT-BG-diar-whisper
```

### 2. Set Up Python Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies based on your setup:
```

#### For CPU-only Installation:

```bash
pip install -r requirement.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

#### For GPU Installation (CUDA 12.1):

```bash
pip install -r requirement-GPU.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

### 3. Install FFmpeg

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

**Windows:**
Download from [FFmpeg official website](https://ffmpeg.org/download.html) and add to PATH.

### 4. Set Up Environment Variables

1. Copy the example environment file:
```bash
cp .env.example .env
```

2. Edit the `.env` file with your Hugging Face token:
```bash
HF_TOKEN=your_huggingface_token_here
```

**Important**: Before using the diarization models, you must manually accept the terms of service on Hugging Face:
1. Visit [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
2. Read and accept the terms and conditions
3. Visit [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
4. Read and accept the terms and conditions

Without accepting these terms, the models will not download and the application will fail.

### 5. whisper.cpp Setup (Optional)

The whisper.cpp folder is included for reference but doesn't need to be downloaded or compiled separately. The application uses the Python-based faster-whisper implementation.

If you want to use whisper.cpp separately:

```bash
cd whisper.cpp
mkdir build
cd build
cmake ..
cmake --build . --config Release
```

## Usage

### Running the Application

```bash
python server.py
```

The server will start on `http://0.0.0.0:8000`. Open this URL in your web browser.

### API Documentation

When the server is running, you can access the interactive FastAPI documentation at:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

These interfaces provide:
- Interactive API testing
- Parameter documentation
- Response examples
- Real-time API exploration

### Using the Web Interface

The application provides a **unified media input interface**:

#### **🔗 Media or URL Input**
- **Drag & Drop Area**: Accepts audio files, video files, or any URL
- **URL Input Field**: Paste YouTube links or direct media file URLs
- **Smart Detection**: Automatically identifies input type and routes to correct pipeline
- **File Browse**: Local file upload for audio and video files

#### **Supported Input Types:**
- **Audio Files**: WAV, MP3, M4A, FLAC, OGG, and more
- **Video Files**: MP4, AVI, MOV, MKV, WebM, FLV, WMV (audio automatically extracted)
- **YouTube URLs**: youtube.com/watch?v=, youtu.be/, youtube.com/embed/
- **Direct Media URLs**: Any HTTP/HTTPS link to audio or video files

#### **Configuration:**
- **Number of speakers** (1-5)
- **Language** (auto-detect or specific language)

#### **Processing:**
- **Single "Start Transcription" button** for all input types
- **Real-time processing statistics** with timing and performance metrics
- **Smart backend routing** automatically handles different input types

#### **Results:**
- Transcription appears with speaker labels and timestamps
- **Processing Statistics**: Shows processing time, audio duration, and speed ratio
- **Export** option to download transcript as text file

### Supported Input Formats

**Audio Files:**
- WAV
- MP3
- M4A
- FLAC
- OGG
- And other formats supported by FFmpeg

**Video Files:**
- MP4
- AVI
- MOV
- MKV
- WebM
- FLV
- WMV
- M4V

**URLs:**
- YouTube (youtube.com, youtu.be, youtube.com/embed)
- Direct media file links (HTTP/HTTPS)

**YouTube URLs:**
- youtube.com/watch?v=VIDEO_ID
- youtu.be/VIDEO_ID
- youtube.com/embed/VIDEO_ID

**Note**: YouTube videos are limited to 1.5 hours (5400 seconds) for processing. Audio is extracted at 128 kbps MP3 quality for optimal processing speed and quality balance.

## API Endpoints

### POST /api/transcribe

Transcribe audio from uploaded file, YouTube URL, or direct media URL.

**Parameters:**
- `audio` (file, optional): Audio or video file to transcribe
- `youtube_url` (string, optional): YouTube video URL
- `file_url` (string, optional): Direct media file URL
- `num_speakers` (integer): Number of speakers (1-5, default: 2)
- `language` (string): Language code or "auto" for auto-detection

**Response:**
```json
{
  "segments": [
    {
      "start": 0.0,
      "end": 5.2,
      "text": "Hello, this is speaker one.",
      "speaker": "SPEAKER_00"
    }
  ],
  "language": "en",
  "timing": {
    "processing_time": 45.2,
    "audio_duration": 180.0,
    "processing_ratio": 3.98,
    "formatted_time": "45.2 seconds",
    "formatted_ratio": "3.98x"
  }
}
```

Note: `video_info` is only included when processing YouTube URLs.

### GET /api/health

Check server status and available features.

**Response:**
```json
{
  "status": "running",
  "device": "cuda",
  "diarization_available": true
}
```

## Configuration

### Model Settings

The application uses:
- **Whisper Model**: `large-v3` (can be changed in `server.py`)
- **Diarization Model**: `pyannote/speaker-diarization-3.1`
- **Chunk Duration**: 2 minutes (configurable)

### Performance Tuning

- **GPU Memory**: The app automatically clears GPU memory between chunks
- **Chunk Size**: Adjust `chunk_duration_ms` in `server.py` for different file sizes
- **Model Size**: Change Whisper model size for speed vs accuracy trade-off

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**:
   - Use CPU-only installation
   - Reduce chunk size
   - Close other GPU applications

2. **FFmpeg Not Found**:
   - Install FFmpeg and ensure it's in your PATH
   - Verify installation with `ffmpeg -version`

3. **Hugging Face Token Error**:
   - Ensure you have a valid token with proper permissions
   - Check that the token is correctly set in `server.py`

4. **Memory Issues**:
   - The app automatically manages memory with garbage collection
   - For very large files, consider reducing chunk duration

### Performance Tips

- **GPU**: Use CUDA for 5-10x speed improvement
- **Model Size**: Consider smaller models for faster processing
- **Chunk Duration**: Optimize based on your typical file sizes

## Development

### Project Structure

```
STT-BG-diar-whisper/
├── server.py              # FastAPI backend
├── index.html             # Web frontend
├── .env.example           # Environment variables template
├── .env                   # Your environment variables (don't commit)
├── requirement.txt        # CPU dependencies
├── requirement-GPU.txt    # GPU dependencies
├── whisper.cpp/          # Whisper C++ implementation (reference)
└── GOOD/                 # Additional files
```

### Key Components

- **server.py**: Main FastAPI application with transcription logic
- **index.html**: Responsive web interface
- **Audio Processing**: FFmpeg for conversion, pydub for manipulation
- **Models**: Whisper for transcription, PyAnnote for diarization

## License

This project builds upon several open-source components. Please refer to individual component licenses:

- [Whisper](https://github.com/openai/whisper) - MIT License
- [PyAnote Audio](https://github.com/pyannote/pyannote-audio) - MIT License
- [FastAPI](https://github.com/tiangolo/fastapi) - MIT License

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review the component documentation
3. Open an issue with detailed information about your environment and problem
