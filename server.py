from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import torch
from pyannote.audio import Pipeline
from faster_whisper import WhisperModel
import ffmpeg
import tempfile
import os
import gc
from pydub import AudioSegment
from dotenv import load_dotenv
import os
import yt_dlp
import re
import subprocess

def format_duration(seconds):
    """Format duration in human readable format"""
    if seconds < 60:
        return f"{seconds:.1f} seconds"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.0f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {minutes}m {secs:.0f}s"

# Load environment variables
load_dotenv()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Initialize models
device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "float16" if device == "cuda" else "int8"
print(f"Using device: {device} with compute_type: {compute_type}")

# Lazy loading - models will be loaded on first request
whisper_model = None
print("Whisper model will be loaded on first request")

HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    raise ValueError("HF_TOKEN not found in environment variables. Please set up your .env file with your Hugging Face token.")

# Don't load diarization yet - load on demand
diarization_pipeline = None

def load_whisper_model():
    """Load Whisper model on demand"""
    global whisper_model
    if whisper_model is None:
        print("Loading Whisper model...")
        whisper_model = WhisperModel("large-v3", device=device, compute_type=compute_type)
        print("Whisper model loaded")
    return whisper_model

def load_diarization():
    global diarization_pipeline
    if diarization_pipeline is None:
        original_load = torch.load
        torch.load = lambda *args, **kwargs: original_load(*args, **{**kwargs, 'weights_only': False})
        try:
            diarization_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=HF_TOKEN
            )
            # Only use GPU if available
            if device == "cuda":
                diarization_pipeline.to(torch.device("cuda"))
            else:
                print("Running diarization on CPU")
            print("Diarization pipeline loaded")
        finally:
            torch.load = original_load
    return diarization_pipeline

def is_youtube_url(url):
    """Check if the input is a YouTube URL"""
    youtube_pattern = r'(https?://)?(www\.)?(youtube\.com/watch\?v=|youtu\.be/|youtube\.com/embed/)[\w-]+'
    return re.match(youtube_pattern, url) is not None

def download_youtube_audio(youtube_url):
    """Download audio from YouTube URL and return the path to the audio file"""
    temp_video_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
    temp_audio_path = tempfile.NamedTemporaryFile(delete=False, suffix='.wav').name
    
    try:
        # Get video info first
        info_loader = yt_dlp.YoutubeDL()
        info = info_loader.extract_info(youtube_url, download=False)
        
        # Check duration limit (1.5 hours = 5400 seconds)
        duration = info.get("duration", 0)
        if duration > 5400:
            raise Exception(f"YouTube video too long: {duration}s (max: 5400s)")
        
        # Download options - good quality audio
        ydl_opts = {
            "outtmpl": temp_video_path.replace('.mp4', '.%(ext)s'),  # Keep original extension
            "format": "bestaudio",  # GOOD quality audio for transcription
            "quiet": True,
            "no_warnings": True,
            "postprocessors": [],  # No postprocessors to avoid ffprobe issues
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([youtube_url])
        
        # Find the downloaded audio file by listing directory
        import glob
        base_name = temp_video_path.replace('.mp4', '')
        possible_files = glob.glob(f"{base_name}.*")
        
        downloaded_file = None
        if possible_files:
            downloaded_file = possible_files[0]  # Take the first match
        
        if not downloaded_file or not os.path.exists(downloaded_file):
            # Debug: list all files in temp directory
            temp_dir = os.path.dirname(temp_video_path)
            all_files = os.listdir(temp_dir)
            raise Exception(f"Could not find downloaded audio file. Found files: {all_files}")
        
        # Convert to WAV using ffmpeg (handles any audio format)
        cmd = [
            'ffmpeg', '-i', downloaded_file, 
            '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le', 
            '-b:a', '128k',  # Set bitrate to 128k
            temp_audio_path, '-y'
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        
        # Clean up downloaded file
        os.unlink(downloaded_file)
        
        return temp_audio_path, {
            "title": info.get("title", "Unknown"),
            "duration": duration,
            "duration_string": info.get("duration_string", "Unknown")
        }
            
    except Exception as e:
        # Clean up temp files on error
        for path in [temp_video_path, temp_audio_path]:
            if os.path.exists(path):
                os.unlink(path)
        raise e

def convert_to_wav(input_path, output_path):
    try:
        stream = ffmpeg.input(input_path)
        stream = ffmpeg.output(stream, output_path, acodec='pcm_s16le', ac=1, ar=16000)
        ffmpeg.run(stream, overwrite_output=True, quiet=True)
        return True
    except Exception as e:
        print(f"FFmpeg conversion error: {e}")
        return False

def split_audio(audio_path, chunk_duration_ms=120000):  # 2 minute chunks
    audio = AudioSegment.from_wav(audio_path)
    chunks = []
    for i in range(0, len(audio), chunk_duration_ms):
        chunk = audio[i:i + chunk_duration_ms]
        chunk_path = tempfile.NamedTemporaryFile(delete=False, suffix='.wav').name
        chunk.export(chunk_path, format='wav')
        chunks.append({
            'path': chunk_path,
            'start_offset': i / 1000.0  # Convert to seconds
        })
    return chunks

def get_speaker_at_time(diarization, time):
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        if turn.start <= time <= turn.end:
            return speaker
    return "Unknown"

@app.post("/api/transcribe")
async def transcribe(
    audio: UploadFile = File(None),
    youtube_url: str = Form(None),
    file_url: str = Form(None),
    num_speakers: int = Form(2),
    language: str = Form("auto")
):
    import time
    start_time = time.time()
    
    # Validate input
    if not audio and not youtube_url and not file_url:
        raise HTTPException(status_code=400, detail="No audio file, YouTube URL, or file URL provided")
    
    if audio and (youtube_url or file_url):
        raise HTTPException(status_code=400, detail="Provide either audio file OR URL, not both")
    
    if youtube_url and file_url:
        raise HTTPException(status_code=400, detail="Provide either YouTube URL OR file URL, not both")
    
    input_file = None
    wav_file = None
    chunk_files = []
    youtube_file = None
    video_info = None
    is_video_file = False
    
    try:
        # Handle YouTube URL or uploaded file
        if youtube_url and is_youtube_url(youtube_url):
            # Download audio from YouTube
            wav_file, video_info = download_youtube_audio(youtube_url)
            input_file = wav_file
            youtube_file = wav_file
        elif file_url:
            # Download audio from file URL
            import requests
            response = requests.get(file_url, stream=True)
            response.raise_for_status()
            
            # Save downloaded file
            temp_download = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
            temp_download.close()
            
            with open(temp_download.name, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            # Convert to WAV
            wav_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav').name
            cmd = [
                'ffmpeg', '-i', temp_download.name, 
                '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le', 
                wav_file, '-y'
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            os.unlink(temp_download.name)
            
            input_file = wav_file
            youtube_file = wav_file
        elif audio:
            # Save uploaded file
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio.filename)[1]) as tmp:
                content = await audio.read()
                tmp.write(content)
                input_file = tmp.name
            
            # Check if it's a video file and extract audio if needed
            video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv', '.wmv', '.m4v']
            file_ext = os.path.splitext(audio.filename)[1].lower()
            
            if file_ext in video_extensions:
                # It's a video file - extract audio
                is_video_file = True
                print(f"Video file detected: {audio.filename}, extracting audio...")
                
                # Extract audio from video
                audio_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav').name
                cmd = [
                    'ffmpeg', '-i', input_file,
                    '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le',
                    '-y', audio_file
                ]
                result = subprocess.run(cmd, check=True, capture_output=True, text=True)
                
                # Replace input_file with extracted audio
                os.unlink(input_file)  # Remove video file
                input_file = audio_file  # Use extracted audio
                print(f"Audio extracted successfully: {audio_file}")
        else:
            return {"error": "Either audio file or YouTube URL must be provided"}
        
        # Convert to WAV if needed
        if not input_file.lower().endswith('.wav'):
            wav_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav').name
            if not convert_to_wav(input_file, wav_file):
                return {"error": "Failed to convert audio file"}
            input_file = wav_file
        
        # Clear GPU memory before starting
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        
        # Split audio into chunks
        chunks = split_audio(input_file)
        chunk_files = [c['path'] for c in chunks]
        
        all_segments = []
        
        # Process each chunk
        for chunk_info in chunks:
            chunk_path = chunk_info['path']
            offset = chunk_info['start_offset']
            
            # Transcribe chunk
            lang = None if language == "auto" else language
            model = load_whisper_model()  # Load model on first use
            segments, info = model.transcribe(
                chunk_path, 
                language=lang,
                vad_filter=True
            )
            segments_list = list(segments)
            
            # Clear memory after transcription
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            
            # Diarize chunk if multiple speakers
            if num_speakers > 1:
                pipeline = load_diarization()
                diarization = pipeline(chunk_path, num_speakers=num_speakers)
                
                for segment in segments_list:
                    mid_time = (segment.start + segment.end) / 2
                    speaker = get_speaker_at_time(diarization, mid_time)
                    all_segments.append({
                        "start": segment.start + offset,
                        "end": segment.end + offset,
                        "text": segment.text.strip(),
                        "speaker": speaker
                    })
                
                # Clear diarization from memory
                del diarization
            else:
                for s in segments_list:
                    all_segments.append({
                        "start": s.start + offset,
                        "end": s.end + offset,
                        "text": s.text.strip(),
                        "speaker": "Speaker 1"
                    })
            
            # Clear memory after each chunk
            del segments_list
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        
        response_data = {
            "segments": all_segments,
            "language": info.language if hasattr(info, 'language') else language
        }
        
        # Add YouTube video info if available
        if video_info:
            response_data["video_info"] = video_info
        
        # Calculate timing and ratio
        end_time = time.time()
        processing_time = end_time - start_time
        
        # Get audio duration
        audio_duration = 0
        if video_info and "duration" in video_info:
            audio_duration = video_info["duration"]
        else:
            # Get duration from audio file
            try:
                import ffmpeg
                probe = ffmpeg.probe(input_file)
                audio_duration = float(probe['streams'][0]['duration'])
            except:
                audio_duration = 0
        
        # Calculate processing ratio
        if audio_duration > 0:
            ratio = audio_duration / processing_time
        else:
            ratio = 0
        
        # Add timing info
        response_data["timing"] = {
            "processing_time": processing_time,
            "audio_duration": audio_duration,
            "processing_ratio": ratio,
            "formatted_time": format_duration(processing_time),
            "formatted_ratio": f"{ratio:.2f}x" if ratio > 0 else "N/A"
        }
        
        return response_data
    
    except Exception as e:
        return {"error": str(e)}
    
    finally:
        # Cleanup
        if input_file and os.path.exists(input_file):
            os.unlink(input_file)
        if wav_file and os.path.exists(wav_file):
            os.unlink(wav_file)
        if youtube_file and os.path.exists(youtube_file):
            os.unlink(youtube_file)
        for chunk_file in chunk_files:
            if os.path.exists(chunk_file):
                os.unlink(chunk_file)
        
        # Final memory cleanup
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

@app.get("/api/health")
async def health():
    return {
        "status": "running",
        "device": device,
        "diarization_available": True,
        "whisper_model_loaded": whisper_model is not None,
        "message": "Whisper model loads on first transcription request"
    }

# Add after the imports
from fastapi.staticfiles import StaticFiles

@app.get("/")
async def root():
    return FileResponse("index.html")

if __name__ == "__main__":
    import uvicorn
    import socket
    hostname = socket.gethostbyname(socket.gethostname())
    print("\n" + "="*50)
    print(f"Starting server on http://{hostname}:8000")
    print("="*50)
    uvicorn.run(app, host="0.0.0.0", port=8000)
