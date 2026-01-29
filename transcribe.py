import os
import sys
import argparse
from openai import OpenAI
from dotenv import load_dotenv

from moviepy import VideoFileClip, AudioFileClip

# Load environment variables from .env file
load_dotenv()

def compress_audio(input_path, output_path=None):
    """
    Compresses audio/video file to a 64k bitrate MP3.
    Returns the path to the compressed file.
    """
    try:
        print(f"Compressing/Converting '{input_path}'...")
        
        # Use AudioFileClip which works for both audio and video files for audio extraction
        clip = AudioFileClip(input_path)
        
        if output_path is None:
            base_name = os.path.splitext(os.path.basename(input_path))[0]
            output_path = f"{base_name}_compressed.mp3"
        
        # Write to mp3 with 64k bitrate (good compromise for speech/size)
        clip.write_audiofile(output_path, bitrate="64k", logger=None)
        clip.close()
        return output_path
    except Exception as e:
        print(f"Error compressing audio: {e}")
        sys.exit(1)

def transcribe_audio(file_path):
    """
    Transcribes the given audio file using OpenAI's Whisper model.
    Handles video files and large audio files by compressing them first.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    
    if not api_key:
        print("Error: OPENAI_API_KEY not found in environment variables or .env file.")
        print("Please create a .env file with your API key: OPENAI_API_KEY=sk-...")
        sys.exit(1)

    client = OpenAI(api_key=api_key, base_url=base_url)

    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
        sys.exit(1)
        
    # Check file size (limit is 25MB, we use 24MB to be safe)
    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
    MAX_SIZE_MB = 24.0
    
    # Check if the file is a video or if it's too large
    video_extensions = {'.mp4', '.mkv', '.avi', '.mov', '.flv', '.wmv', '.webm'}
    _, ext = os.path.splitext(file_path)
    is_video = ext.lower() in video_extensions
    is_large = file_size_mb > MAX_SIZE_MB
    
    actual_audio_path = file_path
    temp_audio_created = False

    if is_video or is_large:
        reason = "Video file" if is_video else f"File too large ({file_size_mb:.2f}MB)"
        print(f"{reason} detected. Converting to compressed MP3...")
        actual_audio_path = compress_audio(file_path)
        temp_audio_created = True

    print(f"Transcribing '{actual_audio_path}'...")
    
    try:
        with open(actual_audio_path, "rb") as audio_file:
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file
            )
        
        # Cleanup temporary audio file if created from video
        if temp_audio_created and os.path.exists(actual_audio_path):
            os.remove(actual_audio_path)
            
        return transcript.text
    except Exception as e:
        print(f"An error occurred during transcription: {e}")
        # Try to cleanup even on error
        if temp_audio_created and os.path.exists(actual_audio_path):
            os.remove(actual_audio_path)
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Transcribe audio files using OpenAI Whisper API.")
    parser.add_argument("file_path", help="Path to the audio file (e.g., audio.mp3)")
    parser.add_argument("--output", "-o", help="Output text file path (optional)")
    
    args = parser.parse_args()
    
    # Determine output path
    if args.output:
        output_path = args.output
    else:
        # Default to 'transcricoes' folder with same basename
        output_dir = "transcricoes"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        base_name = os.path.splitext(os.path.basename(args.file_path))[0]
        output_path = os.path.join(output_dir, f"{base_name}.txt")

    transcript_text = transcribe_audio(args.file_path)
    
    print("\n--- Transcription ---\n")
    print(transcript_text)
    print("\n---------------------\n")
    
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(transcript_text)
        print(f"Transcription saved to '{output_path}'")
    except Exception as e:
        print(f"Error saving to file: {e}")

if __name__ == "__main__":
    main()
