import os
import sys
import argparse
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

def transcribe_audio(file_path):
    """
    Transcribes the given audio file using OpenAI's Whisper model.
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

    print(f"Transcribing '{file_path}'...")
    
    try:
        with open(file_path, "rb") as audio_file:
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file
            )
        return transcript.text
    except Exception as e:
        print(f"An error occurred during transcription: {e}")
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
