#!/usr/bin/env python3
"""
Transcription script using whisper-timestamped.

This script takes a song with vocals, a minus track (without vocals), and lyrics file,
and produces word-level timestamped transcription.

Usage:
    python main.py --song <song_path> --minus <minus_path> --lyrics <lyrics_path>
"""

import argparse
import json
import whisper_timestamped as whisper


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Transcribe audio with word-level timestamps using whisper-timestamped"
    )
    parser.add_argument(
        "--song",
        type=str,
        required=True,
        help="Path to the song with vocals"
    )
    parser.add_argument(
        "--minus",
        type=str,
        required=True,
        help="Path to the song without vocals (minus track)"
    )
    parser.add_argument(
        "--lyrics",
        type=str,
        required=True,
        help="Path to the lyrics file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file path (default: print to stdout)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="base",
        help="Whisper model to use (default: base). Options: tiny, base, small, medium, large"
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language code for the audio (default: auto-detect)"
    )
    return parser.parse_args()


def load_lyrics(lyrics_path):
    """Load lyrics from file."""
    with open(lyrics_path, 'r', encoding='utf-8') as f:
        return f.read()


def transcribe_audio(audio_path, model_name, language=None):
    """
    Transcribe audio using whisper-timestamped.
    
    Returns list of segments with word-level timestamps in format:
    [{word, start, end, confidence}, ...]
    """
    # Load the model
    model = whisper.load_model(model_name)
    
    # Transcribe with word-level timestamps
    result = whisper.transcribe(
        model,
        audio_path,
        language=language,
        verbose=False
    )
    
    # Extract word-level timestamps
    word_timestamps = []
    
    for segment in result.get('segments', []):
        for word_info in segment.get('words', []):
            word_entry = {
                'word': word_info['text'],
                'start': word_info['start'],
                'end': word_info['end'],
                'confidence': word_info.get('confidence', 1.0)
            }
            word_timestamps.append(word_entry)
    
    return word_timestamps


def main():
    """Main entry point."""
    args = parse_args()
    
    # Validate input files exist
    import os
    for path_arg, name in [(args.song, "song"), (args.minus, "minus"), (args.lyrics, "lyrics")]:
        if not os.path.exists(path_arg):
            print(f"Error: {name} file not found: {path_arg}")
            return 1
    
    # Load lyrics (for reference/validation if needed)
    lyrics = load_lyrics(args.lyrics)
    print(f"Loaded lyrics from: {args.lyrics}")
    
    # Transcribe the song with vocals
    print(f"Transcribing song: {args.song}")
    print(f"Using model: {args.model}")
    
    word_timestamps = transcribe_audio(
        args.song,
        args.model,
        args.language
    )
    
    # Output results
    output_json = json.dumps(word_timestamps, indent=2, ensure_ascii=False)
    
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(output_json)
        print(f"Results saved to: {args.output}")
    else:
        print("\nWord-level timestamps:")
        print(output_json)
    
    return 0


if __name__ == "__main__":
    exit(main())