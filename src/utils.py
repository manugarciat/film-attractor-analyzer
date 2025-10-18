import subprocess
import sys

def get_video_duration(video_path: str) -> float:

    command = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except FileNotFoundError:
        print("Error: ffprobe no se encuentra. Asegúrate de que FFmpeg esté instalado y en el PATH del sistema.",
              file=sys.stderr)
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"Error al obtener la duración del video: {e.stderr}", file=sys.stderr)
        sys.exit(1)