import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path


MODELS = {
    "tiny": "ggml-tiny-q5_1.bin",
    "base": "ggml-base-q5_1.bin",
    "small": "ggml-small-q5_1.bin",
}


def main():
    parser = argparse.ArgumentParser(description="Ejecuta whisper.cpp y guarda metadatos.")
    parser.add_argument("--audio", required=True, help="Archivo WAV de entrada.")
    parser.add_argument(
        "--model",
        required=True,
        choices=MODELS.keys(),
        help="Modelo a utilizar."
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directorio donde guardar los resultados."
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    audio = Path(args.audio)
    stem = audio.stem

    root = Path(__file__).resolve().parents[1]

    whisper_cli = (
        root /
        "tools" /
        "whispercpp" /
        "bin" /
        "Release" /
        "whisper-cli.exe"
    )

    model_path = (
        root /
        "tools" /
        "whispercpp" /
        "models" /
        MODELS[args.model]
    )

    cmd = [
        str(whisper_cli),
        "-m", str(model_path),
        "-f", str(audio),
        "-l", "es",
        "-of", str(output_dir / stem),
        "-otxt",
        "-ovtt",
        "-osrt"
    ]

    print("\nEjecutando:")
    print(" ".join(cmd))
    print()

    start = time.perf_counter()

    subprocess.run(cmd, check=True)

    elapsed = time.perf_counter() - start

    meta = {
        "engine": "whisper.cpp",
        "model": args.model,
        "model_file": MODELS[args.model],
        "audio": str(audio),
        "execution_time_seconds": round(elapsed, 2),
        "python": sys.version,
        "platform": platform.system(),
    }

    meta_path = output_dir / f"{stem}.meta.json"

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4, ensure_ascii=False)

    print(f"\nTiempo de ejecución: {elapsed:.2f} segundos")
    print(f"Metadatos guardados en: {meta_path}")


if __name__ == "__main__":
    main()

