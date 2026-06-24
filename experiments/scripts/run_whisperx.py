import subprocess
import time
import json
import argparse
import os
import platform
import torch
import whisperx
import sys

def safe_platform():
    # platform.platform() puede petar en Windows por WMI
    try:
        return platform.platform()
    except Exception as e:
        return f"{platform.system()} {platform.release()} ({type(e).__name__})"

def safe_processor():
    try:
        return platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "")
    except Exception:
        return os.environ.get("PROCESSOR_IDENTIFIER", "")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute_type", default="int8")
    parser.add_argument("--language", default="es")
    parser.add_argument("--output_dir", required=True)

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    cmd = [
        sys.executable, "-m", "whisperx",
        args.audio,
        "--model", args.model,
        "--language", args.language,
        "--device", args.device,
        "--compute_type", args.compute_type,
        "--output_dir", args.output_dir,
        "--task", "transcribe"
    ]

    print("Ejecutando:", " ".join(cmd))

    start = time.perf_counter()
    subprocess.run(cmd, check=True)
    end = time.perf_counter()

    execution_time = end - start

    base_name = os.path.splitext(os.path.basename(args.audio))[0]
    json_path = os.path.join(args.output_dir, f"{base_name}.json")

    data = json.load(open(json_path, "r", encoding="utf-8"))

    wrapped = {
        "meta": {
            "model": args.model,
            "device": args.device,
            "compute_type": args.compute_type,
            "language": args.language,
            "execution_time_seconds": execution_time,
            "whisperx_version": getattr(whisperx, "__version__", "unknown"),
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
	    "system": platform.system(),
	    "release": platform.release(),
	    "machine": platform.machine(),
            "processor": safe_processor(),
            "platform": safe_platform()
        },
        "segments": data.get("segments", data)
    }

    meta_path = os.path.join(args.output_dir, f"{base_name}.meta.json")

    json.dump(wrapped, open(meta_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    print(f"\nTiempo de ejecución: {execution_time:.2f} segundos")
    print(f"Archivo con metadatos guardado en: {meta_path}")

if __name__ == "__main__":
    main()
