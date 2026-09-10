# -*- coding: utf-8 -*-

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from qwen_asr import Qwen3ASRModel


MODEL_ID = "Qwen/Qwen3-ASR-0.6B"
SEED = 42


def configure_environment() -> None:
    """Configura codificación, semillas y ejecución CPU reproducible."""

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    cpu_count = os.cpu_count() or 1
    torch.set_num_threads(cpu_count)

    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Solo puede configurarse una vez durante la vida del proceso.
        pass


def get_package_version(package_name: str) -> str | None:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def get_audio_duration(audio_path: Path) -> float:
    info = sf.info(str(audio_path))

    if info.duration <= 0:
        raise ValueError("La duración del audio no es válida.")

    return float(info.duration)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluación local de Qwen3-ASR-0.6B en CPU."
        )
    )

    parser.add_argument(
        "--audio",
        required=True,
        help="Ruta del audio de entrada.",
    )

    parser.add_argument(
        "--out",
        required=True,
        help="Ruta del archivo JSON de salida.",
    )

    parser.add_argument(
        "--language",
        default="Spanish",
        help="Idioma indicado al modelo. Valor por defecto: Spanish.",
    )

    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=1024,
        help="Número máximo de tokens generados.",
    )

    return parser


def main() -> None:
    configure_environment()

    parser = build_parser()
    args = parser.parse_args()

    audio_path = Path(args.audio).expanduser().resolve()
    output_path = Path(args.out).expanduser().resolve()

    if not audio_path.exists():
        raise FileNotFoundError(
            f"No existe el audio de entrada: {audio_path}"
        )

    if not audio_path.is_file():
        raise ValueError(
            f"La ruta de audio no corresponde a un archivo: {audio_path}"
        )

    if args.max_new_tokens <= 0:
        raise ValueError("--max_new_tokens debe ser mayor que cero.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    audio_duration = get_audio_duration(audio_path)

    offline_mode = (
        os.environ.get("HF_HUB_OFFLINE") == "1"
        or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    )

    print("=" * 70)
    print("PRUEBA QWEN3-ASR-0.6B")
    print("=" * 70)
    print(f"Modelo:              {MODEL_ID}")
    print("Dispositivo:         CPU")
    print("Precisión:           float32")
    print(f"Idioma solicitado:   {args.language}")
    print(f"Audio:               {audio_path}")
    print(f"Duración del audio:  {audio_duration:.3f} s")
    print(f"Máximo de tokens:    {args.max_new_tokens}")
    print(f"Modo offline:        {offline_mode}")
    print(f"Hilos CPU:           {torch.get_num_threads()}")
    print("=" * 70)

    total_start = time.perf_counter()

    print("\nCargando modelo...", flush=True)
    load_start = time.perf_counter()

    model = Qwen3ASRModel.from_pretrained(
        MODEL_ID,
        dtype=torch.float32,
        device_map="cpu",
        max_inference_batch_size=1,
        max_new_tokens=args.max_new_tokens,
    )

    load_end = time.perf_counter()
    model_load_seconds = load_end - load_start

    print(
        f"Modelo cargado en {model_load_seconds:.2f} s",
        flush=True,
    )

    print("\nTranscribiendo...", flush=True)
    inference_start = time.perf_counter()

    results = model.transcribe(
        audio=str(audio_path),
        language=args.language,
    )

    inference_end = time.perf_counter()
    total_end = inference_end

    if not results:
        raise RuntimeError(
            "Qwen3-ASR terminó sin devolver resultados."
        )

    first_result = results[0]

    transcription = str(
        getattr(first_result, "text", "")
    ).strip()

    detected_language = getattr(
        first_result,
        "language",
        None,
    )

    if not transcription:
        raise RuntimeError(
            "Qwen3-ASR devolvió una transcripción vacía."
        )

    inference_seconds = inference_end - inference_start
    total_seconds = total_end - total_start
    real_time_factor = inference_seconds / audio_duration

    payload = {
        "status": "ok",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "experiment": {
            "model_id": MODEL_ID,
            "device": "cpu",
            "dtype": "float32",
            "seed": SEED,
            "cpu_threads": torch.get_num_threads(),
            "max_new_tokens": args.max_new_tokens,
            "offline_mode": offline_mode,
        },
        "input": {
            "audio_path": str(audio_path),
            "audio_size_bytes": audio_path.stat().st_size,
            "audio_duration_seconds": round(
                audio_duration,
                3,
            ),
            "language_requested": args.language,
        },
        "output": {
            "language_detected": detected_language,
            "text": transcription,
            "character_count": len(transcription),
            "word_count": len(transcription.split()),
        },
        "timing": {
            "model_load_seconds": round(
                model_load_seconds,
                3,
            ),
            "inference_seconds": round(
                inference_seconds,
                3,
            ),
            "total_seconds": round(
                total_seconds,
                3,
            ),
            "real_time_factor": round(
                real_time_factor,
                3,
            ),
        },
        "environment": {
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "qwen_asr_version": get_package_version(
                "qwen-asr"
            ),
            "transformers_version": get_package_version(
                "transformers"
            ),
            "numpy_version": np.__version__,
            "soundfile_version": get_package_version(
                "soundfile"
            ),
        },
    }

    output_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("TRANSCRIPCIÓN")
    print("=" * 70)
    print(transcription)

    print("\n" + "=" * 70)
    print("RENDIMIENTO")
    print("=" * 70)
    print(
        f"Carga del modelo:    {model_load_seconds:.2f} s"
    )
    print(
        f"Inferencia:          {inference_seconds:.2f} s"
    )
    print(
        f"Tiempo total:        {total_seconds:.2f} s"
    )
    print(
        f"Duración del audio:  {audio_duration:.2f} s"
    )
    print(
        f"RTF:                 {real_time_factor:.3f}"
    )
    print(
        f"JSON guardado en:    {output_path}"
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            "\nEjecución cancelada por el usuario.",
            file=sys.stderr,
        )
        raise SystemExit(130)
    except Exception as exc:
        print(
            f"\nERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise