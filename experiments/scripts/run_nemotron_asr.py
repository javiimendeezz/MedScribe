# -*- coding: utf-8 -*-

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import soundfile as sf
import torch
from transformers import AutoModelForRNNT, AutoProcessor
from transformers.audio_utils import load_audio


MODEL_ID = "nvidia/nemotron-3.5-asr-streaming-0.6b"


def get_audio_duration(audio_path: Path) -> float | None:
    try:
        return float(sf.info(str(audio_path)).duration)
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcripción local con Nemotron 3.5 ASR 0.6B en CPU."
    )
    parser.add_argument(
        "--audio",
        required=True,
        help="Ruta del audio de entrada.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Ruta del JSON de salida.",
    )
    parser.add_argument(
        "--language",
        default="es-ES",
        help="Locale del idioma, por ejemplo es-ES o auto.",
    )
    args = parser.parse_args()

    audio_path = Path(args.audio).resolve()
    output_path = Path(args.out).resolve()

    if not audio_path.exists():
        raise FileNotFoundError(
            f"No se encontró el audio de entrada: {audio_path}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Modelo: {MODEL_ID}")
    print("Dispositivo: CPU")
    print(f"Idioma: {args.language}")
    print(f"Audio: {audio_path}")
    print("Cargando procesador y modelo...", flush=True)

    load_start = time.perf_counter()

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    model = AutoModelForRNNT.from_pretrained(
        MODEL_ID,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )

    model.to("cpu")
    model.eval()

    load_end = time.perf_counter()

    print(
        f"Modelo cargado en {load_end - load_start:.2f} s",
        flush=True,
    )

    sample_rate = processor.feature_extractor.sampling_rate

    print(
        f"Cargando audio a {sample_rate} Hz...",
        flush=True,
    )

    audio = load_audio(
        str(audio_path),
        sampling_rate=sample_rate,
    )

    inputs = processor(
        audio,
        sampling_rate=sample_rate,
        language=args.language,
        return_tensors="pt",
    )

    # Fuerza CPU y float32 para evitar intentos de CUDA.
    inputs = inputs.to(
        device="cpu",
        dtype=torch.float32,
    )

    print("Transcribiendo...", flush=True)

    transcription_start = time.perf_counter()

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            return_dict_in_generate=True,
            max_new_tokens=4096,
        )

    transcription_end = time.perf_counter()

    decoded = processor.batch_decode(
        output.sequences,
        skip_special_tokens=True,
    )

    if not decoded:
        raise RuntimeError("Nemotron no devolvió ninguna transcripción.")

    text = decoded[0].strip()

    if not text:
        raise RuntimeError(
            "Nemotron devolvió una transcripción vacía."
        )

    audio_duration = get_audio_duration(audio_path)
    transcription_seconds = (
        transcription_end - transcription_start
    )

    rtf = None

    if audio_duration and audio_duration > 0:
        rtf = transcription_seconds / audio_duration

    payload = {
        "status": "ok",
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "model": MODEL_ID,
        "device": "cpu",
        "dtype": "float32",
        "input_audio": str(audio_path),
        "language_requested": args.language,
        "text": text,
        "timing": {
            "model_load_seconds": round(
                load_end - load_start,
                3,
            ),
            "transcription_seconds": round(
                transcription_seconds,
                3,
            ),
            "total_seconds": round(
                transcription_end - load_start,
                3,
            ),
            "audio_duration_seconds": (
                round(audio_duration, 3)
                if audio_duration is not None
                else None
            ),
            "real_time_factor": (
                round(rtf, 3)
                if rtf is not None
                else None
            ),
        },
        "environment": {
            "torch_version": torch.__version__,
            "offline_mode": (
                os.environ.get("HF_HUB_OFFLINE") == "1"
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

    print("\nTranscripción:")
    print(text)

    print(
        f"\nTiempo de inferencia: "
        f"{transcription_seconds:.2f} s"
    )

    if rtf is not None:
        print(f"RTF: {rtf:.3f}")

    print(f"JSON guardado en: {output_path}")


if __name__ == "__main__":
    main()