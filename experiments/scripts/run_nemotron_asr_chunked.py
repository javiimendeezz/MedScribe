# -*- coding: utf-8 -*-
import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import AutoModelForRNNT, AutoProcessor

MODEL_ID = "nvidia/nemotron-3.5-asr-streaming-0.6b"


def configure_output():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def load_audio_mono(path, target_sample_rate):
    audio, _ = librosa.load(str(path), sr=target_sample_rate, mono=True)
    if audio.size == 0:
        raise ValueError("El audio está vacío.")
    return np.asarray(audio, dtype=np.float32)


def chunk_ranges(total_samples, sample_rate, chunk_seconds, overlap_seconds):
    chunk_samples = int(round(chunk_seconds * sample_rate))
    overlap_samples = int(round(overlap_seconds * sample_rate))
    step_samples = chunk_samples - overlap_samples
    if chunk_samples <= 0:
        raise ValueError("--chunk_seconds debe ser mayor que cero.")
    if overlap_samples < 0 or step_samples <= 0:
        raise ValueError("El solapamiento debe ser menor que el fragmento.")
    start = 0
    index = 0
    while start < total_samples:
        end = min(start + chunk_samples, total_samples)
        yield index, start, end
        if end >= total_samples:
            break
        start += step_samples
        index += 1


def merge_with_overlap(accumulated, new_text, max_words=30):
    accumulated = accumulated.strip()
    new_text = new_text.strip()
    if not accumulated:
        return new_text
    if not new_text:
        return accumulated
    left = accumulated.split()
    right = new_text.split()
    for size in range(min(max_words, len(left), len(right)), 2, -1):
        a = [w.lower().strip(".,;:!?¿¡") for w in left[-size:]]
        b = [w.lower().strip(".,;:!?¿¡") for w in right[:size]]
        if a == b:
            return " ".join(left + right[size:])
    return f"{accumulated} {new_text}".strip()


def main():
    configure_output()
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--language", default="es-ES")
    parser.add_argument("--chunk_seconds", type=float, default=30.0)
    parser.add_argument("--overlap_seconds", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    args = parser.parse_args()

    audio_path = Path(args.audio).expanduser().resolve()
    output_path = Path(args.out).expanduser().resolve()
    if not audio_path.is_file():
        raise FileNotFoundError(f"No existe el audio: {audio_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Modelo: {MODEL_ID}")
    total_start = time.perf_counter()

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

    sample_rate = int(processor.feature_extractor.sampling_rate)
    audio = load_audio_mono(audio_path, sample_rate)
    duration_seconds = len(audio) / sample_rate
    ranges = list(chunk_ranges(
        len(audio), sample_rate, args.chunk_seconds, args.overlap_seconds
    ))

    print(f"Duración: {duration_seconds:.2f} s | Fragmentos: {len(ranges)}")
    print(f"Carga: {load_end - load_start:.2f} s")

    merged_text = ""
    chunk_results = []
    inference_total = 0.0

    for index, start_sample, end_sample in ranges:
        start_s = start_sample / sample_rate
        end_s = end_sample / sample_rate
        chunk_audio = audio[start_sample:end_sample]

        print(f"[{index + 1}/{len(ranges)}] {start_s:.2f}-{end_s:.2f} s", flush=True)

        inputs = processor(
            chunk_audio,
            sampling_rate=sample_rate,
            language=args.language,
            return_tensors="pt",
        )
        inputs = inputs.to(device="cpu", dtype=torch.float32)

        t0 = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                return_dict_in_generate=True,
                max_new_tokens=args.max_new_tokens,
            )
        elapsed = time.perf_counter() - t0
        inference_total += elapsed

        decoded = processor.batch_decode(
            generated.sequences,
            skip_special_tokens=True,
        )
        text = decoded[0].strip() if decoded else ""
        merged_text = merge_with_overlap(merged_text, text)

        chunk_results.append({
            "chunk_index": index,
            "start_seconds": round(start_s, 3),
            "end_seconds": round(end_s, 3),
            "inference_seconds": round(elapsed, 3),
            "text": text,
        })

        del inputs, generated, decoded
        gc.collect()

    total_end = time.perf_counter()
    load_seconds = load_end - load_start
    total_seconds = total_end - total_start
    rtf = inference_total / duration_seconds

    payload = {
        "status": "ok",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": MODEL_ID,
        "text": merged_text,
        "output": {"text": merged_text},
        "input": {
            "audio_path": str(audio_path),
            "audio_duration_seconds": round(duration_seconds, 3),
            "language_requested": args.language,
        },
        "chunking": {
            "enabled": True,
            "chunk_seconds": args.chunk_seconds,
            "overlap_seconds": args.overlap_seconds,
            "number_of_chunks": len(ranges),
            "merge_method": "maximum_exact_word_overlap",
        },
        "timing": {
            "model_load_seconds": round(load_seconds, 3),
            "inference_seconds": round(inference_total, 3),
            "total_seconds": round(total_seconds, 3),
            "real_time_factor": round(rtf, 3),
        },
        "environment": {
            "device": "cpu",
            "dtype": "float32",
            "torch_version": torch.__version__,
            "transformers_version": package_version("transformers"),
            "librosa_version": package_version("librosa"),
        },
        "chunks": chunk_results,
    }

    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Inferencia: {inference_total:.2f} s | RTF: {rtf:.3f}")
    print(f"JSON: {output_path}")


if __name__ == "__main__":
    main()
