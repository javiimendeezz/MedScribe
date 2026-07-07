# -*- coding: utf-8 -*-

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def run_ffmpeg(input_audio: Path, output_wav: Path):
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(input_audio),
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(output_wav),
    ]

    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if completed.returncode != 0:
        raise RuntimeError(
            "FFmpeg failed\n\nSTDOUT:\n"
            + completed.stdout
            + "\n\nSTDERR:\n"
            + completed.stderr
        )


def run_whisperx_cli(
    audio_path: Path,
    output_dir: Path,
    model_name: str,
    hf_token: str | None,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "whisperx",
        str(audio_path),
        "--model",
        model_name,
        "--language",
        "es",
        "--device",
        "cpu",
        "--compute_type",
        "int8",
        "--output_dir",
        str(output_dir),
        "--task",
        "transcribe",
    ]

    if hf_token:
        cmd.extend(["--diarize", "--hf_token", hf_token])

    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if completed.returncode != 0:
        raise RuntimeError(
            "WhisperX failed\n\nSTDOUT:\n"
            + completed.stdout
            + "\n\nSTDERR:\n"
            + completed.stderr
        )

    return {
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def load_whisperx_segments(whisperx_json_path: Path):
    if not whisperx_json_path.exists():
        raise FileNotFoundError(f"No se encontró el JSON de WhisperX: {whisperx_json_path}")

    whisperx_data = json.loads(
        whisperx_json_path.read_text(encoding="utf-8")
    )

    segments = []

    for seg in whisperx_data.get("segments", []):
        text = (seg.get("text") or "").strip()

        if not text:
            continue

        segments.append({
            "speaker": seg.get("speaker", "UNKNOWN"),
            "start": float(seg.get("start", 0.0)),
            "end": float(seg.get("end", 0.0)),
            "text": text,
        })

    return segments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="small")
    parser.add_argument("--hf_token", default=None)
    args = parser.parse_args()

    input_audio = Path(args.audio)
    out_path = Path(args.out)
    work_dir = out_path.parent

    normalized_wav = work_dir / "consulta_16k_mono.wav"
    whisperx_out_dir = work_dir / "whisperx"
    whisperx_json = whisperx_out_dir / f"{normalized_wav.stem}.json"

    t0 = time.time()

    run_ffmpeg(input_audio, normalized_wav)
    t_after_ffmpeg = time.time()

    cli_log = run_whisperx_cli(
        audio_path=normalized_wav,
        output_dir=whisperx_out_dir,
        model_name=args.model,
        hf_token=args.hf_token,
    )
    t_after_whisperx = time.time()

    segments = load_whisperx_segments(whisperx_json)

    result = {
        "status": "ok",
        "pipeline_version": "0.3.0",
        "pipeline_stage": "preprocess_ffmpeg_whisperx_cli",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_audio": str(input_audio),
        "input_exists": input_audio.exists(),
        "input_size_bytes": input_audio.stat().st_size if input_audio.exists() else 0,
        "normalized_wav": str(normalized_wav),
        "normalized_exists": normalized_wav.exists(),
        "normalized_size_bytes": normalized_wav.stat().st_size if normalized_wav.exists() else 0,
        "whisperx_json": str(whisperx_json),
        "diarization_enabled": bool(args.hf_token),
        "model": {
            "asr": f"whisperx_{args.model}",
            "language": "es",
            "device": "cpu",
            "compute_type": "int8",
        },
        "timing": {
            "ffmpeg_seconds": round(t_after_ffmpeg - t0, 3),
            "whisperx_seconds": round(t_after_whisperx - t_after_ffmpeg, 3),
            "total_seconds": round(t_after_whisperx - t0, 3),
        },
        "segments": segments,
        "logs": {
            "whisperx_stdout_tail": cli_log["stdout"][-2000:],
            "whisperx_stderr_tail": cli_log["stderr"][-2000:],
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()