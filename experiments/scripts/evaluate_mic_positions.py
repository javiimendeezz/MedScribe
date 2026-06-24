import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple


WORD_RE = re.compile(r"\b[\wáéíóúüñÁÉÍÓÚÜÑ]+\b", re.UNICODE)


def run(cmd: list, check=True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def ffprobe_duration_seconds(audio_path: Path) -> float:
    cp = run([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=nk=1:nw=1",
        str(audio_path)
    ])
    return float(cp.stdout.strip())


def normalize_to_wav16k_mono(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    run([
        "ffmpeg", "-y", "-i", str(src),
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(dst)
    ])


def parse_volumedetect(stderr: str) -> Dict[str, Optional[float]]:
    # Example lines:
    # mean_volume: -21.3 dB
    # max_volume: -1.2 dB
    out = {"mean_volume_db": None, "max_volume_db": None}
    m = re.search(r"mean_volume:\s*(-?\d+(\.\d+)?)\s*dB", stderr)
    if m:
        out["mean_volume_db"] = float(m.group(1))
    m = re.search(r"max_volume:\s*(-?\d+(\.\d+)?)\s*dB", stderr)
    if m:
        out["max_volume_db"] = float(m.group(1))
    return out


def ffmpeg_volumedetect(audio_path: Path) -> Dict[str, Optional[float]]:
    cp = run([
        "ffmpeg", "-hide_banner", "-nostats",
        "-i", str(audio_path),
        "-af", "volumedetect",
        "-f", "null", "-"
    ], check=False)
    # volumedetect logs to stderr
    return parse_volumedetect(cp.stderr)


def ffmpeg_silence_ratio(audio_path: Path, silence_db: float = -35.0, min_silence: float = 0.3) -> Dict[str, float]:
    """
    Uses silencedetect to estimate silent time ratio.
    """
    # silencedetect reports silence_start / silence_end / silence_duration in stderr
    filt = f"silencedetect=noise={silence_db}dB:d={min_silence}"
    cp = run([
        "ffmpeg", "-hide_banner", "-nostats",
        "-i", str(audio_path),
        "-af", filt,
        "-f", "null", "-"
    ], check=False)

    durations = [float(x) for x in re.findall(r"silence_duration:\s*([0-9.]+)", cp.stderr)]
    silent_total = sum(durations)
    total = ffprobe_duration_seconds(audio_path)
    ratio = (silent_total / total) if total > 0 else 0.0
    return {
        "silence_db_threshold": silence_db,
        "min_silence_seconds": min_silence,
        "silent_total_seconds": silent_total,
        "duration_seconds": total,
        "silence_ratio": ratio,
    }


def tokenize(text: str):
    return [w.lower() for w in WORD_RE.findall(text)]


def trigram_repetition_score(tokens) -> Tuple[float, list]:
    trigrams = [" ".join(tokens[i:i+3]) for i in range(max(0, len(tokens) - 2))]
    if not trigrams:
        return 0.0, []
    counts = Counter(trigrams)
    rep = [(k, v) for k, v in counts.most_common(8) if v >= 3]
    rep_tris = sum(1 for _, v in counts.items() if v >= 3)
    score = rep_tris / len(counts) if counts else 0.0
    return score, rep



def load_whisperx_text(json_path: Path) -> str:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    segs = data.get("segments", []) or []
    text = " ".join([(s.get("text") or "").strip() for s in segs]).strip()
    return text


def read_meta(meta_path: Path) -> Dict:
    if not meta_path.exists():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))


def transcript_stats(text: str, duration_seconds: float) -> Dict:
    tokens = tokenize(text)
    n_words = len(tokens)
    uniq_ratio = (len(set(tokens)) / n_words) if n_words else 0.0
    rep_score, top_rep = trigram_repetition_score(tokens)
    wpm = (n_words / (duration_seconds / 60.0)) if duration_seconds > 0 else None
    cpm = (len(text) / (duration_seconds / 60.0)) if duration_seconds > 0 else None
    return {
        "text_chars": len(text),
        "words": n_words,
        "unique_ratio": uniq_ratio,
        "repetition_score": rep_score,
        "top_repeated_trigrams": top_rep,
        "words_per_min": wpm,
        "chars_per_min": cpm,
        "preview": text[:220].replace("\n", " "),
    }


def run_whisperx_runner(experiments_dir: Path, audio_wav: Path, model: str, out_dir: Path) -> Path:
    """
    Calls your existing scripts/run_whisperx.py
    Returns path to produced JSON.
    """
    runner = experiments_dir / "scripts" / "run_whisperx.py"
    if not runner.exists():
        raise FileNotFoundError(f"No encuentro {runner}")
    cmd = [
        str(experiments_dir / ".venv" / "Scripts" / "python"),
        str(runner),
        "--audio", str(audio_wav),
        "--model", model,
        "--output_dir", str(out_dir),
    ]
    subprocess.run(cmd, check=True)
    return out_dir / f"{audio_wav.stem}.json"


def main():
    ap = argparse.ArgumentParser(description="Comparar dos posiciones de micrófono (audio+ASR).")
    ap.add_argument("--audio_a", required=True, help="Archivo A (mp3/wav/…)")
    ap.add_argument("--audio_b", required=True, help="Archivo B (mp3/wav/…)")
    ap.add_argument("--label_a", default="A", help="Etiqueta para A (p.ej. punto_A)")
    ap.add_argument("--label_b", default="B", help="Etiqueta para B (p.ej. punto_B)")
    ap.add_argument("--engine", choices=["whisperx"], default="whisperx", help="Motor ASR a usar para la comparación.")
    ap.add_argument("--whisperx_model", default="small", help="Modelo WhisperX (small/medium/...).")
    ap.add_argument("--silence_db", type=float, default=-35.0, help="Umbral dB para silencedetect.")
    ap.add_argument("--min_silence", type=float, default=0.3, help="Duración mínima silencio (s).")
    ap.add_argument("--out_dir", default="runs/mic_eval", help="Carpeta de salida (ignoradas por git normalmente).")
    args = ap.parse_args()

    exp_dir = Path.cwd()  # asume que lo ejecutas desde experiments/
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_a = Path(args.audio_a)
    src_b = Path(args.audio_b)

    # Normalización a WAV 16k mono (para justicia)
    wav_a = out_dir / f"{src_a.stem}_16k_mono.wav"
    wav_b = out_dir / f"{src_b.stem}_16k_mono.wav"
    normalize_to_wav16k_mono(src_a, wav_a)
    normalize_to_wav16k_mono(src_b, wav_b)

    # Métricas de audio
    a_vol = ffmpeg_volumedetect(wav_a)
    b_vol = ffmpeg_volumedetect(wav_b)

    a_sil = ffmpeg_silence_ratio(wav_a, silence_db=args.silence_db, min_silence=args.min_silence)
    b_sil = ffmpeg_silence_ratio(wav_b, silence_db=args.silence_db, min_silence=args.min_silence)

    # Transcripción (misma configuración)
    asr_dir = out_dir / f"asr_{args.engine}_{args.whisperx_model}"
    asr_dir.mkdir(parents=True, exist_ok=True)

    a_json = run_whisperx_runner(exp_dir, wav_a, args.whisperx_model, asr_dir)
    b_json = run_whisperx_runner(exp_dir, wav_b, args.whisperx_model, asr_dir)

    # Texto + stats
    a_text = load_whisperx_text(a_json)
    b_text = load_whisperx_text(b_json)

    a_dur = ffprobe_duration_seconds(wav_a)
    b_dur = ffprobe_duration_seconds(wav_b)

    a_meta = read_meta(asr_dir / f"{wav_a.stem}.meta.json")
    b_meta = read_meta(asr_dir / f"{wav_b.stem}.meta.json")

    a_tstats = transcript_stats(a_text, a_dur)
    b_tstats = transcript_stats(b_text, b_dur)

    # Score simple (sin ground truth): prioriza estabilidad + diversidad y penaliza repetición
    # (la idea es detectar el “se raya”)
    def score(tstats: Dict) -> float:
        return (tstats["unique_ratio"] * 1.0) - (tstats["repetition_score"] * 2.0)

    res = {
        "inputs": {
            "audio_a": str(src_a),
            "audio_b": str(src_b),
            "label_a": args.label_a,
            "label_b": args.label_b,
        },
        "normalized_wavs": {
            "a": str(wav_a),
            "b": str(wav_b),
        },
        "audio_metrics": {
            args.label_a: {"volumedetect": a_vol, "silence": a_sil},
            args.label_b: {"volumedetect": b_vol, "silence": b_sil},
        },
        "asr": {
            "engine": args.engine,
            "whisperx_model": args.whisperx_model,
            args.label_a: {
                "json": str(a_json),
                "meta": a_meta,
                "transcript_stats": a_tstats,
                "score": score(a_tstats),
            },
            args.label_b: {
                "json": str(b_json),
                "meta": b_meta,
                "transcript_stats": b_tstats,
                "score": score(b_tstats),
            },
        }
    }

    out_json = out_dir / "mic_comparison_summary.json"
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== AUDIO (volumedetect) ===")
    print(f"{args.label_a}: mean={a_vol['mean_volume_db']} dB, max={a_vol['max_volume_db']} dB")
    print(f"{args.label_b}: mean={b_vol['mean_volume_db']} dB, max={b_vol['max_volume_db']} dB")

    print("\n=== AUDIO (silence ratio) ===")
    print(f"{args.label_a}: silence_ratio={a_sil['silence_ratio']:.3f} (threshold {args.silence_db}dB)")
    print(f"{args.label_b}: silence_ratio={b_sil['silence_ratio']:.3f} (threshold {args.silence_db}dB)")

    print("\n=== ASR (text stability) ===")
    print(f"{args.label_a}: unique_ratio={a_tstats['unique_ratio']:.3f}, repetition_score={a_tstats['repetition_score']:.3f}, score={res['asr'][args.label_a]['score']:.3f}")
    print(f"{args.label_b}: unique_ratio={b_tstats['unique_ratio']:.3f}, repetition_score={b_tstats['repetition_score']:.3f}, score={res['asr'][args.label_b]['score']:.3f}")

    winner = args.label_a if res["asr"][args.label_a]["score"] >= res["asr"][args.label_b]["score"] else args.label_b
    print(f"\nGanador sugerido (sin ground truth): {winner}")
    print(f"Resumen guardado en: {out_json}")


if __name__ == "__main__":
    main()

