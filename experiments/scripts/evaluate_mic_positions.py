import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple
import pandas as pd
import matplotlib.pyplot as plt


WORD_RE = re.compile(r"\b[\wáéíóúüñÁÉÍÓÚÜÑ]+\b", re.UNICODE)
FIGURES_DIR = Path("figures")
EXPORT_PNG = True
EXPORT_PDF = True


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

def save_figure(name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if EXPORT_PDF:
        plt.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")

    if EXPORT_PNG:
        plt.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight")

    plt.close()


def build_report_table(res: Dict, label_a: str, label_b: str) -> pd.DataFrame:
    rows = []

    for label in [label_a, label_b]:
        audio = res["audio_metrics"][label]
        asr = res["asr"][label]
        tstats = asr["transcript_stats"]

        rows.append({
            "opcion": label,
            "mean_volume_db": audio["volumedetect"]["mean_volume_db"],
            "max_volume_db": audio["volumedetect"]["max_volume_db"],
            "words": tstats["words"],
            "unique_ratio": tstats["unique_ratio"],
            "repetition_score": tstats["repetition_score"],
            "words_per_min": tstats["words_per_min"],
        })

    return pd.DataFrame(rows)


def save_report_outputs(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    df.to_csv(out_dir / "mic_comparison_table.csv", index=False, encoding="utf-8")

    latex_df = df.rename(columns={
        "opcion": "Opción",
        "mean_volume_db": "Vol. medio [dB]",
        "max_volume_db": "Vol. máx. [dB]",
        "words": "Palabras",
        "unique_ratio": "Ratio único",
        "repetition_score": "Repetición",
        "words_per_min": "Palabras/min",
    })

    latex_df.to_latex(
        out_dir / "mic_comparison_table.tex",
        index=False,
        float_format="%.3f",
        caption="Comparación experimental de configuraciones de captura de audio.",
        label=f"tab:{name}",
        escape=True,
    )


def plot_mic_comparison(df: pd.DataFrame, name: str) -> None:
    plot_df = df.copy()
    plot_df["mean_volume_db"] = plot_df["mean_volume_db"].abs()
    plot_df["max_volume_db"] = plot_df["max_volume_db"].abs()

    metrics = [
        "mean_volume_db",
        "max_volume_db",
        "unique_ratio",
    ]

    titles = {
        "mean_volume_db": "Nivel medio de señal [dB]",
        "max_volume_db": "Nivel máximo de señal [dB]",
        "unique_ratio": "Ratio de palabras únicas",
    }

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    for ax, metric in zip(axes, metrics):
        bars = ax.bar(plot_df["opcion"], plot_df[metric])
        ax.set_title(titles[metric])
        ax.grid(axis="y", alpha=0.3)

        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{height:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.suptitle("Comparación experimental de configuraciones de captura")
    fig.tight_layout()

    save_figure(f"{name}_mic_metrics")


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
            },
            args.label_b: {
                "json": str(b_json),
                "meta": b_meta,
                "transcript_stats": b_tstats,
            },
        }
    }

    out_json = out_dir / "mic_comparison_summary.json"
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    report_name = out_dir.name.replace("\\", "_").replace("/", "_")

    report_df = build_report_table(
        res=res,
        label_a=args.label_a,
        label_b=args.label_b,
    )

    save_report_outputs(
        df=report_df,
        out_dir=out_dir,
        name=report_name,
    )

    plot_mic_comparison(
        df=report_df,
        name=report_name,
    )

    print("\n=== AUDIO (volumedetect) ===")
    print(f"{args.label_a}: mean={a_vol['mean_volume_db']} dB, max={a_vol['max_volume_db']} dB")
    print(f"{args.label_b}: mean={b_vol['mean_volume_db']} dB, max={b_vol['max_volume_db']} dB")

    print("\n=== AUDIO (nivel de señal) ===")
    print(f"{args.label_a}: mean={a_vol['mean_volume_db']} dB, max={a_vol['max_volume_db']} dB")
    print(f"{args.label_b}: mean={b_vol['mean_volume_db']} dB, max={b_vol['max_volume_db']} dB")

    print("\n=== ASR (estabilidad textual) ===")
    print(
        f"{args.label_a}: "
        f"unique_ratio={a_tstats['unique_ratio']:.3f}, "
        f"repetition_score={a_tstats['repetition_score']:.3f}, "
        f"words={a_tstats['words']}"
    )
    print(
        f"{args.label_b}: "
        f"unique_ratio={b_tstats['unique_ratio']:.3f}, "
        f"repetition_score={b_tstats['repetition_score']:.3f}, "
        f"words={b_tstats['words']}"
    )

    print(f"Resumen guardado en: {out_json}")
    print(f"- {out_dir / 'mic_comparison_table.csv'}")
    print(f"- {out_dir / 'mic_comparison_table.tex'}")
    print(f"- {FIGURES_DIR / f'{report_name}_mic_metrics.png'}")
    print(f"- {FIGURES_DIR / f'{report_name}_mic_metrics.pdf'}")


if __name__ == "__main__":
    main()

