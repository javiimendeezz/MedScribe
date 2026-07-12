import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd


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
        str(audio_path),
    ])
    return float(cp.stdout.strip())


def normalize_to_wav16k_mono(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)

    run([
        "ffmpeg", "-y", "-i", str(src),
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(dst),
    ])


def parse_volumedetect(stderr: str) -> Dict[str, Optional[float]]:
    out = {
        "mean_volume_db": None,
        "max_volume_db": None,
    }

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
        "-f", "null", "-",
    ], check=False)

    return parse_volumedetect(cp.stderr)


def ffmpeg_silence_ratio(
    audio_path: Path,
    silence_db: float = -35.0,
    min_silence: float = 0.3,
) -> Dict[str, float]:
    filt = f"silencedetect=noise={silence_db}dB:d={min_silence}"

    cp = run([
        "ffmpeg", "-hide_banner", "-nostats",
        "-i", str(audio_path),
        "-af", filt,
        "-f", "null", "-",
    ], check=False)

    durations = [
        float(x)
        for x in re.findall(r"silence_duration:\s*([0-9.]+)", cp.stderr)
    ]

    silent_total = sum(durations)
    total = ffprobe_duration_seconds(audio_path)

    return {
        "silence_db_threshold": silence_db,
        "min_silence_seconds": min_silence,
        "silent_total_seconds": silent_total,
        "duration_seconds": total,
        "silence_ratio": silent_total / total if total > 0 else 0.0,
    }


def tokenize(text: str):
    return [w.lower() for w in WORD_RE.findall(text)]


def trigram_repetition_score(tokens) -> Tuple[float, list]:
    trigrams = [
        " ".join(tokens[i:i + 3])
        for i in range(max(0, len(tokens) - 2))
    ]

    if not trigrams:
        return 0.0, []

    counts = Counter(trigrams)

    repeated = [
        (trigram, count)
        for trigram, count in counts.most_common(8)
        if count >= 3
    ]

    repeated_trigram_count = sum(
        1 for _, count in counts.items()
        if count >= 3
    )

    score = repeated_trigram_count / len(counts) if counts else 0.0

    return score, repeated


def load_whisperx_text(json_path: Path) -> str:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    segments = data.get("segments", []) or []

    return " ".join([
        (segment.get("text") or "").strip()
        for segment in segments
    ]).strip()


def read_meta(meta_path: Path) -> Dict:
    if not meta_path.exists():
        return {}

    return json.loads(meta_path.read_text(encoding="utf-8"))


def transcript_stats(text: str, duration_seconds: float) -> Dict:
    tokens = tokenize(text)
    n_words = len(tokens)

    unique_ratio = len(set(tokens)) / n_words if n_words else 0.0
    repetition_score, top_repeated_trigrams = trigram_repetition_score(tokens)

    words_per_min = (
        n_words / (duration_seconds / 60.0)
        if duration_seconds > 0
        else None
    )

    chars_per_min = (
        len(text) / (duration_seconds / 60.0)
        if duration_seconds > 0
        else None
    )

    return {
        "text_chars": len(text),
        "words": n_words,
        "unique_ratio": unique_ratio,
        "repetition_score": repetition_score,
        "top_repeated_trigrams": top_repeated_trigrams,
        "words_per_min": words_per_min,
        "chars_per_min": chars_per_min,
    }


def run_whisperx_runner(
    experiments_dir: Path,
    audio_wav: Path,
    model: str,
    out_dir: Path,
) -> Path:
    runner = experiments_dir / "scripts" / "run_whisperx.py"

    if not runner.exists():
        raise FileNotFoundError(f"No encuentro el runner de WhisperX: {runner}")

    python_exe = experiments_dir.parent / ".venv" / "Scripts" / "python"

    cmd = [
        str(python_exe),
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
            "silence_ratio": audio["silence"]["silence_ratio"],
            "silent_total_seconds": audio["silence"]["silent_total_seconds"],
            "duration_seconds": audio["silence"]["duration_seconds"],
            "words": tstats["words"],
            "unique_ratio": tstats["unique_ratio"],
            "repetition_score": tstats["repetition_score"],
            "words_per_min": tstats["words_per_min"],
        })

    return pd.DataFrame(rows)


def save_report_outputs(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    df.to_csv(
        out_dir / "mic_comparison_table.csv",
        index=False,
        encoding="utf-8",
    )

    latex_df = df[[
        "opcion",
        "mean_volume_db",
        "max_volume_db",
        "silence_ratio",
        "words",
        "unique_ratio",
        "repetition_score",
        "words_per_min",
    ]].copy()

    latex_df = latex_df.rename(columns={
        "opcion": "Opción",
        "mean_volume_db": "Vol. medio [dBFS]",
        "max_volume_db": "Vol. máx. [dBFS]",
        "silence_ratio": "Silencio",
        "words": "Palabras",
        "unique_ratio": "Ratio único",
        "repetition_score": "Repetición",
        "words_per_min": "Palabras/min",
    })

    latex = latex_df.to_latex(
        index=False,
        float_format="%.3f",
        caption="Comparación experimental de configuraciones de captura de audio.",
        label=f"tab:{name}",
        escape=True,
    )

    (out_dir / "mic_comparison_table.tex").write_text(
        latex,
        encoding="utf-8",
    )


def add_bar_labels(ax, bars, fmt="{:.2f}") -> None:
    for bar in bars:
        height = bar.get_height()

        if height >= 0:
            va = "bottom"
            y = height
        else:
            va = "top"
            y = height

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            fmt.format(height),
            ha="center",
            va=va,
            fontsize=9,
        )


def plot_signal_metrics(df: pd.DataFrame, name: str) -> None:
    plot_df = df.copy()

    metrics = [
        "mean_volume_db",
        "max_volume_db",
        "silence_ratio",
    ]

    titles = {
        "mean_volume_db": "Nivel medio de señal [dBFS]",
        "max_volume_db": "Nivel máximo de señal [dBFS]",
        "silence_ratio": "Proporción de silencio estimado",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for ax, metric in zip(axes, metrics):
        bars = ax.bar(plot_df["opcion"], plot_df[metric])
        ax.set_title(titles[metric])
        ax.grid(axis="y", alpha=0.3)

        if metric in ["mean_volume_db", "max_volume_db"]:
            ax.axhline(0, linewidth=1)
            ax.set_ylabel("dBFS")
            add_bar_labels(ax, bars, fmt="{:.1f}")
        else:
            ax.set_ylim(0, 1)
            ax.set_ylabel("Proporción")
            add_bar_labels(ax, bars, fmt="{:.3f}")

        ax.tick_params(axis="x", rotation=15)

    fig.suptitle("Comparación acústica de configuraciones de captura")
    fig.tight_layout()

    save_figure(f"{name}_mic_signal_metrics")


def plot_text_metrics(df: pd.DataFrame, name: str) -> None:
    plot_df = df.copy()

    metrics = [
        "words",
        "unique_ratio",
        "repetition_score",
    ]

    titles = {
        "words": "Número de palabras transcritas",
        "unique_ratio": "Ratio de palabras únicas",
        "repetition_score": "Repetición textual",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for ax, metric in zip(axes, metrics):
        bars = ax.bar(plot_df["opcion"], plot_df[metric])
        ax.set_title(titles[metric])
        ax.grid(axis="y", alpha=0.3)

        if metric == "words":
            ax.set_ylabel("Palabras")
            add_bar_labels(ax, bars, fmt="{:.0f}")
        else:
            ax.set_ylim(0, 1)
            ax.set_ylabel("Proporción")
            add_bar_labels(ax, bars, fmt="{:.3f}")

        ax.tick_params(axis="x", rotation=15)

    fig.suptitle("Comparación textual de las transcripciones obtenidas")
    fig.tight_layout()

    save_figure(f"{name}_mic_text_metrics")


def print_summary(df: pd.DataFrame) -> None:
    print("\n=== TABLA RESUMEN ===\n")

    cols = [
        "opcion",
        "mean_volume_db",
        "max_volume_db",
        "silence_ratio",
        "words",
        "unique_ratio",
        "repetition_score",
        "words_per_min",
    ]

    print(df[cols].to_string(index=False))

    print("\nNota:")
    print("- Los niveles de señal están en dBFS.")
    print("- En dBFS, 0 representa el máximo digital.")
    print("- Por tanto, valores menos negativos indican mayor nivel de señal.")
    print("- El silence_ratio indica la proporción estimada de audio silencioso.")


def main():
    parser = argparse.ArgumentParser(
        description="Compara dos configuraciones de micrófono mediante métricas acústicas y transcripción ASR."
    )

    parser.add_argument(
        "--audio_a",
        required=True,
        help="Archivo de audio A.",
    )
    parser.add_argument(
        "--audio_b",
        required=True,
        help="Archivo de audio B.",
    )
    parser.add_argument(
        "--label_a",
        default="A",
        help="Etiqueta legible para A, por ejemplo: mesa_ordenador.",
    )
    parser.add_argument(
        "--label_b",
        default="B",
        help="Etiqueta legible para B, por ejemplo: mesa_conversacion.",
    )
    parser.add_argument(
        "--engine",
        choices=["whisperx"],
        default="whisperx",
        help="Motor ASR usado para la comparación.",
    )
    parser.add_argument(
        "--whisperx_model",
        default="small",
        help="Modelo WhisperX utilizado.",
    )
    parser.add_argument(
        "--silence_db",
        type=float,
        default=-35.0,
        help="Umbral de silencio para FFmpeg silencedetect.",
    )
    parser.add_argument(
        "--min_silence",
        type=float,
        default=0.3,
        help="Duración mínima de silencio en segundos.",
    )
    parser.add_argument(
        "--out_dir",
        default="runs/mic_eval",
        help="Carpeta de salida.",
    )

    args = parser.parse_args()

    experiments_dir = Path.cwd()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_a = Path(args.audio_a)
    src_b = Path(args.audio_b)

    if not src_a.exists():
        raise FileNotFoundError(f"No existe el audio A: {src_a}")

    if not src_b.exists():
        raise FileNotFoundError(f"No existe el audio B: {src_b}")

    wav_a = out_dir / f"{src_a.stem}_16k_mono.wav"
    wav_b = out_dir / f"{src_b.stem}_16k_mono.wav"

    print("\nNormalizando audios...")
    normalize_to_wav16k_mono(src_a, wav_a)
    normalize_to_wav16k_mono(src_b, wav_b)

    print("Calculando métricas acústicas...")
    a_vol = ffmpeg_volumedetect(wav_a)
    b_vol = ffmpeg_volumedetect(wav_b)

    a_sil = ffmpeg_silence_ratio(
        wav_a,
        silence_db=args.silence_db,
        min_silence=args.min_silence,
    )
    b_sil = ffmpeg_silence_ratio(
        wav_b,
        silence_db=args.silence_db,
        min_silence=args.min_silence,
    )

    print("Ejecutando ASR con WhisperX...")
    asr_dir = out_dir / f"asr_{args.engine}_{args.whisperx_model}"
    asr_dir.mkdir(parents=True, exist_ok=True)

    a_json = run_whisperx_runner(
        experiments_dir=experiments_dir,
        audio_wav=wav_a,
        model=args.whisperx_model,
        out_dir=asr_dir,
    )

    b_json = run_whisperx_runner(
        experiments_dir=experiments_dir,
        audio_wav=wav_b,
        model=args.whisperx_model,
        out_dir=asr_dir,
    )

    a_text = load_whisperx_text(a_json)
    b_text = load_whisperx_text(b_json)

    a_duration = ffprobe_duration_seconds(wav_a)
    b_duration = ffprobe_duration_seconds(wav_b)

    a_meta = read_meta(asr_dir / f"{wav_a.stem}.meta.json")
    b_meta = read_meta(asr_dir / f"{wav_b.stem}.meta.json")

    a_tstats = transcript_stats(a_text, a_duration)
    b_tstats = transcript_stats(b_text, b_duration)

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
            args.label_a: {
                "volumedetect": a_vol,
                "silence": a_sil,
            },
            args.label_b: {
                "volumedetect": b_vol,
                "silence": b_sil,
            },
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
        },
    }

    out_json = out_dir / "mic_comparison_summary.json"
    out_json.write_text(
        json.dumps(res, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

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

    plot_signal_metrics(report_df, report_name)
    plot_text_metrics(report_df, report_name)

    print_summary(report_df)

    print("\nArchivos generados:")
    print(f"- {out_json}")
    print(f"- {out_dir / 'mic_comparison_table.csv'}")
    print(f"- {out_dir / 'mic_comparison_table.tex'}")
    print(f"- {FIGURES_DIR / f'{report_name}_mic_signal_metrics.png'}")
    print(f"- {FIGURES_DIR / f'{report_name}_mic_signal_metrics.pdf'}")
    print(f"- {FIGURES_DIR / f'{report_name}_mic_text_metrics.png'}")
    print(f"- {FIGURES_DIR / f'{report_name}_mic_text_metrics.pdf'}")


if __name__ == "__main__":
    main()

