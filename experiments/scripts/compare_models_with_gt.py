import json
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from collections import Counter


def relaunch_with_project_venv() -> None:

    script_path = Path(__file__).resolve()
    experiments_dir = script_path.parents[1]
    project_root = experiments_dir.parent

    if os.name == "nt":
        venv_python = project_root / ".venv" / "Scripts" / "python.exe"
    else:
        venv_python = project_root / ".venv" / "bin" / "python"

    current_python = Path(sys.executable).resolve()

    if not venv_python.exists():
        print(f">>> No se encontró el entorno virtual esperado en: {venv_python}")
        print(">>> Continuando con el Python actual.")
        return

    if current_python != venv_python.resolve():
        print(">>> Relanzando con el entorno virtual del proyecto:")
        print(f">>> {venv_python}")
        subprocess.run([str(venv_python), str(script_path), *sys.argv[1:]], check=True)
        sys.exit(0)


# Importante: relanzar ANTES de importar librerías externas.
relaunch_with_project_venv()


import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from jiwer import wer, cer


GT_PATH = Path("ground_truth/consulta1_groundtruth.tsv")
RESULTS_DIR = Path("runs/results")
FIGURES_DIR = Path("figures")

AUDIO_DURATION_SECONDS = 695.12  # Duración de consulta1_16k_mono.wav


MODELS = [
    {
        "engine": "WhisperX",
        "model": "base",
        "txt": Path("runs/whisperx_base/consulta1_16k_mono.txt"),
        "meta": Path("runs/whisperx_base/consulta1_16k_mono.meta.json"),
    },
    {
        "engine": "WhisperX",
        "model": "small",
        "txt": Path("runs/whisperx_small/consulta1_16k_mono.txt"),
        "meta": Path("runs/whisperx_small/consulta1_16k_mono.meta.json"),
    },
    {
        "engine": "WhisperX",
        "model": "medium",
        "txt": Path("runs/whisperx_medium/consulta1_16k_mono.txt"),
        "meta": Path("runs/whisperx_medium/consulta1_16k_mono.meta.json"),
    },
    {
        "engine": "Vosk",
        "model": "small-es",
        "txt": Path("runs/vosk/consulta1_16k_mono.txt"),
        "meta": Path("runs/vosk/consulta1_16k_mono.meta.json"),
    },
    {
        "engine": "whisper.cpp",
        "model": "tiny-q5_1",
        "txt": Path("runs/whispercpp_tiny/consulta1_16k_mono.txt"),
        "meta": Path("runs/whispercpp_tiny/consulta1_16k_mono.meta.json"),
    },
    {
        "engine": "whisper.cpp",
        "model": "base-q5_1",
        "txt": Path("runs/whispercpp_base/consulta1_16k_mono.txt"),
        "meta": Path("runs/whispercpp_base/consulta1_16k_mono.meta.json"),
    },
    {
        "engine": "whisper.cpp",
        "model": "small-q5_1",
        "txt": Path("runs/whispercpp_small/consulta1_16k_mono.txt"),
        "meta": Path("runs/whispercpp_small/consulta1_16k_mono.meta.json"),
    },
    {
        "engine": "Nemotron",
        "model": "3.5-asr-streaming-0.6b",
        "json": Path("runs/nemotron_0.6b/consulta1_16k_mono.json"),
        "time_field": "total_seconds",
    },
    {
        "engine": "Qwen3-ASR",
        "model": "0.6b",
        "json": Path("runs/qwen3_0.6b/consulta1_16k_mono.json"),
        "time_field": "total_seconds",
    },
]


PRETTY_NAMES = {
    ("WhisperX", "medium"): "WhisperX Medium",
    ("WhisperX", "small"): "WhisperX Small",
    ("WhisperX", "base"): "WhisperX Base",
    ("Vosk", "small-es"): "Vosk Small-ES",
    ("whisper.cpp", "small-q5_1"): "whisper.cpp Small",
    ("whisper.cpp", "base-q5_1"): "whisper.cpp Base",
    ("whisper.cpp", "tiny-q5_1"): "whisper.cpp Tiny",
    ("Nemotron", "3.5-asr-streaming-0.6b"): "Nemotron 3.5 ASR 0.6B",
    ("Qwen3-ASR", "0.6b"): "Qwen3-ASR 0.6B",
}


FLAG_NAMES = {
    "sin_evidencia": "Sin evidencia",
    "baja": "Baja",
    "media": "Media",
    "alta": "Alta",
}


def pretty_model_name(engine: str, model: str) -> str:
    return PRETTY_NAMES.get((engine, model), f"{engine} {model}".replace("_", "-"))


def pretty_flag(flag: str) -> str:
    return FLAG_NAMES.get(flag, flag.replace("_", " ").capitalize())


def latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }

    out = str(text)
    for old, new in replacements.items():
        out = out.replace(old, new)

    return out


def format_float(value, decimals: int = 3) -> str:
    if value is None:
        return "--"

    try:
        if pd.isna(value):
            return "--"
    except TypeError:
        pass

    return f"{float(value):.{decimals}f}"


def normalize_text(text: str) -> str:
    text = text.lower()
    text = text.replace("[inaudible]", " ")
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^a-zñ0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_ground_truth(path: Path) -> str:
    texts = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            if "|" not in line:
                continue

            _, text = line.split("|", 1)
            text = text.strip()

            if text:
                texts.append(text)

    return " ".join(texts)


def load_prediction(item: dict) -> str:
    """Carga una transcripción desde TXT o desde los JSON de los modelos nuevos."""

    txt_path = item.get("txt")

    if txt_path is not None:
        if not txt_path.exists():
            return ""

        return txt_path.read_text(
            encoding="utf-8",
            errors="ignore",
        )

    json_path = item.get("json")

    if json_path is None or not json_path.exists():
        return ""

    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"AVISO: no se pudo leer la transcripción en {json_path}: {exc}")
        return ""

    # Qwen3-ASR: {"output": {"text": "..."}}
    output = data.get("output")
    if isinstance(output, dict):
        text = output.get("text")
        if isinstance(text, str):
            return text

    # Nemotron y formatos sencillos: {"text": "..."}
    text = data.get("text")
    if isinstance(text, str):
        return text

    # Compatibilidad adicional.
    transcription = data.get("transcription")
    if isinstance(transcription, str):
        return transcription

    # Compatibilidad con JSON que almacenen segmentos.
    segments = data.get("segments")
    if isinstance(segments, list):
        segment_texts = []
        for segment in segments:
            if isinstance(segment, dict):
                segment_text = segment.get("text")
                if isinstance(segment_text, str) and segment_text.strip():
                    segment_texts.append(segment_text.strip())
        if segment_texts:
            return " ".join(segment_texts)

    return ""


def load_execution_time(item: dict):
    """Obtiene el tiempo comparable de inferencia desde metadatos o JSON."""

    meta_path = item.get("meta")

    if meta_path is not None:
        if not meta_path.exists():
            return None

        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))

            possible_keys = [
                "execution_time_seconds",
                "execution_seconds",
                "elapsed_seconds",
                "runtime_seconds",
                "time_seconds",
            ]

            for key in possible_keys:
                value = data.get(key)
                if value is not None:
                    return float(value)

            meta = data.get("meta", {})
            if isinstance(meta, dict):
                for key in possible_keys:
                    value = meta.get(key)
                    if value is not None:
                        return float(value)

        except Exception as exc:
            print(
                f"AVISO: no se pudo leer el tiempo de ejecución "
                f"en {meta_path}: {exc}"
            )

        return None

    json_path = item.get("json")

    if json_path is None or not json_path.exists():
        return None

    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        timing = data.get("timing", {})

        if not isinstance(timing, dict):
            return None

        requested_field = item.get("time_field", "inference_seconds")

        possible_keys = [
            requested_field,
            "inference_seconds",
            "transcription_seconds",
            "whisperx_seconds",
            "execution_time_seconds",
            "execution_seconds",
            "elapsed_seconds",
            "runtime_seconds",
            "total_seconds",
        ]

        # Evita consultar dos veces la misma clave.
        seen = set()
        for key in possible_keys:
            if key in seen:
                continue
            seen.add(key)

            value = timing.get(key)
            if value is not None:
                return float(value)

        return None

    except Exception as exc:
        print(f"AVISO: no se pudo leer el tiempo en {json_path}: {exc}")
        return None

def get_ngrams(words, n: int):
    return [
        " ".join(words[i:i + n])
        for i in range(len(words) - n + 1)
    ]


def consecutive_repetition_metrics(
    text: str,
    min_n: int = 5,
    max_n: int = 10,
) -> dict:
    words = text.split()

    if len(words) < min_n:
        return {
            "max_repeated_phrase": "",
            "max_repeated_count": 0,
            "max_consecutive_repetitions": 0,
            "hallucination_index": 0,
            "hallucination_flag": "sin_evidencia",
        }

    best_phrase = ""
    best_total_count = 0
    best_consecutive = 0
    best_n = 0

    for n in range(min_n, max_n + 1):
        ngrams = get_ngrams(words, n)

        if not ngrams:
            continue

        counts = Counter(ngrams)
        phrase, count = counts.most_common(1)[0]

        if count > best_total_count:
            best_phrase = phrase
            best_total_count = count
            best_n = n

        current_run = 1
        local_best_run = 1

        for i in range(1, len(ngrams)):
            if ngrams[i] == ngrams[i - 1]:
                current_run += 1
                local_best_run = max(local_best_run, current_run)
            else:
                current_run = 1

        if local_best_run > best_consecutive:
            best_consecutive = local_best_run

    hallucination_index = best_consecutive * best_n

    if best_consecutive >= 20 or hallucination_index >= 120:
        flag = "alta"
    elif best_consecutive >= 8 or hallucination_index >= 50:
        flag = "media"
    elif best_consecutive >= 4 or hallucination_index >= 25:
        flag = "baja"
    else:
        flag = "sin_evidencia"

    return {
        "max_repeated_phrase": best_phrase,
        "max_repeated_count": best_total_count,
        "max_consecutive_repetitions": best_consecutive,
        "hallucination_index": hallucination_index,
        "hallucination_flag": flag,
    }


def write_main_latex_table(df: pd.DataFrame, out_path: Path) -> None:
    rows = []

    for _, row in df.iterrows():
        rows.append(
            f"{latex_escape(row['Modelo_mostrar'])} & "
            f"{format_float(row['WER'])} & "
            f"{format_float(row['CER'])} & "
            f"{format_float(row['Tiempo_s'], 1)} & "
            f"{format_float(row['RTF'])} \\\\"
        )

    latex = rf"""
\begin{{table}}[htbp]
\centering
\small
\caption{{Comparación principal de modelos ASR frente al \textit{{ground truth}}.}}
\label{{tab:asr_comparison_main}}
\begin{{tabular}}{{lrrrr}}
\hline
\textbf{{Modelo}} & \textbf{{WER}} & \textbf{{CER}} & \textbf{{Tiempo (s)}} & \textbf{{RTF}} \\
\hline
{chr(10).join(rows)}
\hline
\end{{tabular}}

\begin{{flushleft}}
\footnotesize
\textit{{Nota:}} WER y CER representan las tasas de error a nivel de palabra y carácter, respectivamente. RTF indica el factor de tiempo real, calculado como el tiempo de ejecución dividido entre la duración del audio. Valores de RTF inferiores a 1 indican procesamiento más rápido que la duración real del audio.
\end{{flushleft}}
\end{{table}}
""".strip()

    out_path.write_text(latex, encoding="utf-8")


def write_hallucination_latex_table(df: pd.DataFrame, out_path: Path) -> None:
    rows = []

    for _, row in df.iterrows():
        rows.append(
            f"{latex_escape(row['Modelo_mostrar'])} & "
            f"{int(row['Diferencia_palabras'])} & "
            f"{int(row['Max_consecutive_repetitions'])} & "
            f"{int(row['Hallucination_index'])} & "
            f"{latex_escape(row['Hallucination_flag'])} \\\\"
        )

    latex = rf"""
\begin{{table}}[htbp]
\centering
\small
\caption{{Análisis de estabilidad textual y repeticiones anómalas.}}
\label{{tab:asr_hallucination_analysis}}
\begin{{tabular}}{{lrrrr}}
\hline
\textbf{{Modelo}} & \textbf{{$\Delta$ palabras}} & \textbf{{Rep. consec.}} & \textbf{{Índice}} & \textbf{{Nivel}} \\
\hline
{chr(10).join(rows)}
\hline
\end{{tabular}}

\begin{{flushleft}}
\footnotesize
\textit{{Nota:}} $\Delta$ palabras representa la diferencia entre el número de palabras transcritas y el número de palabras de la referencia manual. ``Rep. consec.'' indica la mayor repetición consecutiva detectada para secuencias de entre 5 y 10 palabras. El índice combina la longitud de la secuencia repetida y el número de repeticiones consecutivas. Esta métrica se utilizó como indicador heurístico de repeticiones anómalas, no como diagnóstico clínico ni como medida estándar de alucinación.
\end{{flushleft}}
\end{{table}}
""".strip()

    out_path.write_text(latex, encoding="utf-8")


def save_figure(name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_error_metrics(df: pd.DataFrame) -> None:
    plot_df = df.copy()
    plot_df["Modelo_plot"] = plot_df["Modelo_mostrar"]

    plt.figure(figsize=(10, 5))
    x = range(len(plot_df))
    width = 0.35

    plt.bar([i - width / 2 for i in x], plot_df["WER"], width, label="WER")
    plt.bar([i + width / 2 for i in x], plot_df["CER"], width, label="CER")

    plt.xticks(x, plot_df["Modelo_plot"], rotation=45, ha="right")
    plt.ylabel("Error")
    plt.title("WER y CER por modelo")
    plt.legend()
    plt.tight_layout()

    save_figure("asr_error_metrics")


def plot_execution_time(df: pd.DataFrame) -> None:
    plot_df = df.dropna(subset=["Tiempo_s"]).copy()
    plot_df["Modelo_plot"] = plot_df["Modelo_mostrar"]

    plt.figure(figsize=(10, 5))
    plt.bar(plot_df["Modelo_plot"], plot_df["Tiempo_s"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Tiempo de ejecución (s)")
    plt.title("Tiempo de ejecución por modelo")
    plt.tight_layout()

    save_figure("asr_execution_time")


def plot_time_vs_wer(df: pd.DataFrame) -> None:
    plot_df = df.dropna(subset=["Tiempo_s"]).copy()
    plot_df["Modelo_plot"] = plot_df["Modelo_mostrar"]

    plt.figure(figsize=(8, 5))
    plt.scatter(plot_df["Tiempo_s"], plot_df["WER"])

    for _, row in plot_df.iterrows():
        plt.annotate(
            row["Modelo_plot"],
            (row["Tiempo_s"], row["WER"]),
            fontsize=8,
        )

    plt.xlabel("Tiempo de ejecución (s)")
    plt.ylabel("WER")
    plt.title("Compromiso entre tiempo de ejecución y WER")
    plt.tight_layout()

    save_figure("asr_time_vs_wer")


def plot_rtf(df: pd.DataFrame) -> None:
    plot_df = df.dropna(subset=["RTF"]).copy()
    plot_df["Modelo_plot"] = plot_df["Modelo_mostrar"]

    plt.figure(figsize=(10, 5))
    plt.bar(plot_df["Modelo_plot"], plot_df["RTF"])
    plt.axhline(1.0, linestyle="--", linewidth=1)

    plt.xticks(rotation=45, ha="right")
    plt.ylabel("RTF")
    plt.title("Factor de tiempo real por modelo")
    plt.tight_layout()

    save_figure("asr_rtf")


def plot_rtf_vs_wer(df: pd.DataFrame) -> None:
    plot_df = df.dropna(subset=["RTF"]).copy()
    plot_df = plot_df[plot_df["RTF"] > 0]
    plot_df["Modelo_plot"] = plot_df["Modelo_mostrar"]

    plt.figure(figsize=(10, 6))
    plt.scatter(
        plot_df["RTF"],
        plot_df["WER"],
        s=55,
    )

    label_offsets = {
        "WhisperX Medium": (5, -14),
        "WhisperX Small": (5, 8),
        "WhisperX Base": (5, -14),
        "Vosk Small-ES": (5, 8),
        "whisper.cpp Tiny": (5, -3),
        "whisper.cpp Base": (5, 8),
        "whisper.cpp Small": (5, -14),
        "Nemotron 3.5 ASR 0.6B": (5, -14),
        "Qwen3-ASR 0.6B": (-105, 8),
    }

    for _, row in plot_df.iterrows():
        offset = label_offsets.get(
            row["Modelo_plot"],
            (5, 5),
        )

        plt.annotate(
            row["Modelo_plot"],
            (row["RTF"], row["WER"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
        )

    plt.axvline(
        1.0,
        linestyle="--",
        linewidth=1,
        label="Tiempo real (RTF = 1)",
    )

    plt.xscale("log")

    plt.xlabel("Factor de tiempo real, RTF (escala logarítmica)")
    plt.ylabel("WER")
    plt.title("Compromiso entre velocidad de procesamiento y WER")
    plt.legend()
    plt.tight_layout()

    save_figure("asr_rtf_vs_wer")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if not GT_PATH.exists():
        raise FileNotFoundError(f"No existe el ground truth: {GT_PATH}")

    gt_raw = load_ground_truth(GT_PATH)
    gt_norm = normalize_text(gt_raw)

    gt_words = len(gt_norm.split())

    rows = []

    for item in MODELS:
        pred_raw = load_prediction(item)

        if not pred_raw:
            source_path = item.get("txt") or item.get("json")
            print(
                f"AVISO: no se encontró transcripción para "
                f"{item['engine']} {item['model']}: {source_path}"
            )
            continue

        pred_norm = normalize_text(pred_raw)

        model_wer = wer(gt_norm, pred_norm)
        model_cer = cer(gt_norm, pred_norm)

        pred_words = len(pred_norm.split())

        exec_time = load_execution_time(item)
        rtf = (
            exec_time / AUDIO_DURATION_SECONDS
            if exec_time is not None
            else None
        )

        rep = consecutive_repetition_metrics(pred_norm)

        rows.append({
            "Motor": item["engine"],
            "Modelo": item["model"],
            "Modelo_mostrar": pretty_model_name(item["engine"], item["model"]),
            "WER": model_wer,
            "CER": model_cer,
            "Tiempo_s": exec_time,
            "RTF": rtf,
            "Palabras_GT": gt_words,
            "Palabras_pred": pred_words,
            "Diferencia_palabras": pred_words - gt_words,
            "Max_repeated_phrase": rep["max_repeated_phrase"],
            "Max_repeated_count": rep["max_repeated_count"],
            "Max_consecutive_repetitions": rep["max_consecutive_repetitions"],
            "Hallucination_index": rep["hallucination_index"],
            "Hallucination_flag": pretty_flag(rep["hallucination_flag"]),
        })

    df = pd.DataFrame(rows)

    if df.empty:
        raise RuntimeError("No se pudo evaluar ningún modelo. Revisa las rutas de runs/.")

    df = df.sort_values(
        ["WER", "CER", "Tiempo_s"],
        ascending=[True, True, True],
        na_position="last",
    )

    csv_path = RESULTS_DIR / "comparison.csv"
    json_path = RESULTS_DIR / "comparison.json"
    main_tex_path = RESULTS_DIR / "comparison_main.tex"
    hall_tex_path = RESULTS_DIR / "comparison_hallucinations.tex"

    df.to_csv(csv_path, index=False, encoding="utf-8")
    df.to_json(json_path, orient="records", force_ascii=False, indent=2)

    write_main_latex_table(df, main_tex_path)
    write_hallucination_latex_table(df, hall_tex_path)

    plot_error_metrics(df)
    plot_execution_time(df)
    plot_time_vs_wer(df)
    plot_rtf(df)
    plot_rtf_vs_wer(df)

    print("\n=== COMPARACIÓN ASR FRENTE A GROUND TRUTH ===\n")
    print(df.to_string(index=False))

    print("\nArchivos generados:")
    print(f"- {csv_path}")
    print(f"- {json_path}")
    print(f"- {main_tex_path}")
    print(f"- {hall_tex_path}")
    print(f"- {FIGURES_DIR / 'asr_error_metrics.pdf'}")
    print(f"- {FIGURES_DIR / 'asr_execution_time.pdf'}")
    print(f"- {FIGURES_DIR / 'asr_time_vs_wer.pdf'}")
    print(f"- {FIGURES_DIR / 'asr_rtf.pdf'}")
    print(f"- {FIGURES_DIR / 'asr_rtf_vs_wer.pdf'}")


if __name__ == "__main__":
    main()